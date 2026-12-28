"""Background two-stage wake listener (lwake Stage A + Whisper Stage B).

PRIVACY & MIC OWNERSHIP:
  * When enabled, opens the mic continuously for wake detection ONLY.
  * Live chunks stay in an in-RAM ring buffer and are immediately discarded.
  * Strictly one mic owner at a time: stops its InputStream before handing off
    to VAD capture and pauses while Piper speaks.
"""
from __future__ import annotations

from collections import deque
import queue
import threading
import time
import traceback
from typing import Callable

import numpy as np

from ..config import Settings
from ..logging_utils import log_line
from .audio import default_device_name, open_input_stream_resilient, reinit_portaudio
from .vad import PRE_ROLL_MS, float32_chunks_to_vad_frames
from .lwake_engine import (
    DEFAULT_REF_DIR,
    AsyncConfirmer,
    CandidateMeta,
    ConfirmRing,
    LWakeDetector,
    LWakeError,
    SAMPLE_RATE,
)

CHUNK_MS = 50
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)  # 800 samples


class WakeService:
    """Resident background wake detector integrated with Controller."""

    def __init__(
        self,
        settings: Settings,
        stt,
        on_wake: Callable[[], None],
        on_status: Callable[[str], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
        is_stt_busy: Callable[[], bool] | None = None,
        detector: LWakeDetector | None = None,
    ) -> None:
        self.s = settings
        self.stt = stt
        self._on_wake = on_wake
        self._on_status = on_status or (lambda _: None)
        self._on_notice = on_notice or (lambda _: None)
        self._is_stt_busy = is_stt_busy
        self._detector = detector

        self._stop = threading.Event()
        self._pause_ev = threading.Event()
        self._resume_signal = threading.Event()
        self._stream_closed_ev = threading.Event()
        self._stream_closed_ev.set()

        self._thread: threading.Thread | None = None
        self._status_lock = threading.Lock()
        self._status = "off"
        self._active = False
        self.last_confirm_ms: float = 0.0
        self._started_once = False
        self.stats_candidates = 0
        self.stats_confirmed = 0
        self.stats_rejected = 0
        self.stats_bypassed = 0
        self.stats_would_bypass = 0
        self.stats_bypass_whisper_rejected = 0
        self.stats_timeout_fallbacks = 0
        self.stats_timeout_fallback_rejected = 0
        self.stats_timeout_fallback_no_speech = 0
        self.last_wake_outcome: str = ""
        self._pending_fallback_speech_check = False
        # Passive 600 ms RAM ring buffer of post-confirm chunks (zero effect on wake logic/thresholds)
        self._post_confirm_lock = threading.Lock()
        self._post_confirm_ring: deque[np.ndarray] = deque(maxlen=max(1, int(round(PRE_ROLL_MS / CHUNK_MS))))

    def pop_post_wake_preroll_i16(self) -> list[np.ndarray]:
        """Return up to 600 ms of RAM audio captured during Stage B confirm (never on immediate bypass)."""
        with self._post_confirm_lock:
            chunks = list(self._post_confirm_ring)
            self._post_confirm_ring.clear()
        if self.last_confirm_ms < 500.0 or not chunks:
            return []
        return float32_chunks_to_vad_frames(chunks, max_ms=PRE_ROLL_MS)

    @property
    def status(self) -> str:
        with self._status_lock:
            return self._status

    @property
    def running(self) -> bool:
        return self._active and not self._stop.is_set()

    def _set_status(self, st: str, force: bool = False) -> None:
        with self._status_lock:
            if not force and st == self._status:
                return
            self._status = st
        self._on_status(st)

    def start(self, start_paused: bool = False) -> bool:
        """Load refs and launch background wake thread, or fall back cleanly to 'off'."""
        if not self.s.wake_enabled or self.s.wake_engine != "lwake":
            print(
                f"[urja-wake] disabled (WAKE_ENABLED={int(self.s.wake_enabled)}, WAKE_ENGINE={self.s.wake_engine})",
                flush=True,
            )
            self._set_status("off", force=True)
            return False

        if self._detector is None:
            ref_dir = self.s.wake_ref_dir or DEFAULT_REF_DIR
            self._detector = LWakeDetector(
                ref_dir=ref_dir,
                threshold=self.s.lwake_threshold,
                buffer_size=1.5,
                slide_size=0.25,
                min_gate_rms=0.015,
                max_gate_rms=self.s.wake_max_gate_rms,
                gate_multiplier=2.5,
                min_speech_rms=0.030,
                energy_gate_enabled=True,
                consensus=self.s.lwake_consensus,
            )
        try:
            info = self._detector.load()
        except (LWakeError, OSError) as exc:
            msg = f"Wake off: {exc}"
            print(f"[urja-wake] {msg}", flush=True)
            self._on_notice("Wake off: missing or invalid ref clips (PTT / Ctrl+Alt+U ready)")
            self._set_status("off", force=True)
            return False

        print(
            f"[urja-wake] loaded {len(info)} ref(s) from {self._detector.ref_dir} "
            f"(th={self.s.lwake_threshold:.2f}, consensus={self.s.lwake_consensus}, "
            f"cooldown={self.s.wake_cooldown_s:.1f}s)",
            flush=True,
        )
        self._stop.clear()
        if start_paused:
            self._pause_ev.set()
            self._set_status("paused")
        else:
            self._pause_ev.clear()
        self._active = True
        self._started_once = True
        self._thread = threading.Thread(target=self._run_guarded, daemon=True, name="urja-wake")
        self._thread.start()
        return True

    def pause(self, timeout_s: float = 1.5) -> None:
        """Pause wake listening and release the mic stream before VAD or TTS."""
        if not self.running:
            return
        self._pause_ev.set()
        self._resume_signal.set()
        if threading.current_thread() is not self._thread:
            self._stream_closed_ev.wait(timeout=timeout_s)
        self._set_status("paused")

    def resume(self) -> None:
        """Resume wake listening cleanly after a turn + Piper reply complete."""
        if not self.running:
            return
        self._pause_ev.clear()
        self._resume_signal.set()

    def stop(self) -> None:
        """Shut down the wake thread cleanly on app exit."""
        self._active = False
        self._stop.set()
        self._pause_ev.set()
        self._resume_signal.set()
        with self._post_confirm_lock:
            self._post_confirm_ring.clear()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self._stream_closed_ev.set()
        self._set_status("off", force=True)
        if self._started_once:
            self._started_once = False
            self.print_summary()

    def is_high_confidence_bypass(self, meta: CandidateMeta, det: LWakeDetector) -> bool:
        """Return True when Stage A match meets strict immediate bypass (best2 <= 0.115)."""
        if len(det.support) < self.s.wake_bypass_min_refs:
            return False
        gate = max(det.min_speech_rms, det.effective_gate_rms())
        return (
            meta.under_count >= self.s.wake_bypass_min_refs
            and meta.best2_mean <= self.s.wake_bypass_best2
            and meta.speech_rms >= gate
        )

    def is_timeout_fallback_ok(self, meta: CandidateMeta, det: LWakeDetector) -> bool:
        """Stage A-only fallback used ONLY when Stage B Whisper times out or errors."""
        if len(det.support) < self.s.wake_timeout_fallback_min_refs:
            return False
        gate = max(det.min_speech_rms, det.effective_gate_rms())
        return (
            meta.under_count >= self.s.wake_timeout_fallback_min_refs
            and meta.best2_mean <= self.s.wake_timeout_fallback_best2
            and meta.speech_rms >= gate
            and meta.speech_rms >= self.s.wake_timeout_fallback_min_rms
        )

    def record_wake_turn_result(self, had_speech: bool) -> None:
        """Called by Controller after the first post-wake capture to track false timeout-fallbacks."""
        if not self._pending_fallback_speech_check:
            return
        self._pending_fallback_speech_check = False
        if not had_speech:
            self.stats_timeout_fallback_no_speech += 1
            log_line("[urja-wake] timeout-fallback followed by no speech (possible false wake)")

    def _format_candidate_log(
        self,
        meta: CandidateMeta,
        n_refs: int,
        outcome: str,
        sim: float,
        ms: float,
        *,
        raw: str = "",
        norm: str = "",
        span: str = "",
    ) -> str:
        line = (
            f"[urja-wake] cand={meta.hit_name} dist={meta.best_dist:.4f} "
            f"under={meta.under_count}/{n_refs} best2={meta.best2_mean:.4f} "
            f"speech_rms={meta.speech_rms:.3f} outcome={outcome} "
            f"sim={sim:.2f} ms={ms:.0f}"
        )
        if self.s.wake_log_transcripts:
            line += f" transcript={raw!r} norm={norm!r} span={span!r}"
        return line

    def print_summary(self) -> None:
        """Print & log per-session wake candidate, shadow-bypass, and timeout-fallback statistics."""
        log_line(
            f"[urja-wake-summary] candidates={self.stats_candidates} "
            f"confirmed={self.stats_confirmed} rejected={self.stats_rejected} "
            f"bypassed={self.stats_bypassed} would_bypass={self.stats_would_bypass} "
            f"would_bypass_whisper_rejected={self.stats_bypass_whisper_rejected} "
            f"timeout_fallbacks={self.stats_timeout_fallbacks} "
            f"timeout_fallback_rejected={self.stats_timeout_fallback_rejected} "
            f"timeout_fallback_no_speech={self.stats_timeout_fallback_no_speech}"
        )

    def _run_guarded(self) -> None:
        try:
            self._run()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Wake crashed: {exc}")
            self._active = False
            self._stream_closed_ev.set()
            self._set_status("off", force=True)

    def _fire_wake(self) -> None:
        try:
            self._on_wake()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Wake handler error: {exc}")

    def _run(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            print(f"[urja-wake] sounddevice missing: {exc}", flush=True)
            self._on_notice("Wake off: sounddevice unavailable (PTT ready)")
            self._active = False
            self._set_status("off")
            return

        det = self._detector
        assert det is not None
        wake_phrases = [p.strip() for p in self.s.wake_phrases.split(",") if p.strip()] or ["hey urja"]
        confirm_ring = ConfirmRing(int(max(self.s.wake_confirm_buffer_s, det.buffer_size) * SAMPLE_RATE))
        post_target = int(max(0, self.s.wake_post_ms) * SAMPLE_RATE / 1000)
        last_dev_logged = ""
        err_streak = 0

        while not self._stop.is_set():
            if self._pause_ev.is_set():
                self._set_status("paused")
                self._resume_signal.wait(timeout=0.2)
                self._resume_signal.clear()
                continue

            q: queue.Queue[np.ndarray] = queue.Queue()

            def cb(indata, frames, time_info, status):  # noqa: ARG001
                q.put_nowait(indata[:, 0].copy())

            det.reset()
            confirm_ring.clear()
            confirmer = AsyncConfirmer()
            pending_post: tuple[CandidateMeta, int] | None = None
            last_cand_at = -1e9
            wake_fired = False

            def _dispatch_confirm(meta: CandidateMeta) -> None:
                if (self._is_stt_busy and self._is_stt_busy()) or getattr(self.stt, "busy", False):
                    print("[urja-wake] skipping Stage B confirm (real STT in progress)", flush=True)
                    self._set_status("listening")
                    return
                self._set_status("confirming")
                with self._post_confirm_lock:
                    self._post_confirm_ring.clear()
                confirmer.start(
                    meta,
                    confirm_ring.snapshot(),
                    self.stt,
                    wake_phrases,
                    self.s.wake_match_threshold,
                    self.s.wake_prompt_hint,
                    self.s.wake_confirm_timeout_s,
                    skip_if_busy=True,
                    is_busy=self._is_stt_busy,
                )

            try:
                self._stream_closed_ev.clear()
                with open_input_stream_resilient(
                    sd,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=CHUNK_SAMPLES,
                    callback=cb,
                ):
                    err_streak = 0
                    dev_name = default_device_name(sd, "input")
                    if dev_name != last_dev_logged:
                        last_dev_logged = dev_name
                        print(f"[urja-wake] mic device: {dev_name}", flush=True)
                    self._set_status("listening")

                    # Quick adaptive ambient calibration (~1.0 s) on stream start
                    cal_chunks: list[np.ndarray] = []
                    cal_got = 0
                    cal_target = SAMPLE_RATE
                    while cal_got < cal_target and not self._stop.is_set() and not self._pause_ev.is_set():
                        try:
                            c = q.get(timeout=0.05)
                            cal_chunks.append(c)
                            cal_got += c.size
                        except queue.Empty:
                            continue
                    if cal_chunks and not (self._stop.is_set() or self._pause_ev.is_set()):
                        det.seed_noise_floor(cal_chunks)

                    slide_buf: list[np.ndarray] = []
                    slide_count = 0

                    while not self._stop.is_set() and not self._pause_ev.is_set():
                        done_c = confirmer.poll()
                        if done_c is not None:
                            meta_c, res_b = done_c
                            ok_b, raw_b, norm_b, span_b, sim_b, ms_b = res_b
                            n_refs = len(det.support)
                            is_timeout_err = raw_b.startswith("(error/timeout:")
                            fallback_eligible = self.is_timeout_fallback_ok(meta_c, det)
                            would_bypass = fallback_eligible or self.is_high_confidence_bypass(meta_c, det)

                            self.stats_candidates += 1
                            if is_timeout_err:
                                if fallback_eligible:
                                    confirmed = True
                                    outcome = "timeout-fallback-yes"
                                    self.stats_confirmed += 1
                                    self.stats_timeout_fallbacks += 1
                                    self.stats_would_bypass += 1
                                else:
                                    confirmed = False
                                    outcome = "timeout-fallback-no"
                                    self.stats_rejected += 1
                                    self.stats_timeout_fallback_rejected += 1
                            else:
                                # Whisper answered -> its verdict ALWAYS stands (no fallback on reject)
                                confirmed = bool(ok_b)
                                outcome = "confirmed-whisper" if confirmed else "rejected-whisper"
                                if confirmed:
                                    self.stats_confirmed += 1
                                else:
                                    self.stats_rejected += 1
                                if would_bypass:
                                    self.stats_would_bypass += 1
                                    if not confirmed:
                                        self.stats_bypass_whisper_rejected += 1

                            log_line(
                                self._format_candidate_log(
                                    meta_c,
                                    n_refs,
                                    outcome,
                                    sim_b,
                                    ms_b,
                                    raw=raw_b,
                                    norm=norm_b,
                                    span=span_b,
                                )
                            )
                            if confirmed:
                                self.last_confirm_ms = float(ms_b)
                                self.last_wake_outcome = outcome
                                self._pending_fallback_speech_check = outcome == "timeout-fallback-yes"
                                wake_fired = True
                                self._pause_ev.set()
                                self._set_status("paused")
                                break
                            self._set_status("listening")

                        try:
                            chunk = q.get(timeout=0.05)
                        except queue.Empty:
                            continue

                        if pending_post is not None:
                            confirm_ring.push(chunk)
                            meta_p, collected = pending_post
                            collected += chunk.size
                            if collected >= post_target:
                                pending_post = None
                                _dispatch_confirm(meta_p)
                            else:
                                pending_post = (meta_p, collected)
                            continue

                        now = time.monotonic()
                        if confirmer.busy or (now - last_cand_at) < self.s.wake_cooldown_s:
                            # Keep draining the mic stream during confirm/cooldown; keep last ~600 ms in RAM while confirming
                            if confirmer.busy:
                                with self._post_confirm_lock:
                                    self._post_confirm_ring.append(chunk)
                            slide_buf.clear()
                            slide_count = 0
                            continue

                        confirm_ring.push(chunk)
                        slide_buf.append(chunk)
                        slide_count += chunk.size
                        if slide_count >= det.slide_samples:
                            slide = np.concatenate(slide_buf)
                            slide_buf.clear()
                            slide_count = 0
                            res = det.push_slide(slide)
                            if res.hit is not None and (now - last_cand_at) >= self.s.wake_cooldown_s:
                                last_cand_at = now
                                meta_p = CandidateMeta(
                                    hit_name=res.hit,
                                    best_dist=res.best_dist,
                                    under_count=res.under_count,
                                    best2_mean=res.best2_mean,
                                    speech_rms=res.speech_rms,
                                    window_rms=res.window_rms,
                                )
                                if self.is_high_confidence_bypass(meta_p, det):
                                    n_refs = len(det.support)
                                    self.stats_candidates += 1
                                    self.stats_confirmed += 1
                                    self.stats_bypassed += 1
                                    self.stats_would_bypass += 1
                                    log_line(
                                        self._format_candidate_log(
                                            meta_p,
                                            n_refs,
                                            "bypass",
                                            1.0,
                                            0.0,
                                            raw="(bypassed: high-confidence lwake)",
                                        )
                                    )
                                    self.last_confirm_ms = 0.0
                                    self.last_wake_outcome = "bypass"
                                    self._pending_fallback_speech_check = False
                                    wake_fired = True
                                    self._pause_ev.set()
                                    self._set_status("paused")
                                    break
                                if post_target > 0:
                                    pending_post = (meta_p, 0)
                                else:
                                    _dispatch_confirm(meta_p)
            except Exception as exc:
                err_streak += 1
                backoff = min(5.0, 1.0 * err_streak)
                print(f"[urja-wake] mic stream error (retry in {backoff:.1f}s): {exc}", flush=True)
                if err_streak == 1:
                    self._on_notice("Wake reconnecting mic (audio device changed)...")
                self._set_status("paused")
                if self._stop.wait(timeout=backoff):
                    break
                reinit_portaudio(sd)
                continue
            finally:
                self._stream_closed_ev.set()

            if self._stop.is_set():
                break

            if wake_fired:
                threading.Thread(target=self._fire_wake, daemon=True, name="urja-wake-turn").start()
