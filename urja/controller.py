"""Glue between input (text + speech), actions, hybrid brain, TTS, and the UI."""
from __future__ import annotations

import inspect
import io
import queue
import re
import threading
import time
import traceback
import wave
from dataclasses import dataclass, field
from typing import Callable

from .actions import ActionRunner, explain_intent, normalize_for_intent
from .bridge import UIBridge
from .brain import Brain
from .config import Settings
from .hotkey import GlobalHotkey
from .logging_utils import log_line
from .notes import NoteWriter, WriteIntent, infer_extension, parse_write_intent
from .people import PeopleStore, PersonEntry
from .research import ResearchIntent, ResearchRunner, parse_research_intent
from .power import (
    SHUTDOWN_CONFIRM_WINDOW_S,
    build_abort_args,
    build_shutdown_args,
    clamp_shutdown_delay,
    is_shutdown_cancel,
    is_shutdown_confirm,
    parse_power_intent,
    parse_shutdown_disambig,
    resolve_shutdown_exe,
    run_shutdown_command,
)
from .speech import MicError, PiperTTS, TTSError, WakeService, WhisperError, WhisperServer, play_chime, record_utterance
from .sysdiag import CpuSampler, power_snapshot, sample_point

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NON_SENTENCE_DOT_RE = re.compile(
    r"(?:"
    r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|approx|no|fig|vol|inc|ltd|co)\."
    r"|\b(?:e\.g|i\.e|u\.s|u\.k|d\.c|a\.m|p\.m)\."
    r"|\b[A-Za-z]\."
    r"|(?:^|\s)\d+\."
    r")$",
    re.I,
)


def split_tts_buffer(buf: str, *, force: bool = False) -> tuple[list[str], str]:
    """Split streamed LLM text into complete spoken sentences without chopping abbreviations or URLs."""
    if force:
        rem = buf.strip()
        return ([rem] if rem else []), ""
    if not buf:
        return [], ""

    ready: list[str] = []
    pos = 0
    for m in _SENTENCE_SPLIT_RE.finditer(buf):
        end = m.start()
        candidate = buf[pos:end]
        if buf[end - 1 : end] == "." and _NON_SENTENCE_DOT_RE.search(candidate.rstrip()):
            continue
        seg = candidate.strip()
        if seg:
            ready.append(seg)
        pos = m.end()

    tail = buf[pos:]
    # Only flush at end-of-buffer on unambiguous ! or ? (never bare '.', which could be 'U.S.' or 'google.com')
    stripped_tail = tail.strip()
    if len(stripped_tail) >= 12 and stripped_tail[-1] in "!?":
        ready.append(stripped_tail)
        tail = ""
    return ready, tail


def _wav_audio_seconds(wav_bytes: bytes) -> float:
    if not wav_bytes or len(wav_bytes) < 44:
        return 0.0
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            return (wf.getnframes() / sr) if sr > 0 else 0.0
    except Exception:
        return 0.0


@dataclass
class _TurnStats:
    wake_confirm_ms: float | None = None
    capture_ms: float = 0.0
    onset_wait_s: float = 0.0
    speech_s: float = 0.0
    trail_silence_s: float = 0.0
    chime_to_cap_ms: float | None = None
    speech_at_open: bool = False
    preroll_s: float = 0.0
    audio_s: float = 0.0
    stt_ms: float = 0.0
    whisper_t: int = 0
    route_ms: float = 0.0
    first_tok_ms: float | None = None
    first_audio_ms: float | None = None
    total_ms: float = 0.0
    brain: str = "LOCAL"
    qwen_cold: str = "na"
    ollama: dict = field(default_factory=dict)
    history_len: int = 0
    sys_hash: str = ""
    sys_identical: bool = False
    sys_stt: dict = field(default_factory=dict)
    sys_tok: dict = field(default_factory=dict)
    power: dict = field(default_factory=dict)
    wake_stt: str = "off"
    wake_llm: str = "off"
    ui_perf: dict | None = None


def _fmt_cpu(snap: dict) -> str:
    c = snap.get("cpu_pct")
    return f"{c:.0f}%" if isinstance(c, (int, float)) else "na"


def _log_turn_timing(st: _TurnStats) -> None:
    wc = f"{st.wake_confirm_ms:.0f}ms" if st.wake_confirm_ms is not None else "na"
    c2c = f"{st.chime_to_cap_ms:.0f}ms" if st.chime_to_cap_ms is not None else "na"
    sao = "yes" if st.speech_at_open else "no"
    ft = f"{st.first_tok_ms:.0f}ms" if st.first_tok_ms is not None else "na"
    fa = f"{st.first_audio_ms:.0f}ms" if st.first_audio_ms is not None else "na"
    ms_per_s = f"{st.stt_ms / st.audio_s:.0f}ms/s" if st.audio_s > 0.05 else "na"
    log_line(
        f"[urja-timing] wake_confirm={wc} capture={st.capture_ms:.0f}ms"
        f"(onset={st.onset_wait_s:.2f}s,speech={st.speech_s:.2f}s,trail={st.trail_silence_s:.2f}s,"
        f"chime_to_cap={c2c},speech_at_open={sao},preroll={st.preroll_s:.2f}s) "
        f"stt={st.stt_ms:.0f}ms({st.audio_s:.2f}s,{ms_per_s},-t={st.whisper_t}) "
        f"route={st.route_ms:.0f}ms first_tok={ft} first_audio={fa} "
        f"total={st.total_ms:.0f}ms brain={st.brain} qwen_cold={st.qwen_cold}"
    )
    ol = st.ollama or {}
    s1, s2 = st.sys_stt or {}, st.sys_tok or {}
    pw = st.power or {}
    ui_s = (
        f"{st.ui_perf.get('fps', 0):.1f}fps/{st.ui_perf.get('frameMs', 0):.1f}ms"
        if isinstance(st.ui_perf, dict)
        else "na"
    )
    log_line(
        f"[urja-diag] ollama(load={ol.get('load_ms', 0):.0f}ms peval={ol.get('prompt_eval_ms', 0):.0f}ms "
        f"eval={ol.get('eval_ms', 0):.0f}ms ptok={ol.get('prompt_tokens', 0)} "
        f"hist={st.history_len} sys={st.sys_hash or 'na'} same_sys={st.sys_identical} "
        f"nt={ol.get('num_thread', 'na')} ps={ol.get('ps_mb', -1)}MB/{ol.get('ps_vram_mb', -1)}MB) "
        f"http(hdr={ol.get('resp_headers_ms', 0):.0f}ms tok={ol.get('req_first_tok_ms', 0):.0f}ms "
        f"warm_q={ol.get('warm_overlap', False)}) "
        f"ram_avail(stt={s1.get('avail_mb', -1)}MB tok={s2.get('avail_mb', -1)}MB) "
        f"commit(stt={s1.get('commit_mb', -1)}MB tok={s2.get('commit_mb', -1)}MB) "
        f"pf(stt={s1.get('pagefile_mb', -1)}MB tok={s2.get('pagefile_mb', -1)}MB) "
        f"cpu(stt={_fmt_cpu(s1)} tok={_fmt_cpu(s2)}) "
        f"pwr={pw.get('ac', '?')}/{pw.get('battery_pct', 'na')}({pw.get('plan', '?')}) "
        f"wake(stt={st.wake_stt} llm={st.wake_llm}) ui={ui_s}"
    )


class Controller:
    FLUSH_S = 0.06   # batch streamed tokens -> fewer evaluate_js calls

    def __init__(
        self,
        brain: Brain,
        ui: UIBridge,
        actions: ActionRunner | None = None,
        settings: Settings | None = None,
        stt: WhisperServer | None = None,
        tts: PiperTTS | None = None,
        recorder=None,
        chime=None,
        wake: WakeService | None = None,
        hotkey: GlobalHotkey | None = None,
        on_show_window: Callable[[], None] | None = None,
        on_idle_timeout: Callable[[], None] | None = None,
        on_mic_state: Callable[[str], None] | None = None,
        on_writing_state: Callable[[bool], None] | None = None,
        on_quit: Callable[[str], None] | None = None,
        on_shutdown_state: Callable[[bool], None] | None = None,
        note_writer: NoteWriter | None = None,
        research_runner: ResearchRunner | None = None,
        people: PeopleStore | None = None,
        shutdown_runner=None,
        shutdown_exe_resolver=None,
        shutdown_confirm_timeout_s: float = SHUTDOWN_CONFIRM_WINDOW_S,
        followup_tail_s: float = 0.4,
    ):
        self.brain = brain
        self.ui = ui
        self.s = settings or getattr(brain, "s", None) or Settings()
        self.actions = actions or ActionRunner()
        self.stt = stt or WhisperServer(self.s.whisper_server_exe, self.s.whisper_model, self.s.whisper_threads)
        self.tts = tts or PiperTTS(self.s.piper_model)
        self._record = recorder or record_utterance
        self._chime = chime or play_chime
        self._wake = wake
        self._hotkey = hotkey
        self._on_show_window = on_show_window or (lambda: None)
        self._on_idle_timeout = on_idle_timeout or (lambda: None)
        self._on_mic_state = on_mic_state
        self._on_writing_state = on_writing_state
        self._on_quit = on_quit
        self._on_shutdown_state = on_shutdown_state
        self._note_writer = note_writer
        self._research_runner = research_runner
        self._people = people if people is not None else PeopleStore()
        self._shutdown_runner = shutdown_runner
        self._shutdown_exe_resolver = shutdown_exe_resolver or resolve_shutdown_exe
        self._shutdown_confirm_timeout_s = max(0.05, float(shutdown_confirm_timeout_s))
        self._followup_tail_s = max(0.0, float(followup_tail_s))

        self._cancel = threading.Event()
        self._write_cancel = threading.Event()
        self._listen_stop = threading.Event()
        self._listening = False
        self._writing_active = False
        self._research_active = False
        self._pending_write: WriteIntent | None = None
        self._pending_research: bool = False
        self._pending_people_disambig: tuple[PersonEntry, ...] | None = None
        self._pending_shutdown_confirm_until: float | None = None
        self._pending_shutdown_disambig_until: float | None = None
        self._shutdown_countdown_active = False
        self._shutdown_countdown_stop = threading.Event()
        self._shutdown_countdown_deadline = 0.0
        self._shutdown_countdown_thread: threading.Thread | None = None
        self._shutdown_lock = threading.Lock()
        self._mic_muted = False
        self._shutdown = False
        self._lock = threading.Lock()
        self._wake_gate_lock = threading.Lock()
        self._voice_busy = 0
        self._tts_busy = 0
        self._last_warm = 0.0
        self._qwen_cold_for_turn = "na"
        self._last_action_target = ""
        self._cpu = CpuSampler()
        self._cpu.prime()
        self._speech_ready = False

    def set_on_mic_state(self, callback: Callable[[str], None] | None) -> None:
        self._on_mic_state = callback
        self._notify_mic_state()

    def set_on_writing_state(self, callback: Callable[[bool], None] | None) -> None:
        self._on_writing_state = callback

    def set_on_shutdown_state(self, callback: Callable[[bool], None] | None) -> None:
        self._on_shutdown_state = callback

    @property
    def is_writing(self) -> bool:
        return self._writing_active or self._research_active

    @property
    def is_researching(self) -> bool:
        return self._research_active

    @property
    def is_shutdown_pending(self) -> bool:
        return self._shutdown_countdown_active

    def _notify_writing_state(self, active: bool) -> None:
        cb = self._on_writing_state
        if cb is not None:
            try:
                cb(bool(active))
            except Exception:
                pass

    def _notify_shutdown_state(self, active: bool) -> None:
        cb = self._on_shutdown_state
        if cb is not None:
            try:
                cb(bool(active))
            except Exception:
                pass

    def cancel_writing(self) -> bool:
        """Cancel an in-progress note writing or research job (Esc or tray Cancel writing)."""
        if not (self._writing_active or self._research_active):
            return False
        self._write_cancel.set()
        self.ui.set_notice("Canceling research..." if self._research_active else "Canceling writing...")
        return True

    def cancel_pc_shutdown(self, *, speak: bool = True, on_level: Callable[[float], None] | None = None) -> bool:
        """Cancel an active PC shutdown countdown via shutdown.exe /a (fixed args, shell=False)."""
        with self._shutdown_lock:
            if not self._shutdown_countdown_active:
                return False
            self._shutdown_countdown_stop.set()
            self._shutdown_countdown_active = False
            self._shutdown_countdown_deadline = 0.0
            if self._listening:
                self._listen_stop.set()
        self._notify_shutdown_state(False)

        exe = self._shutdown_exe_resolver()
        if exe is not None:
            ok, err = run_shutdown_command(build_abort_args(exe), runner=self._shutdown_runner)
            if not ok and err:
                self.ui.set_notice(f"Shutdown abort warning: {err}")
        log_line("[urja-power] shutdown cancelled")
        fn_cd = getattr(self.ui, "set_shutdown_countdown", None)
        if callable(fn_cd):
            fn_cd(0)
        msg = "Shutdown cancelled."
        if speak and self.s.auto_tts and self.tts.configured and not self._shutdown:
            self._speak_text(
                msg,
                threading.Event(),
                on_level=on_level or self.ui.set_level,
                on_start=lambda: (self.ui.set_state("speaking"), self.ui.set_transcript("urja", msg)),
            )
        else:
            self.ui.set_transcript("urja", msg)
        self.ui.set_notice(msg)
        self.ui.set_state("idle")
        return True

    def _get_note_writer(self) -> NoteWriter:
        if self._note_writer is None:
            self._note_writer = NoteWriter(
                self.s,
                getattr(self.brain, "cloud", None),
                getattr(self.brain, "local", None),
            )
        return self._note_writer

    def _get_research_runner(self) -> ResearchRunner:
        if self._research_runner is None:
            self._research_runner = ResearchRunner(
                self.s,
                getattr(self.brain, "cloud", None),
            )
        return self._research_runner

    @property
    def mic_muted(self) -> bool:
        return self._mic_muted

    def mic_state(self) -> str:
        """Return coarse mic indicator state for system tray: muted | active | live | off."""
        if self._mic_muted:
            return "muted"
        if self._listening or self._voice_busy > 0:
            return "active"
        wst = self._wake_status_str()
        if wst == "listening":
            return "live"
        if wst == "confirming":
            return "active"
        return "off"

    def _notify_mic_state(self) -> None:
        cb = self._on_mic_state
        if cb is not None:
            try:
                cb(self.mic_state())
            except Exception:
                pass

    def _ui_wake_status(self, status: str) -> None:
        shown = "off" if self._mic_muted else status
        fn = getattr(self.ui, "set_wake_status", None)
        if callable(fn):
            fn(shown)
        self._notify_mic_state()

    def set_mic_muted(self, muted: bool) -> bool:
        """Hard stop on mic listening: closes wake InputStream and aborts/blocks mic capture."""
        target = bool(muted)
        with self._wake_gate_lock:
            self._mic_muted = target
            if target:
                self._listen_stop.set()
                if self._wake is not None:
                    self._wake.pause()
            else:
                if (
                    self._voice_busy == 0
                    and self._tts_busy == 0
                    and not self._shutdown
                    and self._wake is not None
                ):
                    self._wake.resume()
        if target:
            self._ui_wake_status("off")
            self.ui.set_notice("Mic muted (hard stop)")
            print("[urja] mic muted (hard stop)", flush=True)
        else:
            self._ui_wake_status(self._wake_status_str())
            self.ui.set_notice("Mic live")
            print("[urja] mic unmuted", flush=True)
        self._notify_mic_state()
        return self._mic_muted

    def toggle_mic_mute(self) -> bool:
        return self.set_mic_muted(not self._mic_muted)

    def _show_ui(self) -> None:
        self._on_show_window()
        fn = getattr(self.ui, "set_visible", None)
        if callable(fn):
            fn(True)

    def _report_wake_speech(self, had_speech: bool) -> None:
        if self._wake is None:
            return
        fn = getattr(self._wake, "record_wake_turn_result", None)
        if callable(fn):
            fn(bool(had_speech))

    def _report_error(self, where: str, exc: Exception) -> None:
        traceback.print_exc()
        self.ui.set_notice(f"Error ({where}): {exc}")

    def is_stt_busy(self) -> bool:
        return bool(self._listening or self._voice_busy > 0 or getattr(self.stt, "busy", False))

    def _wake_status_str(self) -> str:
        if self._wake is None:
            return "off"
        st = getattr(self._wake, "status", None)
        if st is not None:
            return str(st)
        return "paused" if getattr(self._wake, "paused", False) else "listening"

    def _enter_wake_pause(self, kind: str) -> None:
        with self._wake_gate_lock:
            if kind == "voice":
                self._voice_busy += 1
            else:
                self._tts_busy += 1
            if self._wake is not None:
                self._wake.pause()
        self._notify_mic_state()

    def _exit_wake_pause(self, kind: str) -> None:
        with self._wake_gate_lock:
            if kind == "voice":
                self._voice_busy = max(0, self._voice_busy - 1)
            else:
                self._tts_busy = max(0, self._tts_busy - 1)
            if (
                self._voice_busy == 0
                and self._tts_busy == 0
                and not self._mic_muted
                and not self._shutdown
                and self._wake is not None
            ):
                self._wake.resume()
        self._notify_mic_state()

    def start_speech(self) -> None:
        """Start resident whisper-server (127.0.0.1), Piper voice, wake listener, and Ctrl+Alt+U."""
        if self._hotkey is None:
            self._hotkey = GlobalHotkey(
                callback=self.trigger_hotkey,
                on_error=self.ui.set_notice,
            )
        self._hotkey.start()

        def _boot():
            try:
                ok = True
                if self.stt.configured:
                    try:
                        self.stt.start()
                        print(f"[urja] whisper-server ready on 127.0.0.1:{self.stt.port} (pid {self.stt.pid})", flush=True)
                    except WhisperError as e:
                        ok = False
                        print(f"[urja] whisper-server unavailable: {e}", flush=True)
                        self.ui.set_notice(f"Speech STT unavailable: {e}")
                else:
                    ok = False
                    if self.s.wake_enabled:
                        print("[urja] wake disabled: whisper-server or model not configured", flush=True)
                if self.tts.configured:
                    try:
                        self.tts.load()
                        print(f"[urja] piper voice loaded ({self.tts.model_path.name})", flush=True)
                    except TTSError as e:
                        print(f"[urja] piper unavailable: {e}", flush=True)
                self._speech_ready = ok
                self.ui.set_speech_ready(ok)

                if self._shutdown:
                    return
                if not ok:
                    self._ui_wake_status("off")
                    if self.s.wake_enabled:
                        self.ui.set_notice("Wake off: whisper-server unavailable (Ctrl+Alt+U / PTT ready)")
                    return
                if self._wake is None:
                    self._wake = WakeService(
                        self.s,
                        self.stt,
                        on_wake=self.on_wake,
                        on_status=self._ui_wake_status,
                        on_notice=self.ui.set_notice,
                        is_stt_busy=self.is_stt_busy,
                    )
                start_paused = self._voice_busy > 0 or self._tts_busy > 0 or self._mic_muted
                self._wake.start(start_paused=start_paused)
                self._notify_mic_state()
            except Exception as exc:
                self._report_error("speech-boot", exc)
                self._ui_wake_status("off")

        threading.Thread(target=_boot, daemon=True, name="urja-speech-boot").start()

    def shutdown(self) -> None:
        self._shutdown = True
        self._cancel.set()
        self._write_cancel.set()
        self._shutdown_countdown_stop.set()
        self._listen_stop.set()
        if self._hotkey is not None:
            self._hotkey.stop()
        if self._wake is not None:
            self._wake.stop()
        cd_th = self._shutdown_countdown_thread
        if cd_th is not None and cd_th.is_alive() and threading.current_thread() is not cd_th:
            cd_th.join(timeout=1.5)
        self._shutdown_countdown_thread = None
        self.stt.stop()

    def warm(self) -> None:
        """No-op: qwen loads on demand when routed to LOCAL brain (zero queued /api/generate)."""
        return

    def ask(self, text: str) -> None:
        text = (text or "").strip()[:2000]
        if not text:
            return
        if self._shutdown_countdown_active and is_shutdown_cancel(text):
            self.ui.set_transcript("user", text)
            threading.Thread(target=self.cancel_pc_shutdown, daemon=True, name="urja-cancel-shutdown").start()
            return
        if self.is_writing:
            p_intent = parse_power_intent(text)
            if p_intent is not None and p_intent.kind == "cancel_job":
                self.ui.set_transcript("user", text)
                self.cancel_writing()
                msg = "Cancelling the current job."
                self.ui.set_transcript("urja", msg)
                return
            what = "researching" if self._research_active else "writing a file"
            msg = f"I'm already {what}. Press Esc, say abort, or click Cancel writing in the tray."
            self.ui.set_notice(msg)
            self.ui.set_transcript("urja", msg)
            return
        self._cancel.set()
        self._cancel = cancel = threading.Event()
        threading.Thread(target=self._run, args=(text, cancel), daemon=True, name="urja-ask").start()

    def toggle_listen(self) -> None:
        """Push-to-talk: start recording, or stop early if already listening."""
        if self.is_writing:
            self.ui.set_notice("Job in progress (press Esc or tray Cancel writing)")
            return
        if self._mic_muted:
            self.ui.set_notice("Mic is muted (unmute from tray)")
            return
        if self._listening:
            self._listen_stop.set()
            return
        self._cancel.set()
        self._cancel = cancel = threading.Event()
        self._listen_stop = stop_ev = threading.Event()
        threading.Thread(
            target=self._listen_and_ask,
            args=(stop_ev, cancel),
            kwargs={"followup": True},
            daemon=True,
            name="urja-ptt",
        ).start()

    def on_wake(self) -> None:
        """Triggered after two-stage wake confirms 'Hey Urja' and releases the wake mic."""
        if self._mic_muted or self.is_writing:
            return
        if self._shutdown or self._listening or self._lock.locked():
            if not self._shutdown and not self._mic_muted and not self.is_writing and self._wake is not None and not self._listening and self._tts_busy == 0:
                self._wake.resume()
            return
        self._cancel.set()
        self._cancel = cancel = threading.Event()
        self._listen_stop = stop_ev = threading.Event()
        confirm_ms = getattr(self._wake, "last_confirm_ms", None) if self._wake is not None else None
        self._listen_and_ask(stop_ev, cancel, from_wake=True, followup=True, wake_confirm_ms=confirm_ms)

    def trigger_hotkey(self) -> None:
        """Triggered by global Ctrl+Alt+U hotkey, even when window is hidden/minimized."""
        if self._shutdown:
            return
        self._show_ui()
        if self.is_writing:
            self.ui.set_notice("Job in progress (press Esc or tray Cancel writing)")
            return
        if self._mic_muted:
            self.ui.set_notice("Mic is muted (unmute from tray)")
            return
        if self._listening:
            return
        self._cancel.set()
        self._cancel = cancel = threading.Event()
        self._listen_stop = stop_ev = threading.Event()
        threading.Thread(
            target=self._listen_and_ask,
            args=(stop_ev, cancel),
            kwargs={"from_wake": True, "followup": True},
            daemon=True,
            name="urja-hotkey-listen",
        ).start()

    def _recorder_supports_preroll(self) -> bool:
        if self._record is record_utterance:
            return True
        try:
            params = inspect.signature(self._record).parameters
            return "before_capture" in params
        except (TypeError, ValueError):
            return False

    def _log_intent(
        self,
        heard: str,
        normalized: str,
        decision: str,
        target: str = "",
        reason: str = "",
    ) -> None:
        """Emit [urja-intent] diagnostic line; write to urja.log ONLY when LOG_COMMAND_TRANSCRIPTS=1."""
        why = f" ({reason})" if reason else ""
        line = f"[urja-intent] heard={heard!r} normalized={normalized!r} -> {decision} target={target!r}{why}"
        if getattr(self.s, "log_command_transcripts", False):
            log_line(line)
        else:
            print(line, flush=True)

    def _listen_and_ask(
        self,
        stop_ev: threading.Event,
        cancel: threading.Event,
        from_wake: bool = False,
        followup: bool = False,
        wake_confirm_ms: float | None = None,
    ) -> None:
        self._enter_wake_pause("voice")
        ended_idle = False
        try:
            with self._lock:
                if cancel.is_set() or self._shutdown:
                    return
                if from_wake:
                    self._show_ui()
                if not self.stt.configured:
                    self.ui.set_notice("Speech STT not ready (missing whisper-server or model)")
                    self.ui.set_state("idle")
                    return

                turn_idx = 0
                follow_deadline = 0.0
                pending_tail_wait = 0.0
                supports_preroll = self._recorder_supports_preroll()
                while not cancel.is_set() and not self._shutdown and not self._mic_muted:
                    is_first = turn_idx == 0
                    if not is_first:
                        remaining = follow_deadline - time.monotonic()
                        if self._pending_shutdown_confirm_until is not None:
                            rem_conf = self._pending_shutdown_confirm_until - time.monotonic()
                            if rem_conf <= 0:
                                self._expire_pending_shutdown_confirm()
                                self.ui.set_state("idle")
                                ended_idle = True
                                break
                            remaining = min(remaining, rem_conf) if remaining > 0 else rem_conf
                        if remaining <= 0:
                            self.ui.set_state("idle")
                            ended_idle = True
                            break
                        timeout_s = max(0.5, remaining)
                    else:
                        timeout_s = self.s.vad_no_speech_timeout_s
                        if self._pending_shutdown_confirm_until is not None:
                            rem_conf = self._pending_shutdown_confirm_until - time.monotonic()
                            if rem_conf <= 0:
                                self._expire_pending_shutdown_confirm()
                                self.ui.set_state("idle")
                                ended_idle = True
                                break
                            timeout_s = max(0.5, min(timeout_s, rem_conf))
                    turn_t0 = time.perf_counter()

                    self._listening = True
                    cap_stats: dict = {}
                    fallback_c2c_ms: float | None = None
                    try:
                        if not self._shutdown_countdown_active:
                            self.ui.set_state("listening")
                        rec_kwargs: dict = {
                            "silence_s": self.s.vad_silence_s,
                            "max_record_s": self.s.vad_max_record_s,
                            "no_speech_timeout_s": timeout_s,
                            "min_rms": self.s.vad_min_rms,
                            "stats_out": cap_stats,
                        }
                        if supports_preroll:
                            if is_first:
                                wake_pre = []
                                if from_wake and self._wake is not None:
                                    pop_fn = getattr(self._wake, "pop_post_wake_preroll_i16", None)
                                    if callable(pop_fn):
                                        wake_pre = pop_fn()
                                if wake_pre:
                                    rec_kwargs["pre_roll_frames"] = wake_pre
                                rec_kwargs["before_capture"] = self._chime
                            elif pending_tail_wait > 0.0:
                                wait_s = pending_tail_wait
                                pending_tail_wait = 0.0
                                rec_kwargs["before_capture"] = lambda w=wait_s: cancel.wait(w)
                            wav_bytes = self._record(stop_ev, on_level=self.ui.set_level, **rec_kwargs)
                        else:
                            if is_first:
                                self._chime()
                                t_chime_end = time.perf_counter()
                            else:
                                t_chime_end = None
                            try:
                                wav_bytes = self._record(stop_ev, on_level=self.ui.set_level, **rec_kwargs)
                            except TypeError:
                                rec_kwargs.pop("stats_out", None)
                                wav_bytes = self._record(stop_ev, on_level=self.ui.set_level, **rec_kwargs)
                            if t_chime_end is not None and "chime_to_cap_ms" not in cap_stats:
                                fallback_c2c_ms = float(cap_stats.get("stream_open_ms", 0.0))
                    except MicError as e:
                        if self._pending_shutdown_confirm_until is not None:
                            self._expire_pending_shutdown_confirm()
                        self.ui.set_notice(str(e))
                        self.ui.set_state("idle")
                        ended_idle = True
                        break
                    except Exception as exc:
                        if self._pending_shutdown_confirm_until is not None:
                            self._expire_pending_shutdown_confirm()
                        self._report_error("mic-capture", exc)
                        self.ui.set_state("idle")
                        ended_idle = True
                        break
                    finally:
                        self._listening = False
                        self.ui.set_level(0.0)

                    t_cap_end = time.perf_counter()
                    if cancel.is_set() or self._mic_muted or not wav_bytes:
                        if self._pending_shutdown_confirm_until is not None and not cancel.is_set():
                            self._expire_pending_shutdown_confirm()
                        if is_first and from_wake and not cancel.is_set() and not self._mic_muted and not wav_bytes:
                            self._report_wake_speech(False)
                        if not self._shutdown_countdown_active:
                            self.ui.set_state("idle")
                        ended_idle = not cancel.is_set() and not self._mic_muted
                        break

                    if not self._shutdown_countdown_active:
                        self.ui.set_state("thinking")
                    sys_at_stt = sample_point(self._cpu)
                    pwr = power_snapshot()
                    wake_at_stt = self._wake_status_str()
                    t_stt0 = time.perf_counter()
                    try:
                        stt_prompt = self._stt_prompt()
                        text = self.stt.transcribe(wav_bytes, prompt=stt_prompt) if stt_prompt else self.stt.transcribe(wav_bytes)
                    except WhisperError as e:
                        if self._pending_shutdown_confirm_until is not None:
                            self._expire_pending_shutdown_confirm()
                        self.ui.set_notice(str(e))
                        self.ui.set_state("idle")
                        ended_idle = True
                        break
                    except Exception as exc:
                        if self._pending_shutdown_confirm_until is not None:
                            self._expire_pending_shutdown_confirm()
                        self._report_error("stt", exc)
                        self.ui.set_state("idle")
                        ended_idle = True
                        break
                    t_stt1 = time.perf_counter()

                    if not text or cancel.is_set():
                        if self._pending_shutdown_confirm_until is not None and not cancel.is_set():
                            self._expire_pending_shutdown_confirm()
                            self.ui.set_state("idle")
                            ended_idle = True
                            break
                        if is_first and from_wake and not text and not cancel.is_set():
                            self._report_wake_speech(False)
                        if not text:
                            self.ui.set_notice("No speech recognized")
                        if not self._shutdown_countdown_active:
                            self.ui.set_state("idle")
                        if not text and followup and not cancel.is_set() and not stop_ev.is_set():
                            turn_idx += 1
                            cancel.wait(self._followup_tail_s)
                            if is_first:
                                follow_deadline = time.monotonic() + self.s.wake_followup_idle_s
                            continue
                        ended_idle = not cancel.is_set()
                        break

                    if is_first and from_wake:
                        self._report_wake_speech(True)

                    audio_s = _wav_audio_seconds(wav_bytes) or float(cap_stats.get("audio_s", 0.0))
                    c2c_val = cap_stats.get("chime_to_cap_ms", fallback_c2c_ms) if is_first else None
                    stats = _TurnStats(
                        wake_confirm_ms=wake_confirm_ms if is_first else None,
                        capture_ms=(t_cap_end - turn_t0) * 1000.0,
                        onset_wait_s=float(cap_stats.get("onset_wait_s", 0.0)),
                        speech_s=float(cap_stats.get("speech_s", 0.0)),
                        trail_silence_s=float(cap_stats.get("trail_silence_s", 0.0)),
                        chime_to_cap_ms=float(c2c_val) if c2c_val is not None else None,
                        speech_at_open=bool(cap_stats.get("speech_at_open", False)),
                        preroll_s=float(cap_stats.get("preroll_s", 0.0)),
                        audio_s=audio_s,
                        stt_ms=(t_stt1 - t_stt0) * 1000.0,
                        whisper_t=self.s.whisper_threads,
                        qwen_cold="na",
                        sys_stt=sys_at_stt,
                        power=pwr,
                        wake_stt=wake_at_stt,
                    )
                    end_window = self._process_text(text, cancel, wait_tts=followup, turn_stats=stats)
                    stats.total_ms = (time.perf_counter() - turn_t0) * 1000.0
                    _log_turn_timing(stats)

                    if end_window or not followup or cancel.is_set() or stop_ev.is_set():
                        if cancel.is_set():
                            self.ui.set_state("idle")
                        ended_idle = end_window or (followup and not cancel.is_set())
                        break

                    turn_idx += 1
                    # Brief mic-closed tail after Piper finishes; absorb remainder into pre-roll stream open
                    if self._followup_tail_s > 0:
                        if supports_preroll:
                            closed_tail = min(0.12, self._followup_tail_s)
                            cancel.wait(closed_tail)
                            pending_tail_wait = max(0.0, self._followup_tail_s - closed_tail)
                        else:
                            cancel.wait(self._followup_tail_s)
                    if self._pending_shutdown_confirm_until is not None:
                        follow_deadline = self._pending_shutdown_confirm_until
                    elif self._shutdown_countdown_active:
                        follow_deadline = max(
                            time.monotonic() + self.s.wake_followup_idle_s,
                            self._shutdown_countdown_deadline + 1.0,
                        )
                    else:
                        follow_deadline = time.monotonic() + self.s.wake_followup_idle_s
        except Exception as exc:
            self._report_error("listen-loop", exc)
            self.ui.set_state("idle")
            ended_idle = True
        finally:
            self._listening = False
            self.ui.set_level(0.0)
            if ended_idle:
                self._pending_write = None
                self._pending_research = False
                self._pending_people_disambig = None
                self._pending_shutdown_disambig_until = None
                if self._pending_shutdown_confirm_until is not None:
                    self._expire_pending_shutdown_confirm()
            self._exit_wake_pause("voice")
            if ended_idle and not self._shutdown and not self._shutdown_countdown_active:
                self._on_idle_timeout()

    def _run(self, text: str, cancel: threading.Event) -> None:
        try:
            with self._lock:
                if cancel.is_set():
                    return
                self._process_text(text, cancel)
        except Exception as exc:
            self._report_error("ask", exc)
            self.ui.set_state("idle")

    def _stt_prompt(self) -> str | None:
        if not getattr(self.s, "stt_prompt_enabled", True):
            return None
        custom = (getattr(self.s, "stt_prompt_hint", "") or "").strip()
        if custom:
            return None if custom.lower() in ("0", "off", "none") else custom
        hint = getattr(self.actions, "stt_prompt_hint", lambda: "")()
        if getattr(self.s, "people_in_stt_hint", False):
            names = self._people.stt_hint_names()
            if names:
                base = hint.rstrip(". ")
                extra = ", ".join(names)
                hint = f"{base}, {extra}." if base else f"{extra}."
        return hint or None

    def _speak_text(
        self,
        text: str,
        cancel: threading.Event,
        already_paused: bool = False,
        on_level: Callable[[float], None] | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        if not (self.s.auto_tts and self.tts.configured) or cancel.is_set():
            if on_start is not None and not cancel.is_set():
                on_start()
            if already_paused:
                self._exit_wake_pause("tts")
            return
        if not already_paused:
            self._enter_wake_pause("tts")
        started = [False]

        def _fire_start() -> None:
            if not started[0]:
                started[0] = True
                if on_start is not None:
                    on_start()

        try:
            if isinstance(self.tts, PiperTTS):
                self.tts.speak(text, cancel, on_level=on_level or self.ui.set_level, on_start=_fire_start)
            else:
                _fire_start()
                self.tts.speak(text, cancel, on_level=on_level or self.ui.set_level)
        except TTSError as e:
            _fire_start()
            self.ui.set_notice(str(e))
        except Exception as exc:
            _fire_start()
            self._report_error("tts", exc)
        finally:
            if not started[0] and not cancel.is_set():
                _fire_start()
            self._exit_wake_pause("tts")

    def _execute_write_job(
        self,
        intent: WriteIntent,
        *,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """Run one bounded note-writing job, open in allowlisted Notepad, and give short voice feedback."""
        if self.is_writing:
            msg = "I'm already busy with a writing or research job. Press Esc or click Cancel writing in the tray."
            self.ui.set_notice(msg)
            self.ui.set_transcript("urja", msg)
            return

        ui = self.ui
        writer = self._get_note_writer()
        self._write_cancel = cancel_w = threading.Event()
        self._writing_active = True
        self._enter_wake_pause("voice")
        self._notify_writing_state(True)

        hb_stop = threading.Event()
        t0 = time.monotonic()
        last_chars = [0]

        def _emit_prog(elapsed_s: float, chars: int) -> None:
            last_chars[0] = chars
            fn = getattr(ui, "set_writing_progress", None)
            if callable(fn):
                fn(elapsed_s, chars)

        def _heartbeat() -> None:
            while not hb_stop.wait(timeout=0.5):
                if cancel_w.is_set() or self._shutdown:
                    return
                _emit_prog(time.monotonic() - t0, last_chars[0])

        try:
            will_speak = bool(self.s.auto_tts and self.tts.configured)
            use_cloud = bool(
                self.s.note_use_cloud
                and not intent.force_local
                and getattr(getattr(self.brain, "cloud", None), "available", False)
            )
            ui.set_brain("CLOUD" if use_cloud else "LOCAL")

            # Short acknowledgement at start (never speaks or shows generated content)
            if will_speak:
                self._speak_text(
                    "On it.",
                    threading.Event(),
                    on_level=on_level or ui.set_level,
                    on_start=lambda: (ui.set_state("speaking"), ui.set_transcript("urja", "On it.")),
                )
            else:
                ui.set_transcript("urja", "On it.")

            ui.set_state("writing")
            _emit_prog(0.0, 0)
            hb = threading.Thread(target=_heartbeat, daemon=True, name="urja-write-hb")
            hb.start()

            res = writer.run(intent, cancel_w, on_progress=_emit_prog)
            hb_stop.set()
            ui.set_brain(res.brain.upper())

            spoken = res.spoken_message
            if res.file_path is not None:
                open_res = self.actions.open_file_in_notepad(res.file_path, writer._root())
                if not open_res.ok:
                    spoken = f"Saved {res.filename}, but couldn't open Notepad: {open_res.message}"

            if will_speak and not self._shutdown:
                self._speak_text(
                    spoken,
                    threading.Event(),
                    on_level=on_level or ui.set_level,
                    on_start=lambda: (ui.set_state("speaking"), ui.set_transcript("urja", spoken)),
                )
            else:
                ui.set_transcript("urja", spoken)
            if res.partial or not res.ok:
                ui.set_notice(spoken)
        except Exception as exc:
            self._report_error("note-writer", exc)
        finally:
            hb_stop.set()
            self._writing_active = False
            self._notify_writing_state(False)
            self._exit_wake_pause("voice")
            ui.set_state("idle")

    def _execute_research_job(
        self,
        intent: ResearchIntent,
        *,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """Run one bounded voice-research job, open report in Notepad and images in Chrome."""
        if self.is_writing:
            msg = "I'm already busy with a writing or research job. Press Esc or click Cancel writing in the tray."
            self.ui.set_notice(msg)
            self._say_short(msg, on_level=on_level)
            return

        ui = self.ui
        runner = self._get_research_runner()
        pre_err = runner.preflight_error()
        if pre_err is not None:
            ui.set_notice(pre_err)
            self._say_short(pre_err, on_level=on_level)
            ui.set_state("idle")
            return

        self._write_cancel = cancel_r = threading.Event()
        self._research_active = True
        self._enter_wake_pause("voice")
        self._notify_writing_state(True)

        def _emit_prog(stage: str, detail: str) -> None:
            fn = getattr(ui, "set_research_progress", None)
            if callable(fn):
                fn(stage, detail)

        try:
            ui.set_brain("CLOUD")
            start_msg = f"Researching {intent.topic}."
            ui.set_notice(start_msg)
            self._say_short(start_msg, on_level=on_level)

            ui.set_state("writing")
            _emit_prog("searching", f"searching: {intent.topic[:40]}")

            res = runner.run(intent, cancel_r, on_progress=_emit_prog)
            spoken = res.spoken_message
            if res.file_path is not None:
                open_res = self.actions.open_file_in_notepad(res.file_path, runner._root())
                if not open_res.ok:
                    spoken = f"Saved {res.filename}, but couldn't open Notepad: {open_res.message}"
                if res.open_images and not cancel_r.is_set():
                    img_res = self.actions.open_image_search(intent.topic)
                    if not img_res.ok and not res.partial:
                        spoken = f"Done. I saved {res.filename} and opened it in Notepad, but couldn't open image search: {img_res.message}"

            if not self._shutdown:
                self._say_short(spoken, on_level=on_level)
            if res.partial or not res.ok:
                ui.set_notice(spoken)
        except Exception as exc:
            self._report_error("research", exc)
        finally:
            self._research_active = False
            self._notify_writing_state(False)
            self._exit_wake_pause("voice")
            ui.set_state("idle")

    def _say_short(
        self,
        msg: str,
        *,
        cancel: threading.Event | None = None,
        on_level: Callable[[float], None] | None = None,
        keep_state: bool = False,
    ) -> None:
        ui = self.ui
        ev = cancel if cancel is not None else threading.Event()
        if self.s.auto_tts and self.tts.configured and not ev.is_set() and not self._shutdown:
            def _on_start():
                if not keep_state:
                    ui.set_state("speaking")
                ui.set_transcript("urja", msg)
            self._speak_text(msg, ev, on_level=on_level or ui.set_level, on_start=_on_start)
        else:
            ui.set_transcript("urja", msg)

    def _reply_person(
        self,
        person: PersonEntry,
        *,
        cancel: threading.Event,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """Display person.text and speak person.spoken; log ONLY 'people-memory hit' (never name/answer)."""
        log_line("[urja-people] people-memory hit")
        ui = self.ui
        ui.set_brain("LOCAL")
        if self.s.auto_tts and self.tts.configured and not cancel.is_set() and not self._shutdown:
            def _on_start():
                ui.set_state("speaking")
                ui.set_transcript("urja", person.text)
            self._speak_text(person.spoken, cancel, on_level=on_level or ui.set_level, on_start=_on_start)
        else:
            ui.set_transcript("urja", person.text)
        ui.set_state("idle")

    def _expire_pending_shutdown_confirm(self, on_level: Callable[[float], None] | None = None) -> None:
        if self._pending_shutdown_confirm_until is None:
            return
        self._pending_shutdown_confirm_until = None
        log_line("[urja-power] shutdown cancelled")
        self._say_short("Okay, cancelled.", on_level=on_level)

    def _execute_voice_quit(self, on_level: Callable[[float], None] | None = None) -> None:
        self._say_short("Quitting. Goodbye.", on_level=on_level)
        if self._on_quit is not None:
            self._on_quit("voice quit")

    def _request_pc_shutdown(self, on_level: Callable[[float], None] | None = None) -> None:
        if not self.s.allow_pc_shutdown:
            msg = "PC shutdown is disabled in settings."
            self.ui.set_notice(msg)
            self._say_short(msg, on_level=on_level)
            self.ui.set_state("idle")
            return
        if self._shutdown_countdown_active:
            self._say_short("Shutdown is already counting down. Say cancel to stop.", on_level=on_level, keep_state=True)
            return
        log_line("[urja-power] shutdown requested")
        self._say_short("Shut down the PC? Say confirm to continue, or cancel.", on_level=on_level)
        # Start the 10 s confirmation timer AFTER Piper finishes prompting
        self._pending_shutdown_confirm_until = time.monotonic() + self._shutdown_confirm_timeout_s
        self.ui.set_state("idle")

    def _start_pc_shutdown_countdown(self, on_level: Callable[[float], None] | None = None) -> None:
        if not self.s.allow_pc_shutdown:
            self._say_short("PC shutdown is disabled in settings.", on_level=on_level)
            self.ui.set_state("idle")
            return
        exe = self._shutdown_exe_resolver()
        if exe is None:
            msg = "Could not find Windows shutdown.exe."
            self.ui.set_notice(msg)
            self._say_short(msg, on_level=on_level)
            self.ui.set_state("idle")
            return
        delay = clamp_shutdown_delay(self.s.shutdown_delay_s)
        argv = build_shutdown_args(exe, delay)
        ok, err = run_shutdown_command(argv, runner=self._shutdown_runner)
        if not ok:
            msg = f"Could not schedule shutdown: {err or 'unknown error'}."
            self.ui.set_notice(msg)
            self._say_short(msg, on_level=on_level)
            self.ui.set_state("idle")
            return

        log_line("[urja-power] shutdown confirmed")
        self._shutdown_countdown_stop.clear()
        self._shutdown_countdown_active = True
        self._shutdown_countdown_deadline = time.monotonic() + delay
        self._notify_shutdown_state(True)

        fn_cd = getattr(self.ui, "set_shutdown_countdown", None)
        if callable(fn_cd):
            fn_cd(delay)
        else:
            self.ui.set_state("shutdown")

        def _tick() -> None:
            while not self._shutdown_countdown_stop.wait(timeout=1.0):
                if self._shutdown or not self._shutdown_countdown_active:
                    return
                rem = int(round(self._shutdown_countdown_deadline - time.monotonic()))
                if rem <= 0:
                    self._shutdown_countdown_active = False
                    self._notify_shutdown_state(False)
                    if callable(fn_cd):
                        fn_cd(0)
                    return
                if callable(fn_cd):
                    fn_cd(rem)

        cd_th = threading.Thread(target=_tick, daemon=True, name="urja-shutdown-countdown")
        self._shutdown_countdown_thread = cd_th
        cd_th.start()
        self._say_short(
            f"Shutting down in {delay} seconds. Say cancel to stop.",
            on_level=on_level,
            keep_state=True,
        )

    def _process_text(
        self,
        text: str,
        cancel: threading.Event,
        wait_tts: bool = False,
        turn_stats: _TurnStats | None = None,
    ) -> bool:
        """Process one user utterance. Returns True if user asked to end the listening window."""
        ui = self.ui
        t_proc0 = time.perf_counter()
        first_audio_recorded = False

        def _tts_level(lvl: float) -> None:
            nonlocal first_audio_recorded
            if turn_stats is not None and not first_audio_recorded:
                first_audio_recorded = True
                turn_stats.first_audio_ms = (time.perf_counter() - t_proc0) * 1000.0
            ui.set_level(lvl)

        norm_text = normalize_for_intent(text)

        # 1. Active PC shutdown countdown: voice "cancel"/"stop"/"abort" aborts immediately
        if self._shutdown_countdown_active and is_shutdown_cancel(text):
            self._log_intent(text, norm_text, "shutdown_cancel", reason="active countdown voice cancel")
            ui.set_transcript("user", text)
            self.cancel_pc_shutdown(on_level=_tts_level)
            return False

        # 2. Pending two-step PC shutdown confirmation: ONLY the very next utterance within 10s
        if self._pending_shutdown_confirm_until is not None:
            deadline = self._pending_shutdown_confirm_until
            self._pending_shutdown_confirm_until = None
            ui.set_transcript("user", text)
            if time.monotonic() <= deadline and is_shutdown_confirm(text):
                self._log_intent(text, norm_text, "shutdown_confirm", reason="confirmed within window")
                self._start_pc_shutdown_countdown(on_level=_tts_level)
            else:
                self._log_intent(text, norm_text, "shutdown_confirm_rejected", reason="not confirmed or expired")
                log_line("[urja-power] shutdown cancelled")
                self._say_short("Okay, cancelled.", on_level=_tts_level)
                ui.set_state("idle")
            return False

        # 3. Pending bare "shutdown" disambiguation ("Do you mean the PC or the URJA program?")
        if self._pending_shutdown_disambig_until is not None:
            deadline = self._pending_shutdown_disambig_until
            self._pending_shutdown_disambig_until = None
            ui.set_transcript("user", text)
            if time.monotonic() <= deadline:
                choice = parse_shutdown_disambig(text)
                if choice == "urja":
                    self._log_intent(text, norm_text, "quit_app", reason="disambiguated to urja")
                    self._execute_voice_quit(on_level=_tts_level)
                    return True
                if choice == "pc":
                    self._log_intent(text, norm_text, "shutdown_pc", reason="disambiguated to pc")
                    self._request_pc_shutdown(on_level=_tts_level)
                    return False
            self._log_intent(text, norm_text, "shutdown_disambig_cancelled", reason="unrecognized or expired")
            self._say_short("Okay, cancelled.", on_level=_tts_level)
            ui.set_state("idle")
            return False

        # 4. Follow-up answer to a pending bare write request (e.g. "plan my day" -> tasks & times)
        if self._pending_write is not None:
            pending = self._pending_write
            if norm_text in ("stop", "cancel", "abort", "never mind", "nevermind", "that's all", "thats all", "forget it"):
                self._pending_write = None
                ui.set_transcript("user", text)
                ui.set_transcript("urja", "Okay.")
                ui.set_state("idle")
                return True
            self._pending_write = None
            ui.set_transcript("user", text)
            combined_req = f"{pending.raw_request}: {text}"
            ext = infer_extension(combined_req) if pending.ext == ".txt" else pending.ext
            combined = WriteIntent(
                raw_request=combined_req,
                topic=pending.topic,
                kind=pending.kind,
                ext=ext,
                force_local=pending.force_local or bool(re.search(r"\b(?:privately|offline|locally)\b", text, re.I)),
                needs_clarification=False,
            )
            self._execute_write_job(combined, on_level=_tts_level)
            return False

        # 4b. Follow-up answer to "Research what?"
        if self._pending_research:
            self._pending_research = False
            if norm_text in ("stop", "cancel", "abort", "never mind", "nevermind", "that's all", "thats all", "forget it"):
                ui.set_transcript("user", text)
                ui.set_transcript("urja", "Okay.")
                ui.set_state("idle")
                return True
            ui.set_transcript("user", text)
            follow_intent = ResearchIntent(
                raw_request=text,
                topic=text.strip(" .!?,;:"),
                needs_clarification=False,
                reason="research topic follow-up",
            )
            self._execute_research_job(follow_intent, on_level=_tts_level)
            return False

        # 4c. Follow-up answer to people-memory "Which one?" disambiguation
        if self._pending_people_disambig is not None:
            cands = self._pending_people_disambig
            self._pending_people_disambig = None
            ui.set_transcript("user", text)
            if norm_text in ("stop", "cancel", "abort", "never mind", "nevermind", "that's all", "thats all", "forget it"):
                ui.set_transcript("urja", "Okay.")
                ui.set_state("idle")
                return True
            picked = self._people.resolve_disambiguation(text, cands)
            if picked is not None:
                if turn_stats is not None:
                    turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                    turn_stats.brain = "LOCAL"
                    turn_stats.qwen_cold = "na"
                    turn_stats.wake_llm = self._wake_status_str()
                self._reply_person(picked, cancel=cancel, on_level=_tts_level)
                return False
            self._say_short("I didn't catch which one.", cancel=cancel, on_level=_tts_level)
            ui.set_state("idle")
            return False

        # 5. Deterministic voice quit & PC shutdown intents (before actions and before LLM)
        p_intent = parse_power_intent(text)
        if p_intent is not None:
            if p_intent.kind == "cancel_job":
                if self.is_writing:
                    self._log_intent(text, norm_text, "cancel_job", reason=p_intent.reason)
                    ui.set_transcript("user", text)
                    was_research = self._research_active
                    self.cancel_writing()
                    self._say_short("Research cancelled." if was_research else "Writing cancelled.", on_level=_tts_level)
                    return False
                # No active job/countdown -> fall through normally (do not quit on bare "abort"/"cancel")
            else:
                self._log_intent(text, norm_text, p_intent.kind, reason=p_intent.reason)
                ui.set_transcript("user", text)
                if turn_stats is not None:
                    turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                    turn_stats.brain = "LOCAL"
                    turn_stats.qwen_cold = "na"
                    turn_stats.wake_llm = self._wake_status_str()
                ui.set_brain("LOCAL")
                if p_intent.kind == "quit_app":
                    self._execute_voice_quit(on_level=_tts_level)
                    return True
                if p_intent.kind == "shutdown_pc":
                    self._request_pc_shutdown(on_level=_tts_level)
                    return False
                if p_intent.kind == "ambiguous_shutdown":
                    self._say_short("Do you mean the PC or the URJA program?", on_level=_tts_level)
                    self._pending_shutdown_disambig_until = time.monotonic() + self.s.wake_followup_idle_s
                    ui.set_state("idle")
                    return False

        # 5b. Deterministic local people memory (BEFORE actions/LLM; NEVER logs name or answer)
        p_lookup = self._people.lookup(text)
        if p_lookup is not None:
            ui.set_transcript("user", text)
            if turn_stats is not None:
                turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                turn_stats.brain = "LOCAL"
                turn_stats.qwen_cold = "na"
                turn_stats.wake_llm = self._wake_status_str()
            if p_lookup.kind == "hit" and p_lookup.person is not None:
                self._reply_person(p_lookup.person, cancel=cancel, on_level=_tts_level)
                return False
            if p_lookup.kind == "ambiguous" and p_lookup.candidates:
                self._pending_people_disambig = p_lookup.candidates
                ui.set_brain("LOCAL")
                self._say_short("Which one?", cancel=cancel, on_level=_tts_level)
                ui.set_state("idle")
                return False

        ui.set_transcript("user", text)

        # Allowlisted local actions, built-in clock, and early stop phrases first
        try:
            act = self.actions.try_handle(text, last_target=self._last_action_target)
        except TypeError:
            act = self.actions.try_handle(text)
        if act.handled:
            decision = "stop" if act.kind == "stop_listen" else (act.kind or "denied")
            self._log_intent(text, norm_text, decision, target=act.target, reason=act.reason)
            if act.ok and act.target and act.kind in ("web_search", "open_app", "open_site", "find_files"):
                self._last_action_target = act.target
            if turn_stats is not None:
                turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                turn_stats.brain = "LOCAL"
                turn_stats.qwen_cold = "na"
                turn_stats.wake_llm = self._wake_status_str()
            ui.set_brain("LOCAL")
            if act.kind == "stop_listen":
                ui.set_transcript("urja", act.message)
                ui.set_state("idle")
                return True
            will_speak = bool(self.s.auto_tts and self.tts.configured and not cancel.is_set())
            if act.kind in ("clock", "memory"):
                if will_speak:
                    def _on_start_spoken():
                        ui.set_state("speaking")
                        ui.set_transcript("urja", act.message)
                    self._speak_text(act.message, cancel, on_level=_tts_level, on_start=_on_start_spoken)
                else:
                    ui.set_transcript("urja", act.message)
                ui.set_state("idle")
                return False
            if act.ok:
                ui.set_state("idle")
                ui.set_state("action")   # action lock-on reticle (~1.4s)
                if will_speak:
                    self._enter_wake_pause("tts")
                    th = threading.Thread(
                        target=self._speak_text,
                        args=(act.message, cancel),
                        kwargs={
                            "already_paused": True,
                            "on_level": _tts_level,
                            "on_start": lambda: ui.set_transcript("urja", act.message),
                        },
                        daemon=True,
                        name="urja-act-tts",
                    )
                    th.start()
                    if wait_tts:
                        th.join()
                else:
                    ui.set_transcript("urja", act.message)
            else:
                ui.set_notice(act.message)
                if will_speak:
                    def _on_start_denied():
                        ui.set_state("speaking")
                        ui.set_transcript("urja", act.message)
                    self._speak_text(act.message, cancel, on_level=_tts_level, on_start=_on_start_denied)
                else:
                    ui.set_transcript("urja", act.message)
                ui.set_state("idle")
            return False

        # Deterministic voice research intent (before note-writer and chat LLM; never logs topic)
        r_intent = parse_research_intent(text)
        if r_intent is not None:
            if turn_stats is not None:
                turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                turn_stats.brain = "CLOUD"
                turn_stats.qwen_cold = "na"
                turn_stats.wake_llm = self._wake_status_str()
            if r_intent.needs_clarification:
                self._pending_research = True
                self._say_short(r_intent.clarification_question, cancel=cancel, on_level=_tts_level)
                ui.set_state("idle")
                return False
            self._execute_research_job(r_intent, on_level=_tts_level)
            return False

        # Deterministic note/code/schedule writing intent (before chat LLM)
        w_intent = parse_write_intent(text)
        if w_intent is not None:
            if turn_stats is not None:
                turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                turn_stats.brain = "LOCAL" if w_intent.force_local else "CLOUD"
                turn_stats.qwen_cold = "na"
                turn_stats.wake_llm = self._wake_status_str()
            if w_intent.needs_clarification:
                self._pending_write = w_intent
                q_msg = w_intent.clarification_question
                will_speak = bool(self.s.auto_tts and self.tts.configured and not cancel.is_set())
                if will_speak:
                    self._speak_text(
                        q_msg,
                        cancel,
                        on_level=_tts_level,
                        on_start=lambda: (ui.set_state("speaking"), ui.set_transcript("urja", q_msg)),
                    )
                else:
                    ui.set_transcript("urja", q_msg)
                ui.set_state("idle")
                return False
            self._execute_write_job(w_intent, on_level=_tts_level)
            return False

        brain_reason = act.reason or "no command pattern matched"
        self._log_intent(text, norm_text, "brain", target="", reason=brain_reason)

        ui.set_state("thinking")
        use_tts = bool(self.s.auto_tts and self.tts.configured)
        pipelined_tts = bool(use_tts and isinstance(self.tts, PiperTTS))
        tts_q: queue.Queue[str | None] | None = queue.Queue() if use_tts else None
        tts_err: list[str] = []
        tts_threads: list[threading.Thread] = []
        ui_reply_lock = threading.Lock()
        ui_reply_started = [False]
        spoken_chunks: list[str] = []

        def _reveal_spoken_chunk(chunk_text: str) -> None:
            if not chunk_text or cancel.is_set():
                return
            with ui_reply_lock:
                ui.set_state("speaking")
                if not ui_reply_started[0]:
                    ui_reply_started[0] = True
                    ui.reply_begin()
                    ui.reply_append(chunk_text)
                else:
                    ui.reply_append(" " + chunk_text)
                spoken_chunks.append(chunk_text)

        if use_tts and tts_q is not None:
            self._enter_wake_pause("tts")
            if pipelined_tts:
                play_q: queue.Queue[tuple[str, list] | None] = queue.Queue(maxsize=4)
                play_done = threading.Event()

                def _put_play(item: tuple[str, list] | None) -> bool:
                    while not (cancel.is_set() or play_done.is_set()):
                        try:
                            play_q.put(item, timeout=0.1)
                            return True
                        except queue.Full:
                            continue
                    return False

                def _synth_worker():
                    try:
                        while not (cancel.is_set() or play_done.is_set()):
                            chunk = tts_q.get()
                            if chunk is None or cancel.is_set() or play_done.is_set():
                                return
                            try:
                                audio_chunks = list(self.tts.synthesize_chunks(chunk))
                            except TTSError as e:
                                tts_err.append(str(e))
                                return
                            except Exception as exc:
                                traceback.print_exc()
                                tts_err.append(f"Audio error: {exc}")
                                return
                            if not _put_play((chunk, audio_chunks)):
                                return
                    finally:
                        if not play_done.is_set():
                            _put_play(None)

                def _play_items():
                    while not cancel.is_set():
                        try:
                            item = play_q.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if item is None or cancel.is_set():
                            return
                        yield item

                def _play_worker():
                    try:
                        self.tts.play_audio_stream(
                            _play_items(),
                            cancel,
                            on_level=_tts_level,
                            on_chunk_start=_reveal_spoken_chunk,
                        )
                    except TTSError as e:
                        tts_err.append(str(e))
                    except Exception as exc:
                        traceback.print_exc()
                        tts_err.append(f"Audio error: {exc}")
                    finally:
                        play_done.set()
                        self._exit_wake_pause("tts")

                th_synth = threading.Thread(target=_synth_worker, daemon=True, name="urja-tts-synth")
                th_play = threading.Thread(target=_play_worker, daemon=True, name="urja-tts-play")
                th_synth.start()
                th_play.start()
                tts_threads.extend([th_synth, th_play])
            else:
                def _tts_worker():
                    try:
                        while True:
                            chunk = tts_q.get()
                            if chunk is None or cancel.is_set():
                                return
                            shown_c = [False]

                            def _show_c(c=chunk):
                                if not shown_c[0]:
                                    shown_c[0] = True
                                    _reveal_spoken_chunk(c)

                            try:
                                _show_c()
                                self.tts.speak(chunk, cancel, on_level=_tts_level)
                            except TTSError as e:
                                _show_c()
                                tts_err.append(str(e))
                                return
                            except Exception as exc:
                                _show_c()
                                traceback.print_exc()
                                tts_err.append(f"Audio error: {exc}")
                                return
                    finally:
                        self._exit_wake_pause("tts")

                th_tts = threading.Thread(target=_tts_worker, daemon=True, name="urja-tts")
                th_tts.start()
                tts_threads.append(th_tts)

        buf: list[str] = []
        full_tokens: list[str] = []
        tts_buf = ""
        last_flush = time.monotonic()
        started = False
        routed_recorded = False

        def flush():
            nonlocal last_flush
            if buf:
                ui.reply_append("".join(buf))
                buf.clear()
            last_flush = time.monotonic()

        def push_tts(force: bool = False):
            nonlocal tts_buf
            if tts_q is None:
                return
            ready, tts_buf = split_tts_buffer(tts_buf, force=force)
            for sent in ready:
                tts_q.put(sent)

        for ev in self.brain.ask(text, cancel):
            if cancel.is_set():
                break
            k = ev.kind
            if k == "route":
                b_name = ev.data["route"].upper()
                ui.set_brain(b_name)
                if turn_stats is not None:
                    if not routed_recorded:
                        routed_recorded = True
                        turn_stats.route_ms = (time.perf_counter() - t_proc0) * 1000.0
                    turn_stats.brain = b_name
                    turn_stats.wake_llm = self._wake_status_str()
            elif k == "token":
                tok = ev.data["text"]
                if not started:
                    started = True
                    if turn_stats is not None and turn_stats.first_tok_ms is None:
                        turn_stats.first_tok_ms = (time.perf_counter() - t_proc0) * 1000.0
                        turn_stats.sys_tok = sample_point(self._cpu)
                        get_perf = getattr(ui, "get_perf", None)
                        turn_stats.ui_perf = get_perf() if callable(get_perf) else None
                    if not use_tts:
                        ui.reply_begin()
                        ui.set_state("speaking")
                full_tokens.append(tok)
                if use_tts:
                    tts_buf += tok
                    push_tts(force=False)
                else:
                    buf.append(tok)
                    if time.monotonic() - last_flush >= self.FLUSH_S:
                        flush()
            elif k == "done":
                if turn_stats is not None:
                    ol = ev.data.get("ollama") or {}
                    turn_stats.ollama = ol
                    turn_stats.history_len = int(ev.data.get("history_len") or 0)
                    turn_stats.sys_hash = str(ev.data.get("sys_hash") or "")
                    turn_stats.sys_identical = bool(ev.data.get("sys_identical", False))
                    if ol.get("qwen_cold"):
                        turn_stats.qwen_cold = str(ol["qwen_cold"])
                    elif turn_stats.brain == "CLOUD":
                        turn_stats.qwen_cold = "na"
            elif k == "fallback":
                buf.clear()
                full_tokens.clear()
                tts_buf = ""
                if started and not use_tts:
                    ui.reply_discard()
                started = False
                ui.set_brain("LOCAL")
                if turn_stats is not None:
                    turn_stats.brain = "LOCAL"
                ui.set_state("thinking")
                ui.set_notice(f"cloud failed ({ev.data['reason']}) - using local")
            elif k == "offline":
                ui.set_offline(True)
            elif k == "online":
                ui.set_offline(False)
            elif k == "error":
                ui.set_transcript("urja", f"[{ev.data['reason']}]")

        if not use_tts:
            flush()
            if started:
                ui.reply_end()
        else:
            if tts_q is not None:
                if not cancel.is_set():
                    push_tts(force=True)
                tts_q.put(None)
            for th in tts_threads:
                th.join()
            # If TTS failed before revealing the full reply, display remaining text so nothing is lost
            full_text = "".join(full_tokens).strip()
            if full_text and not cancel.is_set():
                shown_text = " ".join(spoken_chunks).strip()
                if not ui_reply_started[0]:
                    ui.reply_begin()
                    ui.reply_append(full_text)
                    ui_reply_started[0] = True
                elif len(shown_text) < len(full_text) and tts_err:
                    rem = full_text[len(shown_text):].lstrip()
                    if rem:
                        ui.reply_append(" " + rem)
            if ui_reply_started[0]:
                ui.reply_end()
        if tts_err:
            ui.set_notice(tts_err[0])
        ui.set_level(0.0)
        if not cancel.is_set():
            ui.set_state("idle")
        return False
