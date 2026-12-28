"""In-memory microphone capture with adaptive energy VAD.

PRIVACY:
  * Nothing is recorded until record_utterance() is explicitly called.
  * Audio stays in RAM only (no .wav files written to disk).
"""
from __future__ import annotations

import io
import math
import queue
import threading
import time
import wave
from collections import deque
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples
PRE_ROLL_MS = 600
PRE_ROLL_FRAMES = max(1, int(round(PRE_ROLL_MS / FRAME_MS)))  # 20 frames = 600 ms in RAM


def float32_chunks_to_vad_frames(
    chunks: list[np.ndarray],
    max_ms: int = PRE_ROLL_MS,
) -> list[np.ndarray]:
    """Convert float32 [-1, 1] mono 16kHz chunks into at most max_ms of 30ms int16 frames in RAM."""
    if not chunks:
        return []
    raw = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
    if raw.size == 0:
        return []
    max_samples = max(FRAME_SAMPLES, int(SAMPLE_RATE * max_ms / 1000))
    if raw.size > max_samples:
        raw = raw[-max_samples:]
    pcm = np.clip(raw * 32767.0, -32768.0, 32767.0).astype(np.int16)
    n_frames = pcm.size // FRAME_SAMPLES
    if n_frames <= 0:
        return []
    tail = pcm[pcm.size - n_frames * FRAME_SAMPLES :]
    return [tail[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES].copy() for i in range(n_frames)]


class MicError(Exception):
    pass


def pcm_rms_level(samples: np.ndarray, scale: float = 5500.0) -> float:
    """Map int16 PCM samples to a smooth 0..1 UI level."""
    if samples.size == 0:
        return 0.0
    arr = samples.astype(np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 25.0:
        return 0.0
    return min(1.0, math.sqrt(rms / scale))


def frames_to_wav_bytes(frames: list[np.ndarray], sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode int16 mono PCM frames into in-memory WAV bytes (zero disk writes)."""
    if not frames:
        return b""
    pcm = np.concatenate(frames).astype(np.int16, copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class VadDetector:
    """Stateful energy VAD with RAM pre-roll, adaptive noise floor, and silence cutoff."""

    def __init__(
        self,
        silence_s: float = 1.0,
        max_record_s: float = 15.0,
        no_speech_timeout_s: float = 4.5,
        min_rms: float = 320.0,
        pre_roll_ms: int = PRE_ROLL_MS,
    ):
        self.silence_frames = max(5, int(silence_s * 1000 / FRAME_MS))
        self.max_frames = max(20, int(max_record_s * 1000 / FRAME_MS))
        self.no_speech_frames = max(15, int(no_speech_timeout_s * 1000 / FRAME_MS))
        self.min_rms = float(min_rms)
        self.pre_roll_max_frames = max(1, int(round(max(FRAME_MS, pre_roll_ms) / FRAME_MS)))

        self.pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_max_frames)
        self.captured: list[np.ndarray] = []
        self.noise_rms = min_rms * 0.45
        self.speech_started = False
        self.speech_at_open = False
        self.preroll_used_frames = 0
        self._seeded_remaining = 0
        self._open_voiced = 0
        self._voiced_run = 0
        self._silent_run = 0
        self._total = 0
        self._onset_frame = 0

    def seed_pre_roll(self, frames: list[np.ndarray]) -> None:
        """Load RAM frames captured before live VAD started (never triggers onset by itself)."""
        if not frames:
            return
        for fr in frames[-self.pre_roll_max_frames :]:
            arr = np.asarray(fr, dtype=np.int16).reshape(-1)
            if arr.size == FRAME_SAMPLES:
                self.pre_roll.append(arr.copy())
        self._seeded_remaining = len(self.pre_roll)

    def push(self, frame: np.ndarray) -> tuple[bool, float]:
        """Feed one 30 ms int16 frame. Returns (done, level_0_to_1)."""
        self._total += 1
        arr = frame.astype(np.float32)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        level = pcm_rms_level(frame)

        thresh = min(max(self.noise_rms * 2.8, self.min_rms), 3500.0)
        is_voice = rms >= thresh

        if self._total <= 3 and is_voice:
            self._open_voiced += 1
            if self._open_voiced >= 2:
                self.speech_at_open = True

        if not self.speech_started:
            if len(self.pre_roll) == self.pre_roll.maxlen and self._seeded_remaining > 0:
                self._seeded_remaining -= 1
            self.pre_roll.append(frame.copy())
            if is_voice:
                self._voiced_run += 1
                if self._voiced_run >= 3:  # ~90 ms onset avoids mouse clicks
                    self.speech_started = True
                    self.preroll_used_frames = self._seeded_remaining
                    self._onset_frame = max(0, self._total - self._voiced_run)
                    self.captured.extend(self.pre_roll)
                    self.pre_roll.clear()
                    self._seeded_remaining = 0
                    self._silent_run = 0
            else:
                self._voiced_run = 0
                # Adapt ambient noise floor gently before speech starts
                self.noise_rms = 0.9 * self.noise_rms + 0.1 * rms
                if self._total >= self.no_speech_frames:
                    return True, level
            return False, level

        self.captured.append(frame.copy())
        if is_voice:
            self._silent_run = 0
        else:
            self._silent_run += 1

        if self._silent_run >= self.silence_frames or len(self.captured) >= self.max_frames:
            return True, level
        return False, level

    def wav_bytes(self) -> bytes:
        if not self.speech_started or not self.captured:
            return b""
        return frames_to_wav_bytes(self.captured)

    def stats(self) -> dict[str, float | bool]:
        """Breakdown of onset wait, active speech, trailing silence, clipping, and pre-roll."""
        total_s = self._total * FRAME_MS / 1000.0
        if not self.speech_started or not self.captured:
            return {
                "onset_wait_s": total_s,
                "speech_s": 0.0,
                "trail_silence_s": 0.0,
                "audio_s": 0.0,
                "speech_at_open": self.speech_at_open,
                "preroll_s": 0.0,
            }
        onset_wait_s = self._onset_frame * FRAME_MS / 1000.0
        audio_s = len(self.captured) * FRAME_MS / 1000.0
        trail_frames = min(self._silent_run, len(self.captured))
        trail_silence_s = trail_frames * FRAME_MS / 1000.0
        speech_s = max(0.0, audio_s - trail_silence_s)
        return {
            "onset_wait_s": onset_wait_s,
            "speech_s": speech_s,
            "trail_silence_s": trail_silence_s,
            "audio_s": audio_s,
            "speech_at_open": self.speech_at_open,
            "preroll_s": self.preroll_used_frames * FRAME_MS / 1000.0,
        }


def record_utterance(
    stop_event: threading.Event,
    on_level: Callable[[float], None] | None = None,
    silence_s: float = 1.0,
    max_record_s: float = 15.0,
    no_speech_timeout_s: float = 4.5,
    min_rms: float = 320.0,
    stats_out: dict | None = None,
    pre_roll_ms: int = PRE_ROLL_MS,
    pre_roll_frames: list[np.ndarray] | None = None,
    before_capture: Callable[[], None] | None = None,
    stall_timeout_s: float | None = None,
) -> bytes:
    """Capture one spoken utterance from the default mic into WAV bytes in RAM.

    When before_capture (e.g. play_chime) is provided, the InputStream opens FIRST so
    the mic stays active across the chime/tail and buffers the last ~600 ms in RAM
    before live VAD starts (eliminating stream-open clipping).
    """
    try:
        import sounddevice as sd
    except ImportError as e:
        raise MicError("sounddevice is not installed") from e

    vad = VadDetector(
        silence_s=silence_s,
        max_record_s=max_record_s,
        no_speech_timeout_s=no_speech_timeout_s,
        min_rms=min_rms,
        pre_roll_ms=pre_roll_ms,
    )
    q: queue.Queue[np.ndarray] = queue.Queue()
    last_emit = 0.0
    stream_open_ms = 0.0
    chime_to_cap_ms: float | None = None

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    try:
        from .audio import open_input_stream_resilient

        t_open0 = time.perf_counter()
        with open_input_stream_resilient(
            sd,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            callback=callback,
        ):
            stream_open_ms = (time.perf_counter() - t_open0) * 1000.0
            pre_ring: deque[np.ndarray] = deque(maxlen=vad.pre_roll_max_frames)
            if pre_roll_frames:
                for fr in pre_roll_frames[-vad.pre_roll_max_frames :]:
                    arr = np.asarray(fr, dtype=np.int16).reshape(-1)
                    if arr.size == FRAME_SAMPLES:
                        pre_ring.append(arr.copy())

            if before_capture is not None and not stop_event.is_set():
                # Ensure the stream is actively delivering callbacks before running chime/tail
                try:
                    pre_ring.append(q.get(timeout=0.15))
                except queue.Empty:
                    pass
                before_capture()
                t_before_end = time.perf_counter()
                while True:
                    try:
                        pre_ring.append(q.get_nowait())
                    except queue.Empty:
                        break
                chime_to_cap_ms = (time.perf_counter() - t_before_end) * 1000.0

            if pre_ring:
                vad.seed_pre_roll(list(pre_ring))

            t_loop_start = time.monotonic()
            last_frame_at = t_loop_start
            stall_s = (
                max(0.05, float(stall_timeout_s))
                if stall_timeout_s is not None
                else max(1.0, min(float(no_speech_timeout_s) + 0.5, 5.0))
            )
            hard_deadline = t_loop_start + max(float(no_speech_timeout_s), float(max_record_s)) + 5.0

            while not stop_event.is_set():
                try:
                    frame = q.get(timeout=0.1)
                except queue.Empty:
                    now_m = time.monotonic()
                    if now_m >= hard_deadline or (now_m - last_frame_at) >= stall_s:
                        break
                    continue
                last_frame_at = time.monotonic()
                done, level = vad.push(frame)
                if on_level:
                    now = time.monotonic()
                    if now - last_emit >= 0.035 or done:
                        last_emit = now
                        on_level(level)
                if done:
                    break
    except Exception as e:
        if isinstance(e, MicError):
            raise
        raise MicError(f"Mic unavailable: {e}") from e
    finally:
        if on_level:
            on_level(0.0)
        if stats_out is not None:
            stats_out.update(vad.stats())
            stats_out["stream_open_ms"] = stream_open_ms
            if chime_to_cap_ms is not None:
                stats_out["chime_to_cap_ms"] = chime_to_cap_ms

    return vad.wav_bytes()
