"""Resident Piper TTS (OHF-Voice/piper1-gpl) with live playback volume metering.

Audio is synthesized and played completely in memory (zero .wav files on disk).
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import app_dir, bundle_dir
from .audio import adapt_pcm16, default_device_name, open_output_stream_resilient
from .vad import pcm_rms_level

# Spoken-only normalization so Piper/espeak-ng pronounces replies cleanly
# (strips markdown/symbols, expands times/dates/units/abbreviations, fixes proper names)
# without changing the text displayed in the chat transcript.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://(?:www\.)?([^\s/)\],.;!?]+)[^\s)\]]*", re.I)
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_EMPH_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}|_{2,3}([^_]+)_{2,3}|`([^`]+)`|~~([^~]+)~~")
_TZ_OFFSET_RE = re.compile(r"\b(UTC|GMT)\s*([+-])\s*(\d{1,2})(?::(\d{2}))?\b", re.I)
_TIME_ZERO_RE = re.compile(r"\b(\d{1,2}):00\s*(AM|PM)\b", re.I)
_TIME_OH_RE = re.compile(r"\b(\d{1,2}):0([1-9])\s*(AM|PM)\b", re.I)
_MONTHS_SHORT = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "aug": "August", "sep": "September", "sept": "September",
    "oct": "October", "nov": "November", "dec": "December",
}
_DATE_DAY_MON_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\.?(?=\b|\s|$)", re.I
)
_DATE_MON_DAY_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\.?\s+(\d{1,2})\b", re.I
)
_WORD_SLASH_RE = re.compile(r"\b(and|yes|true|local|on|he|his|him)/(or|no|false|cloud|off|she|her)\b", re.I)
_UNDERSCORE_WORD_RE = re.compile(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])")
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]+")

_TTS_REPLACEMENTS = (
    (re.compile(r"\be\.g\.?,?", re.I), "for example,"),
    (re.compile(r"\bi\.e\.?,?", re.I), "that is,"),
    (re.compile(r"\bvs\.?(?=\s|$)", re.I), "versus"),
    (re.compile(r"\betc\.?(?=\s|$)", re.I), "et cetera"),
    (re.compile(r"\bapprox\.?(?=\s|$)", re.I), "approximately"),
    (re.compile(r"°\s*C\b"), " degrees Celsius"),
    (re.compile(r"°\s*F\b"), " degrees Fahrenheit"),
    (re.compile(r"°"), " degrees"),
    (re.compile(r"\bkm/h\b", re.I), "kilometers per hour"),
    (re.compile(r"\bm/s\b", re.I), "meters per second"),
    (re.compile(r"\bmph\b", re.I), "miles per hour"),
    (re.compile(r"\b24/7\b"), "24 7"),
    (re.compile(r"\s*[—–]\s*"), ", "),
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"\s*→\s*|\s*->\s*"), " to "),
    (re.compile(r"\s*×\s*"), " times "),
    (re.compile(r"\s*÷\s*"), " divided by "),
    (re.compile(r"\s*≈\s*"), " approximately "),
    (re.compile(r"\s*≠\s*"), " not equal to "),
    (re.compile(r"\s*≤\s*"), " less than or equal to "),
    (re.compile(r"\s*≥\s*"), " greater than or equal to "),
    (re.compile(r"\burja\b", re.I), "Oorja"),
)


def _for_speech(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = _FENCE_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub(r"\1", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    for _ in range(3):
        new_s = _MD_EMPH_RE.sub(lambda m: next(g for g in m.groups() if g is not None), s)
        if new_s == s:
            break
        s = new_s
    # Strip any remaining stray markdown syntax tokens that espeak reads verbatim ("asterisk", "tilde")
    s = re.sub(r"[*`~#|]+", " ", s)
    s = _EMOJI_RE.sub(" ", s)
    s = _TZ_OFFSET_RE.sub(
        lambda m: (
            f"{m.group(1).upper()} {'plus' if m.group(2) == '+' else 'minus'} "
            f"{m.group(3)}" + (f" {m.group(4)}" if m.group(4) else "")
        ),
        s,
    )
    s = _TIME_ZERO_RE.sub(r"\1 \2", s)
    s = _TIME_OH_RE.sub(r"\1 oh \2 \3", s)
    s = _DATE_DAY_MON_RE.sub(lambda m: f"{m.group(1)} {_MONTHS_SHORT[m.group(2).lower()]}", s)
    s = _DATE_MON_DAY_RE.sub(lambda m: f"{_MONTHS_SHORT[m.group(1).lower()]} {m.group(2)}", s)
    s = _WORD_SLASH_RE.sub(r"\1 \2", s)
    s = _UNDERSCORE_WORD_RE.sub(" ", s)
    for pat, repl in _TTS_REPLACEMENTS:
        s = pat.sub(repl, s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class TTSError(Exception):
    pass


def play_chime() -> None:
    """Short, soft two-tone wake/listen chime in RAM."""
    try:
        import sounddevice as sd
    except ImportError:
        return
    sr = 22050
    t1 = np.linspace(0, 0.055, int(sr * 0.055), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 0.075, int(sr * 0.075), endpoint=False, dtype=np.float32)
    env1 = np.sin(np.pi * t1 / 0.055)
    env2 = np.sin(np.pi * t2 / 0.075)
    tone = np.concatenate([
        0.14 * env1 * np.sin(2 * np.pi * 660 * t1),
        0.16 * env2 * np.sin(2 * np.pi * 880 * t2),
    ])
    try:
        sd.play(tone, samplerate=sr, blocking=True)
    except Exception:
        pass


class PiperTTS:
    def __init__(self, model_path: str | Path, config_path: str | Path | None = None):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else Path(f"{self.model_path}.json")
        self._voice = None
        self._load_lock = threading.Lock()
        self._play_lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return self.model_path.is_file() and self.config_path.is_file()

    def load(self) -> None:
        if self._voice is not None:
            return
        with self._load_lock:
            if self._voice is not None:
                return
            if not self.configured:
                raise TTSError(f"Missing Piper voice model: {self.model_path}")
            try:
                import json
                import onnxruntime as ort
                from piper_tts import PiperConfig, PiperVoice
                from piper_tts.voice import ESPEAK_DATA_DIR
            except ImportError as e:
                raise TTSError("piper_tts is not installed in .venv") from e
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg_dict = json.load(f)
                opts = ort.SessionOptions()
                # Limit to 2 threads + disable busy-spinning so Piper doesn't starve Ollama
                # during concurrent streaming on 2C/4T CPUs (keep CPU arena enabled for fast synth).
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = True
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                espeak_dir = Path(ESPEAK_DATA_DIR)
                if not espeak_dir.is_dir():
                    cand = bundle_dir() / "piper_tts" / "espeak-ng-data"
                    if cand.is_dir():
                        espeak_dir = cand
                self._voice = PiperVoice(
                    config=PiperConfig.from_dict(cfg_dict),
                    session=sess,
                    espeak_data_dir=espeak_dir,
                    download_dir=app_dir(),
                )
            except Exception:
                self._voice = PiperVoice.load(
                    str(self.model_path),
                    config_path=str(self.config_path),
                    use_cuda=False,
                )

    def synthesize_chunks(self, text: str):
        """Yield (sample_rate, int16_array) per sentence in memory."""
        self.load()
        assert self._voice is not None
        spoken = _for_speech(text)
        if not spoken or not re.search(r"[A-Za-z0-9]", spoken):
            return
        for chunk in self._voice.synthesize(spoken):
            arr = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).copy()
            yield int(chunk.sample_rate), arr

    def play_audio_stream(
        self,
        items,
        cancel: threading.Event,
        on_level: Callable[[float], None] | None = None,
        on_chunk_start: Callable[[str], None] | None = None,
    ) -> None:
        """Play pre-synthesized (text, [(sr, int16_array), ...]) items on one OutputStream.

        Fires on_chunk_start(text) at the exact moment audio playback for that chunk begins,
        keeping chat transcript reveal tightly synchronized with voice output.
        """
        if cancel.is_set():
            return
        try:
            import sounddevice as sd
        except ImportError as e:
            raise TTSError("sounddevice is not installed") from e

        with self._play_lock:
            stream = None
            stream_sr = 0
            stream_ch = 1
            last_emit = 0.0
            played_any = False
            try:
                for text, audio_chunks in items:
                    if cancel.is_set():
                        break
                    chunk_started = False
                    for sr, samples in audio_chunks:
                        if cancel.is_set():
                            break
                        if samples.size == 0:
                            continue
                        if stream is None:
                            stream, stream_sr, stream_ch = open_output_stream_resilient(
                                sd, samplerate=sr, channels=1, dtype="int16"
                            )

                        if played_any and not chunk_started:
                            # Brief natural ~110 ms pause between sentences on the same stream
                            pad = np.zeros((int(stream_sr * 0.11), stream_ch), dtype=np.int16)
                            stream.write(pad)

                        if not chunk_started:
                            chunk_started = True
                            if on_chunk_start is not None:
                                on_chunk_start(text)

                        played_any = True
                        out_pcm = adapt_pcm16(samples, sr, stream_sr, stream_ch)
                        block = max(256, int(stream_sr * 0.03))  # ~30 ms chunks for smooth pulsing
                        for pos in range(0, out_pcm.shape[0], block):
                            if cancel.is_set():
                                break
                            part = out_pcm[pos : pos + block]
                            if on_level:
                                now = time.monotonic()
                                if now - last_emit >= 0.03:
                                    last_emit = now
                                    on_level(pcm_rms_level(part[:, 0], scale=4500.0))
                            stream.write(part)
                    if not chunk_started and on_chunk_start is not None and not cancel.is_set():
                        on_chunk_start(text)
            except TTSError:
                raise
            except Exception as e:
                dev = default_device_name(sd, "output")
                print(f"[urja-tts] audio playback error on '{dev}': {e}", flush=True)
                raise TTSError(f"Audio playback failed ({dev}): {e}") from e
            finally:
                if on_level:
                    on_level(0.0)
                if stream is not None:
                    try:
                        stream.stop()
                        stream.close()
                    except Exception:
                        pass

    def speak(
        self,
        text: str,
        cancel: threading.Event,
        on_level: Callable[[float], None] | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        text = (text or "").strip()
        if not text or cancel.is_set():
            return
        chunks = list(self.synthesize_chunks(text))
        if cancel.is_set():
            return
        self.play_audio_stream(
            [(text, chunks)],
            cancel,
            on_level=on_level,
            on_chunk_start=(lambda _t: on_start()) if on_start is not None else None,
        )
