"""Pure-NumPy reimplementation of local-wake (lwake) embedding + cosine DTW.

Matches st-matskevich/local-wake (v0.1.2, MIT) embedding mode:
  * Loads the bundled speech-embedding.onnx via importlib.util.find_spec('lwake')
    (avoids importing lwake/__init__.py, which pulls silero-vad / soundfile).
  * Runs ONNX Runtime (CPUExecutionProvider, intra_op_num_threads=1) on 16 kHz
    float32 audio -> (96, time_frames).
  * Computes vectorized cosine distance matrix + exact same unweighted 3-step DTW
    ((1,1), (0,1), (1,0)) normalized by (N + M), matching librosa.sequence.dtw.
  * Adaptive noise-floor energy gate + speech-portion RMS verification so room
    noise never counts as a wake-word hit.

PRIVACY:
  * Only user-recorded reference clips are stored in models/wake/ref/ (git-ignored).
  * Live mic windows are processed in RAM only and never written or sent anywhere.
"""
from __future__ import annotations

import difflib
import functools
import importlib.util
import io
import re
import threading
import time
import warnings
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from ..config import app_dir, bundle_dir

SAMPLE_RATE = 16000
MIN_EMBED_SAMPLES = 12400   # speech-embedding.onnx 1-frame minimum (~0.775 s)
MIN_REF_SAMPLES = 19200     # ~1.20 s -> yields >= 6 embedding frames
MIN_REF_FRAMES_VALID = 2    # 1-frame refs are rejected as invalid
RECOMMENDED_REF_FRAMES = 6
DEFAULT_REF_DIR = app_dir() / "models" / "wake" / "ref"


class LWakeError(Exception):
    pass


def find_embedding_model() -> Path:
    """Locate speech-embedding.onnx in frozen bundle, external models/, or installed local-wake."""
    candidates = [
        bundle_dir() / "lwake" / "models" / "speech-embedding.onnx",
        app_dir() / "models" / "wake" / "speech-embedding.onnx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    spec = importlib.util.find_spec("lwake")
    if spec is not None and spec.submodule_search_locations:
        model = Path(spec.submodule_search_locations[0]) / "models" / "speech-embedding.onnx"
        if model.is_file():
            return model
        raise LWakeError(f"Bundled speech-embedding.onnx missing at {model}")
    raise LWakeError(
        "speech-embedding.onnx not found (expected in bundle lwake/models/ or installed local-wake)"
    )


@functools.cache
def load_embedding_session():
    """Load speech-embedding.onnx once on CPU (intra_op_num_threads=1, matching lwake)."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise LWakeError("onnxruntime is not installed in .venv") from e

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    model_path = find_embedding_model()
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def load_wav_16k_mono(path: str | Path) -> np.ndarray:
    """Load a PCM WAV file using stdlib wave, converting to 16 kHz mono float32."""
    p = Path(path)
    if not p.is_file():
        raise LWakeError(f"Missing WAV file: {p}")
    try:
        with wave.open(str(p), "rb") as wf:
            comptype = wf.getcomptype()
            if comptype != "NONE":
                raise LWakeError(f"Unsupported WAV compression {comptype!r} in {p.name}")
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error as e:
        raise LWakeError(f"Invalid WAV file {p.name}: {e}") from e

    if n_frames == 0 or not raw:
        raise LWakeError(f"Empty WAV file: {p.name}")
    if ch < 1 or sr <= 0:
        raise LWakeError(f"Invalid WAV geometry (ch={ch}, sr={sr}) in {p.name}")

    if sw == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise LWakeError(f"Unsupported WAV sample width ({sw * 8}-bit) in {p.name}")

    if ch > 1:
        usable = (y.size // ch) * ch
        y = y[:usable].reshape(-1, ch).mean(axis=1)

    if sr != SAMPLE_RATE:
        out_len = max(1, int(round(y.size * SAMPLE_RATE / sr)))
        idx = np.linspace(0.0, float(y.size - 1), out_len)
        y = np.interp(idx, np.arange(y.size, dtype=np.float64), y).astype(np.float32)

    return np.clip(y.astype(np.float32, copy=False), -1.0, 1.0)


def save_wav_16k_mono(path: str | Path, samples: np.ndarray) -> None:
    """Write a 16 kHz mono 16-bit PCM WAV file (used only for user reference clips)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    int16 = np.round(pcm * 32767.0).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def pcm_float_to_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 mono PCM into in-memory 16-bit WAV bytes (never written to disk)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    int16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def normalize_wake_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for wake confirmation."""
    s = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", s).strip()


_DISALLOWED_SINGLE_WAKE_WORDS = frozenset({"urja", "urge", "erja", "orja", "uja"})


def confirm_wake_transcript(
    transcript: str,
    phrases: Iterable[str],
    threshold: float = 0.78,
    allow_fused: bool = False,
) -> tuple[bool, str, str, float, str]:
    """Fuzzy-match 2-word spans against WAKE_PHRASES, with strict single-word gating.

    Rules:
      * Multi-word transcripts (len >= 2) are matched ONLY by 2-word spans against
        multi-word WAKE_PHRASES (so a real phrase like "hi hilda" never matches a
        single-word alias).
      * Single-word transcripts (len == 1) NEVER confirm when allow_fused=False
        (borderline/weak Stage A).
      * When allow_fused=True (strong Stage A: dist < 0.14 and >= 4 refs under
        threshold) and len(words) == 1, allows fused 2-word tokens closely matching
        multi-word phrases (e.g. 'hiyuja', 'heyurja') or an explicit non-disallowed
        single-word alias configured by the user.
      * Lone 'urja' / 'urge' / 'erja' / 'orja' / 'uja' are always rejected.
    Returns (confirmed, target_phrase, matched_span, best_similarity, normalized_transcript).
    """
    norm = normalize_wake_text(transcript)
    targets = [normalize_wake_text(p) for p in phrases]
    targets = [t for t in targets if t]
    if not norm or not targets:
        return False, "", "", 0.0, norm

    words = norm.split()
    best_sim = 0.0
    best_phrase = targets[0]
    best_span = norm

    # 1. Multi-word transcripts: 2-word span fuzzy matching against multi-word WAKE_PHRASES only
    multi_targets = [t for t in targets if len(t.split()) >= 2]
    if len(words) >= 2 and multi_targets:
        spans = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        best_span = spans[0]
        for target in multi_targets:
            t_words = target.split()
            for span in spans:
                s_words = span.split()
                # Require the first word to plausibly match the wake prefix ("hey"/"hi"),
                # avoiding unrelated words like "the", "say", "way" (~0.667 ratio to "hey").
                lead_sim = difflib.SequenceMatcher(None, s_words[0], t_words[0]).ratio()
                same_initial = s_words[0][:1] == t_words[0][:1]
                if not ((same_initial and lead_sim >= 0.66) or lead_sim >= 0.75):
                    continue
                sim = difflib.SequenceMatcher(None, span, target).ratio()
                if sim > best_sim:
                    best_sim = sim
                    best_phrase = target
                    best_span = span

    # 2. Single-word transcripts: ONLY allowed when Stage A is strong (allow_fused=True)
    if allow_fused and len(words) == 1:
        w = words[0]
        if w not in _DISALLOWED_SINGLE_WAKE_WORDS:
            # Explicit user-configured single-word alias (exact lone-word match only)
            single_targets = {
                t for t in targets if len(t.split()) == 1 and t not in _DISALLOWED_SINGLE_WAKE_WORDS
            }
            if w in single_targets:
                return True, w, w, 1.0, norm
            # Fused 2-word tokens (e.g. "hiyuja", "heyurja") against multi-word WAKE_PHRASES
            if len(w) >= 6 and not w.startswith("urj") and multi_targets:
                for target in multi_targets:
                    fused_t = target.replace(" ", "")
                    if w[:1] != fused_t[:1]:
                        continue
                    sim = difflib.SequenceMatcher(None, w, fused_t).ratio()
                    if sim > best_sim:
                        best_sim = sim
                        best_phrase = target
                        best_span = w

    return best_sim >= float(threshold), best_phrase, best_span, best_sim, norm


def pad_min_samples(y: np.ndarray, min_samples: int = MIN_EMBED_SAMPLES) -> np.ndarray:
    """Center-pad with zeros to min_samples (matches lwake.record.pad_audio)."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size >= min_samples:
        return arr
    pad_total = min_samples - arr.size
    pad_left = pad_total // 2
    return np.pad(arr, (pad_left, pad_total - pad_left), mode="constant")


def speech_portion_rms(y: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """RMS over the loudest ~25% of 100 ms sub-frames (reflects speech energy inside buffer)."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    sub_len = max(1, int(sample_rate * 0.10))
    n_subs = arr.size // sub_len
    if n_subs == 0:
        return float(np.sqrt(np.mean(arr * arr)))
    subs = arr[: n_subs * sub_len].reshape(n_subs, sub_len)
    sub_rms = np.sqrt(np.mean(subs * subs, axis=1))
    top_k = max(1, n_subs // 4)
    top = np.sort(sub_rms)[-top_k:]
    return float(np.mean(top))


@dataclass
class TrimReport:
    audio: np.ndarray
    raw_duration_s: float
    voiced_duration_s: float
    trimmed_duration_s: float
    peak: float
    rms: float
    median_voiced_rms: float
    speech_found: bool
    too_quiet: bool
    clipped: bool
    cut_off_start: bool
    cut_off_end: bool

    def warnings(self) -> list[str]:
        msgs: list[str] = []
        if not self.speech_found or self.too_quiet:
            msgs.append(
                f"too quiet / no clear speech detected (peak={self.peak:.3f}, median_rms={self.median_voiced_rms:.3f})"
            )
        if self.clipped:
            msgs.append(f"audio clipped (peak={self.peak:.3f})")
        if self.cut_off_start:
            msgs.append("looks cut off at the start (speak slightly after countdown)")
        if self.cut_off_end:
            msgs.append("looks cut off at the end (finish before recording stops)")
        return msgs


def trim_silence_rms(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = 20,
    pad_ms: int = 200,
    min_rms_floor: float = 0.010,
    min_output_samples: int = MIN_REF_SAMPLES,
) -> TrimReport:
    """Pure-NumPy adaptive RMS silence trimmer + clip quality diagnostics.

    Keeps ~200 ms margin on each side of detected speech and enforces min_output_samples
    (19200 = 1.20 s) so reference clips always yield >= 6 embedding frames.
    """
    y = np.asarray(samples, dtype=np.float32).reshape(-1)
    raw_dur = y.size / sample_rate
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms_all = float(np.sqrt(np.mean(y * y))) if y.size else 0.0

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = y.size // frame_len
    if n_frames == 0:
        padded = pad_min_samples(y, min_output_samples)
        return TrimReport(
            padded, raw_dur, 0.0, padded.size / sample_rate,
            peak, rms_all, rms_all, False, True, peak >= 0.98, False, False,
        )

    frames = y[: n_frames * frame_len].reshape(n_frames, frame_len)
    f_rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise_floor = float(np.percentile(f_rms, 15))
    peak_frame_rms = float(np.max(f_rms))
    thresh = max(noise_floor * 3.0, peak_frame_rms * 0.14, min_rms_floor)

    voiced = np.flatnonzero(f_rms >= thresh)
    if voiced.size == 0 or peak < 0.03:
        padded = pad_min_samples(y, min_output_samples)
        return TrimReport(
            padded, raw_dur, 0.0, padded.size / sample_rate,
            peak, rms_all, 0.0, False, True, peak >= 0.98, False, False,
        )

    med_voiced_rms = float(np.median(f_rms[voiced]))
    voiced_dur = (int(voiced[-1]) - int(voiced[0]) + 1) * frame_len / sample_rate

    edge_frames = max(1, int(40 / frame_ms))
    cut_start = bool(np.any(f_rms[:edge_frames] >= thresh))
    cut_end = bool(np.any(f_rms[-edge_frames:] >= thresh))

    pad_frames = max(0, int(pad_ms / frame_ms))
    start_idx = max(0, int(voiced[0]) - pad_frames) * frame_len
    end_idx = min(y.size, (int(voiced[-1]) + 1 + pad_frames) * frame_len)
    trimmed = pad_min_samples(y[start_idx:end_idx], min_output_samples)

    return TrimReport(
        audio=trimmed,
        raw_duration_s=raw_dur,
        voiced_duration_s=voiced_dur,
        trimmed_duration_s=trimmed.size / sample_rate,
        peak=peak,
        rms=rms_all,
        median_voiced_rms=med_voiced_rms,
        speech_found=True,
        too_quiet=peak < 0.04 or med_voiced_rms < 0.015,
        clipped=peak >= 0.98,
        cut_off_start=cut_start,
        cut_off_end=cut_end,
    )


def extract_embedding_features(y: np.ndarray, session=None) -> np.ndarray:
    """Extract (96, time_frames) embeddings via speech-embedding.onnx (matches lwake)."""
    sess = session or load_embedding_session()
    arr = pad_min_samples(np.asarray(y, dtype=np.float32), MIN_EMBED_SAMPLES)
    emb = sess.run(None, {"samples:0": arr[None, :]})[0]
    return emb[0, :, 0, :].T


def cosine_distance_matrix(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """Vectorized cosine distance matrix: 1 - cos_sim, shape (N, M) matching scipy cdist."""
    x = np.asarray(f1, dtype=np.float64)
    y = np.asarray(f2, dtype=np.float64)
    x_norm = x / np.maximum(np.linalg.norm(x, axis=0, keepdims=True), 1e-12)
    y_norm = y / np.maximum(np.linalg.norm(y, axis=0, keepdims=True), 1e-12)
    dist = 1.0 - (x_norm.T @ y_norm)
    np.clip(dist, 0.0, 2.0, out=dist)
    return dist


def dtw_cosine_normalized_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    """Normalized cosine DTW distance matching librosa.sequence.dtw(metric='cosine').

    Uses standard unweighted 3-neighbor step pattern (1,1), (0,1), (1,0) and
    normalizes total cost by (f1.shape[1] + f2.shape[1]).
    """
    n = f1.shape[1]
    m = f2.shape[1]
    if n == 0 or m == 0:
        return 1.0
    dist = cosine_distance_matrix(f1, f2)
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        row = dist[i - 1]
        d_prev = D[i - 1]
        d_cur = D[i]
        for j in range(1, m + 1):
            best = d_prev[j - 1]
            if d_prev[j] < best:
                best = d_prev[j]
            if d_cur[j - 1] < best:
                best = d_cur[j - 1]
            d_cur[j] = row[j - 1] + best
    return float(D[n, m] / (n + m))


@dataclass
class SlideResult:
    hit: str | None
    best_ref: str | None
    best_dist: float
    gated: bool
    window_ms: float
    speech_rms: float
    window_rms: float
    rejected_quiet: bool = False
    min_over_refs_hit: bool = False
    under_count: int = 0
    best2_mean: float = float("inf")
    candidate_audio: np.ndarray | None = None


class LWakeDetector:
    """Sliding-window few-shot wake detector with capped adaptive gate & consensus."""

    def __init__(
        self,
        ref_dir: str | Path = DEFAULT_REF_DIR,
        threshold: float = 0.16,
        buffer_size: float = 1.5,
        slide_size: float = 0.25,
        min_gate_rms: float = 0.015,
        max_gate_rms: float = 0.045,
        gate_multiplier: float = 2.5,
        min_speech_rms: float = 0.030,
        energy_gate_enabled: bool = True,
        consensus: str = "2",
    ):
        self.ref_dir = Path(ref_dir)
        self.threshold = float(threshold)
        self.buffer_size = float(buffer_size)
        self.slide_size = float(slide_size)
        self.min_gate_rms = float(min_gate_rms)
        self.max_gate_rms = max(self.min_gate_rms, float(max_gate_rms))
        self.gate_multiplier = float(gate_multiplier)
        self.min_speech_rms = float(min_speech_rms)
        self.energy_gate_enabled = bool(energy_gate_enabled)
        self.consensus = str(consensus).strip().lower()  # "2" | "best2" | "off"

        self._session = None
        self.support: list[tuple[str, np.ndarray, float]] = []
        self.warnings_list: list[str] = []
        self.buffer_samples = max(MIN_EMBED_SAMPLES, int(round(self.buffer_size * SAMPLE_RATE)))
        self.slide_samples = max(160, int(round(self.slide_size * SAMPLE_RATE)))
        self._buf = np.zeros(self.buffer_samples, dtype=np.float32)

        self.noise_floor_rms: float = 0.0
        self._rms_history: deque[float] = deque(maxlen=120)  # ~30 s rolling history

    def load(self) -> list[tuple[str, tuple[int, int], float]]:
        self._session = load_embedding_session()
        if not self.ref_dir.is_dir():
            raise LWakeError(f"Reference folder does not exist: {self.ref_dir}")
        wavs = sorted(self.ref_dir.glob("*.wav"))
        if not wavs:
            raise LWakeError(f"No .wav reference clips found in {self.ref_dir}")

        self.support.clear()
        self.warnings_list.clear()
        info: list[tuple[str, tuple[int, int], float]] = []
        for wav_path in wavs:
            y = load_wav_16k_mono(wav_path)
            emb = extract_embedding_features(y, self._session)
            dur = y.size / SAMPLE_RATE
            n_frames = int(emb.shape[1])
            if n_frames < MIN_REF_FRAMES_VALID:
                msg = (
                    f"INVALID 1-frame ref '{wav_path.name}' ({dur:.2f}s, {n_frames} frame) "
                    f"— skipped. Re-record with urja.wake_record."
                )
                self.warnings_list.append(msg)
                warnings.warn(msg, stacklevel=2)
                continue
            if n_frames < RECOMMENDED_REF_FRAMES:
                msg = (
                    f"Short ref '{wav_path.name}' ({dur:.2f}s, {n_frames} frames < {RECOMMENDED_REF_FRAMES}) "
                    f"— consider re-recording for stronger matching."
                )
                self.warnings_list.append(msg)
                warnings.warn(msg, stacklevel=2)
            self.support.append((wav_path.name, emb, dur))
            info.append((wav_path.name, emb.shape, dur))

        if not self.support:
            raise LWakeError(
                f"No valid reference clips (>= {MIN_REF_FRAMES_VALID} frames) in {self.ref_dir}. "
                "Re-record clips with: python -m urja.wake_record"
            )
        self.reset()
        return info

    def reset(self) -> None:
        self._buf.fill(0.0)

    def seed_noise_floor(self, chunks: list[np.ndarray]) -> float:
        """Measure initial ~2 s noise floor from quiet-ish low percentile of chunks."""
        vals = [float(np.sqrt(np.mean(c * c))) for c in chunks if c.size]
        if vals:
            self._rms_history.extend(vals[-120:])
            self.noise_floor_rms = float(np.percentile(vals, 15))
        else:
            self.noise_floor_rms = 0.0
        return self.noise_floor_rms

    def effective_gate_rms(self) -> float:
        if not self.energy_gate_enabled:
            return 0.0
        adaptive = max(self.min_gate_rms, self.noise_floor_rms * self.gate_multiplier)
        return min(self.max_gate_rms, adaptive)

    def required_speech_rms(self) -> float:
        return min(
            max(self.min_speech_rms, self.max_gate_rms),
            max(self.min_speech_rms, self.noise_floor_rms * self.gate_multiplier),
        )

    def _update_noise_floor(self, chunk_rms: float) -> None:
        self._rms_history.append(chunk_rms)
        if len(self._rms_history) >= 8:
            self.noise_floor_rms = float(np.percentile(list(self._rms_history), 15))

    def snapshot_distance(self, audio: np.ndarray | None = None) -> tuple[str | None, float]:
        """Force one DTW evaluation without gating (for reporting silence baseline distance)."""
        if self._session is None or not self.support:
            self.load()
        buf = self._buf if audio is None else np.asarray(audio, dtype=np.float32)
        feats = extract_embedding_features(buf, self._session)
        best_name: str | None = None
        best_dist = float("inf")
        for name, ref_emb, _ in self.support:
            d = dtw_cosine_normalized_distance(feats, ref_emb)
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name, best_dist

    def push_slide(self, chunk: np.ndarray) -> SlideResult:
        """Push one slide chunk (float32, 16 kHz) into the rolling buffer."""
        if self._session is None or not self.support:
            self.load()
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        chunk_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        self._update_noise_floor(chunk_rms)

        if arr.size >= self.buffer_samples:
            self._buf[:] = arr[-self.buffer_samples :]
        elif arr.size > 0:
            self._buf = np.roll(self._buf, -arr.size)
            self._buf[-arr.size :] = arr

        win_rms = float(np.sqrt(np.mean(self._buf * self._buf)))
        sp_rms = speech_portion_rms(self._buf)
        gate = self.effective_gate_rms()
        if self.energy_gate_enabled and max(chunk_rms, sp_rms) < gate:
            return SlideResult(None, None, float("inf"), True, 0.0, sp_rms, win_rms)

        t0 = time.perf_counter()
        feats = extract_embedding_features(self._buf, self._session)
        scored: list[tuple[float, str]] = []
        for name, ref_emb, _ in self.support:
            dist = dtw_cosine_normalized_distance(feats, ref_emb)
            scored.append((dist, name))
        scored.sort(key=lambda x: x[0])
        dt_ms = (time.perf_counter() - t0) * 1000.0

        best_dist, best_name = scored[0]
        under_count = sum(1 for d, _ in scored if d < self.threshold)
        top2 = [d for d, _ in scored[:2]]
        best2_mean = sum(top2) / len(top2)

        speech_ok = sp_rms >= self.required_speech_rms()
        min_over_refs_hit = (best_dist < self.threshold) and speech_ok

        if self.consensus in ("2", "count"):
            req_refs = min(2, len(scored))
            crit = under_count >= req_refs
        elif self.consensus in ("best2", "best2-mean", "mean2"):
            crit = best2_mean < self.threshold
        else:
            crit = best_dist < self.threshold

        hit_name: str | None = None
        rejected_quiet = False
        cand_audio: np.ndarray | None = None
        if crit:
            if speech_ok:
                hit_name = best_name
                cand_audio = self._buf.copy()
                self.reset()
            else:
                rejected_quiet = True
        elif best_dist < self.threshold and not speech_ok:
            rejected_quiet = True

        return SlideResult(
            hit=hit_name,
            best_ref=best_name,
            best_dist=best_dist,
            gated=False,
            window_ms=dt_ms,
            speech_rms=sp_rms,
            window_rms=win_rms,
            rejected_quiet=rejected_quiet,
            min_over_refs_hit=min_over_refs_hit,
            under_count=under_count,
            best2_mean=best2_mean,
            candidate_audio=cand_audio,
        )


class ConfirmRing:
    """Bounded RAM ring buffer holding recent mic samples for padded Stage B confirm."""

    def __init__(self, max_samples: int) -> None:
        self.max_samples = max(1, int(max_samples))
        self._buf = np.zeros(self.max_samples, dtype=np.float32)
        self._filled = 0

    def clear(self) -> None:
        self._buf.fill(0.0)
        self._filled = 0

    def push(self, chunk: np.ndarray) -> None:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        if x.size >= self.max_samples:
            self._buf[:] = x[-self.max_samples:]
            self._filled = self.max_samples
            return
        n = x.size
        self._buf[:-n] = self._buf[n:]
        self._buf[-n:] = x
        self._filled = min(self.max_samples, self._filled + n)

    def snapshot(self) -> np.ndarray:
        if self._filled == 0:
            return np.zeros(0, dtype=np.float32)
        return self._buf[-self._filled:].copy()


@dataclass(frozen=True)
class CandidateMeta:
    """Metadata captured when Stage A emits a candidate wake window."""

    hit_name: str
    best_dist: float
    under_count: int
    best2_mean: float
    speech_rms: float
    window_rms: float
    elapsed_s: float = 0.0


def confirm_stage_b(
    audio: np.ndarray,
    ws,
    wake_phrases: list[str],
    match_threshold: float,
    prompt_hint: str,
    timeout_s: float = 5.0,
    skip_if_busy: bool = False,
    is_busy: Callable[[], bool] | None = None,
    allow_fused: bool = False,
) -> tuple[bool, str, str, str, float, float]:
    """Run Stage B Whisper confirmation in RAM without blocking real STT.

    Returns (confirmed, raw_transcript, norm_transcript, matched_span, similarity, latency_ms).
    """
    if ws is None:
        return True, "(stage B disabled)", "", "", 1.0, 0.0
    if skip_if_busy and ((is_busy and is_busy()) or getattr(ws, "busy", False)):
        return False, "(skipped: stt busy)", "", "", 0.0, 0.0
    t0 = time.perf_counter()
    try:
        wav_bytes = pcm_float_to_wav_bytes(audio, SAMPLE_RATE)
        try:
            transcript = ws.transcribe(
                wav_bytes,
                prompt=prompt_hint or None,
                timeout_s=timeout_s,
                skip_if_busy=skip_if_busy,
            )
        except TypeError:
            # Compatibility with simpler mock stubs lacking skip_if_busy
            transcript = ws.transcribe(wav_bytes, prompt=prompt_hint or None, timeout_s=timeout_s)
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return False, f"(error/timeout: {exc})", "", "", 0.0, dt_ms
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ok, _, span, sim, norm = confirm_wake_transcript(
        transcript, wake_phrases, match_threshold, allow_fused=allow_fused
    )
    return ok, transcript, norm, span, sim, dt_ms


class AsyncConfirmer:
    """Runs Stage B Whisper confirmation off the audio/matching thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy = False
        self._result: tuple[CandidateMeta, tuple[bool, str, str, str, float, float]] | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def start(
        self,
        meta: CandidateMeta,
        audio: np.ndarray,
        ws,
        wake_phrases: list[str],
        match_threshold: float,
        prompt_hint: str,
        timeout_s: float,
        skip_if_busy: bool = False,
        is_busy: Callable[[], bool] | None = None,
        allow_fused: bool | None = None,
    ) -> None:
        with self._lock:
            self._busy = True
            self._result = None
        fused = (meta.best_dist < 0.14 and meta.under_count >= 4) if allow_fused is None else allow_fused

        def _worker() -> None:
            res = confirm_stage_b(
                audio, ws, wake_phrases, match_threshold, prompt_hint, timeout_s,
                skip_if_busy=skip_if_busy, is_busy=is_busy, allow_fused=fused,
            )
            with self._lock:
                self._result = (meta, res)
                self._busy = False

        threading.Thread(target=_worker, daemon=True, name="urja-wake-confirm").start()

    def poll(self) -> tuple[CandidateMeta, tuple[bool, str, str, str, float, float]] | None:
        with self._lock:
            if self._result is None:
                return None
            out = self._result
            self._result = None
            return out
