"""Streaming wake-word spotter using sherpa-onnx (100% local, no key, no VAD gate).

PRIVACY:
  * Audio frames are processed in RAM only and immediately discarded.
  * Nothing is saved to disk and nothing is sent anywhere.
  * Only the small BPE keyword token file lives in models/wake/ (git-ignored).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import app_dir

SAMPLE_RATE = 16000
DEFAULT_VARIANTS = ("HEY URJA", "HEY OORJA", "HEY URJAH")
DEFAULT_WAKE_MODEL_DIR = (
    app_dir() / "models" / "wake" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
)


class WakeError(Exception):
    pass


def load_token_set(tokens_txt: Path) -> set[str]:
    if not tokens_txt.is_file():
        raise WakeError(f"Missing tokens.txt: {tokens_txt}")
    tokens: set[str] = set()
    for line in tokens_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            tokens.add(parts[0])
    return tokens


def tokenize_phrase(phrase: str, bpe_model: Path, tokens_txt: Path) -> list[str]:
    """Encode a wake phrase into BPE pieces validated against tokens.txt."""
    clean = " ".join((phrase or "").strip().upper().split())
    if not clean:
        raise WakeError("Wake phrase cannot be empty")
    if not bpe_model.is_file():
        raise WakeError(f"Missing bpe.model: {bpe_model}")
    try:
        import sentencepiece as spm
    except ImportError as e:
        raise WakeError("sentencepiece is not installed in .venv") from e

    vocab = load_token_set(tokens_txt)
    sp = spm.SentencePieceProcessor()
    sp.load(str(bpe_model))
    pieces = list(sp.encode(clean, out_type=str))
    missing = [p for p in pieces if p not in vocab]
    if missing:
        raise WakeError(f"Tokens not in tokens.txt for {phrase!r}: {missing}")
    return pieces


def format_keyword_line(
    phrase: str,
    bpe_model: Path,
    tokens_txt: Path,
    boost: float = 1.5,
    threshold: float = 0.25,
) -> tuple[str, list[str]]:
    pieces = tokenize_phrase(phrase, bpe_model, tokens_txt)
    label = "_".join(" ".join(phrase.strip().upper().split()).split())
    line = f"{' '.join(pieces)} :{boost:.2f} #{threshold:.2f} @{label}"
    return line, pieces


def build_keywords_file(
    model_dir: Path,
    phrases: Iterable[str],
    boost: float = 1.5,
    threshold: float = 0.25,
    filename: str = "urja_keywords.txt",
) -> tuple[Path, list[tuple[str, list[str]]]]:
    bpe = model_dir / "bpe.model"
    toks = model_dir / "tokens.txt"
    lines: list[str] = []
    info: list[tuple[str, list[str]]] = []
    for raw in phrases:
        p = " ".join((raw or "").strip().split())
        if not p:
            continue
        line, pieces = format_keyword_line(p, bpe, toks, boost=boost, threshold=threshold)
        lines.append(line)
        info.append((p.upper(), pieces))
    if not lines:
        raise WakeError("No valid wake phrases provided")
    out = model_dir / filename
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, info


class WakeDetector:
    """Streaming sherpa-onnx KeywordSpotter fed directly with raw 16 kHz PCM frames."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_WAKE_MODEL_DIR,
        phrases: Iterable[str] = DEFAULT_VARIANTS,
        boost: float = 1.5,
        threshold: float = 0.25,
        use_int8: bool = True,
        num_threads: int = 1,
    ):
        self.model_dir = Path(model_dir)
        self.phrases = [p.strip() for p in phrases if p and p.strip()]
        self.boost = float(boost)
        self.threshold = float(threshold)
        self.use_int8 = bool(use_int8)
        self.num_threads = max(1, min(4, int(num_threads)))

        self.keyword_tokens: list[tuple[str, list[str]]] = []
        self._kws = None
        self._stream = None

    def _model_paths(self) -> tuple[Path, Path, Path, Path]:
        suffix = ".int8.onnx" if self.use_int8 else ".onnx"
        tokens = self.model_dir / "tokens.txt"
        encoder = self.model_dir / f"encoder-epoch-12-avg-2-chunk-16-left-64{suffix}"
        decoder = self.model_dir / f"decoder-epoch-12-avg-2-chunk-16-left-64{suffix}"
        joiner = self.model_dir / f"joiner-epoch-12-avg-2-chunk-16-left-64{suffix}"
        for p in (tokens, encoder, decoder, joiner):
            if not p.is_file():
                raise WakeError(f"Missing wake model file: {p}")
        return tokens, encoder, decoder, joiner

    def load(self) -> list[tuple[str, list[str]]]:
        try:
            import sherpa_onnx
        except ImportError as e:
            raise WakeError("sherpa-onnx is not installed in .venv") from e

        tokens, encoder, decoder, joiner = self._model_paths()
        kw_path, info = build_keywords_file(
            self.model_dir, self.phrases, boost=self.boost, threshold=self.threshold
        )
        self.keyword_tokens = info
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            keywords_file=str(kw_path),
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            max_active_paths=4,
            keywords_score=self.boost,
            keywords_threshold=self.threshold,
            num_trailing_blanks=8,
            provider="cpu",
        )
        self._stream = self._kws.create_stream()
        return info

    def reset(self) -> None:
        if self._kws is not None and self._stream is not None:
            self._kws.reset_stream(self._stream)

    def accept_audio(self, pcm_float32: np.ndarray) -> list[str]:
        """Feed one float32 16 kHz chunk in RAM. Returns list of triggered keyword labels."""
        if self._kws is None or self._stream is None:
            self.load()
        assert self._kws is not None and self._stream is not None
        if pcm_float32.size == 0:
            return []
        self._stream.accept_waveform(SAMPLE_RATE, pcm_float32)
        hits: list[str] = []
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            res = self._kws.get_result(self._stream)
            if res:
                hits.append(res)
                self._kws.reset_stream(self._stream)
        return hits

    def probe_best(self, buffer_float32: np.ndarray) -> tuple[str | None, float]:
        """Estimate highest passing threshold and matching variant in RAM.

        sherpa-onnx exposes threshold-crossing rather than a raw probability, so we
        binary-search thresholds down to 0.01 (including on misses) to distinguish
        'heard nothing' from 'almost triggered'.
        """
        if self._kws is None or buffer_float32.size == 0:
            return None, 0.0
        bpe = self.model_dir / "bpe.model"
        toks = self.model_dir / "tokens.txt"
        tail = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        thresholds = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85)

        def eval_at(th: float, phrases: Iterable[str]) -> str | None:
            inline = "/".join(
                format_keyword_line(p, bpe, toks, boost=self.boost, threshold=th)[0]
                for p in phrases
            )
            s = self._kws.create_stream(inline)
            s.accept_waveform(SAMPLE_RATE, buffer_float32)
            s.accept_waveform(SAMPLE_RATE, tail)
            s.input_finished()
            while self._kws.is_ready(s):
                self._kws.decode_stream(s)
                res = self._kws.get_result(s)
                if res:
                    return res
            return None

        def best_for(phrases: list[str]) -> tuple[str | None, float]:
            first = eval_at(thresholds[0], phrases)
            if not first:
                return None, 0.0
            lo, hi = 0, len(thresholds) - 1
            best_label, best_th = first, thresholds[0]
            while lo <= hi:
                mid = (lo + hi) // 2
                hit = eval_at(thresholds[mid], phrases)
                if hit:
                    best_label, best_th = hit, thresholds[mid]
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best_label, best_th

        label, score = best_for(self.phrases)
        if label is not None or len(self.phrases) <= 1:
            return label, score

        # Fallback: probe each phrase individually at low thresholds in case beam paths competed.
        best_single: tuple[str | None, float] = (None, 0.0)
        for p in self.phrases:
            lbl, sc = best_for([p])
            if lbl is not None and sc > best_single[1]:
                best_single = (lbl, sc)
        return best_single
