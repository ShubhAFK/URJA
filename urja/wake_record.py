"""Record helper for few-shot wake-word reference clips (models/wake/ref/).

Enforces consistent duration, >= 6 speech-embedding frames (~1.20 s min after
200 ms margins on each side), speech energy quality, and duration outlier check.

PRIVACY:
  * Only your intentional reference clips (4-5 short WAVs) are written to
    git-ignored models/wake/ref/.

Run:
    .\\.venv\\Scripts\\python -m urja.wake_record --count 5 --duration 2.5
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

from .speech.lwake_engine import (
    DEFAULT_REF_DIR,
    MIN_REF_SAMPLES,
    RECOMMENDED_REF_FRAMES,
    SAMPLE_RATE,
    extract_embedding_features,
    save_wav_16k_mono,
    trim_silence_rms,
)
from .wake_eval import _input_device_label, _level_bar


def is_duration_outlier(dur_s: float, prior_durs: list[float]) -> tuple[bool, float]:
    """Return (is_outlier, median_prior) if dur_s differs strongly from prior clips."""
    if not prior_durs:
        return False, dur_s
    med = float(np.median(prior_durs))
    diff = abs(dur_s - med)
    limit = max(0.35, 0.35 * med)
    return diff > limit, med


def record_clip(duration_s: float) -> tuple[np.ndarray, float, float]:
    import sounddevice as sd

    block = int(SAMPLE_RATE * 0.05)  # 50 ms meter updates
    total_samples = max(block, int(round(duration_s * SAMPLE_RATE)))
    q: queue.Queue[np.ndarray] = queue.Queue()
    chunks: list[np.ndarray] = []
    captured = 0
    max_rms = 0.0
    max_peak = 0.0

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=block, callback=cb):
        while captured < total_samples:
            chunk = q.get(timeout=1.0)
            chunks.append(chunk)
            captured += chunk.size
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
            max_rms = max(max_rms, rms)
            max_peak = max(max_peak, peak)
            rem = max(0.0, (total_samples - captured) / SAMPLE_RATE)
            sys.stdout.write(f"\r  {_level_bar(rms, peak)} ({rem:3.1f}s) ")
            sys.stdout.flush()

    sys.stdout.write("\r" + " " * 64 + "\r")
    sys.stdout.flush()
    return np.concatenate(chunks)[:total_samples], max_rms, max_peak


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="urja.wake_record")
    ap.add_argument("--count", type=int, default=4, help="number of reference clips to record (4-5 recommended)")
    ap.add_argument("--duration", type=float, default=2.5, help="seconds per recording window")
    ap.add_argument("--phrase", default="Hey Urja", help="phrase shown in prompts")
    ap.add_argument("--prefix", default="hey-urja", help="filename prefix inside ref folder")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--yes", action="store_true", help="auto-accept clips that pass quality checks")
    args = ap.parse_args(argv)

    print(f"Input mic: {_input_device_label()}")
    print(f"Ref dir:   {args.out_dir} (git-ignored)")
    print(
        f"Recording {args.count} clips of \"{args.phrase}\" ({args.duration:.1f}s each). "
        "Keep pronunciation and pace consistent."
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[Path, float, int, float]] = []
    prior_voiced_durs: list[float] = []

    idx = 1
    while idx <= args.count:
        out_path = args.out_dir / f"{args.prefix}-{idx:02d}.wav"
        if not args.yes:
            input(f"\n[{idx}/{args.count}] Press Enter, pause ~0.3s, then say \"{args.phrase}\"...")
        else:
            print(f"\n[{idx}/{args.count}] Recording \"{args.phrase}\" in 0.4s...", flush=True)
            time.sleep(0.4)

        print("  Recording...", flush=True)
        raw, max_rms, max_peak = record_clip(args.duration)
        rep = trim_silence_rms(raw, sample_rate=SAMPLE_RATE, pad_ms=200, min_output_samples=MIN_REF_SAMPLES)
        emb = extract_embedding_features(rep.audio)
        n_frames = int(emb.shape[1])

        warns = rep.warnings()
        outlier, med_dur = is_duration_outlier(rep.trimmed_duration_s, prior_voiced_durs)
        if outlier:
            warns.append(
                f"duration differs from prior clips ({rep.trimmed_duration_s:.2f}s vs median {med_dur:.2f}s)"
            )
        if n_frames < RECOMMENDED_REF_FRAMES:
            warns.append(f"only {n_frames} embedding frames (< {RECOMMENDED_REF_FRAMES})")

        print(
            f"  Clip stats: dur={rep.trimmed_duration_s:.2f}s (voiced={rep.voiced_duration_s:.2f}s) | "
            f"frames={n_frames} | median_rms={rep.median_voiced_rms:.3f} | peak={max_peak:.3f}"
        )
        for w in warns:
            print(f"  WARNING: {w}")

        hard_reject = (not rep.speech_found) or rep.too_quiet or (n_frames < RECOMMENDED_REF_FRAMES) or outlier
        if hard_reject:
            print("  REJECTED: clip did not pass quality/consistency checks. Please retry.")
            continue

        if not args.yes:
            choice = input("  Save clip? [Enter = save, r = retry, q = quit]: ").strip().lower()
            if choice == "q":
                break
            if choice == "r":
                continue

        save_wav_16k_mono(out_path, rep.audio)
        saved.append((out_path, rep.trimmed_duration_s, n_frames, rep.median_voiced_rms))
        prior_voiced_durs.append(rep.trimmed_duration_s)
        print(f"  Saved {out_path.name} (dur={rep.trimmed_duration_s:.2f}s, frames={n_frames}, median_rms={rep.median_voiced_rms:.3f})")
        idx += 1

    print(f"\nDone: {len(saved)} clip(s) saved in {args.out_dir}:")
    for p, d, fr, mrms in saved:
        print(f"  {p.name:<18} dur={d:.2f}s  frames={fr}  median_rms={mrms:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
