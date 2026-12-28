"""Standalone Stage 5 wake-word evaluator (NOT wired into controller.py).

Mic frames are processed in RAM and immediately discarded (zero disk writes).

Examples:
    .\\.venv\\Scripts\\python -m urja.wake_eval --mode bench
    .\\.venv\\Scripts\\python -m urja.wake_eval --mode detect --trials 10 --threshold 0.20 --boost 1.5
    .\\.venv\\Scripts\\python -m urja.wake_eval --mode false-trigger --minutes 3 --threshold 0.20 --boost 1.5
"""
from __future__ import annotations

import argparse
import ctypes
import os
import queue
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .config import load_settings
from .speech.lwake_engine import (
    DEFAULT_REF_DIR,
    AsyncConfirmer as _AsyncConfirmer,
    CandidateMeta,
    ConfirmRing as _ConfirmRing,
    LWakeDetector,
    confirm_stage_b as _confirm_stage_b,
)
from .speech.stt import WhisperError, WhisperServer
from .speech.wake import DEFAULT_VARIANTS, SAMPLE_RATE, WakeDetector

CHUNK_MS = 50
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)  # 800 samples


def _proc_stats(pid: int | None = None) -> tuple[float, float]:
    """Return (cpu_seconds_total, working_set_mb) for pid (default current process)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    own = pid is None
    h = k32.GetCurrentProcess() if own else k32.OpenProcess(0x0400 | 0x0010, False, int(pid))
    if not h:
        return 0.0, 0.0

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    k32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
    ]
    k32.GetProcessTimes.restype = ctypes.c_int

    ct, et, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    cpu_s = 0.0
    if k32.GetProcessTimes(h, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
        k = (kt.dwHighDateTime << 32) | kt.dwLowDateTime
        u = (ut.dwHighDateTime << 32) | ut.dwLowDateTime
        cpu_s = (k + u) / 1e7

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    ram_mb = 0.0
    if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        ram_mb = pmc.WorkingSetSize / (1024 * 1024)
    if not own:
        k32.CloseHandle(h)
    return cpu_s, ram_mb


def _cpu_pct(cpu_delta: float, wall_delta: float) -> tuple[float, float]:
    """Return (total_system_pct, one_core_pct)."""
    if wall_delta <= 0:
        return 0.0, 0.0
    cores = os.cpu_count() or 1
    one_core = (cpu_delta / wall_delta) * 100.0
    return one_core / cores, one_core


def _input_device_label() -> str:
    try:
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        name = dev.get("name", "unknown")
        hostapi = sd.query_hostapis(dev["hostapi"]).get("name", "") if "hostapi" in dev else ""
        ch = dev.get("max_input_channels", "?")
        return f"{name} ({hostapi}, max_ch={ch}, {SAMPLE_RATE} Hz)" if hostapi else f"{name} ({SAMPLE_RATE} Hz)"
    except Exception as e:
        return f"unavailable ({e})"


def _level_bar(rms: float, peak: float, width: int = 16) -> str:
    norm = min(1.0, (peak * 2.5) ** 0.5) if peak > 0 else 0.0
    filled = int(round(norm * width))
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] rms={rms:.3f} peak={peak:.3f}"


def _print_banner(det: WakeDetector, info: list[tuple[str, list[str]]]) -> None:
    model_mode = "int8" if det.use_int8 else "fp32"
    print(f"Input mic: {_input_device_label()}")
    print(f"Engine:    sherpa-onnx KWS ({model_mode}, threads={det.num_threads}, no VAD gate)")
    print(f"Params:    threshold={det.threshold:.2f}, boost={det.boost:.2f}")
    print("BPE tokenization:")
    for phrase, pieces in info:
        print(f"  {phrase:<14} -> {' '.join(pieces)}")


def run_detect(det: WakeDetector, trials: int, window_s: float) -> int:
    import sounddevice as sd

    q: queue.Queue[np.ndarray] = queue.Queue()
    ring: deque[np.ndarray] = deque(maxlen=max(1, int((window_s + 0.5) * SAMPLE_RATE / CHUNK_SAMPLES)))
    hits = 0
    by_variant: Counter[str] = Counter()
    scores: list[float] = []
    miss_scores: list[tuple[str | None, float]] = []
    prompt_phrases = " / ".join(f'"{p}"' for p in det.phrases)

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    cpu0, ram0 = _proc_stats()
    wall0 = time.perf_counter()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES, callback=cb):
        for i in range(1, trials + 1):
            # Flush stale audio & reset stream before each trial
            while not q.empty():
                q.get_nowait()
            ring.clear()
            det.reset()

            print(f"\n[{i}/{trials}] Say {prompt_phrases} now (waiting up to {window_s:.0f}s)...", flush=True)
            deadline = time.monotonic() + window_s
            matched = None
            t_start = time.monotonic()
            last_meter = 0.0
            max_rms = 0.0
            max_peak = 0.0
            while time.monotonic() < deadline:
                try:
                    chunk = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                ring.append(chunk)
                rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
                if rms > max_rms:
                    max_rms = rms
                if peak > max_peak:
                    max_peak = peak
                now = time.monotonic()
                if now - last_meter >= 0.09:
                    last_meter = now
                    rem = max(0.0, deadline - now)
                    sys.stdout.write(f"\r  {_level_bar(rms, peak)} ({rem:3.1f}s) ")
                    sys.stdout.flush()
                res = det.accept_audio(chunk)
                if res:
                    matched = res[0]
                    break

            sys.stdout.write("\r" + " " * 64 + "\r")
            sys.stdout.flush()
            buf = np.concatenate(list(ring)) if ring else np.empty(0, dtype=np.float32)
            ring.clear()

            if matched:
                hits += 1
                by_variant[matched] += 1
                closest_lbl, score = det.probe_best(buf)
                score = max(score, det.threshold)
                scores.append(score)
                elapsed = time.monotonic() - t_start
                print(
                    f"  HIT  -> {matched} (score >= {score:.2f}, max_rms={max_rms:.3f}, "
                    f"max_peak={max_peak:.3f}, t={elapsed:.2f}s)",
                    flush=True,
                )
                time.sleep(0.9)  # short pause before next prompt
            else:
                closest_lbl, best_score = det.probe_best(buf)
                miss_scores.append((closest_lbl, best_score))
                if closest_lbl:
                    closest_str = f"closest={closest_lbl} (score >= {best_score:.2f})"
                else:
                    closest_str = "closest=none (<0.01)"
                quiet = " — mic quiet/no speech" if max_peak < 0.015 else ""
                print(
                    f"  MISS -> {closest_str}, max_rms={max_rms:.3f}, max_peak={max_peak:.3f}{quiet}",
                    flush=True,
                )

    cpu1, ram1 = _proc_stats()
    wall1 = time.perf_counter()
    sys_pct, core_pct = _cpu_pct(cpu1 - cpu0, wall1 - wall0)
    print("\n--- Mode 1 Summary ---")
    print(f"Detections: {hits}/{trials} ({(100 * hits / max(1, trials)):.0f}%)")
    if scores:
        print(f"Hit scores: min>={min(scores):.2f}, max>={max(scores):.2f}, avg>={sum(scores)/len(scores):.2f}")
    if miss_scores:
        near = [(lbl, sc) for lbl, sc in miss_scores if lbl is not None]
        if near:
            best_miss = max(near, key=lambda x: x[1])
            print(f"Miss best:  {best_miss[0]} (score >= {best_miss[1]:.2f})")
        else:
            print("Miss best:  none (<0.01 across all attempts)")
    if by_variant:
        best = by_variant.most_common(1)[0]
        print(f"By variant: {dict(by_variant)}  (best: {best[0]})")
    print(f"CPU:        {sys_pct:.2f}% total ({core_pct:.2f}% of 1 core)")
    print(f"RAM:        {ram1:.1f} MB (delta {ram1 - ram0:+.1f} MB)")
    return 0


def run_false_trigger(det: WakeDetector, minutes: float, cooldown_s: float = 1.5) -> int:
    import sounddevice as sd

    q: queue.Queue[np.ndarray] = queue.Queue()

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    total_s = max(5.0, minutes * 60.0)
    triggers: list[tuple[float, str]] = []
    by_variant: Counter[str] = Counter()
    last_hit = -1e9

    cpu0, ram0 = _proc_stats()
    wall0 = time.perf_counter()
    next_report = wall0 + 30.0
    print(f"\nListening for false triggers for {minutes:.1f} min ({total_s:.0f}s) — talk normally / play audio...", flush=True)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES, callback=cb):
        while True:
            now = time.perf_counter()
            elapsed = now - wall0
            if elapsed >= total_s:
                break
            try:
                chunk = q.get(timeout=0.1)
            except queue.Empty:
                continue
            hits = det.accept_audio(chunk)
            if hits and (now - last_hit) >= cooldown_s:
                last_hit = now
                label = hits[0]
                triggers.append((elapsed, label))
                by_variant[label] += 1
                print(f"  [FALSE TRIGGER @ {elapsed:6.1f}s] {label}", flush=True)

            if now >= next_report:
                next_report = now + 30.0
                c_now, r_now = _proc_stats()
                s_pct, c_pct = _cpu_pct(c_now - cpu0, now - wall0)
                print(
                    f"  [{elapsed:5.0f}s/{total_s:.0f}s] triggers={len(triggers)} | "
                    f"CPU={s_pct:.2f}% total ({c_pct:.2f}% 1-core) | RAM={r_now:.1f} MB",
                    flush=True,
                )

    cpu1, ram1 = _proc_stats()
    wall1 = time.perf_counter()
    sys_pct, core_pct = _cpu_pct(cpu1 - cpu0, wall1 - wall0)
    print("\n--- Mode 2 Summary ---")
    print(f"Duration:       {wall1 - wall0:.1f}s")
    print(f"False triggers: {len(triggers)}")
    if by_variant:
        print(f"By variant:     {dict(by_variant)}")
    print(f"Avg CPU:        {sys_pct:.2f}% total ({core_pct:.2f}% of 1 core)")
    print(f"RAM:            {ram1:.1f} MB (peak/end, start {ram0:.1f} MB)")
    return 0


def run_bench(det: WakeDetector, seconds: float) -> int:
    import sounddevice as sd

    q: queue.Queue[np.ndarray] = queue.Queue()

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    cpu0, ram0 = _proc_stats()
    wall0 = time.perf_counter()
    hits = 0
    frames_n = 0
    max_rms = 0.0
    max_peak = 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES, callback=cb):
        while time.perf_counter() - wall0 < seconds:
            try:
                chunk = q.get(timeout=0.1)
            except queue.Empty:
                continue
            frames_n += 1
            if chunk.size:
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                peak = float(np.max(np.abs(chunk)))
                if rms > max_rms:
                    max_rms = rms
                if peak > max_peak:
                    max_peak = peak
            if det.accept_audio(chunk):
                hits += 1
    cpu1, ram1 = _proc_stats()
    wall1 = time.perf_counter()
    sys_pct, core_pct = _cpu_pct(cpu1 - cpu0, wall1 - wall0)
    print(
        f"\n--- Live Mic Idle Bench ({wall1 - wall0:.1f}s, {frames_n} chunks in RAM) ---\n"
        f"CPU:      {sys_pct:.2f}% total ({core_pct:.2f}% of 1 core)\n"
        f"RAM:      {ram1:.1f} MB\n"
        f"Mic peak: max_rms={max_rms:.3f}, max_peak={max_peak:.3f}\n"
        f"Triggers: {hits}"
    )
    return 0


def _calibrate_noise(det: LWakeDetector, q: queue.Queue, seconds: float = 2.0) -> float:
    print(f"Calibrating room noise floor for {seconds:.1f}s (stay quiet)...", flush=True)
    while not q.empty():
        q.get_nowait()
    chunks: list[np.ndarray] = []
    target = int(round(seconds * SAMPLE_RATE))
    got = 0
    while got < target:
        try:
            c = q.get(timeout=0.2)
        except queue.Empty:
            continue
        chunks.append(c)
        got += c.size
    nf = det.seed_noise_floor(chunks)
    print(
        f"Noise floor: rms={nf:.4f} -> active gate={det.effective_gate_rms():.4f} "
        f"(min={det.min_gate_rms:.4f}, cap={det.max_gate_rms:.4f}) | "
        f"min_speech_rms={det.required_speech_rms():.4f}",
        flush=True,
    )
    return nf


def _log_candidate(
    prefix: str,
    meta: CandidateMeta,
    res_b: tuple[bool, str, str, str, float, float],
    n_refs: int,
) -> None:
    ok_b, raw_b, norm_b, span_b, sim_b, ms_b = res_b
    print(
        f"{prefix}{meta.hit_name} dist={meta.best_dist:.4f} (under={meta.under_count}/{n_refs}, "
        f"best2={meta.best2_mean:.4f}, speech_rms={meta.speech_rms:.3f}) | "
        f"whisper({ms_b:.0f}ms): raw={raw_b!r} norm={norm_b!r} span={span_b!r} sim={sim_b:.2f} -> "
        f"CONFIRMED={'YES' if ok_b else 'NO'}",
        flush=True,
    )


def run_lwake_detect(
    det: LWakeDetector,
    trials: int,
    window_s: float,
    phrase: str = "Hey Urja",
    ws: WhisperServer | None = None,
    wake_phrases: list[str] | None = None,
    match_threshold: float = 0.78,
    prompt_hint: str = "Urja.",
    cooldown_s: float = 3.0,
    confirm_buffer_s: float = 2.2,
    post_ms: int = 200,
    confirm_timeout_s: float = 5.0,
) -> int:
    import sounddevice as sd

    block = CHUNK_SAMPLES  # 50 ms chunks for smooth live level meter
    q: queue.Queue[np.ndarray] = queue.Queue()
    w_phrases = wake_phrases or ["hey urja"]
    confirm_ring = _ConfirmRing(int(max(confirm_buffer_s, det.buffer_size) * SAMPLE_RATE))
    post_target = int(max(0, post_ms) * SAMPLE_RATE / 1000)

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    stage_a_cands = 0
    min_over_refs_cands = 0
    confirmed_hits = 0
    by_ref: Counter[str] = Counter()
    hit_dists: list[float] = []
    miss_dists: list[float] = []
    win_ms: list[float] = []
    confirm_ms: list[float] = []
    pre_roll: deque[np.ndarray] = deque(maxlen=5)  # ~0.25 s pre-roll on speech onset

    ws_pid = ws.pid if ws else None
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=block, callback=cb):
        _calibrate_noise(det, q, seconds=2.0)
        cpu0, ram0 = _proc_stats()
        w_cpu0, w_ram0 = _proc_stats(ws_pid) if ws_pid else (0.0, 0.0)
        wall0 = time.perf_counter()

        for i in range(1, trials + 1):
            while not q.empty():
                q.get_nowait()
            det.reset()
            pre_roll.clear()
            confirm_ring.clear()

            # Ignore the first ~0.5 s so stale audio cannot trigger
            sys.stdout.write(f"\n[{i}/{trials}] Clearing buffer (0.5s)...")
            sys.stdout.flush()
            discarded = 0
            discard_target = int(0.5 * SAMPLE_RATE)
            while discarded < discard_target:
                try:
                    c = q.get(timeout=0.1)
                    discarded += c.size
                except queue.Empty:
                    continue

            print(f"\r[{i}/{trials}] Say \"{phrase}\" when ready (waiting for speech)...", flush=True)
            wait_deadline = time.monotonic() + 30.0
            speech_started = False
            detect_deadline = 0.0
            t_speech = 0.0
            last_meter = 0.0
            max_rms = 0.0
            max_peak = 0.0
            slide_buf: list[np.ndarray] = []
            slide_count = 0
            confirmed_trial: tuple[str, float, float, float, str, float] | None = None
            best_dist = float("inf")
            best_ref: str | None = None
            saw_rejected_quiet = False
            last_cand_at = -1e9
            confirmer = _AsyncConfirmer()
            pending_post: tuple[CandidateMeta, int] | None = None
            drain_deadline: float | None = None

            while True:
                now = time.monotonic()
                done_c = confirmer.poll()
                if done_c is not None:
                    meta_c, res_b = done_c
                    if ws is not None:
                        confirm_ms.append(res_b[5])
                    sys.stdout.write("\r" + " " * 70 + "\r")
                    sys.stdout.flush()
                    _log_candidate("  CAND -> ", meta_c, res_b, len(det.support))
                    if res_b[0]:
                        confirmed_trial = (
                            meta_c.hit_name,
                            meta_c.best_dist,
                            meta_c.speech_rms,
                            meta_c.window_rms,
                            res_b[1],
                            res_b[4],
                        )
                        break
                    drain_deadline = None

                in_flight = (pending_post is not None) or confirmer.busy
                if not speech_started and now >= wait_deadline and not in_flight:
                    break
                if speech_started and now >= detect_deadline:
                    if not in_flight:
                        break
                    if drain_deadline is None:
                        drain_deadline = now + confirm_timeout_s + 0.6
                    elif now >= drain_deadline:
                        break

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
                        confirmer.start(
                            meta_p, confirm_ring.snapshot(), ws, w_phrases,
                            match_threshold, prompt_hint, confirm_timeout_s,
                        )
                    else:
                        pending_post = (meta_p, collected)
                    continue

                if confirmer.busy or (now - last_cand_at) < cooldown_s:
                    # Keep draining the mic stream and intentionally drop chunks during confirm/cooldown
                    slide_buf.clear()
                    slide_count = 0
                    continue

                confirm_ring.push(chunk)
                rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
                gate = det.effective_gate_rms()

                if not speech_started:
                    pre_roll.append(chunk)
                    if now - last_meter >= 0.09:
                        last_meter = now
                        sys.stdout.write(f"\r  waiting {_level_bar(rms, peak)} ")
                        sys.stdout.flush()
                    if rms >= gate:
                        speech_started = True
                        t_speech = now
                        detect_deadline = now + window_s
                        max_rms = rms
                        max_peak = peak
                        slide_buf.extend(pre_roll)
                        slide_count = sum(c.size for c in slide_buf)
                    continue

                max_rms = max(max_rms, rms)
                max_peak = max(max_peak, peak)
                if now - last_meter >= 0.09:
                    last_meter = now
                    rem = max(0.0, detect_deadline - now)
                    sys.stdout.write(f"\r  listen  {_level_bar(rms, peak)} ({rem:3.1f}s) ")
                    sys.stdout.flush()

                slide_buf.append(chunk)
                slide_count += chunk.size
                if slide_count >= det.slide_samples:
                    slide = np.concatenate(slide_buf)
                    slide_buf.clear()
                    slide_count = 0
                    res = det.push_slide(slide)
                    if not res.gated:
                        win_ms.append(res.window_ms)
                        if res.rejected_quiet:
                            saw_rejected_quiet = True
                        if res.best_dist < best_dist:
                            best_dist = res.best_dist
                            best_ref = res.best_ref
                        if res.min_over_refs_hit:
                            min_over_refs_cands += 1
                    if res.hit is not None and (now - last_cand_at) >= cooldown_s:
                        last_cand_at = now
                        stage_a_cands += 1
                        meta_p = CandidateMeta(
                            hit_name=res.hit,
                            best_dist=res.best_dist,
                            under_count=res.under_count,
                            best2_mean=res.best2_mean,
                            speech_rms=res.speech_rms,
                            window_rms=res.window_rms,
                            elapsed_s=now - t_speech,
                        )
                        if post_target > 0:
                            pending_post = (meta_p, 0)
                        else:
                            confirmer.start(
                                meta_p, confirm_ring.snapshot(), ws, w_phrases,
                                match_threshold, prompt_hint, confirm_timeout_s,
                            )

            sys.stdout.write("\r" + " " * 70 + "\r")
            sys.stdout.flush()

            if confirmed_trial is not None:
                hit_name, dist, sp_rms, win_rms, tr_b, sim_b = confirmed_trial
                confirmed_hits += 1
                by_ref[hit_name] += 1
                hit_dists.append(dist)
                elapsed = time.monotonic() - t_speech
                print(
                    f"  WAKE -> {hit_name} (dist={dist:.4f}, speech_rms={sp_rms:.3f}, "
                    f"win_rms={win_rms:.3f}, sim={sim_b:.2f}, t={elapsed:.2f}s)",
                    flush=True,
                )
                time.sleep(0.8)
            else:
                if best_ref is not None:
                    miss_dists.append(best_dist)
                    q_note = " (rejected: low speech_rms)" if saw_rejected_quiet else ""
                    detail = f"best_dist={best_dist:.4f} ({best_ref}){q_note}"
                elif not speech_started:
                    detail = "no speech detected (stayed below adaptive gate)"
                else:
                    detail = f"all windows gated (< {det.effective_gate_rms():.4f})"
                print(f"  MISS -> {detail}, max_rms={max_rms:.3f}, max_peak={max_peak:.3f}", flush=True)

    cpu1, ram1 = _proc_stats()
    w_cpu1, w_ram1 = _proc_stats(ws_pid) if ws_pid else (0.0, 0.0)
    wall1 = time.perf_counter()
    py_sys, py_core = _cpu_pct(cpu1 - cpu0, wall1 - wall0)
    ws_sys, ws_core = _cpu_pct(w_cpu1 - w_cpu0, wall1 - wall0) if ws_pid else (0.0, 0.0)
    print("\n--- lwake Mode 1 Summary ---")
    print(f"Stage A cands:  {stage_a_cands} (consensus={det.consensus}; min-over-refs hits={min_over_refs_cands})")
    print(f"Confirmed wake: {confirmed_hits}/{trials} ({(100 * confirmed_hits / max(1, trials)):.0f}%)")
    if hit_dists:
        print(f"Hit dist:       min={min(hit_dists):.4f}, max={max(hit_dists):.4f}, avg={sum(hit_dists)/len(hit_dists):.4f}")
    if miss_dists:
        print(f"Miss best:      min={min(miss_dists):.4f}, max={max(miss_dists):.4f}")
    if by_ref:
        print(f"By ref:         {dict(by_ref)}")
    if win_ms:
        print(f"Stage A ms:     avg={sum(win_ms)/len(win_ms):.2f} ms (max={max(win_ms):.2f} ms)")
    if confirm_ms:
        print(f"Whisper calls:  {len(confirm_ms)} (avg confirm={sum(confirm_ms)/len(confirm_ms):.0f} ms, max={max(confirm_ms):.0f} ms)")
    print(f"CPU:            {py_sys + ws_sys:.2f}% total (py {py_sys:.2f}% + whisper {ws_sys:.2f}%; 1-core {py_core + ws_core:.2f}%)")
    print(f"RAM:            {ram1 + w_ram1:.1f} MB (py {ram1:.1f} MB + whisper {w_ram1:.1f} MB)")
    return 0


def run_lwake_continuous(
    det: LWakeDetector,
    duration_s: float,
    title: str,
    instruction: str,
    cooldown_s: float = 3.0,
    ws: WhisperServer | None = None,
    wake_phrases: list[str] | None = None,
    match_threshold: float = 0.78,
    prompt_hint: str = "Urja.",
    confirm_buffer_s: float = 2.2,
    post_ms: int = 200,
    confirm_timeout_s: float = 5.0,
) -> int:
    import sounddevice as sd

    q: queue.Queue[np.ndarray] = queue.Queue()
    w_phrases = wake_phrases or ["hey urja"]
    confirm_ring = _ConfirmRing(int(max(confirm_buffer_s, det.buffer_size) * SAMPLE_RATE))
    post_target = int(max(0, post_ms) * SAMPLE_RATE / 1000)

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        q.put_nowait(indata[:, 0].copy())

    stage_a_cands = 0
    min_over_refs_cands = 0
    confirmed_wakes = 0
    by_ref: Counter[str] = Counter()
    min_non_cand = float("inf")
    min_non_cand_ref: str | None = None
    gated_n = 0
    eval_n = 0
    win_ms: list[float] = []
    confirm_ms: list[float] = []
    max_rms = 0.0
    max_peak = 0.0
    last_cand_at = -1e9
    last_mor_at = -1e9
    confirmer = _AsyncConfirmer()
    pending_post: tuple[CandidateMeta, int] | None = None
    drain_deadline: float | None = None

    ws_pid = ws.pid if ws else None
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES, callback=cb):
        _calibrate_noise(det, q, seconds=2.0)
        cpu0, ram0 = _proc_stats()
        w_cpu0, w_ram0 = _proc_stats(ws_pid) if ws_pid else (0.0, 0.0)
        wall0 = time.perf_counter()
        next_report = wall0 + 15.0
        print(f"\n{title} ({duration_s:.0f}s, cooldown={cooldown_s:.1f}s) — {instruction}", flush=True)

        slide_buf: list[np.ndarray] = []
        slide_count = 0
        while True:
            now = time.perf_counter()
            elapsed = now - wall0

            done_c = confirmer.poll()
            if done_c is not None:
                meta_c, res_b = done_c
                if ws is not None:
                    confirm_ms.append(res_b[5])
                if res_b[0]:
                    confirmed_wakes += 1
                    by_ref[meta_c.hit_name] += 1
                _log_candidate(f"  [CANDIDATE @ {meta_c.elapsed_s:6.1f}s] ", meta_c, res_b, len(det.support))
                drain_deadline = None

            in_flight = (pending_post is not None) or confirmer.busy
            if elapsed >= duration_s:
                if not in_flight:
                    break
                if drain_deadline is None:
                    drain_deadline = now + confirm_timeout_s + 0.6
                elif now >= drain_deadline:
                    break

            try:
                chunk = q.get(timeout=0.05)
            except queue.Empty:
                continue

            if chunk.size:
                max_rms = max(max_rms, float(np.sqrt(np.mean(chunk * chunk))))
                max_peak = max(max_peak, float(np.max(np.abs(chunk))))

            if pending_post is not None:
                confirm_ring.push(chunk)
                meta_p, collected = pending_post
                collected += chunk.size
                if collected >= post_target:
                    pending_post = None
                    confirmer.start(
                        meta_p, confirm_ring.snapshot(), ws, w_phrases,
                        match_threshold, prompt_hint, confirm_timeout_s,
                    )
                else:
                    pending_post = (meta_p, collected)
                continue

            if confirmer.busy or (now - last_cand_at) < cooldown_s:
                # Keep draining the mic stream and intentionally drop chunks during confirm/cooldown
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
                if res.gated:
                    gated_n += 1
                else:
                    eval_n += 1
                    win_ms.append(res.window_ms)
                    if res.min_over_refs_hit and (now - last_mor_at) >= cooldown_s:
                        last_mor_at = now
                        min_over_refs_cands += 1
                    if res.hit is not None and (now - last_cand_at) >= cooldown_s:
                        last_cand_at = now
                        stage_a_cands += 1
                        meta_p = CandidateMeta(
                            hit_name=res.hit,
                            best_dist=res.best_dist,
                            under_count=res.under_count,
                            best2_mean=res.best2_mean,
                            speech_rms=res.speech_rms,
                            window_rms=res.window_rms,
                            elapsed_s=elapsed,
                        )
                        if post_target > 0:
                            pending_post = (meta_p, 0)
                        else:
                            confirmer.start(
                                meta_p, confirm_ring.snapshot(), ws, w_phrases,
                                match_threshold, prompt_hint, confirm_timeout_s,
                            )
                    elif res.hit is None and res.best_dist < min_non_cand:
                        min_non_cand = res.best_dist
                        min_non_cand_ref = res.best_ref

            if now >= next_report:
                next_report = now + 15.0
                c_now, r_now = _proc_stats()
                wc_now, wr_now = _proc_stats(ws_pid) if ws_pid else (0.0, 0.0)
                s_pct, _ = _cpu_pct((c_now - cpu0) + (wc_now - w_cpu0), now - wall0)
                min_str = f"{min_non_cand:.4f}" if min_non_cand < float("inf") else "gated"
                print(
                    f"  [{elapsed:5.0f}s/{duration_s:.0f}s] cands={stage_a_cands} wakes={confirmed_wakes} | "
                    f"closest={min_str} | gate={det.effective_gate_rms():.4f} | "
                    f"CPU={s_pct:.2f}% | RAM={r_now + wr_now:.1f} MB",
                    flush=True,
                )

    snap_ref, snap_dist = det.snapshot_distance()
    cpu1, ram1 = _proc_stats()
    w_cpu1, w_ram1 = _proc_stats(ws_pid) if ws_pid else (0.0, 0.0)
    wall1 = time.perf_counter()
    py_sys, py_core = _cpu_pct(cpu1 - cpu0, wall1 - wall0)
    ws_sys, ws_core = _cpu_pct(w_cpu1 - w_cpu0, wall1 - wall0) if ws_pid else (0.0, 0.0)
    print(f"\n--- {title} Summary ---")
    print(f"Duration:       {wall1 - wall0:.1f}s")
    print(f"Stage A cands:  {stage_a_cands} (consensus={det.consensus}; min-over-refs would fire={min_over_refs_cands})")
    print(f"Confirmed wake: {confirmed_wakes}")
    if by_ref:
        print(f"By ref:         {dict(by_ref)}")
    if min_non_cand < float("inf"):
        print(f"Closest dist:   {min_non_cand:.4f} ({min_non_cand_ref}, threshold={det.threshold:.4f})")
    else:
        print(f"Closest dist:   all {gated_n} windows energy-gated (end snapshot={snap_dist:.4f} vs {snap_ref})")
    print(f"Windows:        {eval_n} evaluated, {gated_n} energy-gated (final gate={det.effective_gate_rms():.4f})")
    print(f"Mic levels:     max_rms={max_rms:.3f}, max_peak={max_peak:.3f}")
    if win_ms:
        print(f"Stage A ms:     avg={sum(win_ms)/len(win_ms):.2f} ms (max={max(win_ms):.2f} ms)")
    if confirm_ms:
        print(f"Whisper calls:  {len(confirm_ms)} (avg confirm={sum(confirm_ms)/len(confirm_ms):.0f} ms, max={max(confirm_ms):.0f} ms)")
    print(f"Avg CPU:        {py_sys + ws_sys:.2f}% total (py {py_sys:.2f}% + whisper {ws_sys:.2f}%; 1-core {py_core + ws_core:.2f}%)")
    print(f"RAM:            {ram1 + w_ram1:.1f} MB (py {ram1:.1f} MB + whisper {w_ram1:.1f} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    s = load_settings()
    ap = argparse.ArgumentParser(prog="urja.wake_eval")
    ap.add_argument("--engine", choices=("lwake", "sherpa"), default="lwake")
    ap.add_argument("--mode", choices=("detect", "false-trigger", "silence", "bench"), default="detect")
    ap.add_argument("--threshold", type=float, default=None, help="lwake default 0.16, sherpa default 0.25")
    # lwake options
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--buffer-size", type=float, default=1.5, help="lwake sliding buffer seconds")
    ap.add_argument("--slide-size", type=float, default=0.25, help="lwake slide step seconds")
    ap.add_argument("--min-gate-rms", type=float, default=0.015, help="adaptive gate absolute min RMS")
    ap.add_argument("--max-gate-rms", type=float, default=0.045, help="adaptive gate cap so talk/music can't raise it")
    ap.add_argument("--gate-mult", type=float, default=2.5, help="adaptive gate multiplier over noise floor")
    ap.add_argument("--min-speech-rms", type=float, default=0.030, help="min speech-portion RMS to allow a HIT")
    ap.add_argument("--no-energy-gate", action="store_true", help="disable adaptive energy gate")
    ap.add_argument("--consensus", choices=("2", "best2", "off"), default="2", help="Stage A ref consensus")
    ap.add_argument("--cooldown", type=float, default=3.0, help="seconds cooldown after each Stage A candidate")
    ap.add_argument("--no-confirm", action="store_true", help="skip Stage B Whisper confirmation (Stage A only)")
    ap.add_argument("--wake-phrases", default=s.wake_phrases, help="comma-separated Stage B fuzzy match targets")
    ap.add_argument("--match-threshold", type=float, default=s.wake_match_threshold, help="Stage B similarity threshold")
    ap.add_argument("--prompt-hint", default="Urja.", help="minimal Whisper prompt vocabulary hint")
    ap.add_argument("--confirm-buffer", type=float, default=2.2, help="RAM ring buffer seconds for Stage B confirm")
    ap.add_argument("--post-ms", type=int, default=200, help="ms captured after Stage A candidate before Stage B confirm")
    ap.add_argument("--confirm-timeout", type=float, default=5.0, help="seconds timeout for async Stage B Whisper call")
    ap.add_argument("--phrase", default=s.wake_phrase, help="phrase shown in lwake detect prompt")
    # sherpa options (parked)
    ap.add_argument("--phrases", default=",".join(DEFAULT_VARIANTS), help="comma-separated wake phrases (sherpa)")
    ap.add_argument("--boost", type=float, default=s.wake_score_boost)
    ap.add_argument("--fp32", action="store_true", help="use fp32 ONNX instead of int8 (sherpa)")
    ap.add_argument("--threads", type=int, default=1)
    # shared mode options
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--window", type=float, default=4.0, help="seconds to listen after speech onset")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args(argv)

    if args.engine == "lwake":
        th = 0.16 if args.threshold is None else args.threshold
        cpu_init0, ram_init0 = _proc_stats()
        det = LWakeDetector(
            ref_dir=args.ref_dir,
            threshold=th,
            buffer_size=args.buffer_size,
            slide_size=args.slide_size,
            min_gate_rms=args.min_gate_rms,
            max_gate_rms=args.max_gate_rms,
            gate_multiplier=args.gate_mult,
            min_speech_rms=args.min_speech_rms,
            energy_gate_enabled=not args.no_energy_gate,
            consensus=args.consensus,
        )
        info = det.load()
        _, ram_init1 = _proc_stats()
        wake_phrases = [p.strip() for p in args.wake_phrases.split(",") if p.strip()]
        ws: WhisperServer | None = None
        use_stage_b = (not args.no_confirm) and args.mode in ("detect", "false-trigger", "silence")
        if use_stage_b:
            ws_cand = WhisperServer(s.whisper_server_exe, s.whisper_model, s.whisper_threads)
            if ws_cand.configured:
                ws_cand.start()
                ws = ws_cand
                print(f"Stage B:   resident whisper-server on 127.0.0.1:{ws.port} (pid {ws.pid})")
            else:
                print("Stage B:   whisper-server not configured; running Stage A only")

        print(f"Input mic: {_input_device_label()}")
        print(
            f"Engine:    lwake Stage A (buffer={det.buffer_size:.2f}s, slide={det.slide_size:.2f}s, "
            f"consensus={det.consensus}, cooldown={args.cooldown:.1f}s, "
            f"gate=[{det.min_gate_rms:.4f}..{det.max_gate_rms:.4f}], mult={det.gate_multiplier:.1f}x, "
            f"min_speech={det.min_speech_rms:.3f})"
        )
        if ws is not None:
            print(
                f"Stage B:   phrases={wake_phrases}, match_threshold={args.match_threshold:.2f}, "
                f"prompt={args.prompt_hint!r}, confirm_buf={args.confirm_buffer:.2f}s (+{args.post_ms}ms), "
                f"timeout={args.confirm_timeout:.1f}s"
            )
        print(f"Params:    threshold={det.threshold:.4f}, refs={len(info)} in {det.ref_dir}")
        for name, shape, dur in info:
            print(f"  ref: {name:<20} dur={dur:.2f}s frames={shape[1]} emb={shape}")
        for w in det.warnings_list:
            print(f"  WARNING: {w}")
        print(f"Model RAM: {ram_init1:.1f} MB (+{ram_init1 - ram_init0:.1f} MB over baseline Python)")

        try:
            if args.mode == "detect":
                return run_lwake_detect(
                    det, trials=args.trials, window_s=args.window, phrase=args.phrase,
                    ws=ws, wake_phrases=wake_phrases, match_threshold=args.match_threshold,
                    prompt_hint=args.prompt_hint, cooldown_s=args.cooldown,
                    confirm_buffer_s=args.confirm_buffer, post_ms=args.post_ms,
                    confirm_timeout_s=args.confirm_timeout,
                )
            if args.mode == "silence":
                return run_lwake_continuous(
                    det, duration_s=args.seconds, title="lwake Silence Control",
                    instruction="do not talk (stay quiet)", cooldown_s=args.cooldown,
                    ws=ws, wake_phrases=wake_phrases, match_threshold=args.match_threshold,
                    prompt_hint=args.prompt_hint,
                    confirm_buffer_s=args.confirm_buffer, post_ms=args.post_ms,
                    confirm_timeout_s=args.confirm_timeout,
                )
            if args.mode == "false-trigger":
                return run_lwake_continuous(
                    det, duration_s=args.minutes * 60.0, title="lwake Mode 2 (False Trigger)",
                    instruction="talk normally / play background audio", cooldown_s=args.cooldown,
                    ws=ws, wake_phrases=wake_phrases, match_threshold=args.match_threshold,
                    prompt_hint=args.prompt_hint,
                    confirm_buffer_s=args.confirm_buffer, post_ms=args.post_ms,
                    confirm_timeout_s=args.confirm_timeout,
                )
            return run_lwake_continuous(
                det, duration_s=min(args.seconds, 12.0), title="lwake Live Mic Bench",
                instruction="measuring idle CPU/RAM", cooldown_s=args.cooldown,
            )
        finally:
            if ws is not None:
                ws.stop()

    phrases = [p.strip() for p in args.phrases.split(",") if p.strip()]
    th = s.wake_threshold if args.threshold is None else args.threshold
    cpu_init0, ram_init0 = _proc_stats()
    det = WakeDetector(
        model_dir=s.wake_model_dir,
        phrases=phrases,
        boost=args.boost,
        threshold=th,
        use_int8=not args.fp32,
        num_threads=args.threads,
    )
    info = det.load()
    _, ram_init1 = _proc_stats()
    _print_banner(det, info)
    print(f"Model RAM: {ram_init1:.1f} MB (+{ram_init1 - ram_init0:.1f} MB over baseline Python)")

    if args.mode == "detect":
        return run_detect(det, trials=args.trials, window_s=args.window)
    if args.mode == "false-trigger":
        return run_false_trigger(det, minutes=args.minutes)
    return run_bench(det, seconds=args.seconds)


if __name__ == "__main__":
    sys.exit(main())
