"""Stage 4 terminal test & benchmark for whisper-server (127.0.0.1) + Piper + mic.

    .\\.venv\\Scripts\\python -m urja.speech_cli --bench      # synthetic WAV + TTS RAM/latency + netstat
    .\\.venv\\Scripts\\python -m urja.speech_cli              # interactive push-to-talk (press Enter)
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import threading
import time

import numpy as np

from .config import load_settings
from .speech import PiperTTS, WhisperServer, play_chime, record_utterance
from .speech.vad import SAMPLE_RATE, frames_to_wav_bytes


def _rss_mb(pid: int | None = None) -> float:
    if pid is None:
        import os
        pid = os.getpid()
    # Read WorkingSetSize via PowerShell/ctypes fallback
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

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return 0.0
    try:
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024 * 1024)
        return 0.0
    finally:
        k32.CloseHandle(h)


def run_bench() -> int:
    s = load_settings()
    py_before = _rss_mb()
    print(f"Python RAM before Piper: {py_before:.1f} MB")

    tts = PiperTTS(s.piper_model)
    t0 = time.perf_counter()
    tts.load()
    piper_load_s = time.perf_counter() - t0
    py_after_piper = _rss_mb()
    print(f"Piper loaded in {piper_load_s:.2f}s (Python RAM: {py_after_piper:.1f} MB, +{py_after_piper - py_before:.1f} MB)")

    t0 = time.perf_counter()
    chunks = list(tts.synthesize_chunks("URJA speech systems are online and ready."))
    tts_s = time.perf_counter() - t0
    sr, pcm = chunks[0]
    dur_s = pcm.size / sr
    print(f"Piper synthesis: {tts_s:.3f}s for {dur_s:.2f}s of audio (RTF {tts_s / max(dur_s, 0.01):.2f}x)")

    # Resample Piper 22050 Hz -> 16000 Hz in RAM to round-trip through whisper-server without disk files
    idx = np.linspace(0, pcm.size - 1, int(pcm.size * SAMPLE_RATE / sr)).astype(np.int64)
    wav_bytes = frames_to_wav_bytes([pcm[idx]])

    ws = WhisperServer(s.whisper_server_exe, s.whisper_model, s.whisper_threads)
    t0 = time.perf_counter()
    ws.start()
    ws_boot_s = time.perf_counter() - t0
    ws_ram = _rss_mb(ws.pid)
    print(f"whisper-server started in {ws_boot_s:.2f}s on 127.0.0.1:{ws.port} (pid {ws.pid}, RAM: {ws_ram:.1f} MB)")

    out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True)
    for line in out.splitlines():
        if f":{ws.port}" in line or str(ws.pid) in line.split()[-1:]:
            print("netstat:", line.strip())

    t0 = time.perf_counter()
    text = ws.transcribe(wav_bytes)
    stt_s = time.perf_counter() - t0
    print(f"Whisper transcribe ({dur_s:.2f}s audio, {s.whisper_threads} threads): {stt_s:.3f}s -> {text!r}")

    ws.stop()
    print(f"whisper-server stopped cleanly (port={ws.port}, pid={ws.pid})")
    return 0


def run_interactive() -> int:
    s = load_settings()
    ws = WhisperServer(s.whisper_server_exe, s.whisper_model, s.whisper_threads)
    tts = PiperTTS(s.piper_model)
    print("Starting whisper-server and loading Piper...")
    ws.start()
    tts.load()
    print(f"Ready (127.0.0.1:{ws.port}). Press Enter to speak (Ctrl+C to quit).")
    try:
        while True:
            input("[Enter to record] ")
            play_chime()
            stop_ev = threading.Event()
            wav = record_utterance(stop_ev, silence_s=s.vad_silence_s, min_rms=s.vad_min_rms)
            if not wav:
                print("(no speech detected)")
                continue
            t0 = time.perf_counter()
            text = ws.transcribe(wav)
            print(f"Heard ({time.perf_counter() - t0:.2f}s): {text!r}")
            if text:
                tts.speak(f"I heard: {text}", threading.Event())
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        ws.stop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="urja.speech_cli")
    ap.add_argument("--bench", action="store_true", help="measure RAM, latency, and loopback netstat")
    args = ap.parse_args()
    return run_bench() if args.bench else run_interactive()


if __name__ == "__main__":
    sys.exit(main())
