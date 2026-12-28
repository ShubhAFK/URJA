"""Reproducible Stage 6B build script for dist/URJA/URJA.exe (--onedir, console=False).

Generates build/urja.ico from URJA's tray icon, invokes PyInstaller on urja.spec,
and stages external runtime files (.env, allowlist.json, memory.json, bin/whisper/,
models/) alongside dist/URJA/URJA.exe so nothing heavy is packed into the archive.

Usage:
    .\\.venv\\Scripts\\python scripts\\build_exe.py
    .\\.venv\\Scripts\\python scripts\\build_exe.py --no-secrets   # skip copying .env / memory.json
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from urja.tray import save_app_icon


def _copy_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _stage_external_runtime(dist_dir: Path, *, include_secrets: bool) -> list[str]:
    notes: list[str] = []

    # 1. Config & allowlist templates
    if _copy_file(ROOT / "allowlist.json", dist_dir / "allowlist.json"):
        notes.append("allowlist.json")
    if _copy_file(ROOT / ".env.example", dist_dir / ".env.example"):
        notes.append(".env.example")
    if _copy_file(ROOT / "people.example.json", dist_dir / "people.example.json"):
        notes.append("people.example.json")

    # 2. Local personal files (git-ignored dist/ only)
    if include_secrets:
        if _copy_file(ROOT / ".env", dist_dir / ".env"):
            notes.append(".env (local secret, git-ignored dist/)")
        if _copy_file(ROOT / "memory.json", dist_dir / "memory.json"):
            notes.append("memory.json (local profile, git-ignored dist/)")
        if _copy_file(ROOT / "people.json", dist_dir / "people.json"):
            notes.append("people.json (local people memory, git-ignored dist/)")

    # 3. External whisper-server.exe + required whisper/ggml DLLs only
    whisper_src = ROOT / "bin" / "whisper" / "Release"
    whisper_dst = dist_dir / "bin" / "whisper" / "Release"
    if whisper_src.is_dir():
        whisper_dst.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in whisper_src.iterdir():
            if not f.is_file():
                continue
            name_l = f.name.lower()
            if name_l == "whisper-server.exe" or (
                name_l.endswith(".dll") and name_l.startswith(("whisper", "ggml"))
            ):
                shutil.copy2(f, whisper_dst / f.name)
                copied += 1
        notes.append(f"bin/whisper/Release/ ({copied} files)")

    # 4. External models: Whisper ggml, Piper ONNX + JSON, wake reference clips
    for rel in (
        Path("models/whisper/ggml-base.en.bin"),
        Path("models/piper/en_US-lessac-medium.onnx"),
        Path("models/piper/en_US-lessac-medium.onnx.json"),
    ):
        if _copy_file(ROOT / rel, dist_dir / rel):
            notes.append(str(rel).replace("\\", "/"))

    ref_src = ROOT / "models" / "wake" / "ref"
    ref_dst = dist_dir / "models" / "wake" / "ref"
    if ref_src.is_dir():
        wavs = sorted(ref_src.glob("*.wav"))
        if wavs:
            ref_dst.mkdir(parents=True, exist_ok=True)
            for w in wavs:
                shutil.copy2(w, ref_dst / w.name)
            notes.append(f"models/wake/ref/ ({len(wavs)} wav refs)")

    return notes


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build dist/URJA/URJA.exe with PyInstaller (--onedir)")
    ap.add_argument("--no-secrets", action="store_true", help="do not copy .env or memory.json into dist/URJA/")
    ap.add_argument("--no-clean", action="store_true", help="skip PyInstaller --clean cache purge")
    args = ap.parse_args(argv)

    ico = save_app_icon(ROOT / "build" / "urja.ico", state="live")
    print(f"[build] generated icon: {ico}", flush=True)

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm"]
    if not args.no_clean:
        cmd.append("--clean")
    cmd.append(str(ROOT / "urja.spec"))
    print(f"[build] running: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT), shell=False)
    if rc != 0:
        print(f"[build] PyInstaller failed with exit code {rc}", file=sys.stderr, flush=True)
        return rc

    dist_dir = ROOT / "dist" / "URJA"
    staged = _stage_external_runtime(dist_dir, include_secrets=not args.no_secrets)
    print("[build] staged external runtime files next to URJA.exe:", flush=True)
    for item in staged:
        print(f"  - {item}", flush=True)

    total = _dir_size_bytes(dist_dir)
    print(f"\n[build] dist/URJA layout (total: {total / (1024 * 1024):.1f} MB):", flush=True)
    for child in sorted(dist_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        sz = _dir_size_bytes(child) / (1024 * 1024)
        kind = "DIR " if child.is_dir() else "FILE"
        print(f"  {kind} {child.name:<24} {sz:6.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
