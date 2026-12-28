# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for URJA (--onedir, console=False, custom icon).

External runtime files (.env, allowlist.json, memory.json, models/, bin/whisper/)
stay OUTSIDE the PyInstaller archive next to dist/URJA/URJA.exe so startup is fast
and does not unpack ~200 MB into %TEMP%.

Build via:
    .\\.venv\\Scripts\\python scripts\\build_exe.py
or directly:
    .\\.venv\\Scripts\\pyinstaller --noconfirm --clean urja.spec
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure custom multi-resolution .ico exists in git-ignored build/
ICON_PATH = ROOT / "build" / "urja.ico"
if not ICON_PATH.is_file():
    from urja.tray import save_app_icon

    save_app_icon(ICON_PATH, state="live")

# Locate bundled local-wake speech-embedding.onnx WITHOUT importing lwake
_lwake_spec = importlib.util.find_spec("lwake")
if _lwake_spec is None or not _lwake_spec.submodule_search_locations:
    raise SystemExit("local-wake must be installed in .venv to bundle speech-embedding.onnx")
_lwake_onnx = Path(_lwake_spec.submodule_search_locations[0]) / "models" / "speech-embedding.onnx"
if not _lwake_onnx.is_file():
    raise SystemExit(f"Missing speech-embedding.onnx at {_lwake_onnx}")

# Collect required bundled package data & native DLLs
datas = [
    (str(ROOT / "urja" / "ui"), "urja/ui"),
    (str(_lwake_onnx), "lwake/models"),
]
datas += collect_data_files("piper_tts", includes=["espeak-ng-data/**", "*.json"])
datas += collect_data_files("webview", includes=["js/**", "lib/*.dll"])
datas += collect_data_files("clr_loader", includes=["ffi/dlls/amd64/*.dll"])
datas += collect_data_files("pythonnet", includes=["runtime/*.dll", "runtime/*.json"])
datas += collect_data_files("_sounddevice_data", includes=["portaudio-binaries/*64bit*.dll"])
datas += collect_data_files("certifi")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("piper_tts")
binaries += collect_dynamic_libs("clr_loader")
binaries += collect_dynamic_libs("pythonnet")

hiddenimports = [
    "pystray._win32",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
    "clr",
    "pythonnet",
    "clr_loader",
    "cffi",
    "_cffi_backend",
    "onnxruntime",
    "piper_tts",
    "piper_tts.voice",
    "sounddevice",
    "httpx",
    "httpcore",
    "anyio._backends._asyncio",
    "certifi",
    "dotenv",
]

excludes = [
    "sherpa_onnx",
    "sherpa_onnx_core",
    "sentencepiece",
    "lwake",
    "tkinter",
    "_tkinter",
    "unittest",
    "pydoc",
    "doctest",
    "setuptools",
    "pkg_resources",
    "pip",
    "pyinstaller",
    "PyInstaller",
    "pefile",
    "altgraph",
]

a = Analysis(
    [str(ROOT / "scripts" / "urja_launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="URJA",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="URJA",
)
