"""Persistent rotating file logger for URJA (%APPDATA%\\URJA\\logs\\urja.log).

Privacy & bounds:
  * Rotates at ~1 MB with 2 backups (3 files max, ~3 MB cap).
  * Never logs raw audio or secrets.
  * Safe under pythonw.exe and PyInstaller console=False builds.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import subprocess
import sys
import threading
from pathlib import Path

from .config import user_dir

LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 2  # urja.log + .1 + .2 = 3 files max (~3 MB)

_LOCK = threading.Lock()
_LOGGER: logging.Logger | None = None
_HANDLER: logging.handlers.RotatingFileHandler | None = None
_ACTIVE_DIR: Path | None = None


def log_dir() -> Path:
    """Return %APPDATA%\\URJA\\logs (the persistent log folder)."""
    return user_dir() / "logs"


def configure_file_logger(
    directory: Path | None = None,
    *,
    max_bytes: int = LOG_MAX_BYTES,
    backup_count: int = LOG_BACKUP_COUNT,
) -> Path:
    """Initialize (or reconfigure) the rotating file handler and return the log file path."""
    global _LOGGER, _HANDLER, _ACTIVE_DIR
    target_dir = Path(directory) if directory is not None else log_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "urja.log"

    with _LOCK:
        logger = logging.getLogger("urja.file")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if _HANDLER is not None:
            try:
                logger.removeHandler(_HANDLER)
                _HANDLER.close()
            except Exception:
                pass
            _HANDLER = None
        handler = logging.handlers.RotatingFileHandler(
            str(log_file),
            maxBytes=max(256, int(max_bytes)),
            backupCount=max(0, int(backup_count)),
            encoding="utf-8",
            delay=False,
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
        _LOGGER = logger
        _HANDLER = handler
        _ACTIVE_DIR = target_dir
    return log_file


def close_file_logger() -> None:
    """Flush and close the rotating file handler (important on Windows before temp cleanup)."""
    global _LOGGER, _HANDLER, _ACTIVE_DIR
    with _LOCK:
        if _LOGGER is not None and _HANDLER is not None:
            try:
                _LOGGER.removeHandler(_HANDLER)
                _HANDLER.flush()
                _HANDLER.close()
            except Exception:
                pass
        _HANDLER = None
        _LOGGER = None
        _ACTIVE_DIR = None


def log_line(message: str, *, also_print: bool = True) -> None:
    """Write one line to stdout (optional) and to the persistent rotating log file."""
    text = str(message)
    if also_print:
        try:
            print(text, flush=True)
        except Exception:
            pass
    with _LOCK:
        logger = _LOGGER
        handler = _HANDLER
    if logger is not None:
        try:
            logger.info("%s", text)
            if handler is not None:
                handler.flush()
        except Exception:
            pass


def open_log_folder(directory: Path | None = None, launcher=None) -> Path:
    """Open %APPDATA%\\URJA\\logs in Windows Explorer (shell=False, fixed exe + folder arg)."""
    target = Path(directory) if directory is not None else (_ACTIVE_DIR or log_dir())
    target.mkdir(parents=True, exist_ok=True)
    if launcher is not None:
        launcher(target)
        return target
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR") or r"C:\Windows"
        explorer = Path(windir) / "explorer.exe"
        if explorer.is_file():
            subprocess.Popen([str(explorer), str(target.resolve())], shell=False)
    return target
