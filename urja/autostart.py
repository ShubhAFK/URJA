"""Windows user-level autostart helper (HKCU\\...\\Run only; OFF by default).

Never modifies the Registry automatically — only writes when explicitly invoked via
CLI flags (--enable-autostart / --disable-autostart) or the user toggling the tray menu.
"""
from __future__ import annotations

import sys
from pathlib import Path

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "URJA"


def build_autostart_command(executable: str | Path | None = None, frozen: bool | None = None) -> str:
    """Build the command registered under HKCU Run (starts hidden in tray, no console)."""
    is_frozen = getattr(sys, "frozen", False) if frozen is None else bool(frozen)
    exe = Path(executable if executable is not None else sys.executable).resolve()
    if is_frozen:
        return f'"{exe}" --tray'
    # Prefer pythonw.exe alongside python.exe so Windows startup opens no console window.
    if exe.name.lower() == "python.exe":
        pyw = exe.with_name("pythonw.exe")
        if pyw.is_file():
            exe = pyw
    return f'"{exe}" -m urja --tray'


def _get_winreg(reg=None):
    if reg is not None:
        return reg
    if sys.platform != "win32":
        return None
    import winreg
    return winreg


def get_autostart_command(reg=None) -> str | None:
    """Return the currently registered HKCU Run command for URJA, or None if disabled."""
    wr = _get_winreg(reg)
    if wr is None:
        return None
    try:
        with wr.OpenKey(wr.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, wr.KEY_READ) as key:
            val, _ = wr.QueryValueEx(key, VALUE_NAME)
            return str(val) if val else None
    except FileNotFoundError:
        return None
    except OSError:
        return None


def is_autostart_enabled(reg=None) -> bool:
    return bool(get_autostart_command(reg=reg))


def enable_autostart(command: str | None = None, reg=None) -> str:
    """Write URJA to HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run."""
    wr = _get_winreg(reg)
    if wr is None:
        raise RuntimeError("Windows Registry autostart is only supported on Windows.")
    cmd = command or build_autostart_command()
    with wr.CreateKeyEx(wr.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, wr.KEY_SET_VALUE) as key:
        wr.SetValueEx(key, VALUE_NAME, 0, wr.REG_SZ, cmd)
    return cmd


def disable_autostart(reg=None) -> bool:
    """Remove URJA from HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run."""
    wr = _get_winreg(reg)
    if wr is None:
        return False
    try:
        with wr.OpenKey(wr.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, wr.KEY_SET_VALUE) as key:
            wr.DeleteValue(key, VALUE_NAME)
        return True
    except FileNotFoundError:
        return False
