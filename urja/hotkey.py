"""Win32 global hotkey (Ctrl+Alt+U) using ctypes — zero external packages."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import threading
import traceback
from typing import Callable

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
VK_U = 0x55
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
_HOTKEY_ID = 1


class GlobalHotkey:
    """Registers a Win32 Ctrl+Alt+U global hotkey on a dedicated message-loop thread."""

    def __init__(
        self,
        callback: Callable[[], None],
        on_error: Callable[[str], None] | None = None,
        user32=None,
        kernel32=None,
    ) -> None:
        self._callback = callback
        self._on_error = on_error or (lambda _: None)
        self._user32 = user32
        self._kernel32 = kernel32
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self.registered: bool = False

    def start(self) -> bool:
        if self._user32 is None and sys.platform != "win32":
            return False
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="urja-hotkey")
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self.registered

    def stop(self) -> None:
        self._stop.set()
        user32 = self._user32
        if user32 is not None and self._thread_id:
            try:
                user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        self.registered = False

    def _fire(self) -> None:
        try:
            self._callback()
        except Exception as exc:
            traceback.print_exc()
            self._on_error(f"Hotkey handler error: {exc}")

    def _run(self) -> None:
        try:
            user32 = self._user32 or ctypes.windll.user32
            kernel32 = self._kernel32 or ctypes.windll.kernel32
            self._user32 = user32
            self._thread_id = int(kernel32.GetCurrentThreadId())

            ok = bool(user32.RegisterHotKey(None, _HOTKEY_ID, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_U))
            if not ok:
                self.registered = False
                msg = "Global hotkey Ctrl+Alt+U unavailable (already in use)"
                print(f"[urja] {msg}", flush=True)
                self._on_error(msg)
                self._ready.set()
                return

            self.registered = True
            self._ready.set()
            print("[urja] global hotkey Ctrl+Alt+U active", flush=True)

            msg = ctypes.wintypes.MSG()
            try:
                while not self._stop.is_set():
                    ret = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                    if ret <= 0:
                        break
                    if int(msg.message) == WM_HOTKEY and int(msg.wParam) == _HOTKEY_ID:
                        threading.Thread(target=self._fire, daemon=True, name="urja-hotkey-fire").start()
            finally:
                try:
                    user32.UnregisterHotKey(None, _HOTKEY_ID)
                except Exception:
                    pass
                self.registered = False
        except Exception as exc:
            traceback.print_exc()
            self.registered = False
            self._on_error(f"Global hotkey error: {exc}")
            self._ready.set()
