"""Single-instance Win32 named mutex + show-window event (ctypes only, zero ports).

When a second copy of URJA is launched while one is already running, it signals the
existing instance's named Win32 event to bring the window to the foreground and exits.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import threading
import traceback
from typing import Callable

DEFAULT_MUTEX_NAME = "Local\\URJA_Assistant_SingleInstance_Mutex"
DEFAULT_EVENT_NAME = "Local\\URJA_Assistant_ShowEvent"

ERROR_ALREADY_EXISTS = 183
WAIT_OBJECT_0 = 0x00000000


def _make_kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [wt.LPVOID, wt.BOOL, wt.LPCWSTR]
    k32.CreateMutexW.restype = wt.HANDLE
    k32.CreateEventW.argtypes = [wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR]
    k32.CreateEventW.restype = wt.HANDLE
    k32.SetEvent.argtypes = [wt.HANDLE]
    k32.SetEvent.restype = wt.BOOL
    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.WaitForSingleObject.restype = wt.DWORD
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL
    return k32


class SingleInstanceLock:
    """Process-level single-instance guard backed by a Win32 Local\\ named mutex."""

    def __init__(
        self,
        mutex_name: str = DEFAULT_MUTEX_NAME,
        event_name: str = DEFAULT_EVENT_NAME,
        on_show: Callable[[], None] | None = None,
        kernel32=None,
    ):
        self.mutex_name = mutex_name
        self.event_name = event_name
        self._on_show = on_show
        self._k32 = kernel32
        self._mutex = None
        self._event = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_on_show(self, callback: Callable[[], None] | None) -> None:
        self._on_show = callback

    def acquire(self) -> bool:
        """Acquire the single-instance lock.

        Returns True if this process is the primary instance.
        Returns False if another instance is already running (after signaling it to show).
        """
        if sys.platform != "win32" and self._k32 is None:
            return True
        k32 = self._k32 or _make_kernel32()
        self._k32 = k32

        ctypes.set_last_error(0)
        h_mutex = k32.CreateMutexW(None, False, self.mutex_name)
        last_err = ctypes.get_last_error()
        if not h_mutex:
            # Fail open rather than blocking launch if OS refuses mutex creation
            return True

        h_event = k32.CreateEventW(None, False, False, self.event_name)
        if last_err == ERROR_ALREADY_EXISTS:
            # Another URJA instance is already running -> signal it to show its window
            if h_event:
                try:
                    k32.SetEvent(h_event)
                finally:
                    k32.CloseHandle(h_event)
            k32.CloseHandle(h_mutex)
            return False

        self._mutex = h_mutex
        self._event = h_event
        if self._event:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._wait_show_loop,
                daemon=True,
                name="urja-instance-signal",
            )
            self._thread.start()
        return True

    def _wait_show_loop(self) -> None:
        assert self._k32 is not None
        while not self._stop.is_set() and self._event:
            rc = self._k32.WaitForSingleObject(self._event, 250)
            if self._stop.is_set():
                return
            if rc == WAIT_OBJECT_0 and self._on_show is not None:
                try:
                    self._on_show()
                except Exception:
                    traceback.print_exc()

    def release(self) -> None:
        """Stop the show-signal waiter and release OS mutex/event handles."""
        self._stop.set()
        if self._k32 is not None and self._event:
            try:
                self._k32.SetEvent(self._event)  # wake WaitForSingleObject immediately
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._k32 is not None:
            if self._event:
                try:
                    self._k32.CloseHandle(self._event)
                except Exception:
                    pass
                self._event = None
            if self._mutex:
                try:
                    self._k32.CloseHandle(self._mutex)
                except Exception:
                    pass
                self._mutex = None
