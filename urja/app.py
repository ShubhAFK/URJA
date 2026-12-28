"""URJA entry point.

Run:
  python -m urja                  # open window + system tray
  pythonw -m urja --tray          # resident in system tray, no window, no console
  python -m urja --autostart-status | --enable-autostart | --disable-autostart
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
from typing import Callable

import webview

from .autostart import (
    build_autostart_command,
    disable_autostart,
    enable_autostart,
    get_autostart_command,
)
from .brain import Brain
from .bridge import UIBridge
from .config import load_settings
from .controller import Controller
from .instance import SingleInstanceLock
from .logging_utils import close_file_logger, configure_file_logger, log_line, open_log_folder
from .server import start_ui_server
from .tray import TrayService


def _ensure_stdio(attach_parent_console: bool = False) -> None:
    """Under pythonw.exe / PyInstaller console=False, stdout/stderr can be None.

    For CLI-only status flags, attach to the parent console (if any) so output appears in
    PowerShell/cmd; otherwise redirect to devnull so background mode never spawns a console.
    """
    if attach_parent_console and sys.platform == "win32" and (sys.stdout is None or sys.stderr is None):
        try:
            import ctypes
            if ctypes.windll.kernel32.AttachConsole(-1):
                if sys.stdout is None:
                    sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
                if sys.stderr is None:
                    sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


class JsApi:
    """Methods exposed to the page as window.pywebview.api.*

    Keep this surface SMALL: anything here is callable from page JS.
    """

    def __init__(self):
        self._window = None
        self.bridge: UIBridge | None = None
        self.controller: Controller | None = None
        self._on_close_btn: Callable[[], None] | None = None
        self._on_quit_btn: Callable[[], None] | None = None
        self._on_ready_cb: Callable[[], None] | None = None
        self.exit_reason: str | None = None

    def attach(
        self,
        window,
        bridge: UIBridge,
        controller: Controller,
        *,
        on_close_btn: Callable[[], None] | None = None,
        on_quit_btn: Callable[[], None] | None = None,
        on_ready: Callable[[], None] | None = None,
    ):
        self._window = window
        self.bridge = bridge
        self.controller = controller
        self._on_close_btn = on_close_btn
        self._on_quit_btn = on_quit_btn
        self._on_ready_cb = on_ready

    def ask(self, text: str):
        if self.controller and isinstance(text, str):
            self.controller.ask(text)

    def warm(self):
        if self.controller:
            self.controller.warm()

    def toggle_listen(self):
        if self.controller:
            self.controller.toggle_listen()

    def cancel_writing(self):
        if self.controller:
            self.controller.cancel_writing()

    def cancel_shutdown(self):
        if self.controller:
            self.controller.cancel_pc_shutdown()

    def ready(self, info: str = ""):
        print(f"[urja] UI ready {info}", flush=True)
        if self.bridge:
            self.bridge.mark_ready()
        if self._on_ready_cb:
            self._on_ready_cb()
        return True

    def log(self, msg: str):
        # UI diagnostics only; message is truncated and printed, never executed.
        print(f"[urja-ui] {str(msg)[:500]}", file=sys.stderr, flush=True)

    def minimize(self):
        if self._window:
            self._window.minimize()

    def close(self):
        if self._on_close_btn is not None:
            self._on_close_btn()
            return
        self.quit()

    def quit(self):
        if self._on_quit_btn is not None:
            self._on_quit_btn()
            return
        self.exit_reason = "Quit"
        if self.bridge:
            self.bridge.mark_disposed()
        if self._window:
            self._window.destroy()


def _handle_autostart_cli(args: argparse.Namespace) -> int | None:
    if args.autostart_status:
        cmd = get_autostart_command()
        if cmd:
            print(f"[urja] Windows autostart: ENABLED ({cmd})")
        else:
            print(f"[urja] Windows autostart: DISABLED (would register: {build_autostart_command()})")
        return 0
    if args.enable_autostart:
        cmd = enable_autostart()
        print(f"[urja] Windows autostart ENABLED: {cmd}")
        return 0
    if args.disable_autostart:
        removed = disable_autostart()
        print("[urja] Windows autostart DISABLED" if removed else "[urja] Windows autostart was already disabled")
        return 0
    return None


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    wants_cli = any(
        f in raw_argv
        for f in ("--autostart-status", "--enable-autostart", "--disable-autostart", "-h", "--help")
    )
    _ensure_stdio(attach_parent_console=wants_cli)
    ap = argparse.ArgumentParser(prog="urja")
    ap.add_argument("--debug", action="store_true", help="open WebView devtools")
    ap.add_argument("--tray", action="store_true", help="start hidden in the system tray (no window at start)")
    ap.add_argument("--no-tray", action="store_true", help="disable system tray (closing window quits)")
    ap.add_argument("--enable-autostart", action="store_true", help="register URJA in HKCU Windows startup and exit")
    ap.add_argument("--disable-autostart", action="store_true", help="remove URJA from HKCU Windows startup and exit")
    ap.add_argument("--autostart-status", action="store_true", help="print Windows autostart status and exit")
    args = ap.parse_args(raw_argv)

    cli_rc = _handle_autostart_cli(args)
    if cli_rc is not None:
        return cli_rc

    instance_lock = SingleInstanceLock()
    if not instance_lock.acquire():
        print("[urja] already running in system tray (signaled existing window)", flush=True)
        return 0

    try:
        try:
            log_file = configure_file_logger()
            log_line(f"[urja] started (log={log_file})")
        except Exception:
            traceback.print_exc()
        settings = load_settings()
        url, httpd = start_ui_server()
        use_tray = not args.no_tray
        start_hidden = bool(args.tray and use_tray)
        window_visible = [not start_hidden]
        tray_active = [False]
        quitting = threading.Event()

        api = JsApi()
        window = webview.create_window(
            "URJA",
            url,
            js_api=api,
            width=960,
            height=640,
            min_size=(520, 360),
            frameless=True,
            easy_drag=False,          # we use an explicit drag region in the HUD
            background_color="#02060d",
            hidden=start_hidden,
        )
        bridge = UIBridge(window)
        tray_holder: list[TrayService | None] = [None]

        def _refresh_tray() -> None:
            tr = tray_holder[0]
            if tr is not None:
                tr._refresh_menu()

        def _show_window() -> None:
            if quitting.is_set():
                return
            window_visible[0] = True
            try:
                window.show()
                window.restore()
            except Exception:
                pass
            bridge.set_visible(True)
            _refresh_tray()

        def _hide_window() -> None:
            if quitting.is_set() or not tray_active[0]:
                return
            window_visible[0] = False
            bridge.set_visible(False)   # zero Canvas render CPU while hidden in tray
            try:
                window.hide()
            except Exception:
                pass
            _refresh_tray()

        def _quit_app(reason: str = "Quit") -> None:
            if quitting.is_set():
                return
            quitting.set()
            api.exit_reason = reason
            bridge.mark_disposed()
            try:
                window.destroy()
            except Exception:
                pass

        def _on_close_btn() -> None:
            if tray_active[0] and not quitting.is_set():
                _hide_window()
            else:
                _quit_app("window closed")

        def _on_window_closing(*_a):
            if tray_active[0] and not quitting.is_set():
                # Defer hide off the synchronous WinForms FormClosing handler so args.Cancel=True completes first.
                threading.Thread(target=_hide_window, daemon=True, name="urja-hide").start()
                return False            # cancel destroy -> keep resident in tray
            bridge.mark_disposed()
            return True

        def _on_ui_ready() -> None:
            if not window_visible[0]:
                bridge.set_visible(False)
            elif start_hidden:
                _show_window()

        controller = Controller(
            Brain(settings),
            bridge,
            settings=settings,
            on_show_window=_show_window,
            on_idle_timeout=_hide_window,
            on_quit=_quit_app,
        )
        api.attach(
            window,
            bridge,
            controller,
            on_close_btn=_on_close_btn,
            on_quit_btn=lambda: _quit_app("Quit (UI)"),
            on_ready=_on_ui_ready,
        )
        instance_lock.set_on_show(_show_window)

        if use_tray:
            tray = TrayService(
                on_show=_show_window,
                on_hide=_hide_window,
                on_toggle_mute=controller.toggle_mic_mute,
                is_muted=lambda: controller.mic_muted,
                is_visible=lambda: window_visible[0],
                on_quit=lambda: _quit_app("Quit (tray)"),
                on_open_logs=open_log_folder,
                on_cancel_writing=controller.cancel_writing,
                is_writing=lambda: controller.is_writing,
                on_cancel_shutdown=controller.cancel_pc_shutdown,
                is_shutdown_pending=lambda: controller.is_shutdown_pending,
                on_notice=bridge.set_notice,
            )
            if tray.start(initial_state=controller.mic_state()):
                tray_holder[0] = tray
                tray_active[0] = True
                controller.set_on_mic_state(tray.set_state)
                controller.set_on_writing_state(lambda _w: _refresh_tray())
                controller.set_on_shutdown_state(lambda _s: _refresh_tray())
                if start_hidden:
                    print(
                        "[urja] running in system tray (say 'Hey Urja', press Ctrl+Alt+U, or click the tray icon)",
                        flush=True,
                    )
            else:
                # Fallback if tray cannot start: make sure user isn't stranded with a hidden window
                if start_hidden:
                    _show_window()

        controller.start_speech()

        # Near-zero rendering when minimized/hidden, and hide-to-tray on close when tray is active.
        window.events.minimized += lambda *a: bridge.set_visible(False)
        window.events.restored += lambda *a: bridge.set_visible(True)
        window.events.maximized += lambda *a: bridge.set_visible(True)
        window.events.closing += _on_window_closing
        window.events.closed += lambda *a: bridge.mark_disposed()

        try:
            webview.start(gui="edgechromium", debug=args.debug, private_mode=True)
        except Exception as exc:
            traceback.print_exc()
            api.exit_reason = f"exception: {exc}"
            raise
        finally:
            quitting.set()
            bridge.mark_disposed()
            reason = api.exit_reason or "window closed"
            log_line(f"[urja] exiting (reason: {reason})")
            tr = tray_holder[0]
            if tr is not None:
                tr.stop()
            controller.shutdown()
            httpd.shutdown()
            close_file_logger()
    finally:
        instance_lock.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
