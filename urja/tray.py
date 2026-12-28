"""Windows system tray integration via pystray + Pillow.

Shows a dynamic futuristic icon reflecting live mic state:
  - 'live'   : glowing neon cyan + emerald ring with bright green live dot (mic listening for wake)
  - 'active' : bright electric cyan orb with white-cyan active dot (recording/confirming/replying)
  - 'muted'  : dimmed grey/red circle with bold red slash + red dot (hard mic mute)
  - 'off'    : dim cyan-blue ring, no live dot (wake off, PTT ready)

Menu: Show / Hide, Mute mic (hard stop), Start with Windows (explicit user toggle), Quit.
"""
from __future__ import annotations

import threading
import traceback
from typing import Callable

from PIL import Image, ImageDraw

from .autostart import disable_autostart, enable_autostart, is_autostart_enabled

_TOOLTIPS = {
    "live": "URJA — Mic Live (Listening for 'Hey Urja')",
    "active": "URJA — Listening / Active",
    "muted": "URJA — Mic Muted",
    "off": "URJA — Wake Off (Ctrl+Alt+U / Tray)",
}


def render_tray_icon(state: str = "off", size: int = 64) -> Image.Image:
    """Draw a crisp RGBA icon clearly distinguishing mic-live vs muted (scales to any size)."""
    st = state if state in _TOOLTIPS else "off"
    # Render at 2x and downsample with LANCZOS for crisp anti-aliased rings
    s2 = size * 2
    k = s2 / 128.0
    px = lambda v: max(1, int(round(v * k)))
    img = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Dark obsidian circular backing
    pad = px(8)
    d.ellipse([pad, pad, s2 - pad, s2 - pad], fill=(4, 14, 24, 245))

    if st == "live":
        # Glowing neon cyan + aurora emerald rings + bright green live indicator dot
        p10, p22, p44 = px(10), px(22), px(44)
        p38, p4 = px(38), px(4)
        d.ellipse([p10, p10, s2 - p10, s2 - p10], outline=(0, 229, 255, 255), width=px(8))
        d.ellipse([p22, p22, s2 - p22, s2 - p22], outline=(0, 255, 157, 235), width=px(5))
        d.ellipse([p44, p44, s2 - p44, s2 - p44], fill=(0, 255, 180, 110))
        # Live green badge bottom-right with dark halo
        d.ellipse([s2 - p44, s2 - p44, s2 - p4, s2 - p4], fill=(3, 10, 18, 255))
        d.ellipse([s2 - p38, s2 - p38, s2 - p10, s2 - p10], fill=(0, 255, 130, 255))
    elif st == "active":
        # Bright electric cyan active orb
        p8, p24, p42, p44, p38, p10, p4 = px(8), px(24), px(42), px(44), px(38), px(10), px(4)
        d.ellipse([p8, p8, s2 - p8, s2 - p8], outline=(80, 245, 255, 255), width=px(10))
        d.ellipse([p24, p24, s2 - p24, s2 - p24], fill=(0, 210, 255, 175))
        d.ellipse([p42, p42, s2 - p42, s2 - p42], fill=(220, 255, 255, 240))
        d.ellipse([s2 - p44, s2 - p44, s2 - p4, s2 - p4], fill=(3, 10, 18, 255))
        d.ellipse([s2 - p38, s2 - p38, s2 - p10, s2 - p10], fill=(0, 240, 255, 255))
    elif st == "muted":
        # Dimmed ring + bold crimson mute slash + red dot
        p12, p24, p44, p38, p10, p4 = px(12), px(24), px(44), px(38), px(10), px(4)
        d.ellipse([p12, p12, s2 - p12, s2 - p12], outline=(110, 125, 140, 210), width=px(7))
        d.line([(p24, p24), (s2 - p24, s2 - p24)], fill=(255, 72, 72, 255), width=px(11))
        d.ellipse([s2 - p44, s2 - p44, s2 - p4, s2 - p4], fill=(20, 6, 8, 255))
        d.ellipse([s2 - p38, s2 - p38, s2 - p10, s2 - p10], fill=(255, 64, 64, 255))
    else:
        # 'off': subtle dim cyan ring, no live dot
        p12, p36 = px(12), px(36)
        d.ellipse([p12, p12, s2 - p12, s2 - p12], outline=(45, 140, 185, 210), width=px(7))
        d.ellipse([p36, p36, s2 - p36, s2 - p36], outline=(0, 200, 230, 140), width=px(4))

    return img.resize((size, size), Image.Resampling.LANCZOS)


def save_app_icon(path: str | "os.PathLike[str]", state: str = "live") -> str:
    """Save a multi-resolution Windows .ico generated from URJA's tray icon."""
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    base = render_tray_icon(state, size=256)
    base.save(str(out), format="ICO", sizes=[(s, s) for s in sizes])
    return str(out)


class TrayService:
    """Manages the pystray icon in a dedicated background thread."""

    def __init__(
        self,
        *,
        on_show: Callable[[], None],
        on_hide: Callable[[], None],
        on_toggle_mute: Callable[[], bool],
        is_muted: Callable[[], bool],
        is_visible: Callable[[], bool],
        on_quit: Callable[[], None],
        on_open_logs: Callable[[], None] | None = None,
        on_cancel_writing: Callable[[], None] | None = None,
        is_writing: Callable[[], bool] | None = None,
        on_cancel_shutdown: Callable[[], None] | None = None,
        is_shutdown_pending: Callable[[], bool] | None = None,
        on_notice: Callable[[str], None] | None = None,
        is_autostart: Callable[[], bool] = is_autostart_enabled,
        enable_autostart_fn: Callable[[], str] = enable_autostart,
        disable_autostart_fn: Callable[[], bool] = disable_autostart,
    ):
        self._on_show = on_show
        self._on_hide = on_hide
        self._on_toggle_mute = on_toggle_mute
        self._is_muted = is_muted
        self._is_visible = is_visible
        self._on_quit = on_quit
        self._on_open_logs = on_open_logs
        self._on_cancel_writing = on_cancel_writing
        self._is_writing = is_writing or (lambda: False)
        self._on_cancel_shutdown = on_cancel_shutdown
        self._is_shutdown_pending = is_shutdown_pending or (lambda: False)
        self._on_notice = on_notice or (lambda _m: None)
        self._is_autostart = is_autostart
        self._enable_autostart = enable_autostart_fn
        self._disable_autostart = disable_autostart_fn

        self._icons = {st: render_tray_icon(st) for st in _TOOLTIPS}
        self._state = "off"
        self._icon = None
        self._ready = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stopped = False

    def _handle_show_toggle(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            if self._is_visible():
                self._on_hide()
            else:
                self._on_show()
        except Exception:
            traceback.print_exc()

    def _handle_show(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            self._on_show()
        except Exception:
            traceback.print_exc()

    def _handle_mute(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            self._on_toggle_mute()
            self._refresh_menu()
        except Exception:
            traceback.print_exc()

    def _handle_autostart(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            if self._is_autostart():
                self._disable_autostart()
                print("[urja-tray] Windows autostart disabled", flush=True)
                self._on_notice("Start with Windows: OFF")
            else:
                cmd = self._enable_autostart()
                print(f"[urja-tray] Windows autostart enabled: {cmd}", flush=True)
                self._on_notice("Start with Windows: ON")
            self._refresh_menu()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Autostart error: {exc}")

    def _handle_open_logs(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            if self._on_open_logs is not None:
                self._on_open_logs()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Log folder error: {exc}")

    def _handle_cancel_writing(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            if self._on_cancel_writing is not None:
                self._on_cancel_writing()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Cancel writing error: {exc}")

    def _handle_cancel_shutdown(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            if self._on_cancel_shutdown is not None:
                self._on_cancel_shutdown()
        except Exception as exc:
            traceback.print_exc()
            self._on_notice(f"Cancel shutdown error: {exc}")

    def _handle_quit(self, icon=None, item=None) -> None:  # noqa: ARG002
        try:
            self._on_quit()
        except Exception:
            traceback.print_exc()

    def _refresh_menu(self) -> None:
        with self._lock:
            ic = self._icon if self._ready else None
        if ic is not None and not self._stopped:
            try:
                ic.update_menu()
            except Exception:
                pass

    def set_state(self, state: str) -> None:
        """Update tray icon graphic and tooltip to reflect live mic/muted/active state."""
        st = state if state in self._icons else "off"
        with self._lock:
            self._state = st
            ic = self._icon if self._ready else None
        if ic is not None and not self._stopped:
            try:
                ic.icon = self._icons[st]
                ic.title = _TOOLTIPS[st]
                ic.update_menu()
            except Exception:
                pass

    def start(self, initial_state: str = "off") -> bool:
        """Start the pystray icon in a background daemon thread and wait until ready."""
        try:
            import pystray
        except ImportError as exc:
            print(f"[urja-tray] pystray unavailable: {exc}", flush=True)
            return False

        st = initial_state if initial_state in self._icons else "off"
        self._state = st
        self._stopped = False
        self._ready = False
        ready_ev = threading.Event()

        menu = pystray.Menu(
            pystray.MenuItem(
                lambda _item: "Hide to tray" if self._is_visible() else "Show URJA",
                self._handle_show_toggle,
                default=True,
            ),
            pystray.MenuItem(
                "Mute mic",
                self._handle_mute,
                checked=lambda _item: bool(self._is_muted()),
            ),
            pystray.MenuItem(
                "Cancel writing",
                self._handle_cancel_writing,
                enabled=lambda _item: bool(self._is_writing()),
            ),
            pystray.MenuItem(
                "Cancel shutdown",
                self._handle_cancel_shutdown,
                enabled=lambda _item: bool(self._is_shutdown_pending()),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Open log folder",
                self._handle_open_logs,
            ),
            pystray.MenuItem(
                "Start with Windows",
                self._handle_autostart,
                checked=lambda _item: bool(self._is_autostart()),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._handle_quit),
        )
        icon = pystray.Icon("URJA", self._icons[st], _TOOLTIPS[st], menu)

        def _setup(ic) -> None:
            try:
                with self._lock:
                    cur = self._state
                ic.icon = self._icons[cur]
                ic.title = _TOOLTIPS[cur]
                ic.visible = True
                with self._lock:
                    self._icon = ic
                    self._ready = True
            except Exception:
                traceback.print_exc()
            finally:
                ready_ev.set()

        def _run_icon() -> None:
            try:
                icon.run(setup=_setup)
            except Exception:
                traceback.print_exc()
                ready_ev.set()

        self._thread = threading.Thread(target=_run_icon, daemon=True, name="urja-tray")
        self._thread.start()
        ready_ev.wait(timeout=2.0)
        return self._ready and not self._stopped

    def stop(self) -> None:
        """Remove the tray icon cleanly on shutdown."""
        self._stopped = True
        with self._lock:
            self._ready = False
            ic = self._icon
            self._icon = None
        if ic is not None:
            try:
                ic.stop()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        self._thread = None
