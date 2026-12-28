"""Tiny static file server for the UI.

SECURITY:
  * Binds to 127.0.0.1 ONLY (never 0.0.0.0) on an OS-assigned free port.
  * Serves files from the bundled ``ui/`` folder only; directory listing disabled.
  * Rejects requests whose Host header is not our exact loopback origin
    (cheap defence against DNS-rebinding from a browser tab).
"""
from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

from .config import bundle_dir

BIND_HOST = "127.0.0.1"


def ui_dir() -> Path:
    """Locate bundled UI assets both in dev (.venv) and frozen PyInstaller (_MEIPASS)."""
    cand = bundle_dir() / "urja" / "ui"
    if cand.is_dir():
        return cand
    return Path(__file__).resolve().parent / "ui"


UI_DIR = ui_dir()


class _UIHandler(http.server.SimpleHTTPRequestHandler):
    # Windows' registry sometimes maps .js to text/plain, which breaks ES modules.
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".css": "text/css",
        ".html": "text/html",
        ".json": "application/json",
        ".svg": "image/svg+xml",
    }

    allowed_host: str = ""  # set per-server

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") == self.allowed_host

    def do_GET(self):  # noqa: N802
        if not self._host_ok():
            self.send_error(403)
            return
        super().do_GET()

    def do_HEAD(self):  # noqa: N802
        if not self._host_ok():
            self.send_error(403)
            return
        super().do_HEAD()

    def list_directory(self, path):  # no directory listings
        self.send_error(404)
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, *args):  # keep console quiet
        pass


def start_ui_server() -> tuple[str, http.server.ThreadingHTTPServer]:
    """Start the server in a daemon thread. Returns (base_url, server)."""
    handler = functools.partial(_UIHandler, directory=str(ui_dir()))
    httpd = http.server.ThreadingHTTPServer((BIND_HOST, 0), handler)
    port = httpd.server_address[1]
    _UIHandler.allowed_host = f"{BIND_HOST}:{port}"
    threading.Thread(target=httpd.serve_forever, name="urja-ui-http", daemon=True).start()
    return f"http://{BIND_HOST}:{port}/", httpd
