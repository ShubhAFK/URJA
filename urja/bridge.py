"""Python -> UI bridge. Later stages (brain, speech, wake word) drive the
visuals only through this class, so the UI stays decoupled from the logic."""
from __future__ import annotations

from collections import deque
import json
import threading

STATES = ("idle", "listening", "thinking", "speaking", "action", "writing", "shutdown")
BRAINS = ("LOCAL", "CLOUD")
WAKE_STATUSES = ("listening", "confirming", "paused", "off")


class UIBridge:
    def __init__(self, window, async_dispatch: bool = True):
        self._w = window
        self._ready = threading.Event()
        self._disposed = threading.Event()
        self._async = bool(async_dispatch)
        self._q: deque[tuple[str, tuple]] = deque()
        self._q_lock = threading.Lock()
        self._q_cv = threading.Condition(self._q_lock)
        self._in_flight = False
        self._worker: threading.Thread | None = None
        if self._async:
            self._worker = threading.Thread(target=self._dispatch_loop, daemon=True, name="urja-ui-dispatch")
            self._worker.start()

    # called from JS once the scene has booted
    def mark_ready(self):
        self._ready.set()

    def mark_disposed(self):
        """Suppress subsequent WebView2 calls once the window is closing/destroyed."""
        self._disposed.set()
        with self._q_cv:
            self._q.clear()
            self._q_cv.notify_all()

    def close(self, timeout: float = 1.0):
        """Mark disposed and join the async dispatch worker cleanly."""
        self.mark_disposed()
        w = self._worker
        if w is not None and w.is_alive() and threading.current_thread() is not w:
            w.join(timeout=timeout)

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def flush(self, timeout: float = 1.0) -> bool:
        """Wait until queued async UI calls have been dispatched (useful in tests/shutdown)."""
        if not self._async:
            return True
        import time
        end = time.monotonic() + max(0.0, float(timeout))
        with self._q_cv:
            while (self._q or self._in_flight) and not self._disposed.is_set():
                rem = end - time.monotonic()
                if rem <= 0:
                    return False
                self._q_cv.wait(timeout=rem)
            return True

    def _eval(self, script: str):
        if self._disposed.is_set() or self._w is None:
            return None
        try:
            return self._w.evaluate_js(script)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if "ObjectDisposed" in msg or "disposed" in msg.lower() or "closed" in msg.lower():
                self.mark_disposed()
            return None

    def _dispatch_loop(self) -> None:
        while not self._disposed.is_set():
            with self._q_cv:
                while not self._q and not self._disposed.is_set():
                    self._q_cv.wait(timeout=0.5)
                if self._disposed.is_set():
                    self._q.clear()
                    self._q_cv.notify_all()
                    return
                fn, args = self._q.popleft()
                self._in_flight = True
            try:
                js_args = ",".join(json.dumps(a) for a in args)
                self._eval(f"window.urja && window.urja.{fn}({js_args})")
            finally:
                with self._q_cv:
                    self._in_flight = False
                    if not self._q:
                        self._q_cv.notify_all()

    def _call(self, fn: str, *args):
        if self._disposed.is_set() or self._w is None:
            return
        if not self._async:
            js_args = ",".join(json.dumps(a) for a in args)
            self._eval(f"window.urja && window.urja.{fn}({js_args})")
            return
        with self._q_cv:
            if self._disposed.is_set():
                return
            if self._q:
                last_fn, last_args = self._q[-1]
                if fn == "setLevel" and last_fn == "setLevel":
                    self._q[-1] = (fn, args)
                    return
                if fn == "setWritingProgress" and last_fn == "setWritingProgress":
                    self._q[-1] = (fn, args)
                    return
                if fn == "setResearchProgress" and last_fn == "setResearchProgress":
                    self._q[-1] = (fn, args)
                    return
                if fn == "setShutdownCountdown" and last_fn == "setShutdownCountdown":
                    self._q[-1] = (fn, args)
                    return
                if fn == "replyAppend" and last_fn == "replyAppend":
                    self._q[-1] = (fn, (str(last_args[0]) + str(args[0]),))
                    return
            # Cap queue length defensively if WebView2 stalls; drop stale setLevel first
            if len(self._q) >= 128 and fn == "setLevel":
                return
            self._q.append((fn, args))
            self._q_cv.notify()

    def get_perf(self) -> dict | None:
        """Read lightweight render FPS / frame-time telemetry from the WebGL loop."""
        res = self._eval("window.urja && window.urja.getPerf && window.urja.getPerf()")
        return res if isinstance(res, dict) else None

    def set_state(self, state: str):
        if state not in STATES:
            raise ValueError(state)
        self._call("setState", state)

    def set_offline(self, offline: bool):
        self._call("setOffline", bool(offline))

    def set_brain(self, brain: str):
        if brain not in BRAINS:
            raise ValueError(brain)
        self._call("setBrain", brain)

    def set_level(self, level: float):
        """Mic / voice amplitude 0..1 (drives listening & speaking visuals)."""
        self._call("setLevel", max(0.0, min(1.0, float(level))))

    def set_transcript(self, who: str, text: str):
        self._call("setTranscript", who, text)

    def set_visible(self, visible: bool):
        self._call("setVisible", bool(visible))

    # streamed reply line
    def reply_begin(self):
        self._call("replyBegin")

    def reply_append(self, text: str):
        self._call("replyAppend", text)

    def reply_end(self):
        self._call("replyEnd")

    def reply_discard(self):
        self._call("replyDiscard")

    def set_notice(self, text: str):
        self._call("setNotice", text)

    def set_speech_ready(self, ready: bool):
        self._call("setSpeechReady", bool(ready))

    def set_wake_status(self, status: str):
        if status not in WAKE_STATUSES:
            raise ValueError(status)
        self._call("setWakeStatus", status)

    def set_writing_progress(self, elapsed_s: float, chars: int):
        self._call("setWritingProgress", round(max(0.0, float(elapsed_s)), 1), max(0, int(chars)))

    def set_research_progress(self, stage: str, detail: str = ""):
        self._call("setResearchProgress", str(stage or ""), str(detail or ""))

    def set_shutdown_countdown(self, seconds: int):
        self._call("setShutdownCountdown", max(0, int(seconds)))
