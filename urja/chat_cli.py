"""Terminal chat for testing the hybrid brain without the UI.

    python -m urja.chat_cli                 # interactive
    python -m urja.chat_cli "your question" # one shot
Prefix with /local or /cloud to force a route.
"""
from __future__ import annotations

import sys
import time

from .actions import ActionRunner
from .brain import Brain
from .config import load_settings


def run_once(brain: Brain, text: str, actions: ActionRunner | None = None):
    if actions:
        act = actions.try_handle(text)
        if act.handled:
            tag = "ACTION" if act.ok else "DENIED"
            print(f"[{tag} - {act.kind}] {act.message}")
            return
    t0 = time.perf_counter()
    first = None
    for ev in brain.ask(text):
        if ev.kind == "route":
            print(f"[{ev.data['route'].upper()} - {ev.data['reason']}] ", end="", flush=True)
        elif ev.kind == "token":
            if first is None:
                first = time.perf_counter() - t0
            print(ev.data["text"], end="", flush=True)
        elif ev.kind == "fallback":
            print(f"\n[fallback -> LOCAL: {ev.data['reason']}] ", end="", flush=True)
        elif ev.kind in ("offline", "online"):
            print(f"[{ev.kind}] ", end="", flush=True)
        elif ev.kind == "error":
            print(f"\n[error: {ev.data['reason']}]", end="")
        elif ev.kind == "done":
            total = time.perf_counter() - t0
            ft = f"{first:.2f}s" if first is not None else "-"
            print(f"\n  (answered by {ev.data['route'].upper()}, first token {ft}, total {total:.2f}s)")


def main():
    s = load_settings()
    print(f"local={s.local_model}  cloud={'configured: ' + s.cloud_model if s.cloud_configured else 'not configured'}")
    brain = Brain(s)
    actions = ActionRunner()
    if len(sys.argv) > 1:
        run_once(brain, " ".join(sys.argv[1:]), actions)
        return
    print("Type a message (Ctrl+C to quit).")
    try:
        while True:
            text = input("> ").strip()
            if text:
                run_once(brain, text, actions)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
