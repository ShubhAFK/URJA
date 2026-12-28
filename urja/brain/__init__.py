"""Hybrid brain: route -> stream -> fall back to local on any cloud failure.

Conversation history is kept in memory only (never written to disk).
"""
from __future__ import annotations

import hashlib
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

from ..config import Settings
from ..memory import UserMemory, load_memory
from .cloud import CloudBrain, CloudError, CloudUnreachable
from .local import LocalBrain, LocalError
from .router import choose_route

SYSTEM_LOCAL = (
    "You are URJA, a calm Windows voice assistant. "
    "Keep normal replies concise: 2 to 3 clear spoken sentences. "
    "Use one short sentence for simple greetings, thanks, or yes/no. "
    "Only give a longer answer (4 to 6 sentences) when the question truly needs detail or the user asks for more. "
    "Plain text only: no markdown, lists, code, or emojis."
)
SYSTEM_CLOUD = (
    "You are URJA, a calm Windows voice assistant whose replies are spoken aloud. "
    "Default to 2 to 3 short, direct spoken sentences (under 50 words). "
    "Use 1 short sentence for simple greetings or quick facts. "
    "Only give a longer reply (4 to 7 sentences, up to ~120 words) when the user explicitly asks for detail, step-by-step help, or a deep explanation. "
    "Plain spoken text only: no markdown, bullet lists, symbols, subscripts, code blocks, or emojis."
)


@dataclass
class Event:
    kind: str            # route | token | fallback | online | offline | error | done
    data: dict = field(default_factory=dict)


class Brain:
    def __init__(
        self,
        s: Settings,
        local: LocalBrain | None = None,
        cloud: CloudBrain | None = None,
        memory: UserMemory | None = None,
    ):
        self.s = s
        self.local = local or LocalBrain(s)
        self.cloud = cloud or CloudBrain(s)
        self.memory = memory if memory is not None else load_memory()
        local_extra = self.memory.local_prompt_line()
        cloud_extra = self.memory.cloud_prompt_line()
        self._system_local = f"{SYSTEM_LOCAL} {local_extra}".strip() if local_extra else SYSTEM_LOCAL
        self._system_cloud = f"{SYSTEM_CLOUD} {cloud_extra}".strip() if cloud_extra else SYSTEM_CLOUD
        self.history: deque[dict] = deque(maxlen=8)   # capped to last 4 exchanges
        self._last_local_sys_hash: str | None = None
        self._last_cloud_sys_hash: str | None = None

    def reset(self):
        self.history.clear()

    def ask(self, text: str, cancel: threading.Event | None = None) -> Iterator[Event]:
        cancel = cancel or threading.Event()
        route, reason, text = choose_route(text, self.cloud.available, self.s.route_min_words)
        if not text:
            yield Event("done", {"route": route, "text": ""})
            return
        user = {"role": "user", "content": text}
        yield Event("route", {"route": route, "reason": reason})

        reply: list[str] = []
        sys_hash = ""
        sys_identical = False
        history_len = len(self.history)
        if route == "cloud":
            sys_hash = hashlib.sha256(self._system_cloud.encode("utf-8")).hexdigest()[:12]
            sys_identical = self._last_cloud_sys_hash == sys_hash
            self._last_cloud_sys_hash = sys_hash
            msgs = [{"role": "system", "content": self._system_cloud}, *self.history, user]
            try:
                for tok in self.cloud.stream(msgs, cancel):
                    reply.append(tok)
                    yield Event("token", {"text": tok})
                yield Event("online")
            except CloudError as e:
                if isinstance(e, CloudUnreachable):
                    yield Event("offline")
                yield Event("fallback", {"reason": str(e), "partial": bool(reply)})
                reply = []
                route = "local"

        if route == "local":
            sys_hash = hashlib.sha256(self._system_local.encode("utf-8")).hexdigest()[:12]
            sys_identical = self._last_local_sys_hash == sys_hash
            self._last_local_sys_hash = sys_hash
            msgs = [{"role": "system", "content": self._system_local}, *self.history, user]
            try:
                for tok in self.local.stream(msgs, cancel):
                    reply.append(tok)
                    yield Event("token", {"text": tok})
            except LocalError as e:
                yield Event("error", {"reason": str(e)})
                yield Event("done", {"route": route, "text": ""})
                return

        answer = "".join(reply).strip()
        if answer and not cancel.is_set():
            self.history.extend([user, {"role": "assistant", "content": answer}])
        ollama_stats = dict(getattr(self.local, "last_stats", {}) or {}) if route == "local" else {}
        yield Event(
            "done",
            {
                "route": route,
                "text": answer,
                "history_len": history_len,
                "sys_hash": sys_hash,
                "sys_identical": sys_identical,
                "ollama": ollama_stats,
            },
        )
