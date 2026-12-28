"""Local brain: Ollama on 127.0.0.1, streamed, short replies."""
from __future__ import annotations

import json
import threading
import time
from typing import Iterator

import httpx

from ..config import Settings


class LocalError(Exception):
    pass


class LocalBrain:
    def __init__(self, s: Settings):
        self.s = s
        # trust_env=False: never route loopback traffic through a system proxy
        self._client = httpx.Client(
            base_url=s.ollama_url,
            timeout=httpx.Timeout(connect=3.0, read=90.0, write=10.0, pool=5.0),
            trust_env=False,
        )
        self._warm_in_flight = False
        self._cached_ps: tuple[int, int] = (-1, -1)
        self.last_stats: dict = {}

    def model_memory_mb(self) -> tuple[int, int]:
        """Return (size_mb, size_vram_mb) for local_model from Ollama /api/ps, or (-1, -1)."""
        try:
            r = self._client.get("/api/ps", timeout=0.3)
            if r.status_code != 200:
                return -1, -1
            models = r.json().get("models") or []
            target = self.s.local_model.lower()
            for m in models:
                name = str(m.get("name") or m.get("model") or "").lower()
                if name == target or name.split(":")[0] == target.split(":")[0]:
                    sz = int(m.get("size") or 0)
                    vram = int(m.get("size_vram") or 0)
                    return sz // 1048576, vram // 1048576
        except Exception:
            pass
        return -1, -1

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        opts: dict = {
            "num_predict": self.s.local_num_predict,
            "num_ctx": self.s.local_num_ctx,
            "temperature": 0.6,
        }
        if getattr(self.s, "local_num_thread", 0) > 0:
            opts["num_thread"] = int(self.s.local_num_thread)
        warm_overlap = bool(self._warm_in_flight)
        t_req0 = time.perf_counter()
        self.last_stats = {
            "qwen_cold": "no",
            "num_thread": opts.get("num_thread", "auto"),
            "warm_overlap": warm_overlap,
            "resp_headers_ms": 0.0,
            "req_first_tok_ms": 0.0,
            "load_ms": 0.0,
            "prompt_eval_ms": 0.0,
            "eval_ms": 0.0,
            "prompt_tokens": 0,
            "eval_tokens": 0,
            "ps_mb": -1,
            "ps_vram_mb": -1,
        }
        body = {
            "model": self.s.local_model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.s.local_keep_alive,
            "options": opts,
        }
        got_first_tok = False
        try:
            with self._client.stream("POST", "/api/chat", json=body) as r:
                self.last_stats["resp_headers_ms"] = (time.perf_counter() - t_req0) * 1000.0
                if r.status_code != 200:
                    raise LocalError(f"Ollama HTTP {r.status_code}")
                for line in r.iter_lines():
                    if cancel.is_set():
                        return
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise LocalError(f"Ollama: {obj['error']}")
                    tok = obj.get("message", {}).get("content", "")
                    if tok:
                        if not got_first_tok:
                            got_first_tok = True
                            self.last_stats["req_first_tok_ms"] = (time.perf_counter() - t_req0) * 1000.0
                        yield tok
                    if obj.get("done"):
                        load_ms = float(obj.get("load_duration") or 0) / 1e6
                        if load_ms > 500.0 or self._cached_ps[0] < 0:
                            ps_mb, ps_vram_mb = self.model_memory_mb()
                            if ps_mb >= 0:
                                self._cached_ps = (ps_mb, ps_vram_mb)
                        else:
                            ps_mb, ps_vram_mb = self._cached_ps
                        self.last_stats.update({
                            "qwen_cold": "yes" if load_ms > 1000.0 else "no",
                            "load_ms": load_ms,
                            "prompt_eval_ms": float(obj.get("prompt_eval_duration") or 0) / 1e6,
                            "eval_ms": float(obj.get("eval_duration") or 0) / 1e6,
                            "prompt_tokens": int(obj.get("prompt_eval_count") or 0),
                            "eval_tokens": int(obj.get("eval_count") or 0),
                            "ps_mb": ps_mb,
                            "ps_vram_mb": ps_vram_mb,
                        })
                        return
        except httpx.HTTPError as e:
            raise LocalError(f"Ollama unreachable ({type(e).__name__}). Is Ollama running?") from e

    def generate_round(
        self,
        messages: list[dict],
        cancel: threading.Event,
        *,
        num_ctx: int = 4096,
        num_predict: int = 1500,
        round_timeout_s: float = 120.0,
        temperature: float = 0.4,
        on_chunk=None,
    ) -> tuple[str, str]:
        """Stream one local Ollama generation round with per-request num_ctx and return (text, done_reason)."""
        opts: dict = {
            "num_predict": int(num_predict),
            "num_ctx": int(num_ctx),
            "temperature": float(temperature),
        }
        if getattr(self.s, "local_num_thread", 0) > 0:
            opts["num_thread"] = int(self.s.local_num_thread)
        body = {
            "model": self.s.local_model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.s.local_keep_alive,
            "options": opts,
        }
        timeout = httpx.Timeout(
            connect=3.0,
            read=max(30.0, float(round_timeout_s)),
            write=10.0,
            pool=5.0,
        )
        deadline = time.monotonic() + float(round_timeout_s)
        parts: list[str] = []
        done_reason = "stop"
        try:
            with self._client.stream("POST", "/api/chat", json=body, timeout=timeout) as r:
                if r.status_code != 200:
                    raise LocalError(f"Ollama HTTP {r.status_code}")
                for line in r.iter_lines():
                    if cancel.is_set():
                        return "".join(parts), "canceled"
                    if time.monotonic() > deadline:
                        raise LocalError("local round timeout")
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise LocalError(f"Ollama: {obj['error']}")
                    tok = obj.get("message", {}).get("content", "")
                    if tok:
                        parts.append(tok)
                        if on_chunk is not None:
                            on_chunk(tok)
                    if obj.get("done"):
                        dr = obj.get("done_reason")
                        if dr:
                            done_reason = str(dr)
                        break
        except httpx.HTTPError as e:
            raise LocalError(f"Ollama unreachable ({type(e).__name__}). Is Ollama running?") from e
        return "".join(parts), done_reason

    def is_loaded(self) -> bool | None:
        """Return True if local_model is currently loaded in Ollama RAM, False if cold, None if unknown."""
        ps_mb, _ = self.model_memory_mb()
        if ps_mb >= 0:
            return True
        try:
            r = self._client.get("/api/ps", timeout=0.3)
            return False if r.status_code == 200 else None
        except Exception:
            return None

    def warmup(self) -> None:
        """No-op placeholder (qwen loads lazily on first LOCAL /api/chat without queuing warmup)."""
        return
