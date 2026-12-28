"""Cloud brain: any OpenAI-compatible /chat/completions endpoint, streamed (SSE).

SECRET:      the API key is only placed in the Authorization header; it is never
             logged, never included in error messages, never sent to the UI.
RATE LIMIT:  on HTTP 429 we honour Retry-After (default 60 s, max 10 min) and skip
             the cloud entirely until it expires - no retry loops.
PRIVACY:     only the text conversation is sent; never audio.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Iterator

import httpx

from ..config import Settings


class CloudError(Exception):
    """Any cloud failure -> caller falls back to local."""


class CloudUnreachable(CloudError):
    """Network-level failure (DNS/connect/timeout) -> treat as offline."""


class CloudRateLimited(CloudError):
    def __init__(self, message: str, retry_after_s: float = 60.0):
        super().__init__(message)
        self.retry_after_s = float(retry_after_s)


class CloudBrain:
    def __init__(self, s: Settings):
        self.s = s
        self._cooldown_until = 0.0
        self._client = httpx.Client(follow_redirects=False)

    @property
    def available(self) -> bool:
        return self.s.cloud_configured and time.monotonic() >= self._cooldown_until

    def cooldown_left(self) -> float:
        return max(0.0, self._cooldown_until - time.monotonic())

    def _set_cooldown(self, retry_after: str | None) -> float:
        try:
            secs = float(retry_after) if retry_after else 60.0
        except ValueError:
            secs = 60.0
        clamped = min(max(secs, 5.0), 600.0)
        self._cooldown_until = time.monotonic() + clamped
        return clamped

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        if not self.s.cloud_configured:
            raise CloudError("cloud not configured")
        if not self.available:
            left = self.cooldown_left()
            raise CloudRateLimited(f"rate-limit cooldown {left:.0f}s", retry_after_s=left)

        url = self.s.cloud_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.s.cloud_api_key}"}
        body = {
            "model": self.s.cloud_model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.s.cloud_max_tokens,
            "temperature": 0.6,
        }
        timeout = httpx.Timeout(
            connect=self.s.cloud_connect_timeout,
            read=self.s.cloud_first_token_timeout,
            write=10.0,
            pool=5.0,
        )
        deadline = time.monotonic() + self.s.cloud_total_timeout
        try:
            with self._client.stream("POST", url, headers=headers, json=body, timeout=timeout) as r:
                if r.status_code == 429:
                    wait_s = self._set_cooldown(r.headers.get("Retry-After"))
                    raise CloudRateLimited("HTTP 429 rate limited", retry_after_s=wait_s)
                if r.status_code in (401, 403):
                    raise CloudError(f"HTTP {r.status_code} (check OMNIROUTE_API_KEY)")
                if r.status_code != 200:
                    raise CloudError(f"HTTP {r.status_code}")
                for line in r.iter_lines():
                    if cancel.is_set():
                        return
                    if time.monotonic() > deadline:
                        raise CloudUnreachable("total timeout")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        obj = json.loads(data)
                        choice = (obj.get("choices") or [{}])[0]
                        tok = (choice.get("delta") or {}).get("content") or ""
                    except (ValueError, AttributeError, IndexError):
                        continue
                    if tok:
                        yield tok
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise CloudUnreachable(type(e).__name__) from None
        except httpx.HTTPError as e:
            raise CloudError(type(e).__name__) from None

    def generate_round(
        self,
        messages: list[dict],
        cancel: threading.Event,
        *,
        max_tokens: int = 1500,
        round_timeout_s: float = 45.0,
        temperature: float = 0.4,
        on_chunk=None,
    ) -> tuple[str, str]:
        """Stream one completion round and return (text, finish_reason).

        Honors 429 cooldown without retries; never logs API keys.
        """
        if not self.s.cloud_configured:
            raise CloudError("cloud not configured")
        if not self.available:
            left = self.cooldown_left()
            raise CloudRateLimited(f"rate-limit cooldown {left:.0f}s", retry_after_s=left)

        url = self.s.cloud_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.s.cloud_api_key}"}
        body = {
            "model": self.s.cloud_model,
            "messages": messages,
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        timeout = httpx.Timeout(
            connect=self.s.cloud_connect_timeout,
            read=min(float(round_timeout_s), max(15.0, self.s.cloud_first_token_timeout)),
            write=10.0,
            pool=5.0,
        )
        deadline = time.monotonic() + float(round_timeout_s)
        parts: list[str] = []
        finish_reason = "stop"
        try:
            with self._client.stream("POST", url, headers=headers, json=body, timeout=timeout) as r:
                if r.status_code == 429:
                    wait_s = self._set_cooldown(r.headers.get("Retry-After"))
                    raise CloudRateLimited("HTTP 429 rate limited", retry_after_s=wait_s)
                if r.status_code in (401, 403):
                    raise CloudError(f"HTTP {r.status_code} (check OMNIROUTE_API_KEY)")
                if r.status_code != 200:
                    raise CloudError(f"HTTP {r.status_code}")
                for line in r.iter_lines():
                    if cancel.is_set():
                        return "".join(parts), "canceled"
                    if time.monotonic() > deadline:
                        raise CloudUnreachable("round timeout")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                        choice = (obj.get("choices") or [{}])[0]
                        fr = choice.get("finish_reason")
                        if fr:
                            finish_reason = str(fr)
                        tok = (choice.get("delta") or {}).get("content") or ""
                    except (ValueError, AttributeError, IndexError):
                        continue
                    if tok:
                        parts.append(tok)
                        if on_chunk is not None:
                            on_chunk(tok)
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise CloudUnreachable(type(e).__name__) from None
        except httpx.HTTPError as e:
            raise CloudError(type(e).__name__) from None
        return "".join(parts), finish_reason
