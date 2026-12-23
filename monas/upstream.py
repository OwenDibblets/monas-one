"""Talk to one engine over its OpenAI-compatible API (qengine, Strata, LM Studio, a cloud API).

The hub returns the engine's raw text to the parser, so tool calls an engine failed to parse still come out structured.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

DRAIN_AFTER_DONE = 0.5   # seconds to keep reading after [DONE] before closing a connection that stays open


VISION_WORDS = re.compile(r"image|vision|multimodal|multi-modal|vlm|visual", re.I)


def _status_error(r) -> "httpx.HTTPStatusError":
    """An HTTPStatusError that says what the server said, not just the status line."""
    detail = ""
    try:
        j = r.json()
        e = j.get("error", j) if isinstance(j, dict) else j
        detail = (e.get("message") if isinstance(e, dict) else str(e)) or ""
    except Exception:
        detail = r.text or ""
    detail = " ".join(str(detail).split())[:240]
    return httpx.HTTPStatusError(f"HTTP {r.status_code}: {detail or r.reason_phrase}", request=r.request, response=r)


class NoVision(Exception):
    """The engine refused a request that carried pictures because the model cannot read them."""


def has_images(request: dict) -> bool:
    for m in request.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "image") for p in c):
            return True
    return False


def last_turn_has_images(request: dict) -> bool:
    msgs = request.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            return isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "image") for p in c)
    return False


def drop_old_images(messages: list) -> list:
    """Replace every picture in earlier messages with a short note, so a model that cannot read images can still
    carry on a chat where an earlier model was sent pictures. Text stays as it was."""
    out = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "image") for p in c):
            parts, n = [], 0
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image"):
                    n += 1
                else:
                    parts.append(p)
            note = {"type": "text", "text": "[picture sent earlier, not shown to this model]" if n == 1 else f"[{n} pictures sent earlier, not shown to this model]"}
            m = {**m, "content": parts + [note]}
        out.append(m)
    return out


def _vision_refusal(request: dict, status: int, text: str) -> bool:
    return status in (400, 415, 422) and has_images(request) and bool(VISION_WORDS.search(text[:4000]))


@dataclass
class Completion:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: bool = False          # content is raw model text that still needs parsing
    stats: dict | None = None


class Upstream:
    def __init__(self, base_url: str, model: str | None = None, timeout: float = 900.0,
                 headers: dict | None = None, transport: "httpx.AsyncBaseTransport | None" = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # identity: the hub never needs the engine to compress, and a compressed SSE stream would be buffered.
        merged = {"Accept-Encoding": "identity", **(headers or {})}
        self.client = httpx.AsyncClient(timeout=timeout, headers=merged, transport=transport)
        self.last_stats: dict | None = None

    async def close(self) -> None:
        try:
            await self.client.aclose()
        except Exception:
            pass

    async def warm(self) -> None:
        """A cheap GET through the pooled client, so the next chat request finds an open connection."""
        r = await self.client.get(f"{self.base_url}/models", timeout=5.0)
        await r.aread()

    def _body(self, request: dict, stream: bool) -> dict:
        body = dict(request)
        body["stream"] = stream
        body.pop("stream_options", None)
        if stream:
            body["stream_options"] = {"include_usage": True}
        if self.model:
            body["model"] = self.model
        return body

    async def complete(self, request: dict) -> Completion:
        r = await self.client.post(f"{self.base_url}/chat/completions", json=self._body(request, False))
        if _vision_refusal(request, r.status_code, r.text):
            raise NoVision("This model can't read images")
        if r.status_code >= 400:
            raise _status_error(r)
        data = r.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        usage = data.get("usage", {})
        return Completion(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
            tool_calls=msg.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason") or "stop",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=True,
        )

    async def stream_text(self, request: dict) -> AsyncIterator[str]:
        async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=self._body(request, True)) as r:
            if r.status_code in (400, 415, 422) and has_images(request):
                body = (await r.aread()).decode("utf-8", "replace")
                if _vision_refusal(request, r.status_code, body):
                    raise NoVision("This model can't read images")
            r.raise_for_status()
            drain = False   # after [DONE], read to EOF only briefly so the connection can go back to the pool
            lines = r.aiter_lines()
            async for line in lines:
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    drain = True
                    break
                try:
                    data = json.loads(payload)
                except ValueError:
                    continue
                usage = data.get("usage") if isinstance(data, dict) else None
                if usage:
                    self.last_stats = {"prompt_tokens": usage.get("prompt_tokens", 0),
                                       "generation_tokens": usage.get("completion_tokens", 0)}
                try:
                    delta = data["choices"][0].get("delta", {})
                except (KeyError, IndexError, TypeError, AttributeError):
                    continue
                if delta.get("content"):
                    yield delta["content"]
            if drain:
                async def _eof():
                    async for _ in lines:
                        pass
                try:
                    await asyncio.wait_for(_eof(), DRAIN_AFTER_DONE)
                except (asyncio.TimeoutError, httpx.HTTPError):
                    pass   # a keep-alive engine that never closes: let the context manager close it
