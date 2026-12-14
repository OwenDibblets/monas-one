"""Talk to one engine over its OpenAI-compatible API (qengine, Strata, LM Studio, a cloud API).

The hub returns the engine's raw text to the parser, so tool calls an engine failed to parse still come out structured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx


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
        self.client = httpx.AsyncClient(timeout=timeout, headers=headers or None, transport=transport)
        self.last_stats: dict | None = None

    async def close(self) -> None:
        try:
            await self.client.aclose()
        except Exception:
            pass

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
        r.raise_for_status()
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
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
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
