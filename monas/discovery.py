"""Find model servers running on this computer (loopback only)."""

from __future__ import annotations

import asyncio

import httpx

from .devices import probe_endpoint

# (port, name, kind). Ollama, Strata and llama.cpp speak the OpenAI-style /v1 API, so they link as "openai".
CANDIDATES = (
    (1234, "LM Studio", "lmstudio"),
    (1240, "qengine", "qengine"),
    (11434, "Ollama", "openai"),
    (47831, "Strata", "openai"),
    (8080, "llama.cpp", "openai"),
)
TIMEOUT = 0.8


async def scan(transport: httpx.AsyncBaseTransport | None = None) -> list[dict]:
    """Probe http://127.0.0.1 on the usual ports at once; return only those that answer."""
    async with httpx.AsyncClient(timeout=TIMEOUT, transport=transport) as client:
        async def one(port: int, name: str, kind: str) -> dict | None:
            url = f"http://127.0.0.1:{port}"
            try:
                res = await asyncio.wait_for(probe_endpoint(client, url, kind), TIMEOUT + 0.5)
            except Exception:
                return None
            if res["state"] != "online":
                return None  # nothing answered (a server with zero models still counts as answering)
            return {"name": name, "url": url, "kind": kind, "models": res["models"], "port": port}

        found = await asyncio.gather(*(one(*c) for c in CANDIDATES))
    return [f for f in found if f]
