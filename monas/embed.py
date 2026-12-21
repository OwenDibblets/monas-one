"""Optional embeddings for recall, from a local LM Studio-style /v1/embeddings endpoint.

Never required and never slow: the caller gives it 1.5 s in total; vectors for facts that are not cached yet are
made in the background, so later requests profit. A cloud device is refused. Vectors are cached on disk
(owner-only) next to the memory store. Nothing here logs text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path

import httpx

from . import memstore as ms

TOTAL_BUDGET = 1.5
BATCH = 32


def cosine(a: list, b: list) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Embedder:
    def __init__(self, store: ms.MemoryStore, find_device, auth_headers, transport=None):
        self.store = store
        self.find_device = find_device          # async (name) -> device dict or None
        self.auth_headers = auth_headers        # (device id) -> dict
        self.transport = transport
        self.path = store.dir / "embeddings.json"
        self.cache: dict = {}
        self._loaded = False
        self._fill: "asyncio.Task | None" = None
        self.failures = 0

    def enabled(self) -> bool:
        s = self.store.settings
        return bool(s.get("embed_device") and s.get("embed_model"))

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            data = json.loads(self.path.read_text())
            if isinstance(data, dict) and isinstance(data.get("v"), dict):
                self.cache = data
        except (OSError, ValueError):
            pass

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

    async def _embed(self, texts: list[str]) -> "list[list[float]] | None":
        s = self.store.settings
        dev = await self.find_device(s["embed_device"])
        if not dev or dev.get("state") != "online" or dev.get("cloud"):
            return None
        url = dev["url"].rstrip("/")
        url = url if url.endswith("/v1") else url + "/v1"
        async with httpx.AsyncClient(timeout=10.0, transport=self.transport, headers=self.auth_headers(dev["id"])) as c:
            r = await c.post(url + "/embeddings", json={"model": s["embed_model"], "input": texts})
            if r.status_code >= 400:
                return None
            rows = sorted(r.json().get("data") or [], key=lambda d: d.get("index", 0))
            vecs = [d.get("embedding") for d in rows]
        if len(vecs) != len(texts) or not all(isinstance(v, list) and v for v in vecs):
            return None
        return [[round(float(x), 5) for x in v] for v in vecs]

    async def _fill_missing(self, facts: list[dict]) -> None:
        try:
            model = self.store.settings["embed_model"]
            if self.cache.get("model") != model:
                self.cache = {"model": model, "v": {}}
            todo = [f for f in facts if self.cache["v"].get(f["id"], {}).get("h") != self._h(f["text"])][:BATCH * 4]
            for i in range(0, len(todo), BATCH):
                part = todo[i:i + BATCH]
                vecs = await self._embed([f["text"] for f in part])
                if vecs is None:
                    return
                for f, v in zip(part, vecs):
                    self.cache["v"][f["id"]] = {"h": self._h(f["text"]), "e": v}
            if todo:
                ms.write_atomic(self.path, json.dumps(self.cache, separators=(",", ":")).encode())
        except Exception:
            self.failures += 1

    async def _scores(self, query: str, facts: list[dict]) -> "dict[str, float] | None":
        self._load()
        model = self.store.settings["embed_model"]
        if self.cache.get("model") != model:
            self.cache = {"model": model, "v": {}}
        stale = [f for f in facts if self.cache["v"].get(f["id"], {}).get("h") != self._h(f["text"])]
        if stale and (self._fill is None or self._fill.done()):
            self._fill = asyncio.get_running_loop().create_task(self._fill_missing(stale))
        q = await self._embed([query[:500]])
        if q is None:
            return None
        out = {}
        for f in facts:
            row = self.cache["v"].get(f["id"])
            if row and row.get("h") == self._h(f["text"]):
                out[f["id"]] = cosine(q[0], row["e"])
        return out

    async def scores(self, query: str, facts: list[dict]) -> "dict[str, float] | None":
        """Cosine similarity per cached fact, or None when anything goes wrong or it takes over 1.5 s."""
        if not self.enabled() or not query.strip() or not facts:
            return None
        try:
            return await asyncio.wait_for(self._scores(query, facts), TOTAL_BUDGET)
        except Exception:
            self.failures += 1
            return None
