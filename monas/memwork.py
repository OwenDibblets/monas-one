"""Background saving: after a reply finishes, a local model proposes durable facts from the last exchange.

Off the request path: a fire-and-forget worker with a small queue per channel and a global concurrency of one.
It waits while the hub is streaming another reply on the same device and skips the job if that takes too long.
It never raises into the chat and never logs fact text.
"""

from __future__ import annotations

import asyncio
import inspect
from collections import deque

from . import extract, memstore as ms
from .recall import recall

PER_CHANNEL = 5
BUSY_WAIT_SECONDS = 60.0
CALL_TIMEOUT = 240.0


class MemoryWorker:
    def __init__(self, store: ms.MemoryStore, call_model, busy=None, log=None, busy_wait: float = BUSY_WAIT_SECONDS):
        self.store = store
        self.call_model = call_model        # async (channel, model_hint, messages) -> str | None; local routes only
        self.busy = busy or (lambda hint: False)
        self.log = log or (lambda level, msg: None)
        self.busy_wait = busy_wait
        self.queues: dict[str, deque] = {}
        self.order: deque = deque()
        self.task: "asyncio.Task | None" = None
        self.gate: "asyncio.Lock | None" = None      # one model call at a time, shared with the mining job
        self.stats = {"done": 0, "skipped_busy": 0, "skipped_off": 0, "errors": 0, "no_model": 0, "added": 0, "proposed": 0}

    def submit(self, channel: str, message_id: str, user_text: str, reply_text: str, model_hint: "str | None") -> bool:
        """Queue one exchange. Returns False when auto-save is off or there is nothing to look at."""
        if self.store.settings.get("auto_save") == "off":
            self.stats["skipped_off"] += 1
            return False
        if not (user_text or "").strip() or not (reply_text or "").strip():
            return False
        q = self.queues.setdefault(channel, deque(maxlen=PER_CHANNEL))
        q.append((message_id, user_text, reply_text, model_hint))
        if channel not in self.order:
            self.order.append(channel)
        if self.task is None or self.task.done():
            self.task = asyncio.get_running_loop().create_task(self._drain())
        return True

    async def _is_busy(self, hint) -> bool:
        r = self.busy(hint)
        return bool(await r if inspect.isawaitable(r) else r)

    async def idle(self) -> None:
        while self.task is not None and not self.task.done():
            await asyncio.sleep(0.02)

    async def _drain(self) -> None:
        while self.order:
            channel = self.order.popleft()
            q = self.queues.get(channel)
            if not q:
                continue
            job = q.popleft()
            if q:
                self.order.append(channel)          # round robin between channels
            try:
                await self._run(channel, *job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stats["errors"] += 1
                self.log("error", f"memory: extraction failed ({exc.__class__.__name__})")

    async def _run(self, channel: str, message_id: str, user_text: str, reply_text: str, hint: "str | None") -> None:
        waited = 0.0
        while await self._is_busy(hint):
            if waited >= self.busy_wait:
                self.stats["skipped_busy"] += 1
                return
            await asyncio.sleep(0.25)
            waited += 0.25
        if self.store.settings.get("auto_save") == "off":
            return
        n = await self.extract(channel, message_id, user_text, lambda known: extract.build_user_prompt(user_text, reply_text, known),
                               hint, self.store.settings.get("auto_save"), allow_forget=True)
        if n is not None:
            self.stats["done"] += 1

    async def extract(self, channel: str, message_id: str, probe_text: str, make_prompt, hint: "str | None", mode: str,
                      allow_forget: bool = False, timeout: float = CALL_TIMEOUT) -> "int | None":
        """One extraction pass (the global gate keeps it to one at a time). `probe_text` picks which saved facts the
        model is shown. mode 'on' saves, anything else proposes. Returns how many new facts came out, or None if no
        local model answered."""
        live = self.store.live()
        known = recall(live, [{"role": "user", "content": probe_text[:1500]}], everything=True, budget=9000).items   # all it already knows, so it never re-adds
        if len(known) < 15:     # fill up with the newest facts so the model also sees recent context
            have = {f["id"] for f in known}
            known += [f for f in sorted(live, key=lambda f: -f.get("updated", 0)) if f["id"] not in have][:15 - len(known)]
        messages = [{"role": "system", "content": extract.SYSTEM_PROMPT},
                    {"role": "user", "content": make_prompt(known)}]
        if self.gate is None:
            self.gate = asyncio.Lock()
        async with self.gate:
            try:
                answer = await asyncio.wait_for(self.call_model(channel, hint, messages), timeout)
            except asyncio.TimeoutError:
                self.stats["errors"] += 1
                return None
        if answer is None:
            self.stats["no_model"] += 1
            return None
        parsed = extract.parse_answer(answer, known)
        src = {"channel": channel, "message_id": message_id}
        new = 0
        for a in parsed["add"]:
            try:
                if mode == "on":
                    _, st = self.store.add(a["text"], a["kind"], a["topic"], src, replaces=a["replaces"], auto=True, check_instruction=True)
                    if st == "created":
                        self.stats["added"] += 1
                        new += 1
                elif self.store.add_pending(a["text"], a["kind"], a["topic"], src, a["replaces"]):
                    self.stats["proposed"] += 1
                    new += 1
            except ms.MemError:
                continue
        for fid in (parsed["forget"] if allow_forget else []):   # a model never deletes by itself: it can only propose
            try:
                if mode != "off" and self.store.add_pending("", source=src, op="forget", target=fid):
                    self.stats["proposed"] += 1
            except ms.MemError:
                continue
        if parsed["add"] or parsed["forget"]:
            self.log("info", f"memory: {len(parsed['add'])} new, {len(parsed['forget'])} to forget (channel {channel[:40]})")
        return new
