"""'Learn from past chats': a resumable background job that walks old chats and runs the same extractor as the
auto-save pass. One job at a time; state is a small JSON file (written atomically) so a restart carries on from
the chunk it was at. Results go to the pending queue (mode ask/off) or straight into memory (mode on).
Only local routes are ever used (the worker's model call refuses cloud), and nothing here logs text."""

from __future__ import annotations

import asyncio
import json
import time

from . import extract
from . import memstore as ms

CHUNK = 20
CAP = 200
USER_CLIP, ASSISTANT_CLIP, TRANSCRIPT_MAX = 400, 200, 3800


def usable(chats, channel: str, since: "float | None") -> list[dict]:
    cs = chats.chans.get(channel)
    if cs is None:
        return []
    rows = [m for m in cs.msgs.values() if not m["deleted"] and m["role"] in ("user", "assistant") and m["content"].strip()
            and (since is None or (m.get("ts") or 0) >= since)]
    rows.sort(key=lambda m: (m["seq"], m["id"]))
    return rows


def transcript(msgs: list[dict]) -> str:
    out, used = [], 0
    for m in msgs:
        clip = USER_CLIP if m["role"] == "user" else ASSISTANT_CLIP
        line = ("USER: " if m["role"] == "user" else "ASSISTANT: ") + " ".join(m["content"].split())[:clip]
        if used + len(line) > TRANSCRIPT_MAX:
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


class MineJob:
    def __init__(self, store: ms.MemoryStore, chats, worker, busy, log=None, cap: int = CAP, chunk: int = CHUNK):
        self.store, self.chats, self.worker = store, chats, worker
        self.busy = busy                       # callable() -> True while a user request is streaming
        self.log = log or (lambda level, msg: None)
        self.path = store.dir / "mine.json"
        self.cap, self.chunk = cap, chunk
        self.task: "asyncio.Task | None" = None
        self.poll = 0.5
        self.state = self._load()

    def _load(self) -> dict:
        try:
            d = json.loads(self.path.read_text())
            if isinstance(d, dict) and d.get("status") in ("idle", "running", "done", "cancelled", "failed"):
                return d
        except (OSError, ValueError):
            pass
        return {"status": "idle"}

    def _save(self) -> None:
        try:
            ms.write_atomic(self.path, json.dumps(self.state, separators=(",", ":")).encode())
        except OSError:
            pass
        self.store._changed("mine")

    def status(self) -> dict:
        s = dict(self.state)
        s.pop("channels", None)
        s["running"] = s.get("status") == "running"
        return s

    def start(self, channels: "list[str] | None" = None, since: "float | None" = None) -> dict:
        if self.state.get("status") == "running":
            raise ms.MemError("A job is already running", 409, "busy")
        plan = []
        for ch in (channels if channels else sorted(self.chats.chans)):
            if usable(self.chats, ch, since):
                plan.append(ch)
        if not plan:
            raise ms.MemError("There are no chats to read", 404, "not_found")
        self.state = {"id": ms.new_ulid(), "status": "running", "channels": plan, "ci": 0, "offset": 0, "chats_total": len(plan),
                      "chats_done": 0, "chunks_done": 0, "found": 0, "cap": self.cap, "since": since, "started": time.time(),
                      "finished": None, "summary": "", "capped": False}
        self._save()
        self._spawn()
        return self.status()

    def _spawn(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self._run())

    def resume(self) -> None:
        """After a restart: carry on with the job that was running."""
        if self.state.get("status") == "running" and (self.task is None or self.task.done()):
            self._spawn()

    async def cancel(self) -> dict:
        if self.state.get("status") == "running":
            if self.task is not None and not self.task.done():
                self.task.cancel()
                try:
                    await self.task
                except (asyncio.CancelledError, Exception):
                    pass
            self.state.update(status="cancelled", finished=time.time())
            self._summary()
            self._save()
        return self.status()

    def _summary(self) -> None:
        s = self.state
        s["summary"] = f"Found {s['found']} new fact{'' if s['found'] == 1 else 's'} from {s['chats_done']} chat{'' if s['chats_done'] == 1 else 's'}"
        if s.get("capped"):
            s["summary"] += f" (stopped at the limit of {s['cap']})"

    async def _run(self) -> None:
        s = self.state
        try:
            while s["ci"] < len(s["channels"]):
                ch = s["channels"][s["ci"]]
                msgs = usable(self.chats, ch, s.get("since"))
                while s["offset"] < len(msgs):
                    while self.busy():                       # low priority: a user's request always goes first
                        await asyncio.sleep(self.poll)
                    part = msgs[s["offset"]:s["offset"] + self.chunk]
                    text = transcript(part)
                    mode = "on" if self.store.settings.get("auto_save") == "on" else "ask"
                    if text:
                        n = await self.worker.extract(ch, part[-1]["id"], text, lambda known, t=text: extract.build_chunk_prompt(t, known),
                                                      None, mode)
                        if n is None:
                            raise ms.MemError("No local model answered", 503, "no_model")
                        s["found"] += n
                    s["offset"] += self.chunk
                    s["chunks_done"] += 1
                    self._save()
                    if s["found"] >= s["cap"]:
                        s["capped"] = True
                        break
                s["chats_done"] += 1
                s["ci"] += 1
                s["offset"] = 0
                self._save()
                if s.get("capped"):
                    break
            s["status"] = "done"
        except asyncio.CancelledError:
            raise
        except ms.MemError as exc:
            s["status"], s["error"] = "failed", exc.message
        except Exception as exc:
            s["status"], s["error"] = "failed", f"{exc.__class__.__name__}"
        s["finished"] = time.time()
        self._summary()
        self._save()
