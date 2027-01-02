"""Tasks: a prompt the hub runs on a model in the background, then holds for your review.

Each task keeps its own short thread. Status: running -> ready (needs you) -> done (only you mark it).
Stored in tasks.json (owner-readable only, because the text can be private).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

from .hub import write_private

STATUSES = ("proposed", "approved", "running", "ready", "done", "declined", "dismissed", "failed")
PROPOSAL_STATES = ("proposed", "approved", "declined", "dismissed")   # nothing has run yet in any of these
MAX_PROMPT = 8000
MAX_PROPOSALS_PER_REPLY = 3
# The usual fenced block, or the whole thing on one line (small models sometimes do that).
_PROPOSAL_BLOCK = re.compile(r"(?:^|\n)```task(?:[ \t]*\n(.*?)\n```|[ \t]+([^\n]+?)[ \t]*```)", re.S)


class TaskError(Exception):
    """An illegal move (409) or a bad value (400)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# verb -> (states it may start from, state it ends in). A verb repeated on its own result changes nothing.
MOVES = {"approve": (("proposed",), "approved"), "decline": (("proposed",), "declined"),
         "dismiss": (("proposed", "approved"), "dismissed"), "start": (("approved",), "running")}
ALREADY = {"start": ("running", "ready", "done")}   # a repeated tap on Start must never run the task twice


def parse_proposals(text: str) -> list:
    """Task proposals in a model's reply: fenced blocks whose info string is `task`. At most a few, each cut to a sane size.
    A reply can only ever propose: whatever the block says, the task starts out as `proposed`."""
    out = []
    for m in _PROPOSAL_BLOCK.finditer(text or ""):
        body = (m.group(1) or m.group(2) or "").strip()
        if body and body not in out:
            out.append(body[:MAX_PROMPT])
        if len(out) >= MAX_PROPOSALS_PER_REPLY:
            break
    return out


def _title(prompt: str) -> str:
    line = " ".join(prompt.split())
    return line if len(line) <= 70 else line[:67].rstrip() + "..."


def _summary(text: str) -> str:
    line = " ".join(_PROPOSAL_BLOCK.sub(" ", text or "").split())     # the task blocks are not prose
    return line if len(line) <= 140 else line[:137].rstrip() + "..."


class TaskStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.on_change = None     # set by the server: called after any change, so other devices refresh
        self.on_proposed = None   # set by the server: called with a task that now waits for approval (push notification)
        self.tasks: list[dict] = []
        try:
            data = json.loads(self.path.read_text())
            self.tasks = [t for t in data if isinstance(t, dict) and {"id", "title", "status", "messages"} <= t.keys()]
        except (OSError, ValueError, TypeError):
            pass
        changed = False
        for t in self.tasks:  # a task that was running when the hub stopped cannot finish
            if t["status"] == "running":
                t["status"], t["error"], changed = "failed", "The hub restarted before this finished.", True
        if changed:
            self._save()

    def _save(self) -> None:
        write_private(self.path, json.dumps(self.tasks, indent=1, ensure_ascii=False))

    def create(self, prompt: str, channel: str | None = None, model: str | None = None, local_only: bool = False,
               propose: bool = False, source: str | None = None, agent: bool = False) -> dict:
        """A task you typed starts running. A proposed one (from an agent or a model's reply) only waits for you."""
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Describe the task first")
        if len(prompt) > MAX_PROMPT:
            raise ValueError(f"A task can be at most {MAX_PROMPT} characters")
        now = time.time()
        task = {"id": uuid.uuid4().hex[:10], "title": _title(prompt), "status": "proposed" if propose else "running",
                "created": now, "updated": now, "channel": channel or None, "model": model or None,
                "local_only": bool(local_only), "summary": "", "error": None,
                "messages": [{"role": "user", "content": prompt, "ts": now}]}
        if agent:
            task["agent"], task["activity"] = True, []
        if propose:
            task["source"] = (source or "agent")[:60]
        self.tasks.append(task)
        self._save()
        self._changed()
        if propose and self.on_proposed:
            try:
                self.on_proposed(task)
            except Exception:
                pass
        return task

    def _changed(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    def move(self, task_id: str, verb: str) -> "tuple[dict, bool]":
        """Approve, decline, dismiss or start. Returns (task, changed). Raises TaskError(404/409).
        Only a person's tap reaches this (it is a route behind the guard); nothing a model writes can."""
        t = self.get(task_id)
        if t is None:
            raise TaskError(404, "No such task")
        allowed, after = MOVES[verb]
        if t["status"] == after or t["status"] in ALREADY.get(verb, ()):
            return t, False
        if t["status"] not in allowed:
            raise TaskError(409, f"A task that is {t['status']} cannot be {verb}d" if verb != "start" else f"Only an approved task can start; this one is {t['status']}")
        t["status"], t["updated"], t["error"] = after, time.time(), None
        t["decided"] = t["updated"]
        self._save()
        self._changed()
        return t, True

    def get(self, task_id: str) -> dict | None:
        return next((t for t in self.tasks if t["id"] == task_id), None)

    def listing(self) -> list[dict]:
        out = []
        for t in sorted(self.tasks, key=lambda t: t["updated"], reverse=True):
            out.append({k: v for k, v in t.items() if k != "messages"} | {"steps": len(t["messages"])})
        return out

    def add_message(self, task_id: str, role: str, content: str, reasoning: str = "", device: str | None = None) -> None:
        t = self.get(task_id)
        if t is None:
            return
        msg = {"role": role, "content": content, "ts": time.time()}
        if reasoning:
            msg["reasoning"] = reasoning
        if device:
            msg["device"] = device
        t["messages"].append(msg)
        t["updated"] = msg["ts"]
        self._save()
        self._changed()

    def note(self, task_id: str, line: str) -> None:
        """One step of an agent's work, shown while it runs."""
        t = self.get(task_id)
        if t is None:
            return
        t["activity"] = (t.get("activity") or [])[-39:] + [line]
        t["updated"] = time.time()
        self._save()
        self._changed()

    def set_status(self, task_id: str, status: str, summary: str | None = None, error: str | None = None) -> dict | None:
        t = self.get(task_id)
        if t is None or status not in STATUSES:
            return None
        t["status"], t["updated"], t["error"] = status, time.time(), error
        if summary is not None:
            t["summary"] = _summary(summary)
        self._save()
        self._changed()
        return t

    def delete(self, task_id: str) -> bool:
        before = len(self.tasks)
        self.tasks = [t for t in self.tasks if t["id"] != task_id]
        if len(self.tasks) == before:
            return False
        self._save()
        self._changed()
        return True
