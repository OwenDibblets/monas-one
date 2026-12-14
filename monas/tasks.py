"""Tasks: a prompt the hub runs on a model in the background, then holds for your review.

Each task keeps its own short thread. Status: running -> ready (needs you) -> done (only you mark it).
Stored in tasks.json (owner-readable only, because the text can be private).
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .hub import write_private

STATUSES = ("running", "ready", "done", "failed")


def _title(prompt: str) -> str:
    line = " ".join(prompt.split())
    return line if len(line) <= 70 else line[:67].rstrip() + "..."


def _summary(text: str) -> str:
    line = " ".join((text or "").split())
    return line if len(line) <= 140 else line[:137].rstrip() + "..."


class TaskStore:
    def __init__(self, path: Path):
        self.path = Path(path)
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

    def create(self, prompt: str, channel: str | None = None, model: str | None = None, local_only: bool = False) -> dict:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Describe the task first")
        now = time.time()
        task = {"id": uuid.uuid4().hex[:10], "title": _title(prompt), "status": "running", "created": now, "updated": now,
                "channel": channel or None, "model": model or None, "local_only": bool(local_only),
                "summary": "", "error": None, "messages": [{"role": "user", "content": prompt, "ts": now}]}
        self.tasks.append(task)
        self._save()
        return task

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

    def set_status(self, task_id: str, status: str, summary: str | None = None, error: str | None = None) -> dict | None:
        t = self.get(task_id)
        if t is None or status not in STATUSES:
            return None
        t["status"], t["updated"], t["error"] = status, time.time(), error
        if summary is not None:
            t["summary"] = _summary(summary)
        self._save()
        return t

    def delete(self, task_id: str) -> bool:
        before = len(self.tasks)
        self.tasks = [t for t in self.tasks if t["id"] != task_id]
        if len(self.tasks) == before:
            return False
        self._save()
        return True
