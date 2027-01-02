"""Scheduled tasks: a prompt you wrote, run as an ordinary task at a time of day.

Times are the hub computer's own clock. A run that was missed because the hub was asleep or off happens
once when it is back, not once per missed day. Only a person creates a schedule (nothing a model writes can).
Stored in schedules.json (owner-readable only, because the text can be private).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from .hub import write_private
from .tasks import MAX_PROMPT

MAX_SCHEDULES = 20
_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


def next_run(at: str, days: list, after: float) -> float:
    """The first moment later than `after` that is `at` o'clock on one of `days` (0 = Monday; none = every day)."""
    hour, minute = (int(x) for x in at.split(":"))
    start = datetime.fromtimestamp(after)
    for ahead in range(9):
        when = (start + timedelta(days=ahead)).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if when.timestamp() > after and (not days or when.weekday() in days):
            return when.timestamp()
    return after + 86400


class ScheduleStore:
    def __init__(self, path: Path, clock=time.time):
        self.path, self.clock = Path(path), clock
        self.items: list[dict] = []
        try:
            data = json.loads(self.path.read_text())
            self.items = [s for s in data if isinstance(s, dict) and {"id", "prompt", "time", "next_run"} <= s.keys()]
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        write_private(self.path, json.dumps(self.items, indent=1, ensure_ascii=False))

    def get(self, sid: str) -> "dict | None":
        return next((s for s in self.items if s["id"] == sid), None)

    def create(self, prompt, at, days=None, agent: bool = False) -> dict:
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("Describe the task first")
        if len(prompt) > MAX_PROMPT:
            raise ValueError(f"A task can be at most {MAX_PROMPT} characters")
        if not isinstance(at, str) or not _TIME.fullmatch(at):
            raise ValueError("Time must look like 08:30")
        days = [] if days is None else days
        if not isinstance(days, list) or not all(type(d) is int and 0 <= d <= 6 for d in days):
            raise ValueError("days must be numbers from 0 (Monday) to 6 (Sunday)")
        if len(self.items) >= MAX_SCHEDULES:
            raise ValueError(f"You can have at most {MAX_SCHEDULES} scheduled tasks")
        days = sorted(set(days))
        item = {"id": uuid.uuid4().hex[:10], "prompt": prompt, "time": at, "days": days, "agent": bool(agent),
                "enabled": True, "next_run": next_run(at, days, self.clock()), "last_run": None, "last_task": None}
        self.items.append(item)
        self._save()
        return item

    def set_enabled(self, sid: str, on: bool) -> "dict | None":
        s = self.get(sid)
        if s is None:
            return None
        s["enabled"] = bool(on)
        if on:      # switching it back on never runs what was missed while it was off
            s["next_run"] = next_run(s["time"], s.get("days") or [], self.clock())
        self._save()
        return s

    def delete(self, sid: str) -> bool:
        before = len(self.items)
        self.items = [s for s in self.items if s["id"] != sid]
        if len(self.items) == before:
            return False
        self._save()
        return True

    def due(self) -> list:
        now = self.clock()
        return [s for s in self.items if s.get("enabled") and s["next_run"] <= now]

    def ran(self, sid: str, task_id: "str | None") -> None:
        """Move on to the next time. `task_id` is None when the run was skipped."""
        s = self.get(sid)
        if s is None:
            return
        now = self.clock()
        s["next_run"] = next_run(s["time"], s.get("days") or [], now)
        if task_id:
            s["last_run"], s["last_task"] = now, task_id
        self._save()
