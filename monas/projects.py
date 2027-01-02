"""Projects: a named set of chats that share instructions and files.

The hub only keeps them, so every device sees the same ones; the app puts them in front of the model.
Stored in projects.json (owner-readable only, because the files can be private).
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .hub import write_private

MAX_PROJECTS = 30
MAX_NAME = 80
MAX_INSTRUCTIONS = 8000
MAX_FILE_TEXT = 24_000        # all files of one project together: more makes the first word very slow
MAX_CHATS = 500


class ProjectStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: list[dict] = []
        try:
            data = json.loads(self.path.read_text())
            self.items = [p for p in data if isinstance(p, dict) and {"id", "name", "instructions", "files", "chats"} <= p.keys()]
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        write_private(self.path, json.dumps(self.items, ensure_ascii=False))

    def get(self, pid: str) -> "dict | None":
        return next((p for p in self.items if p["id"] == pid), None)

    @staticmethod
    def _clean(patch: dict) -> dict:
        out = {}
        if "name" in patch:
            name = " ".join(str(patch["name"] or "").split())
            if not name:
                raise ValueError("Give the project a name")
            out["name"] = name[:MAX_NAME]
        if "instructions" in patch:
            text = patch["instructions"]
            if not isinstance(text, str) or len(text) > MAX_INSTRUCTIONS:
                raise ValueError(f"Instructions can be at most {MAX_INSTRUCTIONS} characters")
            out["instructions"] = text
        if "files" in patch:
            files = patch["files"]
            if not isinstance(files, list) or not all(isinstance(f, dict) and isinstance(f.get("name"), str)
                                                      and isinstance(f.get("text"), str) for f in files):
                raise ValueError("files must be a list of {name, text}")
            if sum(len(f["text"]) for f in files) > MAX_FILE_TEXT:
                raise ValueError(f"A project's files can be at most {MAX_FILE_TEXT} characters together")
            out["files"] = [{"name": f["name"][:200], "text": f["text"]} for f in files]
        return out

    def create(self, name) -> dict:
        clean = self._clean({"name": name})
        if len(self.items) >= MAX_PROJECTS:
            raise ValueError(f"You can have at most {MAX_PROJECTS} projects")
        project = {"id": uuid.uuid4().hex[:10], "instructions": "", "files": [], "chats": [], "updated": time.time(), **clean}
        self.items.append(project)
        self._save()
        return project

    def update(self, pid: str, patch: dict) -> "dict | None":
        p = self.get(pid)
        if p is None:
            return None
        p.update(self._clean(patch))
        p["updated"] = time.time()
        self._save()
        return p

    def place(self, pid: str, chat, add: bool) -> "dict | None":
        """Put a chat in this project (taking it out of any other), or take it out."""
        p = self.get(pid)
        if p is None:
            return None
        if not isinstance(chat, str) or not chat or len(chat) > 200:
            raise ValueError("Which chat?")
        if add:
            for other in self.items:
                other["chats"] = [c for c in other["chats"] if c != chat]
            p["chats"] = (p["chats"] + [chat])[-MAX_CHATS:]
        else:
            p["chats"] = [c for c in p["chats"] if c != chat]
        p["updated"] = time.time()
        self._save()
        return p

    def delete(self, pid: str) -> bool:
        before = len(self.items)
        self.items = [p for p in self.items if p["id"] != pid]
        if len(self.items) == before:
            return False
        self._save()
        return True
