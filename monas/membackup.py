"""Automatic backups of the memory store, so an update, a bug or a slip of the finger cannot lose it.

A backup is one small JSON file in <memory dir>/backups/ named  <UTC time>-<reason>-<live count>.json,
with a SHA-256 over its contents so a damaged copy is never restored.

When one is taken:
  daily    when memory changes, at most every 30 minutes, the newest replacing earlier ones of that UTC day (keeps 14 days)
  update   the first start after the app version changed, before the new version touches anything (keeps 10)
  safety   right before Forget everything and right before a restore (keeps 15, and only for 30 days)
  manual   the Back up now button (keeps 30)
  corrupt  a verbatim copy of facts.jsonl when some of its lines could not be read, so a later rewrite can never
           be the end of them (keeps 5)

An empty store is never backed up, so an empty copy can never push a good one out. Deleting a single memory also
removes it from every backup (delete is a privacy action). Backups hold ids and text, never anything else, and they
live next to the memory file with the same owner-only permissions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

FORMAT = "monas-memory-backup"
KEEP = {"daily": 14, "update": 10, "safety": 15, "manual": 30}
SAFETY_DAYS = 30
REFRESH_SECONDS = 1800          # the day's backup is refreshed at most this often, replacing earlier ones from the same day
CORRUPT_KEEP = 5
_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-(daily|update|safety|manual)-[0-9]{1,5}(-[0-9]{1,2})?$")
_NAME = re.compile(r"^([0-9]{8}T[0-9]{6}Z)-(daily|update|safety|manual)-([0-9]{1,5})(?:-[0-9]{1,2})?$")
LABELS = {"daily": "Daily", "update": "Before an update", "safety": "Safety copy", "manual": "Manual"}


class BackupError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


def _stamp(now: float) -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))


def _parse_stamp(s: str) -> float:
    import calendar
    return float(calendar.timegm(time.strptime(s, "%Y%m%dT%H%M%SZ")))


def _digest(facts: list, pending: list) -> str:
    h = hashlib.sha256()
    for rows in (facts, pending):
        for r in sorted(rows, key=lambda r: r.get("id", "")):
            h.update(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            h.update(b"\n")
        h.update(b"--\n")
    return h.hexdigest()


class Backups:
    def __init__(self, store, app_version: str, write_atomic, ulid_re, max_text: int, max_live: int, max_history: int, max_pending: int):
        self.store = store
        self.app_version = app_version
        self.dir = Path(store.dir) / "backups"
        self._write = write_atomic
        self._ulid = ulid_re
        self._max_text, self._max_rows, self._max_pending = max_text, max_live + max_history, max_pending
        self.last_error = ""

    # ---- what is in the store right now
    def _snapshot(self) -> tuple:
        facts = [dict(r) for r in self.store.facts.rows.values() if not r.get("deleted")]
        pend = [dict(r) for r in self.store.pend.rows.values()]
        live = sum(1 for r in facts if not r.get("superseded_by"))
        return facts, pend, live

    # ---- listing
    def _files(self) -> list:
        try:
            names = [p for p in self.dir.glob("*.json") if _NAME.match(p.stem)]
        except OSError:
            return []
        return sorted(names, key=lambda p: p.name)

    def list(self) -> list:
        out = []
        for p in reversed(self._files()):
            m = _NAME.match(p.stem)
            try:
                size = p.stat().st_size
            except OSError:
                continue
            out.append({"id": p.stem, "created": _parse_stamp(m.group(1)), "reason": m.group(2), "label": LABELS[m.group(2)],
                        "live": int(m.group(3)), "size": size})
        return out

    def recoverable(self) -> "dict | None":
        """When the store is empty but a backup still holds memories: the newest such backup, to offer a restore."""
        st = self.store
        if st.live() or st.pend.rows:
            return None
        for b in self.list():
            if b["live"] > 0:
                return b
        return None

    # ---- creating
    def create(self, reason: str, force: bool = False, now: "float | None" = None) -> "dict | None":
        """Write a backup. Returns its listing entry, or None when there was nothing to back up (empty store) or an
        identical one of this reason is already the newest. Raises BackupError when the write fails."""
        if reason not in KEEP:
            raise BackupError("unknown backup reason")
        with self.store.lock:
            facts, pend, live = self._snapshot()
            if live == 0 and not pend:
                return None
            dg = _digest(facts, pend)
            now = time.time() if now is None else now
            if not force:
                same = [p for p in self._files() if _NAME.match(p.stem).group(2) == reason]
                if same:
                    try:
                        if json.loads(same[-1].read_text()).get("digest") == dg:
                            return None
                    except (OSError, ValueError):
                        pass
            base = f"{_stamp(now)}-{reason}-{min(live, 99999)}"
            name, n = base, 0
            while (self.dir / (name + ".json")).exists():
                n += 1
                name = f"{base}-{n}"
            doc = {"format": FORMAT, "version": 1, "id": name, "created": now, "reason": reason, "app": self.app_version,
                   "digest": dg, "facts": facts, "pending": pend}
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(self.dir, 0o700)
                except OSError:
                    pass
                self._write(self.dir / (name + ".json"), json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            except OSError:
                self.last_error = "could not write a backup"
                raise BackupError("Could not write a backup", 500, "storage")
            self.last_error = ""
            if reason == "daily":                      # one per day: the newest replaces the earlier ones of that day
                for p in self._files():
                    m = _NAME.match(p.stem)
                    if m.group(2) == "daily" and m.group(1)[:8] == _stamp(now)[:8] and p.stem != name:
                        try:
                            p.unlink()
                        except OSError:
                            pass
            self.prune(now)
            return {"id": name, "created": now, "reason": reason, "label": LABELS[reason], "live": live}

    def maybe_daily(self) -> None:
        """One backup per UTC day, taken the first time memory changes that day. Never raises."""
        try:
            last = [p for p in self._files() if _NAME.match(p.stem).group(2) == "daily"]
            if last and time.time() - _parse_stamp(_NAME.match(last[-1].stem).group(1)) < REFRESH_SECONDS:
                return
            self.create("daily")
        except Exception:
            pass

    def on_start(self, previous_version: "str | None", bad_lines: int) -> None:
        """Called once when the store opens, before the new version changes anything. Never raises."""
        try:
            if bad_lines:
                self._keep_corrupt()
            if self.store.live() or self.store.pend.rows:
                if previous_version != self.app_version:
                    self.create("update", force=previous_version is not None)
                self.maybe_daily()
        except Exception:
            pass

    def _keep_corrupt(self) -> None:
        src = self.store.facts.path
        try:
            raw = src.read_bytes()
        except OSError:
            return
        tag = hashlib.sha256(raw).hexdigest()[:10]
        dest = self.dir / f"corrupt-{tag}.jsonl"
        if dest.exists():
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write(dest, raw)
        old = sorted(self.dir.glob("corrupt-*.jsonl"), key=lambda p: p.stat().st_mtime)
        for p in old[:max(0, len(old) - CORRUPT_KEEP)]:
            try:
                p.unlink()
            except OSError:
                pass

    # ---- keeping the folder small
    def prune(self, now: "float | None" = None) -> None:
        now = time.time() if now is None else now
        files = self._files()
        for reason, keep in KEEP.items():
            mine = [p for p in files if _NAME.match(p.stem).group(2) == reason]
            doomed = mine[:max(0, len(mine) - keep)]
            if reason == "safety":
                doomed += [p for p in mine if now - _parse_stamp(_NAME.match(p.stem).group(1)) > SAFETY_DAYS * 86400 and p not in doomed]
            for p in doomed:
                try:
                    p.unlink()
                except OSError:
                    pass

    # ---- reading, restoring, deleting
    def _read(self, bid: str) -> dict:
        if not isinstance(bid, str) or not _ID.match(bid):
            raise BackupError("No such backup", 404, "not_found")
        p = self.dir / (bid + ".json")
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise BackupError("No such backup", 404, "not_found")
        except (OSError, ValueError, RecursionError):
            raise BackupError("That backup could not be read", 422, "damaged")
        if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("facts"), list) or not isinstance(doc.get("pending"), list):
            raise BackupError("That backup is not in a format this version understands", 422, "damaged")
        if doc.get("digest") != _digest(doc["facts"], doc["pending"]):
            raise BackupError("That backup failed its integrity check and was not used", 422, "damaged")
        return doc

    def _clean_rows(self, rows: list, limit: int, allow_empty_text: bool) -> list:
        out = []
        for r in rows[:limit]:
            if not (isinstance(r, dict) and isinstance(r.get("id"), str) and self._ulid.match(r["id"]) and isinstance(r.get("text", ""), str)):
                continue
            if len(r.get("text", "")) > self._max_text or (not r.get("text") and not allow_empty_text) or r.get("deleted"):
                continue
            out.append(r)
        return out

    def restore(self, bid: str) -> dict:
        """Replace the facts and the waiting suggestions with a backup's. A safety copy of what is there now is taken first."""
        doc = self._read(bid)
        facts = self._clean_rows(doc["facts"], self._max_rows, False)
        pend = self._clean_rows(doc["pending"], self._max_pending, True)
        if not facts and not pend:
            raise BackupError("That backup is empty", 422, "empty")
        st = self.store
        with st.lock:
            self.create("safety", force=True)
            try:
                st.facts.rewrite({r["id"]: r for r in facts})
                st.pend.rewrite({r["id"]: r for r in pend})
            except OSError:
                raise BackupError("Could not write the restored memory", 500, "storage")
            try:
                (st.dir / "embeddings.json").unlink()
            except OSError:
                pass
            st._changed("facts")
            st._changed("pending")
            return {"restored": len([r for r in facts if not r.get("superseded_by")]), "pending": len(pend)}

    def delete(self, bid: str) -> bool:
        if not isinstance(bid, str) or not _ID.match(bid):
            raise BackupError("No such backup", 404, "not_found")
        try:
            (self.dir / (bid + ".json")).unlink()
            return True
        except FileNotFoundError:
            raise BackupError("No such backup", 404, "not_found")
        except OSError:
            raise BackupError("Could not delete that backup", 500, "storage")

    def delete_all(self) -> int:
        n = 0
        for p in list(self._files()) + list(self.dir.glob("corrupt-*.jsonl")):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
        return n

    def scrub(self, fid: str) -> None:
        """A memory was deleted on purpose: take it out of every backup too. Never raises."""
        for p in self._files():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                keep = [r for r in doc.get("facts", []) if isinstance(r, dict) and r.get("id") != fid]
                if len(keep) == len(doc.get("facts", [])):
                    continue
                doc["facts"] = keep
                doc["digest"] = _digest(keep, doc.get("pending", []))
                self._write(p, json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            except (OSError, ValueError, RecursionError):
                continue
