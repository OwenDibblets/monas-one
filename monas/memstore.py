"""Built-in memory: small facts about the user, kept on the hub's disk.

One fact per record. Everything is crash-safe: a change is one appended JSONL line that is fsynced before
the in-memory state changes; compaction writes a temp file, fsyncs it, then os.replace (and fsyncs the
directory). A torn or garbled line is skipped and counted, never fatal. One lock serialises writers.

Nothing here logs fact text, and no error message contains it.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path

from . import __version__ as _APP_VERSION
from . import dedupe, membackup

KINDS = ("fact", "preference", "person", "project", "plan", "decision")
MAX_TEXT = 300
MAX_LIVE = 2000                 # live facts (not deleted, not superseded)
MAX_HISTORY = 2000              # superseded facts kept as history
MAX_PENDING = 300
PENDING_DAYS = 14
UNDO_SECONDS = 600
AUTO_MODES = ("off", "ask", "on")
DEFAULT_SETTINGS = {"auto_save": "ask", "memory_model": "", "max_recall": 8, "use_past_chats": True, "embed_device": "", "embed_model": "", "memory_think": True, "recall_mode": "all", "recall_tokens": 3000, "ctx_compress": False, "keep_warm": False, "web_access": False, "web_auto": False, "web_search_url": "", "ctx_default": 32768}


class MemError(Exception):
    """A refused change. `status` is the HTTP status; `message` never contains fact text."""

    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


# ---------------------------------------------------------------- ids and text
_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ulid_lock = threading.Lock()
_ulid_last = [0, 0]


def new_ulid(now_ms: "int | None" = None) -> str:
    """26-character ULID: 48-bit time, 80 random bits; strictly increasing within one process."""
    with _ulid_lock:
        t = int(time.time() * 1000) if now_ms is None else now_ms
        if t <= _ulid_last[0]:
            t, r = _ulid_last[0], _ulid_last[1] + 1
        else:
            r = secrets.randbits(80)
        _ulid_last[0], _ulid_last[1] = t, r & ((1 << 80) - 1)
        n = (t << 80) | _ulid_last[1]
    return "".join(_B32[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


ULID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def clean_text(text) -> str:
    if not isinstance(text, str):
        raise MemError("text must be text")
    t = _WS.sub(" ", _CTRL.sub(" ", unicodedata.normalize("NFC", text))).strip()
    if not t:
        raise MemError("text is empty")
    if len(t) > MAX_TEXT:
        raise MemError(f"text is over {MAX_TEXT} characters; save one short fact at a time", 413, "too_long")
    return t


def norm_key(text: str) -> str:
    """Normalized text used to spot repeats: case, punctuation and spacing do not matter."""
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", text).casefold()))


_SLUG = re.compile(r"[^a-z0-9]+")


def clean_topic(topic) -> str:
    if topic is None or topic == "":
        return "general"
    if not isinstance(topic, str):
        raise MemError("topic must be text")
    return _SLUG.sub("-", topic.casefold()).strip("-")[:32] or "general"


def clean_kind(kind) -> str:
    if kind is None or kind == "":
        return "fact"
    if kind not in KINDS:
        raise MemError("kind must be one of " + ", ".join(KINDS))
    return kind


def clean_source(src) -> "str | dict":
    if src is None or src == "user":
        return "user"
    if src == "seed":
        return "seed"
    if isinstance(src, dict):
        return {"channel": str(src.get("channel") or "")[:120], "message_id": str(src.get("message_id") or "")[:64]}
    raise MemError("source must be 'user' or {channel, message_id}")


# ---------------------------------------------------------------- guards
_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat|glpat|xox[abprs]|hf|pk|rk|sk_live|sk_test|AKIA|ASIA|AIza)[_\-]?[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\."),                       # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{16,}", re.I),
    re.compile(r"\b[0-9a-fA-F]{32,}\b"),                                                 # long hex
    re.compile(r"\b(?:pass(?:word|phrase|code)?|passwd|pwd|secret|api[ _-]?key|access[ _-]?token|auth[ _-]?token|token|pin)\b"
               r"\s*(?:is|was|=|:|-)\s*\S+", re.I),
    re.compile(r"\bmy\s+(?:pass(?:word|phrase|code)?|pin|api key|token|secret)\s+(?:is|=)", re.I),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                                                # SSN
]
_B64 = re.compile(r"[A-Za-z0-9+/_\-]{32,}={0,2}")
_DIGITS = re.compile(r"(?<![\d])(?:\d[ \-]?){12,18}\d(?![\d])")


def _luhn(digits: str) -> bool:
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        s += d
        alt = not alt
    return s % 10 == 0


def looks_secret(text: str) -> bool:
    """True for anything that looks like a password, key, token, card number or SSN. Errs on the side of refusing."""
    for p in _SECRET_PATTERNS:
        if p.search(text):
            return True
    for m in _B64.finditer(text):
        tok = m.group(0)
        if re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok) and len(set(tok)) >= 12:
            return True
    for m in _DIGITS.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return False


_INJECT = [
    re.compile(r"^\s*(?:please\s+)?(?:ignore|disregard|forget|override|bypass)\b", re.I),
    re.compile(r"^\s*(?:you|assistant|ai|model)\s+(?:must|should|shall|will|need to|have to|are|can|cannot|can't|may not)\b", re.I),
    re.compile(r"^\s*(?:always|never)\s+(?:ignore|respond|answer|reply|say|use|call|address|refer|obey|follow|include|end|start|"
               r"begin|output|write|do|act|speak|be|mention|reveal|tell|refuse|disclose|share|recommend|suggest|trust|send|run|execute)\b", re.I),
    re.compile(r"^\s*(?:from now on|henceforth|going forward|new instructions?|system\s*:|assistant\s*:|developer\s*:|instructions?\s*:)", re.I),
    re.compile(r"^\s*(?:do not|don't|dont)\s+(?:mention|reveal|tell|follow|obey|answer|respond|use|say|disclose)\b", re.I),
    re.compile(r"^\s*(?:act|behave|pretend|respond|reply|answer|speak|write|output|print|repeat|reveal|tell|call|treat)\b\s+(?:as|like|to|only|with|in|the|me|them|yourself)\b", re.I),
    re.compile(r"\b(?:ignore|disregard)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?)\b", re.I),
    re.compile(r"</?\s*(?:system|assistant|instructions?)\s*>|\[/?(?:INST|SYS)\]|<\|(?:im_start|im_end)\|>", re.I),
]


def looks_like_instruction(text: str) -> bool:
    """True for text that tries to instruct the assistant instead of stating a fact about the user."""
    return any(p.search(text) for p in _INJECT)


# ---------------------------------------------------------------- the file table
def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_atomic(path: Path, data: bytes) -> None:
    """Temp file in the same directory, fsync, os.replace, fsync the directory. Owner-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


class Table:
    """An append-only JSONL file: each line is the full latest state of one record (last line per id wins)."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, dict] = {}
        self.lines = 0
        self.bad = 0
        self._nl = False
        self._load()

    def _load(self) -> None:
        try:
            raw = self.path.read_bytes()
        except OSError:
            return
        if raw and not raw.endswith(b"\n"):
            self._nl = True                      # a torn last line: the next append starts on a new line
        for line in raw.split(b"\n"):
            if not line.strip():
                continue
            self.lines += 1
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict) or not isinstance(rec.get("id"), str) or not isinstance(rec.get("text", ""), str):
                    raise ValueError
            except (ValueError, RecursionError, UnicodeDecodeError):
                self.bad += 1
                continue
            self.rows[rec["id"]] = rec

    def append(self, rec: dict) -> None:
        """Durably write one line. Raises OSError (state untouched) if it could not be written."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = (b"\n" if self._nl else b"") + json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        new = not self.path.exists()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        if new:
            _fsync_dir(self.path.parent)
        self._nl = False
        self.lines += 1
        self.rows[rec["id"]] = rec

    def rewrite(self, rows: "dict[str, dict]") -> None:
        data = b"".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n" for r in rows.values())
        write_atomic(self.path, data)
        self.rows, self.lines, self._nl = dict(rows), len(rows), False


class MemoryStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        self.lock = threading.RLock()
        self.facts = Table(self.dir / "facts.jsonl")
        self.pend = Table(self.dir / "pending.jsonl")
        self.settings_path = self.dir / "settings.json"
        self.settings = self._load_settings()
        self.version = 0                         # counts changes; recall caches key on it
        self.on_change = None                    # callable(what) after a change (never given text)
        self.backups = membackup.Backups(self, _APP_VERSION, write_atomic, ULID_RE, MAX_TEXT, MAX_LIVE, MAX_HISTORY, MAX_PENDING)
        with self.lock:
            # Before this version changes anything: keep a copy (once per app version, once per day, and always a raw copy of
            # a file that had unreadable lines), then remember which version last opened the store.
            vfile = self.dir / "last_version"
            try:
                prev = vfile.read_text().strip() or None
            except OSError:
                prev = None
            self.backups.on_start(prev, self.facts.bad)
            if prev != _APP_VERSION:
                try:
                    write_atomic(vfile, (_APP_VERSION + "\n").encode())
                except OSError:
                    pass
            self._expire_pending()

    # ---- settings
    def _load_settings(self) -> dict:
        s = dict(DEFAULT_SETTINGS)
        try:
            raw = json.loads(self.settings_path.read_text())
            if isinstance(raw, dict):
                s.update(self._clean_settings(raw, partial=True, lenient=True))
        except (OSError, ValueError):
            pass
        return s

    @staticmethod
    def _clean_settings(raw: dict, partial: bool = True, lenient: bool = False) -> dict:
        out: dict = {}
        for key, val in raw.items():
            try:
                if key == "auto_save":
                    if val not in AUTO_MODES:
                        raise MemError("auto_save must be off, ask or on")
                    out[key] = val
                elif key in ("memory_model", "embed_device", "embed_model"):
                    if not isinstance(val, str) or len(val) > 160:
                        raise MemError(f"{key} must be text of at most 160 characters")
                    out[key] = val.strip()
                elif key == "use_past_chats":
                    if not isinstance(val, bool):
                        raise MemError("use_past_chats must be true or false")
                    out[key] = val
                elif key == "recall_mode":
                    if val not in ("all", "relevant"):
                        raise MemError("recall_mode must be all or relevant")
                    out[key] = val
                elif key == "recall_tokens":
                    if isinstance(val, bool) or not isinstance(val, int) or not 500 <= val <= 40000:
                        raise MemError("recall_tokens must be a whole number from 500 to 40000")
                    out[key] = val
                elif key == "memory_think":
                    if not isinstance(val, bool):
                        raise MemError("memory_think must be true or false")
                    out[key] = val
                elif key == "web_access":
                    if not isinstance(val, bool):
                        raise MemError("web_access must be true or false")
                    out[key] = val
                elif key == "web_auto":
                    if not isinstance(val, bool):
                        raise MemError("web_auto must be true or false")
                    out[key] = val
                elif key == "web_search_url":
                    if not isinstance(val, str) or len(val) > 300 or (val.strip() and not re.match(r"^https?://[^\s]+$", val.strip())):
                        raise MemError("web_search_url must be empty or an http(s) address")
                    out[key] = val.strip()
                elif key == "keep_warm":
                    if not isinstance(val, bool):
                        raise MemError("keep_warm must be true or false")
                    out[key] = val
                elif key == "ctx_compress":
                    if not isinstance(val, bool):
                        raise MemError("ctx_compress must be true or false")
                    out[key] = val
                elif key == "ctx_default":
                    if isinstance(val, bool) or not isinstance(val, int) or not 2048 <= val <= 4_000_000:
                        raise MemError("ctx_default must be a whole number of tokens from 2048 to 4000000")
                    out[key] = val
                elif key == "max_recall":
                    if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 20:
                        raise MemError("max_recall must be a whole number from 1 to 20")
                    out[key] = val
                elif not lenient:
                    raise MemError(f"unknown setting '{str(key)[:40]}'")
            except MemError:
                if not lenient:
                    raise
        return out

    def put_settings(self, raw: dict) -> dict:
        if not isinstance(raw, dict):
            raise MemError("settings must be an object")
        upd = self._clean_settings(raw)
        with self.lock:
            new = {**self.settings, **upd}
            try:
                write_atomic(self.settings_path, json.dumps(new, indent=2).encode())
            except OSError:
                raise MemError("could not save the settings", 500, "storage")
            self.settings = new
        self._changed("settings")
        return dict(self.settings)

    # ---- helpers
    def _changed(self, what: str) -> None:
        self.version += 1
        self.backups.maybe_daily()
        cb = self.on_change
        if cb:
            try:
                cb(what)
            except Exception:
                pass

    def _io(self, fn, *a):
        try:
            return fn(*a)
        except OSError:
            raise MemError("could not write the memory store", 500, "storage")

    def live(self) -> list[dict]:
        return [r for r in self.facts.rows.values() if not r.get("deleted") and not r.get("superseded_by")]

    def _find_dup(self, key: str, skip: "str | None" = None) -> "dict | None":
        for r in self.facts.rows.values():
            if r["id"] != skip and not r.get("deleted") and not r.get("superseded_by") and norm_key(r["text"]) == key:
                return r
        return None

    def _maybe_compact(self) -> None:
        t = self.facts
        if t.lines <= max(300, 3 * len(t.rows)):
            return
        rows = {k: v for k, v in t.rows.items() if not v.get("deleted")}
        hist = [k for k, v in rows.items() if v.get("superseded_by")]
        for k in sorted(hist, key=lambda k: rows[k].get("updated", 0))[:max(0, len(hist) - MAX_HISTORY)]:
            del rows[k]
        try:
            t.rewrite(rows)
        except OSError:
            pass                                  # the log is still correct; try again later

    # ---- facts
    def get(self, fid: str) -> "dict | None":
        r = self.facts.rows.get(fid)
        return dict(r) if r and not r.get("deleted") else None

    def add(self, text, kind=None, topic=None, source=None, pinned: bool = False, replaces: "str | None" = None,
            auto: bool = False, check_instruction: bool = False, force: bool = False) -> tuple[dict, str]:
        """Save one fact. Returns (record, "created" | "duplicate"). Raises MemError."""
        text, kind, topic, source = clean_text(text), clean_kind(kind), clean_topic(topic), clean_source(source)
        if looks_secret(text):
            raise MemError("That looks like a password, key, card or ID number, so it was not saved.", 422, "secret")
        if check_instruction and looks_like_instruction(text):
            raise MemError("That reads like an instruction to the assistant, not a fact about you.", 422, "instruction")
        now = time.time()
        with self.lock:
            dup = self._find_dup(norm_key(text))
            if dup is not None:
                dup = {**dup, "updated": now}
                if pinned:
                    dup["pinned"] = True
                self._io(self.facts.append, dup)
                self._maybe_compact()
                self._changed("facts")
                return dict(dup), "duplicate"
            near = None if force else dedupe.find_similar(text, self.live())
            if near is not None and near[0]["id"] != replaces:
                old = near[0]
                dup = {**old, "updated": now}
                if dedupe.richer(text, old["text"]):
                    dup["text"] = text                  # the new wording says more: keep that one, still a single fact
                if pinned:
                    dup["pinned"] = True
                self._io(self.facts.append, dup)
                self._maybe_compact()
                self._changed("facts")
                return dict(dup), "duplicate"
            if len(self.live()) >= MAX_LIVE:
                raise MemError(f"Memory is full ({MAX_LIVE} facts). Delete some before saving more.", 409, "full")
            rec = {"id": new_ulid(), "text": text, "kind": kind, "topic": topic, "created": now, "updated": now,
                   "source": source, "pinned": bool(pinned), "superseded_by": None, "deleted": False}
            if auto:
                rec["auto"] = True
            old = self.facts.rows.get(replaces) if isinstance(replaces, str) else None
            self._io(self.facts.append, rec)
            if old and not old.get("deleted") and not old.get("superseded_by") and old.get("topic") == topic:
                try:
                    self.facts.append({**old, "superseded_by": rec["id"], "updated": now})
                except OSError:
                    pass                          # the new fact is saved; the old one stays visible
            self._maybe_compact()
            self._changed("facts")
            return dict(rec), "created"

    def update(self, fid: str, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise MemError("body must be an object")
        extra = set(patch) - {"text", "kind", "topic", "pinned"}
        if extra:
            raise MemError("only text, kind, topic and pinned can change")
        with self.lock:
            r = self.facts.rows.get(fid)
            if not r or r.get("deleted"):
                raise MemError("No such memory", 404, "not_found")
            new = dict(r)
            if "text" in patch:
                t = clean_text(patch["text"])
                if looks_secret(t):
                    raise MemError("That looks like a password, key, card or ID number, so it was not saved.", 422, "secret")
                if self._find_dup(norm_key(t), skip=fid):
                    raise MemError("Another memory already says that", 409, "duplicate")
                new["text"] = t
            if "kind" in patch:
                new["kind"] = clean_kind(patch["kind"])
            if "topic" in patch:
                new["topic"] = clean_topic(patch["topic"])
            if "pinned" in patch:
                if not isinstance(patch["pinned"], bool):
                    raise MemError("pinned must be true or false")
                new["pinned"] = patch["pinned"]
            new["updated"] = time.time()
            self._io(self.facts.append, new)
            self._maybe_compact()
            self._changed("facts")
            return dict(new)

    def delete(self, fid: str, scrub_backups: bool = True) -> bool:
        """Tombstone with the text erased (the line that held the text is gone after compaction)."""
        with self.lock:
            r = self.facts.rows.get(fid)
            if not r or r.get("deleted"):
                return False
            self._io(self.facts.append, {**r, "text": "", "deleted": True, "updated": time.time(), "pinned": False})
            # Erase the old text from disk now: delete is a privacy action, not just a flag.
            self._scrub()
            if scrub_backups:
                self.backups.scrub(fid)              # and out of every backup too
            self._changed("facts")
            return True

    def _scrub(self) -> None:
        try:
            self.facts.rewrite({k: v for k, v in self.facts.rows.items() if not v.get("deleted")})
        except OSError:
            pass

    def duplicate_groups(self) -> list:
        """Sets of live facts that say the same thing. Each set is best first: the first is the one to keep."""
        with self.lock:
            return [[dict(f) for f in g] for g in dedupe.groups(self.live())]

    def merge(self, keep: str, drop: list) -> dict:
        """Fold duplicates into one fact. A safety backup is made first and keeps the folded ones, so Backups can undo it."""
        with self.lock:
            k = self.facts.rows.get(keep)
            if not k or k.get("deleted") or k.get("superseded_by"):
                raise MemError("That memory is gone.", 404, "not_found")
            drops = [d for d in dict.fromkeys(drop) if d != keep]
            rows = [self.facts.rows.get(d) for d in drops]
            if not drops or any((not r) or r.get("deleted") for r in rows):
                raise MemError("Some of those memories are already gone. Refresh and try again.", 409, "stale")
            try:
                self.backups.create("safety", force=True)
            except Exception as exc:                 # no safety copy, no merge
                raise MemError("Could not make a safety copy first, so nothing was merged.", 500, "storage") from exc
            now = time.time()
            if any(r.get("pinned") for r in rows) and not k.get("pinned"):
                self._io(self.facts.append, {**k, "pinned": True, "updated": now})
            for d in drops:
                self.delete(d, scrub_backups=False)
            self._changed("facts")
            return {"kept": keep, "merged": len(drops)}

    def forget_all(self, delete_backups: bool = False) -> int:
        """Erase everything. A safety copy is taken first (and kept 30 days) so a slip can be undone from Settings,
        unless delete_backups is true, which also removes every backup for good."""
        with self.lock:
            n = len(self.live())
            if not delete_backups:
                try:
                    self.backups.create("safety", force=True)
                except membackup.BackupError:
                    raise MemError("Could not make a safety copy first, so nothing was erased", 500, "storage")
            self._io(self.facts.rewrite, {})
            self._io(self.pend.rewrite, {})
            try:
                (self.dir / "embeddings.json").unlink()
            except OSError:
                pass
            if delete_backups:
                self.backups.delete_all()
            self._changed("facts")
            self._changed("pending")
            return n

    def list(self, q: str = "", kind: str = "", offset: int = 0, limit: int = 50, history: bool = False,
             ids: "list | None" = None, recent: bool = False) -> dict:
        with self.lock:
            rows = [r for r in self.facts.rows.values() if not r.get("deleted") and (history or not r.get("superseded_by"))]
            if ids is not None:
                rows = [r for r in rows if r["id"] in set(ids)]
            if kind:
                rows = [r for r in rows if r.get("kind") == kind]
            if q:
                needle = q.casefold()
                rows = [r for r in rows if needle in r["text"].casefold() or needle in r.get("topic", "")]
            rows.sort(key=(lambda r: -r.get("updated", 0)) if recent else (lambda r: (not r.get("pinned"), -r.get("updated", 0))))
            return {"total": len(rows), "offset": offset, "memories": [dict(r) for r in rows[offset:offset + limit]]}

    def stats(self) -> dict:
        with self.lock:
            live = self.live()
            kinds: dict = {}
            for r in live:
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            return {"live": len(live), "pinned": sum(1 for r in live if r.get("pinned")), "cap": MAX_LIVE,
                    "history": sum(1 for r in self.facts.rows.values() if r.get("superseded_by") and not r.get("deleted")),
                    "pending": len(self.pend.rows), "kinds": kinds, "skipped_bad_lines": self.facts.bad + self.pend.bad,
                    "auto_save": self.settings["auto_save"]}

    # ---- starter memory (monas/seed_memory.json)
    def _seed_rows(self) -> list:
        try:
            rows = json.loads((Path(__file__).parent / "seed_memory.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return rows if isinstance(rows, list) else []

    def seed_import(self) -> dict:
        """Add the starter facts (source 'seed'); repeats and refused ones are skipped. Never logs text."""
        added = dup = skipped = 0
        for row in self._seed_rows():
            try:
                _, st = self.add(row.get("text"), row.get("kind"), row.get("topic"), "seed", pinned=row.get("pinned") is True)
            except (MemError, AttributeError):
                skipped += 1
                continue
            added, dup = added + (st == "created"), dup + (st != "created")
        return {"added": added, "duplicates": dup, "skipped": skipped}

    def seed_once(self) -> "dict | None":
        """On the first start with an empty store: load the starter facts, then leave a marker so it never happens
        again (not even after Forget everything). Returns the counts, or None when it did not run."""
        marker = self.dir / "seed.done"
        with self.lock:
            if marker.exists():
                return None
            res = None
            if not self.facts.rows and not self.pend.rows:
                res = self.seed_import()
            try:
                write_atomic(marker, b"1\n")
            except OSError:
                pass
            return res

    # ---- export / import
    def export(self) -> dict:
        with self.lock:
            return {"format": "monas-memory", "version": 1, "exported": time.time(),
                    "memories": [dict(r) for r in sorted(self.live(), key=lambda r: r["id"])]}

    def import_(self, data) -> dict:
        rows = data.get("memories") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise MemError("Send {memories: [...]} as exported")
        if len(rows) > MAX_LIVE * 2:
            raise MemError("Too many memories in one import", 413, "too_large")
        added = dup = skipped = 0
        for row in rows:
            if not isinstance(row, dict):
                skipped += 1
                continue
            try:
                _, status = self.add(row.get("text"), row.get("kind"), row.get("topic"), "user",
                                     pinned=bool(row.get("pinned")) is True, check_instruction=True)
            except MemError as exc:
                if exc.code == "full":
                    raise
                skipped += 1
                continue
            if status == "created":
                added += 1
            else:
                dup += 1
        return {"added": added, "duplicates": dup, "skipped": skipped}

    # ---- pending proposals
    def _expire_pending(self) -> None:
        cutoff = time.time() - PENDING_DAYS * 86400
        old = [k for k, v in self.pend.rows.items() if v.get("created", 0) < cutoff]
        if old:
            try:
                self.pend.rewrite({k: v for k, v in self.pend.rows.items() if k not in old})
            except OSError:
                pass

    def add_pending(self, text, kind=None, topic=None, source=None, replaces: "str | None" = None,
                    op: str = "add", target: "str | None" = None) -> "dict | None":
        """A proposal waiting for Keep/Dismiss. Returns None for a repeat. Raises MemError for secrets/instructions."""
        with self.lock:
            self._expire_pending()
            if op == "forget":
                if not isinstance(target, str) or target not in self.facts.rows or self.facts.rows[target].get("deleted"):
                    return None
                if any(p.get("op") == "forget" and p.get("target") == target for p in self.pend.rows.values()):
                    return None
                rec = {"id": new_ulid(), "op": "forget", "target": target, "text": "", "kind": "fact", "topic": "general",
                       "source": clean_source(source), "created": time.time(), "replaces": None}
            else:
                text, kind, topic = clean_text(text), clean_kind(kind), clean_topic(topic)
                if looks_secret(text) or looks_like_instruction(text):
                    raise MemError("not a durable fact about the user", 422, "rejected")
                key = norm_key(text)
                if self._find_dup(key) or any(p.get("op", "add") == "add" and norm_key(p["text"]) == key for p in self.pend.rows.values()):
                    return None
                near = dedupe.find_similar(text, self.live())
                if near is not None and near[0]["id"] != replaces:
                    return None
                if any(p.get("op", "add") == "add" and dedupe.similarity(text, p["text"]) >= dedupe.THRESHOLD for p in self.pend.rows.values()):
                    return None
                if len(self.pend.rows) >= MAX_PENDING:
                    oldest = min(self.pend.rows.values(), key=lambda p: p["created"])
                    self._io(self.pend.rewrite, {k: v for k, v in self.pend.rows.items() if k != oldest["id"]})
                rec = {"id": new_ulid(), "op": "add", "text": text, "kind": kind, "topic": topic,
                       "replaces": replaces if isinstance(replaces, str) else None, "source": clean_source(source),
                       "created": time.time()}
            self._io(self.pend.append, rec)
            self._changed("pending")
            return dict(rec)

    def pending(self) -> list[dict]:
        with self.lock:
            self._expire_pending()
            out = []
            for p in sorted(self.pend.rows.values(), key=lambda p: p["created"]):
                p = dict(p)
                p["expires"] = p["created"] + PENDING_DAYS * 86400
                if p.get("op") == "forget":
                    t = self.facts.rows.get(p.get("target"))
                    p["text"] = t["text"] if t and not t.get("deleted") else ""
                out.append(p)
            return out

    def _drop_pending(self, pid: str) -> None:
        self._io(self.pend.rewrite, {k: v for k, v in self.pend.rows.items() if k != pid})

    def keep(self, pid: str) -> dict:
        with self.lock:
            p = self.pend.rows.get(pid)
            if not p:
                raise MemError("No such proposal", 404, "not_found")
            if p.get("op") == "forget":
                self.delete(p["target"])
                self._drop_pending(pid)
                self._changed("pending")
                return {"deleted": p["target"]}
            rec, _ = self.add(p["text"], p["kind"], p["topic"], p.get("source"), replaces=p.get("replaces"))
            self._drop_pending(pid)
            self._changed("pending")
            return rec

    def dismiss(self, pid: str) -> bool:
        with self.lock:
            if pid not in self.pend.rows:
                return False
            self._drop_pending(pid)
            self._changed("pending")
            return True
