"""Chat store: the hub keeps every chat so each of your devices shows the same thing.

One append-only JSONL file per channel under <data>/chat (owner-only). Each line is the full
record of one message; the latest line for an id wins. A global revision counter (`rev`) goes up
on every change, so a device can ask "what changed since N". Deleting leaves a tombstone.
Same-field races use last-write-wins by arrival at the hub; see the rules on each method.
Only this module knows the file layout. Everything here runs on the event loop thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Callable

from .blobs import BLOB_ID_RE, MAX_IMAGES, BlobStore
from .hub import MAX_CHANNEL, check_channel_name, write_private

ALL = "_all"                       # channel id for the "no channel" chat (channel "")
MAX_CONTENT = 256 * 1024           # bytes of content, and again of reasoning, per message
MAX_BODY = 1024 * 1024             # bytes of request body
MAX_MESSAGES = 5000                # live (not deleted) messages per channel
MAX_PREFS = 8 * 1024               # bytes of synced settings
TOMBSTONE_DAYS = 30
SYNCED_PREFS = ("model", "local", "think", "favs")   # channel, wi, token stay on each device
MAX_CTX_TITLE = 120                # characters in the title of a pinned context
MAX_FAVS = 64                      # favourite models (ids) kept in the "favs" setting
MAX_FAV_ID = 160                   # characters in one favourite model id
MAX_FAVS_BYTES = 5 * 1024          # bytes of the stored favs list
STATUSES = ("done", "streaming", "failed")
ROLES = ("user", "assistant")
ID_RE = re.compile(r"^[0-9A-Za-z_-]{8,64}$")
LEGACY_RE = re.compile(r"^L[0-9a-f]{24}$")
_SURROGATES = re.compile("[\ud800-\udfff]")
_RESERVED = {"con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "lpt1", "lpt2", "lpt3", "lpt4"}


class ChatError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message

    @property
    def kind(self) -> str:
        return {404: "not_found", 409: "busy", 413: "too_large"}.get(self.status, "bad_request")


def norm_channel(ch) -> str:
    """The stored id of a channel. '' and '_all' are the same chat."""
    if ch is None:
        ch = ""
    if not isinstance(ch, str):
        raise ChatError(400, "channel must be a text value")
    try:
        ch = check_channel_name(ch)
    except ValueError as exc:   # the same rule the hub applies when a channel is created
        raise ChatError(400, str(exc))
    return ALL if ch in ("", ALL) else ch


def check_id(mid) -> str:
    if not isinstance(mid, str) or not ID_RE.match(mid):
        raise ChatError(400, "Message id must be 8 to 64 letters, digits, - or _")
    return mid


def _filename(ch: str) -> str:
    """Safe on any filesystem, including case-insensitive ones: only a-z 0-9 _ - stay as they are."""
    enc = "".join(c if c in "abcdefghijklmnopqrstuvwxyz0123456789_-" else "".join(f"~{b:02x}" for b in c.encode("utf-8"))
                  for c in ch)
    if len(enc) > 200:   # keep under file-name limits (older names were at most 192 long, so they keep their file); "~~" never occurs in an encoded name, so this cannot collide
        enc = enc[:120] + "~~" + hashlib.sha256(ch.encode("utf-8")).hexdigest()[:40]
    if enc in _RESERVED:
        enc = "~" + enc
    return enc + ".jsonl"


def utf16_len(s: str) -> int:
    """Length as JavaScript counts it, so a browser can compare it with its own string length."""
    return len(s.encode("utf-16-le")) // 2


def legacy_id(channel: str, role: str, content: str, occurrence: int) -> str:
    return "L" + hashlib.sha1(f"{channel}|{role}|{content}|{occurrence}".encode("utf-8")).hexdigest()[:24]


def sse_event(event: str, data, rev: "int | None" = None) -> str:
    head = f"id: {rev}\n" if rev is not None else ""
    return f"{head}event: {event}\ndata: {dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _reject_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def loads(raw) -> object:
    """json.loads that refuses NaN, Infinity and -Infinity."""
    return json.loads(raw, parse_constant=_reject_constant)


def dumps(obj, **kw) -> str:
    return json.dumps(obj, allow_nan=False, **kw)


def scrub(s: str) -> str:
    """Replace lone UTF-16 surrogates (which cannot be stored or sent) with U+FFFD."""
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return _SURROGATES.sub("\ufffd", s)


def wellformed(v, depth: int = 0) -> bool:
    """True if every string (and key) in a JSON value can be written as UTF-8 and every number is finite."""
    if depth > 32:
        return False
    if isinstance(v, str):
        try:
            v.encode("utf-8")
            return True
        except UnicodeEncodeError:
            return False
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and wellformed(k, depth + 1) and wellformed(x, depth + 1) for k, x in v.items())
    if isinstance(v, list):
        return all(wellformed(x, depth + 1) for x in v)
    return v is None or isinstance(v, (bool, int))


def check_wellformed(v, what: str) -> None:
    if not wellformed(v):
        raise ChatError(400, f"{what} has text that cannot be stored (a lone surrogate) or a number that is not finite")


def clean_favs(v) -> str:
    """The favourite models setting: a JSON list of model ids (or an already-parsed list), stored in canonical form.

    At most MAX_FAVS ids of up to MAX_FAV_ID characters each; duplicates are dropped, anything else is a 400.
    """
    if isinstance(v, str):
        try:
            v = loads(v) if v.strip() else []
        except ValueError:
            raise ChatError(400, "favs must be a JSON list of model ids")
    if not isinstance(v, list):
        raise ChatError(400, "favs must be a JSON list of model ids")
    out: list = []
    for item in v:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_FAV_ID or not wellformed(item):
            raise ChatError(400, "favs must be a list of model ids (text, up to %d characters)" % MAX_FAV_ID)
        if item not in out:
            out.append(item)
    if len(out) > MAX_FAVS:
        raise ChatError(400, f"favs holds at most {MAX_FAVS} models")
    text = dumps(out)
    if len(text.encode("utf-8")) > MAX_FAVS_BYTES:
        raise ChatError(413, "favs is too large")
    return text


def clean_images(v) -> list:
    """The image ids of a stored record: a list of at most 4 well-formed ids (anything else is dropped)."""
    if not isinstance(v, list):
        return []
    return [i for i in v if isinstance(i, str) and BLOB_ID_RE.match(i)][:MAX_IMAGES]


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _tidy(x: float):
    return int(x) if float(x).is_integer() else x


@dataclass
class _Chan:
    msgs: dict = field(default_factory=dict)
    max_seq: float = 0
    lines: int = 0


@dataclass(eq=False)
class Subscriber:
    queue: asyncio.Queue
    dropped: bool = False


class ChatStore:
    def __init__(self, root: Path, queue_size: int = 1000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        self.blobs = BlobStore(self.root / "blobs")
        self.rev = 0
        self.chans: dict[str, _Chan] = {}
        self.prefs: dict = {"rev": 0, "values": {}}
        self.ctx: dict[str, dict] = {}   # channel id -> {doc, title, rev}; doc None = removed (kept so other devices learn of it)
        self.subs: set[Subscriber] = set()
        self.queue_size = queue_size
        self.heartbeat = 15.0
        self.flush_every = 1.0
        self.compact_min = 50
        self.now: Callable[[], float] = time.time
        self._gen: dict = {}
        self.on_emit = None      # optional callable(message): the search index keeps itself current through this
        self._after: dict = {}   # (channel, question id) -> reply id, while the reply is waiting for its question to arrive
        self._load()
        self._fail_leftovers()

    # ---- loading --------------------------------------------------------
    def _path(self, ch: str) -> Path:
        return self.root / _filename(ch)

    def _load(self) -> None:
        try:
            self.rev = int(loads((self.root / "meta.json").read_text()).get("rev", 0))
        except (OSError, ValueError, TypeError, AttributeError):
            self.rev = 0
        try:
            p = loads((self.root / "prefs.json").read_text())
            if isinstance(p, dict) and isinstance(p.get("values"), dict):
                vals = {k: v for k, v in p["values"].items()
                        if k in SYNCED_PREFS and isinstance(v, dict) and isinstance(v.get("v"), str) and wellformed(v["v"])
                        and _num(v.get("rev"))}
                self.prefs = {"rev": int(p.get("rev") or 0), "values": vals}
        except (OSError, ValueError, TypeError):
            pass
        try:
            c = loads((self.root / "ctx.json").read_text())
            if isinstance(c, dict):
                for k, v in c.items():
                    if isinstance(k, str) and isinstance(v, dict) and _num(v.get("rev")) and (v.get("doc") is None or ID_RE.match(str(v.get("doc")))):
                        self.ctx[k] = {"doc": v.get("doc"), "title": str(v.get("title") or "")[:MAX_CTX_TITLE], "rev": int(v["rev"])}
        except (OSError, ValueError, TypeError, RecursionError):
            pass
        self.rev = max([self.rev] + [c["rev"] for c in self.ctx.values()])
        for f in sorted(self.root.glob("*.jsonl")):
            try:
                raw = f.read_bytes()
            except OSError:
                continue
            if raw and not raw.endswith(b"\n"):  # torn last line: end it so the next append starts clean
                try:
                    self._write_raw(f, b"\n", False)
                except OSError:
                    pass
            lines, owner = 0, None
            for part in raw.split(b"\n"):
                if not part.strip():
                    continue
                lines += 1
                try:
                    rec = loads(part)
                except (ValueError, RecursionError):
                    continue
                if not (isinstance(rec, dict) and wellformed(rec) and isinstance(rec.get("id"), str) and isinstance(rec.get("channel"), str)
                        and rec.get("role") in ROLES and _num(rec.get("seq")) and _num(rec.get("rev"))):
                    continue
                owner = rec["channel"]
                cs = self.chans.setdefault(owner, _Chan())
                cs.msgs[rec["id"]] = self._full(rec)
                cs.max_seq = max(cs.max_seq, rec["seq"])
                self.rev = max(self.rev, int(rec["rev"]))
            if owner is not None:
                self.chans[owner].lines += lines
        self.rev = max(self.rev, int(self.prefs["rev"]))

    @staticmethod
    def _full(rec: dict) -> dict:
        """Fill in any missing field so every record has the same shape."""
        out = {"id": rec["id"], "channel": rec["channel"], "role": rec["role"],
               "content": rec.get("content") if isinstance(rec.get("content"), str) else "",
               "reasoning": rec.get("reasoning") if isinstance(rec.get("reasoning"), str) else "",
               "seq": _tidy(rec["seq"]), "rev": int(rec["rev"]),
               "ts": rec["ts"] if _num(rec.get("ts")) else 0,
               "status": rec.get("status") if rec.get("status") in STATUSES else "done",
               "sent": bool(rec.get("sent", True)), "seen": bool(rec.get("seen", False)),
               "tps": rec["tps"] if _num(rec.get("tps")) else None,
               "timings": rec["timings"] if isinstance(rec.get("timings"), dict) and wellformed(rec["timings"]) else {},
               "react": rec["react"] if isinstance(rec.get("react"), str) and rec["react"] else None,
               "error": rec["error"] if isinstance(rec.get("error"), str) else None,
               "device": rec["device"] if isinstance(rec.get("device"), str) else "",
               "deleted": bool(rec.get("deleted", False)), "legacy": bool(rec.get("legacy", False)),
               "images": clean_images(rec.get("images"))}
        if out["deleted"]:
            out["images"] = []
            out["dts"] = rec["dts"] if _num(rec.get("dts")) else 0
        return out

    def _fail_leftovers(self) -> None:
        """A reply that was still streaming when the hub stopped cannot finish."""
        for ch, cs in self.chans.items():
            for m in cs.msgs.values():
                if m["status"] == "streaming" and not m["deleted"]:
                    try:
                        self._update(ch, m, status="failed", error=m["error"] or "The hub restarted before this reply finished")
                    except OSError:
                        m["status"] = "failed"   # cannot write now; the next start tries again
        self._commit()

    # ---- files ----------------------------------------------------------
    @staticmethod
    def _write_raw(path: Path, data: bytes, durable: bool) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            if durable:
                os.fsync(fd)
        finally:
            os.close(fd)

    def _append(self, ch: str, rec: dict, durable: bool, add: bool = False) -> None:
        """Write one line. With add=True the record also enters memory, but only after the write worked."""
        cs = self.chans[ch]
        self._write_raw(self._path(ch), (dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"), durable)
        if add:
            cs.msgs[rec["id"]] = rec
            cs.max_seq = max(cs.max_seq, rec["seq"])
        cs.lines += 1
        if cs.lines > max(self.compact_min, 3 * len(cs.msgs)):
            self.compact(ch)

    def compact(self, ch: str) -> None:
        """Rewrite the channel file with one line per message. Old tombstones are dropped."""
        cs = self.chans.get(ch)
        if cs is None:
            return
        cutoff = self.now() - TOMBSTONE_DAYS * 86400
        for mid in [i for i, m in cs.msgs.items() if m["deleted"] and m.get("dts", 0) < cutoff and mid_not_busy(self, ch, i)]:
            del cs.msgs[mid]
        ordered = sorted(cs.msgs.values(), key=lambda m: (m["seq"], m["rev"]))
        write_private(self._path(ch), "".join(dumps(m, ensure_ascii=False, separators=(",", ":")) + "\n" for m in ordered))
        cs.lines = len(ordered)

    def _bump(self) -> int:
        self.rev += 1
        return self.rev

    def _update(self, ch: str, m: dict, durable: bool = True, **changes) -> None:
        """Change a stored message: write the new version first, and touch memory and rev only if that worked."""
        new = {**m, **changes, "rev": self.rev + 1}
        self._append(ch, new, durable)
        self.rev = new["rev"]
        m.update(new)
        self._emit(m)

    def _commit(self) -> None:
        write_private(self.root / "meta.json", dumps({"rev": self.rev}))

    def _chan(self, ch: str) -> _Chan:
        return self.chans.setdefault(ch, _Chan())

    # ---- publish --------------------------------------------------------
    def _publish(self, rev: "int | None", text: str) -> None:
        for sub in list(self.subs):
            try:
                sub.queue.put_nowait((rev, text))
            except asyncio.QueueFull:
                sub.dropped = True
                self.subs.discard(sub)

    def _emit(self, m: dict) -> None:
        cb = self.on_emit
        if cb is not None:
            try:
                cb(m)
            except Exception:
                pass
        self._publish(m["rev"], sse_event("msg", m, m["rev"]))

    def subscribe(self) -> Subscriber:
        sub = Subscriber(asyncio.Queue(maxsize=self.queue_size))
        self.subs.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self.subs.discard(sub)

    # ---- reading --------------------------------------------------------
    def get(self, ch: str, mid: str) -> "dict | None":
        cs = self.chans.get(ch)
        return cs.msgs.get(mid) if cs else None

    def messages(self, ch: str, before_seq=None, limit: int = 200) -> dict:
        cs = self.chans.get(ch)
        live = sorted((m for m in (cs.msgs.values() if cs else ()) if not m["deleted"]), key=lambda m: m["seq"])
        if before_seq is not None:
            live = [m for m in live if m["seq"] < before_seq]
        page = live[-limit:]
        return {"channel": ch, "more": len(live) > len(page), "msgs": page}

    def changes(self, since: int = 0, limit: int = 500) -> dict:
        if since > self.rev:   # the device remembers a newer hub than this one (restored or wiped): start over
            return {"rev": self.rev, "more": False, "msgs": [], "prefs": self.prefs, "ctx": self.ctx_since(0), "reset": True}
        if since > 0:
            hits = [] if since >= self.rev else [m for cs in self.chans.values() for m in cs.msgs.values() if m["rev"] > since]
        else:  # a new device: the latest 200 of each channel, no tombstones
            hits = []
            for cs in self.chans.values():
                live = sorted((m for m in cs.msgs.values() if not m["deleted"]), key=lambda m: m["seq"])
                hits.extend(live[-200:])
        hits.sort(key=lambda m: m["rev"])
        more = len(hits) > limit
        hits = hits[:limit]
        return {"rev": hits[-1]["rev"] if more else self.rev, "more": more, "msgs": hits, "prefs": self.prefs,
                "ctx": self.ctx_since(since)}

    # ---- writing messages -----------------------------------------------
    def _check_new(self, ch: str, body: dict) -> dict:
        """Validate the fields of a new message. Unknown fields are ignored."""
        role = body.get("role")
        if role not in ROLES:
            raise ChatError(400, "role must be user or assistant")
        out = {"role": role}
        for key in ("content", "reasoning"):
            v = body.get(key, "")
            if not isinstance(v, str):
                raise ChatError(400, f"{key} must be text")
            check_wellformed(v, key)
            if len(v.encode("utf-8")) > MAX_CONTENT:
                raise ChatError(413, f"{key} is over {MAX_CONTENT // 1024} KB")
            out[key] = v
        status = body.get("status", "done")
        if status not in STATUSES:
            raise ChatError(400, "status must be done, streaming or failed")
        out["status"] = status
        for key, default in (("sent", True), ("seen", False), ("deleted", False), ("legacy", False)):
            v = body.get(key, default)
            if not isinstance(v, bool):
                raise ChatError(400, f"{key} must be true or false")
            out[key] = v
        out["images"] = self._check_images(role, body.get("images"))
        out["tps"] = self._check_tps(body.get("tps"))
        out["react"] = self._check_react(body.get("react"))
        t = body.get("timings")  # checked just below
        if t is not None and not isinstance(t, dict):
            raise ChatError(400, "timings must be a small object")
        if t is not None:
            check_wellformed(t, "timings")
            if len(dumps(t)) > 8192:
                raise ChatError(413, "timings must be a small object")
        out["timings"] = t or {}
        err = body.get("error")
        if err is not None and not isinstance(err, str):
            raise ChatError(400, "error must be text or null")
        check_wellformed(err, "error")
        out["error"] = err[:2000] if err else None
        dev = body.get("device", "")
        if not isinstance(dev, str):
            raise ChatError(400, "device must be text")
        check_wellformed(dev, "device")
        out["device"] = dev[:64]
        ts = body.get("ts")
        out["ts"] = ts if _num(ts) and ts > 0 else self.now()
        return out

    def _check_images(self, role: str, v) -> list:
        """images: up to 4 blob ids (64 lowercase hex), each already uploaded. Only user messages carry pictures."""
        if v is None or v == []:
            return []
        if not isinstance(v, list) or len(v) > MAX_IMAGES:
            raise ChatError(400, f"images must be a list of at most {MAX_IMAGES} image ids")
        if role != "user":
            raise ChatError(400, "Only a user message can carry images")
        for i in v:
            if not isinstance(i, str) or not BLOB_ID_RE.match(i):
                raise ChatError(400, "Each image id must be 64 lowercase hex characters")
            if not self.blobs.exists(i):
                raise ChatError(400, "An image in this message has not been uploaded yet")
        return list(v)

    @staticmethod
    def _check_tps(v):
        if v is None:
            return None
        if not _num(v) or v < 0:
            raise ChatError(400, "tps must be a number or null")
        return v

    @staticmethod
    def _check_react(v):
        if v is None or v == "":
            return None
        if not isinstance(v, str) or len(v) > 32:
            raise ChatError(400, "react must be short text or null")
        check_wellformed(v, "react")
        return v

    def _live_count(self, cs: _Chan) -> int:
        return sum(1 for m in cs.msgs.values() if not m["deleted"])

    def _create(self, ch: str, mid: str, fields: dict, seq=None, durable: bool = True) -> dict:
        cs = self._chan(ch)
        if self._live_count(cs) >= MAX_MESSAGES:
            raise ChatError(413, f"This channel already has {MAX_MESSAGES} messages")
        m = {"id": mid, "channel": ch, "seq": _tidy(seq) if seq is not None else int(math.floor(cs.max_seq)) + 1,
             "rev": self.rev + 1, **{k: fields[k] for k in
             ("role", "content", "reasoning", "ts", "status", "sent", "seen", "tps", "timings", "react", "error", "device", "deleted", "legacy")},
             "images": fields.get("images", [])}
        # keep the documented key order
        m = {k: m[k] for k in ("id", "channel", "role", "content", "reasoning", "seq", "rev", "ts", "status", "sent", "seen",
                               "tps", "timings", "react", "error", "device", "deleted", "legacy", "images")}
        if m["deleted"]:
            m["content"], m["reasoning"], m["images"], m["dts"] = "", "", [], self.now()
        self._append(ch, m, durable, add=True)   # a failed write raises here and leaves no message and no rev behind
        self.rev = m["rev"]
        self._emit(m)
        return m

    def _tombstone(self, ch: str, m: dict) -> None:
        self._update(ch, m, deleted=True, content="", reasoning="", images=[], dts=self.now())

    def put(self, ch: str, mid: str, body: dict) -> "tuple[dict, bool]":
        """Create or update one message. Returns (message, created).

        A new message is stored as sent. An existing one keeps its role, content, reasoning, ts and status
        (so a replayed or stale PUT cannot overwrite a reply or an edit); only seen (false to true), react, tps
        and deleted (true only) can change.
        """
        ch, mid = norm_channel(ch), check_id(mid)
        if not isinstance(body, dict):
            raise ChatError(400, "Body must be a JSON object")
        cur = self.get(ch, mid)
        if cur is None:
            fields = self._check_new(ch, body)
            seq = None
            reply = self.get(ch, self._after.pop((ch, mid), None) or "")
            if reply is not None and not reply["deleted"] and fields["role"] == "user":
                # the answer got here first: slot the question in just above it, so it always reads first
                cs = self._chan(ch)
                below = [x["seq"] for x in cs.msgs.values() if x["seq"] < reply["seq"]]
                seq = ((max(below) if below else reply["seq"] - 1) + reply["seq"]) / 2
            m = self._create(ch, mid, fields, seq=seq)
            self._commit()
            return m, True
        self._merge(ch, cur, body)
        return cur, False

    def _merge(self, ch: str, cur: dict, body: dict) -> bool:
        if cur["deleted"]:
            return False
        for key in ("seen", "deleted"):
            if key in body and not isinstance(body[key], bool):
                raise ChatError(400, f"{key} must be true or false")
        changes: dict = {}
        if body.get("seen") is True and not cur["seen"]:
            changes["seen"] = True
        if "react" in body:
            r = self._check_react(body["react"])
            if r != cur["react"]:
                changes["react"] = r
        if "tps" in body:
            t = self._check_tps(body["tps"])
            if t != cur["tps"]:
                changes["tps"] = t
        # everything is valid now; only here does anything change
        if body.get("deleted") is True:
            self._update(ch, cur, deleted=True, content="", reasoning="", images=[], dts=self.now(), **changes)
            self._commit()
            return True
        if changes:
            self._update(ch, cur, **changes)
            self._commit()
        return bool(changes)

    def patch(self, ch: str, mid: str, body: dict) -> dict:
        ch, mid = norm_channel(ch), check_id(mid)
        if not isinstance(body, dict) or not body:
            raise ChatError(400, "Send at least one of react, seen, tps, deleted")
        extra = set(body) - {"react", "seen", "tps", "deleted"}
        if extra:
            raise ChatError(400, "Only react, seen, tps and deleted can be changed")
        cur = self.get(ch, mid)
        if cur is None:
            raise ChatError(404, "No such message")
        self._merge(ch, cur, body)
        return cur

    def clear(self, ch: str) -> int:
        """Tombstone every live message in a channel. Returns how many."""
        ch = norm_channel(ch)
        cs = self.chans.get(ch)
        n = 0
        for m in sorted((m for m in (cs.msgs.values() if cs else ()) if not m["deleted"]), key=lambda m: m["seq"]):
            self._tombstone(ch, m)
            n += 1
        if n:
            self._commit()
        return n

    # ---- import ---------------------------------------------------------
    def import_threads(self, device: str, threads: dict) -> dict:
        """Merge old per-browser threads. Known ids are skipped; new messages go right after the last
        message of the same thread that was already known, so two devices' copies of one chat collapse
        and different chats are united."""
        imported = skipped = 0
        for raw_ch, items in threads.items():
            ch = norm_channel(raw_ch)
            if not isinstance(items, list):
                raise ChatError(400, "each thread must be a list of messages")
            cs = self._chan(ch)
            seen_occ: dict = {}
            plan: list = []     # (id, fields or None)
            for it in items:
                if not (isinstance(it, dict) and it.get("role") in ROLES and isinstance(it.get("content"), str)
                        and wellformed(it["content"])):
                    skipped += 1
                    continue
                key = (it["role"], it["content"])
                n = seen_occ.get(key, 0)
                seen_occ[key] = n + 1
                mid = it["id"] if isinstance(it.get("id"), str) and LEGACY_RE.match(it["id"]) else legacy_id(ch, it["role"], it["content"], n)
                if mid in cs.msgs:
                    plan.append((mid, None))
                    skipped += 1
                    continue
                try:
                    f = self._check_new(ch, {**it, "status": "failed" if it.get("error") else "done", "device": it.get("device") or device,
                                             "sent": True, "seen": it.get("seen", True), "deleted": False, "legacy": True})
                except ChatError:
                    plan.append((mid, None))
                    skipped += 1
                    continue
                plan.append((mid, f))
            seqs = sorted(m["seq"] for m in cs.msgs.values())
            i = 0
            while i < len(plan):
                if plan[i][1] is None:
                    i += 1
                    continue
                j = i
                while j < len(plan) and plan[j][1] is not None:
                    j += 1
                run = plan[i:j]
                left = next((cs.msgs[plan[k][0]]["seq"] for k in range(i - 1, -1, -1) if plan[k][1] is None), None)
                right = next((cs.msgs[plan[k][0]]["seq"] for k in range(j, len(plan)) if plan[k][1] is None), None)
                if left is not None:
                    lo, hi = left, (seqs[bisect_right(seqs, left)] if bisect_right(seqs, left) < len(seqs) else None)
                elif right is not None:
                    at = bisect_left(seqs, right)
                    lo, hi = (seqs[at - 1] if at > 0 else right - 1), right
                else:
                    lo, hi = (seqs[-1] if seqs else 0), None
                free = MAX_MESSAGES - self._live_count(cs)
                for n, (mid, f) in enumerate(run, 1):
                    if free <= 0:
                        skipped += 1
                        continue
                    seq = lo + n if hi is None else lo + (hi - lo) * n / (len(run) + 1)
                    m = self._create(ch, mid, f, seq=seq)
                    free -= 1
                    imported += 1
                    seqs.insert(bisect_left(seqs, m["seq"]), m["seq"])
                i = j
        self._commit()
        return {"imported": imported, "skipped": skipped, "rev": self.rev}

    # ---- settings -------------------------------------------------------
    def put_prefs(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ChatError(400, "Body must be a JSON object")
        bad = [k for k in body if k not in SYNCED_PREFS]
        if bad:
            raise ChatError(400, f"Only {', '.join(SYNCED_PREFS)} are synced, not {', '.join(sorted(map(str, bad)))}")
        new = {}
        for k, v in body.items():
            if isinstance(v, bool):
                v = "1" if v else "0"
            elif isinstance(v, int):
                v = str(v)
            if k == "favs":
                v = clean_favs(v)
            if not isinstance(v, str):
                raise ChatError(400, f"{k} must be text")
            check_wellformed(v, k)
            new[k] = v
        vals = {k: dict(v) for k, v in self.prefs["values"].items()}
        changed = {k: v for k, v in new.items() if vals.get(k, {}).get("v") != v}
        if not changed:
            return self.prefs
        for k, v in changed.items():
            vals[k] = {"v": v, "rev": self._bump()}
        prefs = {"rev": self.rev, "values": vals}
        if len(dumps(prefs).encode("utf-8")) > MAX_PREFS:
            self.rev -= len(changed)
            raise ChatError(413, "Settings are over 8 KB")
        try:
            write_private(self.root / "prefs.json", dumps(prefs))
        except OSError:
            self.rev -= len(changed)
            raise
        self.prefs = prefs
        self._commit()
        self._publish(self.rev, sse_event("prefs", prefs, self.rev))
        return prefs

    # ---- pinned context: a document (a batch transcript) every device shows on a channel ----
    def ctx_since(self, since: int = 0) -> dict:
        """Pinned contexts newer than `since`. A fresh device (since 0) gets only the live ones; later calls also
        carry removals ({doc: None}) so every device forgets what was unpinned."""
        return {k: dict(v) for k, v in self.ctx.items() if (v["rev"] > since if since > 0 else v["doc"])}

    def get_ctx(self, ch: str) -> "dict | None":
        c = self.ctx.get(norm_channel(ch))
        return dict(c) if c and c["doc"] else None

    def _save_ctx(self) -> None:
        write_private(self.root / "ctx.json", dumps(self.ctx))

    def put_ctx(self, ch: str, body: dict) -> dict:
        ch = norm_channel(ch)
        doc, title = body.get("doc"), body.get("title", "")
        if not isinstance(doc, str) or not ID_RE.match(doc):
            raise ChatError(400, "doc must be the id of a transcript")
        if not isinstance(title, str):
            raise ChatError(400, "title must be text")
        title = scrub(title).strip()[:MAX_CTX_TITLE] or "Transcript"
        cur = self.ctx.get(ch)
        if cur and cur["doc"] == doc and cur["title"] == title:
            return dict(cur)
        new = {"doc": doc, "title": title, "rev": self.rev + 1}
        old, self.ctx[ch] = cur, new
        try:
            self._save_ctx()
        except OSError:
            if old is None:
                del self.ctx[ch]
            else:
                self.ctx[ch] = old
            raise
        self.rev = new["rev"]
        self._commit()
        self._publish(self.rev, sse_event("ctx", {"channel": ch, "ctx": dict(new)}, self.rev))
        return dict(new)

    def del_ctx(self, ch: str) -> bool:
        ch = norm_channel(ch)
        cur = self.ctx.get(ch)
        if not cur or not cur["doc"]:
            return False
        new = {"doc": None, "title": "", "rev": self.rev + 1}
        self.ctx[ch] = new
        try:
            self._save_ctx()
        except OSError:
            self.ctx[ch] = cur
            raise
        self.rev = new["rev"]
        self._commit()
        self._publish(self.rev, sse_event("ctx", {"channel": ch, "ctx": dict(new)}, self.rev))
        return True

    def drop_ctx_for(self, doc: str) -> int:
        """Unpin a document everywhere (it was deleted). Returns how many channels held it."""
        chans = [k for k, v in self.ctx.items() if v["doc"] == doc]
        for k in chans:
            self.del_ctx(k)
        return len(chans)

    def blob_refs(self) -> set:
        """Ids of every picture a chat message names (deleted messages carry none)."""
        return {i for cs in self.chans.values() for m in cs.msgs.values() for i in (m.get("images") or [])}

    def delete_blob(self, blob_id: str) -> str:
        """'deleted', 'missing', or 'in_use' (a chat message shows it)."""
        if not self.blobs.exists(blob_id):
            return "missing"
        if blob_id in self.blob_refs():
            return "in_use"
        return "deleted" if self.blobs.delete(blob_id) else "missing"

    # ---- hub-owned generation -------------------------------------------
    def gen_start(self, ch: str, mid: str, device: str = "", after: "str | None" = None) -> dict:
        """Get the assistant message ready for the hub to write into it.

        `after` is the id of the question this reply answers. If that message has not reached the hub yet,
        the reply is remembered, and the question is placed before it when it does arrive.
        """
        ch, mid = norm_channel(ch), check_id(mid)
        cur = self.get(ch, mid)
        if (ch, mid) in self._gen:
            raise ChatError(409, "This reply is already being written")
        if isinstance(after, str) and ID_RE.match(after) and self.get(ch, after) is None:
            if len(self._after) >= 1000:
                self._after.pop(next(iter(self._after)))
            self._after[(ch, after)] = mid
        if cur is None:
            fields = self._check_new(ch, {"role": "assistant", "status": "streaming", "sent": True, "device": device})
            m = self._create(ch, mid, fields)
        else:
            if cur["role"] != "assistant" or cur["deleted"]:
                raise ChatError(400, "That message id cannot hold a reply")
            ch_ = dict(content="", reasoning="", status="streaming", error=None, tps=None, timings={})
            if device:
                ch_["device"] = scrub(device)[:64]
            self._update(ch, cur, **ch_)
            m = cur
        self._gen[(ch, mid)] = {"flushed": time.monotonic(), "dirty": False,
                                "bytes": {"content": 0, "reasoning": 0}, "at": {"content": 0, "reasoning": 0}}
        self._commit()
        return m

    def gen_release(self, ch: str, mid: str) -> None:
        """Forget a generation that ended without gen_finish (the reply was cleared or deleted)."""
        self._gen.pop((ch, mid), None)

    def gen_append(self, ch: str, mid: str, kind: str, text: str) -> "str | None":
        """Add streamed text. Returns None if fine, 'deleted' if the message was deleted, 'full' at the size limit."""
        g, m = self._gen.get((ch, mid)), self.get(ch, mid)
        if g is None or m is None or m["deleted"]:
            return "deleted"
        kind = "reasoning" if kind == "reasoning" else "content"
        text = scrub(text)
        size = len(text.encode("utf-8", "replace"))
        if g["bytes"][kind] + size > MAX_CONTENT:
            return "full"
        at = g["at"][kind]
        g["bytes"][kind] += size
        g["at"][kind] += utf16_len(text)
        m[kind] += text
        g["dirty"] = True
        self._publish(None, sse_event("delta", {"id": mid, "k": kind, "at": at, "s": text}))
        if time.monotonic() - g["flushed"] >= self.flush_every:
            self._flush(ch, m, g)
        return None

    def _flush(self, ch: str, m: dict, g: dict) -> None:
        g["flushed"], g["dirty"] = time.monotonic(), False
        self._update(ch, m, False)

    def gen_finish(self, ch: str, mid: str, status: str = "done", error: "str | None" = None,
                   tps=None, timings: "dict | None" = None) -> None:
        g, m = self._gen.pop((ch, mid), None), self.get(ch, mid)
        if g is None or m is None or m["deleted"]:
            return
        ch_ = {"status": "failed" if status == "failed" else "done", "error": scrub(error)[:2000] if error else None}
        if _num(tps):
            ch_["tps"] = tps
        if isinstance(timings, dict) and wellformed(timings):
            ch_["timings"] = timings
        self._update(ch, m, **ch_)
        self._commit()


def mid_not_busy(store: ChatStore, ch: str, mid: str) -> bool:
    return (ch, mid) not in store._gen


async def sse_stream(store: ChatStore, since: "int | None") -> AsyncIterator[str]:
    """The text of one /api/chat/events response. Ends if this subscriber fell too far behind."""
    sub = store.subscribe()
    try:
        yield ": hello\n\n"
        floor = 0
        if since is not None and since > store.rev:
            yield sse_event("reset", {"rev": store.rev})
            since = None
        if since is not None:
            floor = store.rev  # everything up to here is in the backlog; queued copies of it are skipped
            backlog = sorted((m for cs in store.chans.values() for m in cs.msgs.values() if m["rev"] > since), key=lambda m: m["rev"])
            for m in backlog:
                yield sse_event("msg", m, m["rev"])
            if store.prefs["rev"] > since:
                yield sse_event("prefs", store.prefs, store.prefs["rev"])
            for ch, c in sorted(store.ctx.items(), key=lambda kv: kv[1]["rev"]):
                if c["rev"] > since:
                    yield sse_event("ctx", {"channel": ch, "ctx": dict(c)}, c["rev"])
        while not sub.dropped:
            try:
                rev, text = await asyncio.wait_for(sub.queue.get(), store.heartbeat)
            except asyncio.TimeoutError:
                yield ": hb\n\n"
                continue
            if rev is None or rev > floor:
                yield text
    finally:
        store.unsubscribe(sub)
