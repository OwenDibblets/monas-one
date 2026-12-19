"""Batch screenshot import: turn many screenshots into one text transcript, a few at a time.

A job holds the ids of pictures already uploaded as blobs (see blobs.py). The hub sends them to a vision model in
chunks (a handful per request, because 100 pictures do not fit in one message), writes what comes back to
<data>/batch/<id>.txt one chunk at a time, and keeps its progress in <data>/batch/<id>.json. Both files are
owner-only. One job runs at a time; the others wait their turn. A job that was running when the hub stopped starts
again from its next unfinished chunk.

The engine knows nothing about routing: the server hands it `call` (one model request) and `check` (can this job
be served at all), so the same code path as chat is used and this module stays easy to test.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from .hub import flag_true, write_private

PRESETS = ("messages", "documents", "plain")
MAX_JOB_IMAGES = 300
CHUNK_DEFAULT, CHUNK_MIN, CHUNK_MAX = 1, 1, 10   # one picture per request: most vision models read several at once badly
CHUNK_TIMEOUT = 300.0          # seconds one chunk may take (a cold model load can take a minute or more)
RETRY_DELAY = 2.0
TAIL_LINES = 20                # transcript lines shown to the model so it can skip screenshots that overlap
GIVE_UP_AFTER = 5              # chunks failing one after another stop the job (the model is clearly not working)
KEEP_JOBS = 100                # finished jobs kept on disk
NAME_MAX = 40
ID_RE = re.compile(r"^[0-9a-f]{16}$")
ACTIVE = ("queued", "running")
FINISHED = ("done", "failed", "cancelled")
_CTRL = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]+")
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*\s*\n|\n?```\s*$")

PRESET_LABEL = {"messages": "Text messages", "documents": "Documents", "plain": "Plain text"}


class BatchError(Exception):
    def __init__(self, status: int, message: str, kind: "str | None" = None):
        super().__init__(message)
        self.status, self.message = status, message
        self.kind = kind or {404: "not_found", 409: "busy", 403: "forbidden", 503: "unavailable"}.get(status, "bad_request")


class JobFatal(Exception):
    """Something that will fail every chunk the same way (the model cannot read pictures, nothing may serve it)."""


# ---- prompts -----------------------------------------------------------------------------------------------
def _names(job: dict) -> tuple:
    return (job.get("me_name") or "Me"), (job.get("them_name") or "Them")


def system_prompt(job: dict) -> str:
    preset = job["preset"]
    if preset == "messages":
        me, them = _names(job)
        return (
            "You transcribe screenshots of text message conversations into plain text. Read every screenshot "
            "carefully, in the order they are given, from top to bottom.\n"
            "Rules:\n"
            f"- Write one message per line as \"{me}: <text>\" or \"{them}: <text>\". "
            f"A bubble on the right side of the screen (blue or green) is {me}. A bubble on the left (grey) is {them}.\n"
            "- A message that wraps over several lines is still one line of output.\n"
            "- Keep every date or time header as its own line shaped like \"--- Tue, Dec 9 ---\".\n"
            "- Keep emoji, links and reactions as text. A reaction goes on its own line as \"[reaction: <emoji or word>]\" "
            "right after the message it belongs to.\n"
            "- Mark a photo, sticker, GIF or video as [image]. Write [unclear] for a word you cannot read.\n"
            "- Copy exactly what is written. Never summarise, never correct spelling or grammar, never invent anything.\n"
            "- The screenshots can overlap because the person scrolled between them. The request lists the last lines "
            "already transcribed. Do not write a message again if it is already there or appears in two screenshots: "
            "continue after it.\n"
            "- Answer with the transcript lines only: no introduction, no commentary, no headings, no code fences.")
    if preset == "documents":
        return (
            "You transcribe screenshots or photos of documents into plain text. Read every image carefully, in the "
            "order given.\n"
            "Rules:\n"
            "- Copy all the text exactly as written, in reading order. Never summarise, never correct anything, never invent text.\n"
            "- Keep headings as lines that start with # (one # for a title, ## for a section, ### below that).\n"
            "- Keep lists as lines starting with \"- \" or the original number. Write a table row as cells separated by \" | \".\n"
            "- Put a blank line between paragraphs and between images. Write [unclear] for a word you cannot read, "
            "[image] for a picture or diagram with no text.\n"
            "- Answer with the transcribed text only: no commentary, no code fences.")
    return (
        "You read the text in screenshots, like an OCR tool. For each image, in the order given, write one line "
        "\"--- image N ---\" (N is the number given in the request) and then every piece of text visible in that image, "
        "in reading order, one line per line of text. Copy exactly. Never summarise, correct or invent anything. "
        "Write [unclear] for a word you cannot read. Answer with that text only: no commentary, no code fences.")


def user_text(job: dict, first: int, last: int, tail: list) -> str:
    total = len(job["images"])
    count = last - first + 1
    span = f"screenshot {first}" if count == 1 else f"screenshots {first} to {last}"
    out = []
    if job["preset"] == "messages":
        if tail:
            out.append("Already transcribed (the last lines so far). Do not repeat any message that is already here; "
                       "continue after it:\n<<<\n" + "\n".join(tail) + "\n>>>")
        else:
            out.append("Nothing has been transcribed yet.")
    out.append(f"Transcribe the {count} image{'s' if count != 1 else ''} attached below ({span} of {total}), in order.")
    if job["preset"] == "plain":
        out.append(f"Label them \"--- image {first} ---\"" + (f" up to \"--- image {last} ---\"." if count > 1 else "."))
    return "\n\n".join(out)


# ---- helpers -----------------------------------------------------------------------------------------------
def clean_name(v: Any, what: str) -> str:
    if v is None:
        return ""
    if not isinstance(v, str):
        raise BatchError(400, f"{what} must be text")
    v = _CTRL.sub(" ", v).strip()
    if len(v) > NAME_MAX:
        raise BatchError(400, f"{what} can be at most {NAME_MAX} characters")
    return v


_SPECIAL = re.compile(r"<\|[A-Za-z0-9_\-]{1,30}\|>")
_REFUSAL = re.compile(r"^\s*(sorry|i'?m sorry|i am sorry|i cannot|i can'?t|i'?m unable|i am unable|as an ai)\b", re.I)


def looks_broken(text: str) -> "str | None":
    """Why this answer is not a transcript (a refusal, a loop of one line, stray end-of-text tokens), or None."""
    t = text.strip()
    if not t:
        return "the model sent back nothing"
    if _REFUSAL.match(t) and len(t) < 600:
        return "the model refused instead of reading the picture: " + t[:100]
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if len(lines) >= 4 and len(set(lines)) <= max(1, len(lines) // 4):
        return "the model repeated one line over and over: " + lines[0][:80]
    return None


def clean_output(text: str) -> str:
    text = _SPECIAL.sub("", text or "")
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    text = _FENCE.sub("", text).strip()
    return "\n".join(line.rstrip() for line in text.split("\n"))


def drop_overlap(lines: list, tail: list) -> list:
    """Safety net for the 'messages' preset: if the model repeated the end of the transcript, cut the repeat.
    One repeated line only counts when it is a date header (a lone 'Me: ok' may really be said twice)."""
    for k in range(min(len(lines), len(tail), TAIL_LINES), 0, -1):
        if lines[:k] == tail[-k:] and (k >= 2 or lines[0].startswith("---")):
            return lines[k:]
    return lines


def _tail(text: str) -> list:
    keep = [ln for ln in text.split("\n") if ln.strip() and not ln.startswith("[chunk ")]
    return keep[-TAIL_LINES:]


def _short(exc: BaseException) -> str:
    msg = _CTRL.sub(" ", str(exc).strip() or exc.__class__.__name__)
    return (msg if isinstance(exc, JobFatal) else f"{exc.__class__.__name__}: {msg}")[:300]


class BatchEngine:
    """Owns the jobs. `call(messages, model, channel, local_only)` returns {text, finish, model, device};
    `check(model, channel, local_only)` raises BatchError when nothing could serve the job;
    `in_chats()` returns the picture ids chat messages use (they are never deleted here)."""

    def __init__(self, root: Path, blobs, call: Callable[..., Awaitable[dict]], check: Callable[..., Awaitable[None]],
                 in_chats: Callable[[], set], logs=None, timeout: float = CHUNK_TIMEOUT, retry_delay: float = RETRY_DELAY):
        self.root = Path(root)
        self.blobs, self.call, self.check, self.in_chats, self.logs = blobs, call, check, in_chats, logs
        self.timeout, self.retry_delay = timeout, retry_delay
        self.jobs: dict = {}
        self._worker: "asyncio.Task | None" = None
        self._current: "tuple | None" = None
        self._cancel: set = set()
        self._load()

    # ---- files ----
    def _meta(self, jid: str) -> Path:
        return self.root / f"{jid}.json"

    def _doc(self, jid: str) -> Path:
        return self.root / f"{jid}.txt"

    def _ensure_dir(self) -> None:
        if not self.root.is_dir():
            self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass

    def _save(self, job: dict) -> None:
        self._ensure_dir()
        write_private(self._meta(job["id"]), json.dumps(job, ensure_ascii=False))

    def _load(self) -> None:
        if not self.root.is_dir():
            return
        for f in sorted(self.root.glob("*.json")):
            try:
                j = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if not (isinstance(j, dict) and isinstance(j.get("id"), str) and ID_RE.match(j["id"]) and f.stem == j["id"]
                    and j.get("preset") in PRESETS and isinstance(j.get("images"), list)):
                continue
            if j.get("status") == "running":
                j["status"] = "queued"          # it was interrupted: it continues from its next chunk
                j["resumed"] = True
            if j.get("status") not in ACTIVE + FINISHED:
                continue
            self.jobs[j["id"]] = j

    def _log(self, level: str, msg: str) -> None:
        if self.logs is not None:
            self.logs.add(level, msg)

    # ---- public views ----
    def view(self, job: dict) -> dict:
        queued = [j for j in sorted(self.jobs.values(), key=lambda j: j["created"]) if j["status"] == "queued"]
        out = {k: job.get(k) for k in (
            "id", "status", "preset", "model", "model_used", "chunk", "total_chunks", "done_chunks", "errors", "words",
            "created", "started", "finished", "transcript_id", "title", "delete_images", "images_deleted", "error",
            "local_only", "channel", "me_name", "them_name")}
        out["images"] = len(job["images"])
        out["queue_position"] = (queued.index(job) + 1) if job["status"] == "queued" and job in queued else 0
        return out

    def listing(self, limit: int = 30) -> list:
        jobs = sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)
        return [self.view(j) for j in jobs[:limit]]

    def get(self, jid: str) -> "dict | None":
        job = self.jobs.get(jid) if isinstance(jid, str) else None
        return self.view(job) if job else None

    def exists(self, jid: str) -> bool:
        return isinstance(jid, str) and jid in self.jobs

    def doc_text(self, jid: str) -> "str | None":
        if not (isinstance(jid, str) and jid in self.jobs):
            return None
        try:
            return self._doc(jid).read_text(encoding="utf-8")
        except OSError:
            return "" if self.jobs[jid]["status"] in ACTIVE else None

    # ---- creating, cancelling, deleting ----
    async def create(self, body: dict) -> dict:
        images = body.get("images")
        if not isinstance(images, list) or not images:
            raise BatchError(400, "images must be a list of uploaded picture ids")
        if len(images) > MAX_JOB_IMAGES:
            raise BatchError(400, f"At most {MAX_JOB_IMAGES} screenshots in one job")
        for n, i in enumerate(images, 1):
            if not isinstance(i, str) or not self.blobs.exists(i):
                raise BatchError(400, f"Screenshot {n} is not uploaded (or its id is not valid)")
        preset = body.get("preset", "messages")
        if preset not in PRESETS:
            raise BatchError(400, f"preset must be one of {', '.join(PRESETS)}")
        model = body.get("model") or ""
        if not isinstance(model, str) or len(model) > 200:
            raise BatchError(400, "model must be text")
        model = "" if model.strip().lower() in ("auto", "default") else model.strip()
        chunk = body.get("chunk", CHUNK_DEFAULT)
        if isinstance(chunk, bool) or not isinstance(chunk, int) or not CHUNK_MIN <= chunk <= CHUNK_MAX:
            raise BatchError(400, f"chunk must be a whole number from {CHUNK_MIN} to {CHUNK_MAX}")
        channel = body.get("channel")
        if channel is not None and not isinstance(channel, str):
            raise BatchError(400, "channel must be text")
        channel = (channel or "").strip() or None
        delete_images = flag_true(body["delete_images"]) if "delete_images" in body else True
        local_only = flag_true(body["local_only"]) if "local_only" in body else True
        me, them = clean_name(body.get("me_name"), "me_name"), clean_name(body.get("them_name"), "them_name")
        await self.check(model, channel, local_only)           # a clear error now, not an hour into the job
        now = time.time()
        jid = uuid.uuid4().hex[:16]
        job = {"id": jid, "status": "queued", "preset": preset, "model": model, "model_used": "", "chunk": chunk,
               "images": list(images), "total_chunks": math.ceil(len(images) / chunk), "done_chunks": 0, "errors": [],
               "words": 0, "tx_len": 0, "created": now, "started": None, "finished": None, "transcript_id": jid,
               "title": f"{PRESET_LABEL[preset]}, {len(images)} screenshot{'s' if len(images) != 1 else ''}",
               "delete_images": delete_images, "images_deleted": None, "error": None, "local_only": local_only,
               "channel": channel, "me_name": me, "them_name": them}
        self.jobs[jid] = job
        self._ensure_dir()
        self._save(job)
        self._log("info", f"batch {jid}: {len(images)} screenshots queued")
        self.kick()
        return self.view(job)

    def cancel(self, jid: str) -> dict:
        job = self.jobs.get(jid) if isinstance(jid, str) else None
        if job is None:
            raise BatchError(404, "No such job")
        if job["status"] == "queued":
            self._finish(job, "cancelled")
        elif job["status"] == "running":
            self._cancel.add(jid)
            if self._current and self._current[0] == jid:
                self._current[1].cancel()
        return self.view(job)

    def delete(self, jid: str) -> dict:
        job = self.jobs.get(jid) if isinstance(jid, str) else None
        if job is None:
            raise BatchError(404, "No such job")
        if job["status"] in ACTIVE:
            raise BatchError(409, "Cancel this job first", "busy")
        self._delete_images(job, force=True)
        for p in (self._meta(jid), self._doc(jid)):
            try:
                p.unlink()
            except OSError:
                pass
        del self.jobs[jid]
        return {"ok": True}

    # ---- running ----
    def kick(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(self._run_all())

    async def shutdown(self) -> None:
        """Stop without touching any job: a running one resumes on the next start."""
        w, self._worker = self._worker, None
        if w is not None and not w.done():
            w.cancel()
            try:
                await w
            except BaseException:
                pass

    def _next(self) -> "dict | None":
        waiting = sorted((j for j in self.jobs.values() if j["status"] == "queued"), key=lambda j: j["created"])
        return waiting[0] if waiting else None

    async def _run_all(self) -> None:
        while True:
            job = self._next()
            if job is None:
                return
            task = asyncio.get_running_loop().create_task(self._run(job))
            self._current = (job["id"], task)
            try:
                await task
            except asyncio.CancelledError:
                if job["id"] not in self._cancel:
                    task.cancel()
                    raise                               # the hub is stopping: leave the job as it is
                self._finish(job, "cancelled")
            except Exception as exc:                    # a bug must not stop the queue
                job["error"] = _short(exc)
                self._finish(job, "failed")
                self._log("error", f"batch {job['id']}: {exc.__class__.__name__}")
            finally:
                self._current = None
                self._cancel.discard(job["id"])

    def _finish(self, job: dict, status: str) -> None:
        job["status"], job["finished"] = status, time.time()
        self._delete_images(job)
        self._save(job)
        self._prune()
        self._log("info" if status == "done" else "error", f"batch {job['id']}: {status}")

    def _prune(self) -> None:
        done = sorted((j for j in self.jobs.values() if j["status"] in FINISHED), key=lambda j: j["finished"] or 0)
        for j in done[:max(0, len(done) - KEEP_JOBS)]:
            self.delete(j["id"])

    def _delete_images(self, job: dict, force: bool = False) -> None:
        """Remove the pictures this job used (when asked), except any a chat message or another waiting job still uses."""
        if not job.get("delete_images") or job.get("images_deleted") is not None:
            return
        if not force and (job.get("status") != "done" or job.get("errors")):
            return          # keep the pictures unless every one was read: they are the only copy on the hub
        keep = set(self.in_chats())
        for other in self.jobs.values():
            if other is not job and other["status"] in ACTIVE:
                keep.update(other["images"])
        n = 0
        for i in dict.fromkeys(job["images"]):
            if i not in keep and self.blobs.delete(i):
                n += 1
        job["images_deleted"] = n

    def _truncate_doc(self, job: dict) -> None:
        """The transcript holds exactly the finished chunks: drop anything a crash left after them."""
        path = self._doc(job["id"])
        self._ensure_dir()
        if not path.exists():
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
        if path.stat().st_size != job["tx_len"]:
            with open(path, "r+b") as f:
                f.truncate(job["tx_len"])

    def _append(self, job: dict, text: str) -> None:
        data = (text.rstrip("\n") + "\n").encode("utf-8") if text else b""
        with open(self._doc(job["id"]), "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        job["tx_len"] += len(data)

    async def _run(self, job: dict) -> None:
        job["status"] = "running"
        job["started"] = job["started"] or time.time()
        job["error"] = None
        self._truncate_doc(job)
        self._save(job)
        n, size = len(job["images"]), job["chunk"]
        streak = 0
        for idx in range(job["done_chunks"], job["total_chunks"]):
            first = idx * size + 1
            last = min(n, first + size - 1)
            try:
                text, problem = await self._chunk(job, idx, first, last)
            except JobFatal as exc:
                job["error"] = str(exc)[:300]
                self._finish(job, "failed")
                return
            if problem:
                job["errors"].append({"chunk": idx + 1, "from": first, "to": last, "error": problem[:300]})
            if text is None:
                text = f"[chunk {idx + 1}: could not read screenshots {first}-{last}]"
                streak += 1
            else:
                streak = 0
            self._append(job, text)
            job["done_chunks"] = idx + 1
            job["words"] += len(text.split())
            self._save(job)
            if streak >= GIVE_UP_AFTER and idx + 1 < job["total_chunks"]:
                job["error"] = f"Stopped: {GIVE_UP_AFTER} chunks in a row could not be read. Last error: {problem or 'unknown'}"[:300]
                self._finish(job, "failed")
                return
        self._finish(job, "done")

    async def _chunk(self, job: dict, idx: int, first: int, last: int) -> tuple:
        """Read first..last; when the server refuses the batch (too many pictures for its context), read it in halves."""
        text, problem = await self._chunk_once(job, idx, first, last)
        if text is not None or first >= last or not problem or "400" not in problem:
            return text, problem
        mid = (first + last) // 2
        a, pa = await self._chunk_once(job, idx, first, mid) if mid == first else await self._chunk(job, idx, first, mid)
        b, pb = await self._chunk(job, idx, mid + 1, last) if mid + 1 < last else await self._chunk_once(job, idx, mid + 1, last)
        if a is None and b is None:
            return None, pb or pa or problem
        parts = [t if t is not None else f"[screenshots {lo}-{hi}: could not be read]" for t, lo, hi in ((a, first, mid), (b, mid + 1, last))]
        return "\n".join(parts), "; ".join(x for x in (pa, pb) if x) or None

    async def _chunk_once(self, job: dict, idx: int, first: int, last: int) -> tuple:
        """Read screenshots first..last. Returns (text, problem): text is None when the chunk could not be read."""
        parts, missing = [], []
        for k, bid in enumerate(job["images"][first - 1:last], first):
            hit = self.blobs.get(bid)
            if hit is None:
                missing.append(k)
                continue
            data, mime = hit
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}})
        note = f"screenshot{'s' if len(missing) > 1 else ''} {', '.join(map(str, missing))} not found on the hub" if missing else None
        if not parts:
            return None, note
        tail = _tail(self._doc(job["id"]).read_text(encoding="utf-8")) if job["preset"] == "messages" else []
        messages = [{"role": "system", "content": system_prompt(job)},
                    {"role": "user", "content": [{"type": "text", "text": user_text(job, first, last, tail)}, *parts]}]
        problem = None
        for attempt in (1, 2):
            try:
                res = await asyncio.wait_for(
                    self.call(messages, job["model"], job["channel"], bool(job["local_only"])), self.timeout)
                text = clean_output(res.get("text") or "")
                why = looks_broken(text)
                if why:
                    raise ValueError(why)
                job["model_used"] = res.get("model") or job["model_used"]
                lines = text.split("\n")
                if job["preset"] == "messages":
                    lines = drop_overlap(lines, tail)
                if res.get("finish") == "length":
                    note = ((note + "; ") if note else "") + "the answer hit the length limit and may be cut off"
                lines += [f"[screenshot {m}: file missing]" for m in missing]
                return "\n".join(lines), note
            except JobFatal:
                raise
            except asyncio.TimeoutError:
                problem = f"no answer within {int(self.timeout)} seconds"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if exc.__class__.__name__ == "NoVision":
                    raise JobFatal("This model can't read images. Pick a vision model.")
                if exc.__class__.__name__ == "NoRoute" and getattr(exc, "status", None) in (403, 404):
                    raise JobFatal(str(exc))
                problem = _short(exc)
            if attempt == 1:
                await asyncio.sleep(self.retry_delay)
        return None, problem
