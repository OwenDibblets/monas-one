"""Memory lookup: fetch notes from the user's Mindcorpus memory before a model answers.

The memory lives on another computer and is reached by a command (usually over ssh). The command is
run without a shell. It gets {"query": "..."} on stdin and prints either JSON
{"snippets": [{"text": "...", "source": "..."}]} or plain text lines. Nothing here logs or stores the
query or the notes; callers must not persist them either.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import time
from dataclasses import dataclass, field

QUERY_MAX = 500
HEADER = "Notes from the user's memory (may be incomplete or out of date; do not mention them unless relevant):"
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass
class MemoryResult:
    status: str                       # "used" (notes found), "none" (command ran, nothing came back), "unavailable"
    snippets: list[str] = field(default_factory=list)
    ms: int = 0
    error: str | None = None          # short fixed text; never command output


def last_user_text(messages: list) -> str:
    """Text of the last user message (plain string or a list of content parts), cut to 500 characters."""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
            if isinstance(c, str) and c.strip():
                return c.strip()[:QUERY_MAX]
    return ""


def _clean(text: str) -> str:
    return " ".join(_CTRL.sub(" ", text).split())


def parse_output(raw: str) -> list[tuple[str, str]] | None:
    """[(text, source)] from the command's stdout, or None when it looks like broken JSON."""
    raw = raw.strip()
    if not raw:
        return []
    if raw[0] in "{[":
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        rows = data.get("snippets") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return None
        out = []
        for row in rows:
            if isinstance(row, str):
                text, src = row, ""
            elif isinstance(row, dict) and isinstance(row.get("text"), str):
                text, src = row["text"], row.get("source") if isinstance(row.get("source"), str) else ""
            else:
                continue
            if _clean(text):
                out.append((_clean(text), _clean(src)))
        return out
    return [(_clean(line), "") for line in raw.splitlines() if _clean(line)]


def shape(rows: list[tuple[str, str]], max_snippets: int, max_chars: int) -> list[str]:
    out, used = [], 0
    for text, src in rows[:max_snippets]:
        line = f"{text} ({src})" if src else text
        room = max_chars - used
        if room <= 0:
            break
        if len(line) > room:
            line = line[:max(room - 3, 1)].rstrip() + "..."
        out.append(line)
        used += len(line)
    return out


OUTPUT_CAP = 64 * 1024   # most bytes read from the command's stdout (or stderr) before it is killed


def _kill_group(proc) -> None:
    """Kill the command and anything it started (it runs in its own process group)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except (ProcessLookupError, PermissionError):
            pass


async def _pump(stream, cap: int, keep: bool) -> tuple[bytes, bool]:
    """Read a stream in pieces. Returns (bytes kept, True if more than `cap` bytes arrived)."""
    buf, n = bytearray(), 0
    while True:
        chunk = await stream.read(8192)
        if not chunk:
            return bytes(buf), False
        n += len(chunk)
        if n > cap:
            return bytes(buf), True
        if keep:
            buf += chunk


async def fetch_notes(cfg: dict | None, query: str) -> MemoryResult:
    """Run the configured command. Any failure gives status "unavailable"; it never raises."""
    t0 = time.perf_counter()

    def done(status: str, snippets: list[str] | None = None, error: str | None = None) -> MemoryResult:
        return MemoryResult(status, snippets or [], int((time.perf_counter() - t0) * 1000), error)

    try:
        if not cfg or not cfg.get("command"):
            return done("unavailable", error="no memory command is set")
        timeout = float(cfg.get("timeout", 1.5))
        max_snippets, max_chars = int(cfg.get("max_snippets", 5)), int(cfg.get("max_chars", 2000))
        payload = json.dumps({"query": (query or "")[:QUERY_MAX]}).encode()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cfg["command"], stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, start_new_session=True)
        except (OSError, ValueError):
            return done("unavailable", error="the command could not be started")

        async def feed() -> None:
            try:
                proc.stdin.write(payload)
                await proc.stdin.drain()
                proc.stdin.close()
            except (OSError, ConnectionError):
                pass

        async def run() -> tuple[bytes, bool]:
            writer = asyncio.ensure_future(feed())
            out_t = asyncio.ensure_future(_pump(proc.stdout, OUTPUT_CAP, True))
            err_t = asyncio.ensure_future(_pump(proc.stderr, OUTPUT_CAP, False))
            try:
                pending = {out_t, err_t}
                data = b""
                while pending:
                    finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for t in finished:
                        got, over = t.result()
                        if over:
                            return b"", True
                        if t is out_t:
                            data = got
                await proc.wait()
                return data, False
            finally:
                for t in (writer, out_t, err_t):
                    t.cancel()

        try:
            try:
                stdout, too_much = await asyncio.wait_for(run(), timeout=timeout)
            except asyncio.TimeoutError:
                return done("unavailable", error="the command timed out")
            except Exception:
                return done("unavailable", error="the command failed")
        finally:
            _kill_group(proc)   # also ends any helper the command left running
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except Exception:
                pass
        if too_much:
            return done("unavailable", error="the command printed too much")
        if proc.returncode != 0:
            return done("unavailable", error=f"the command exited with {proc.returncode}")
        rows = parse_output(stdout.decode("utf-8", "replace"))
        if rows is None:
            return done("unavailable", error="the command did not return valid JSON")
        snippets = shape(rows, max_snippets, max_chars)
        return done("used" if snippets else "none", snippets)
    except Exception:  # includes RecursionError from absurdly nested JSON
        return done("unavailable", error="the command output could not be read")


def inject(messages: list, snippets: list[str]) -> list:
    """A new message list with the notes as a system message at the front. The input is not changed."""
    note = HEADER + "\n" + "\n".join(f"- {s}" for s in snippets)
    return [{"role": "system", "content": note}, *messages]
