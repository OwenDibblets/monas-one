"""How full a model's context window is, and folding the oldest part of a chat into a short summary.

Only numbers and the summary text go through here. The summary is made by the same model that answers, so a chat
never reaches another computer because of it. The stored chat is never changed: only the copy sent to the model is."""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict

from .eta import prompt_tokens_estimate

DEFAULT_WINDOW = 32768
WARN = 0.75
DANGER = 0.9
TRIGGER = 0.85          # compression starts here
TAIL_SHARE = 0.35       # the newest messages that stay word for word, as a share of the window
MIN_TAIL = 2            # never fold the last two messages
SUMMARY_TOKENS = 500

NOTE_HEAD = "Summary of the earlier part of this conversation (folded to save space; the newest messages follow in full):\n"

SUMMARY_PROMPT = (
    "Summarise this earlier part of a conversation so it can be carried on from the summary alone. Keep names, numbers, "
    "decisions, what was asked and answered, files or code mentioned, and anything still open. Write plain short sentences or "
    "bullets, no preamble, under 350 words. Do not invent anything."
)


_OVERFLOW = re.compile(r"(?:maximum context length|context (?:length|size|window)|n_ctx|max_model_len|max_seq_len)[^0-9]{0,40}(\d{3,7})", re.I)
_OVER_WORDS = re.compile(r"context|too long|too many tokens|exceed", re.I)


def parse_overflow(text: str) -> "int | None":
    """A server that refuses a prompt as too long usually says its window in the message. Returns it, or None."""
    t = text or ""
    if not _OVER_WORDS.search(t):
        return None
    m = _OVERFLOW.search(t)
    if not m:
        return None
    n = int(m.group(1))
    return n if 512 <= n <= 64_000_000 else None


def window_for(device: dict, upstream_model: str, name: str, default: int, learned: "dict | None" = None) -> "tuple[int, bool]":
    """(tokens, known). What the computer reports; else what an earlier "too long" refusal taught us; else the default."""
    cm = (device or {}).get("ctx") or {}
    for key in (upstream_model, name):
        v = cm.get(key) if key else None
        if isinstance(v, int) and not isinstance(v, bool) and v >= 512:
            return v, True
    if learned:
        for key in (upstream_model, name):
            v = learned.get(f"{(device or {}).get('id', '')}|{key}") if key else None
            if isinstance(v, int) and v >= 512:
                return v, True
    return default, False


def status(messages: list, window: int, known: bool) -> dict:
    used = prompt_tokens_estimate(messages)
    return {"used": used, "max": window, "known": known, "est": True}


def level(used: int, window: int) -> str:
    r = used / window if window else 0
    return "danger" if r >= DANGER else "warn" if r >= WARN else "ok"


def _tokens(m: dict) -> int:
    return prompt_tokens_estimate([m])


def plan(messages: list, window: int) -> "tuple[list, list, list] | None":
    """(leading system messages, messages to fold, messages kept) or None when there is nothing worth folding."""
    if not isinstance(messages, list):
        return None
    i = 0
    while i < len(messages) and isinstance(messages[i], dict) and messages[i].get("role") == "system":
        i += 1
    head, rest = messages[:i], messages[i:]
    if len(rest) <= MIN_TAIL + 1:
        return None
    budget, keep, total = int(window * TAIL_SHARE), 0, 0
    for m in reversed(rest):
        t = _tokens(m)
        if keep >= MIN_TAIL and total + t > budget:
            break
        total += t
        keep += 1
    keep = max(keep, MIN_TAIL)
    # start the kept part at a user message so the chat still reads correctly
    cut = len(rest) - keep
    while cut < len(rest) - 1 and rest[cut].get("role") != "user":
        cut += 1
    if cut < 2:
        return None
    return head, rest[:cut], rest[cut:]


def _plain(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else "[picture]" for p in c)
    return f"{m.get('role', 'user')}: {c or ''}"


def summary_request(folded: list, earlier_summary: str = "") -> dict:
    text = "\n\n".join(_plain(m) for m in folded if isinstance(m, dict) and m.get("role") in ("user", "assistant", "tool"))
    if earlier_summary:
        text = "(Earlier summary)\n" + earlier_summary + "\n\n(Then, in full)\n" + text
    return {"messages": [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": text[:60000]}],
            "max_tokens": SUMMARY_TOKENS, "temperature": 0.2, "enable_thinking": False}


def apply(head: list, summary: str, kept: list) -> list:
    note = NOTE_HEAD + summary.strip()
    if head:
        first = dict(head[0])
        first["content"] = (first.get("content") if isinstance(first.get("content"), str) else "") + "\n\n" + note
        return [first] + head[1:] + kept
    return [{"role": "system", "content": note}] + kept


def _hash(messages: list) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:24]


class SummaryCache:
    """Remembers summaries (text only) so the same folded start is not summarised again on the next message."""

    def __init__(self, cap: int = 40):
        self.cap, self.items = cap, OrderedDict()

    def find(self, rest: list) -> "tuple[int, str] | None":
        """The longest remembered start of this chat: (how many messages it covers, its summary)."""
        best = None
        for h, (n, text) in self.items.items():
            if n <= len(rest) and _hash(rest[:n]) == h and (best is None or n > best[0]):
                best = (n, text)
        return best

    def put(self, rest: list, n: int, text: str) -> None:
        self.items[_hash(rest[:n])] = (n, text)
        self.items.move_to_end(_hash(rest[:n]))
        while len(self.items) > self.cap:
            self.items.popitem(last=False)
