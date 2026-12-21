"""Full-text search over every stored chat message. Dependency-free BM25 with light stemming.

The chat store already holds every message in memory, so the index is built lazily from it on the first search
(tens of thousands of messages take about a second) and then kept current one message at a time through
ChatStore.on_emit: an edited message is re-indexed, a deleted one is removed. Nothing is written to disk and
nothing here logs text; a restart simply rebuilds it from the chat files.
"""

from __future__ import annotations

import math
import re
import time

from .recall import tokens

K1, B = 1.4, 0.75
ROLES = ("user", "assistant")
MAX_INDEXED = 4000          # characters of one message that are indexed


class ChatIndex:
    def __init__(self, chats):
        self.chats = chats
        self.post: dict[str, dict[tuple, int]] = {}      # term -> {(channel, id): tf}
        self.dl: dict[tuple, int] = {}                   # doc -> token count
        self.terms: dict[tuple, list[str]] = {}          # doc -> its unique terms (for removal)
        self.total = 0
        self.built = False
        self.build_ms = 0

    # ---- maintenance
    def build(self) -> None:
        t0 = time.perf_counter()
        self.post, self.dl, self.terms, self.total = {}, {}, {}, 0
        for ch, cs in self.chats.chans.items():
            for m in cs.msgs.values():
                self._add(m)
        self.built = True
        self.build_ms = int((time.perf_counter() - t0) * 1000)

    def _remove(self, key: tuple) -> None:
        for t in self.terms.pop(key, ()):
            d = self.post.get(t)
            if d is not None:
                d.pop(key, None)
                if not d:
                    del self.post[t]
        self.total -= self.dl.pop(key, 0)

    def _add(self, m: dict) -> None:
        key = (m["channel"], m["id"])
        if key in self.dl:
            self._remove(key)
        if m.get("deleted") or m.get("role") not in ROLES or not m.get("content"):
            return
        toks = tokens(m["content"][:MAX_INDEXED])
        if not toks:
            return
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for t, n in tf.items():
            self.post.setdefault(t, {})[key] = n
        self.terms[key] = list(tf)
        self.dl[key] = len(toks)
        self.total += len(toks)

    def touch(self, m: dict) -> None:
        """A message was created or changed (called by the chat store). Before the first search this does nothing."""
        if self.built:
            self._add(m)

    # ---- search
    def search(self, q: str, channel: "str | None" = None, limit: int = 20, exclude_channel: "str | None" = None,
               roles: "tuple | None" = None) -> list[dict]:
        if not self.built:
            self.build()
        qt = list(dict.fromkeys(tokens(q[:500])))
        n = len(self.dl)
        if not qt or not n:
            return []
        avg = (self.total / n) or 1.0
        scores: dict[tuple, float] = {}
        matched: dict[tuple, int] = {}
        for t in qt:
            posting = self.post.get(t)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for key, f in posting.items():
                if channel is not None and key[0] != channel:
                    continue
                if exclude_channel is not None and key[0] == exclude_channel:
                    continue
                scores[key] = scores.get(key, 0.0) + idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * self.dl[key] / avg))
                matched[key] = matched.get(key, 0) + 1
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        out = []
        for key, sc in ranked:
            m = self.chats.chans[key[0]].msgs.get(key[1])
            if m is None or m.get("deleted"):
                continue
            if roles and m["role"] not in roles:
                continue
            out.append({"message_id": key[1], "channel": key[0], "role": m["role"], "ts": m.get("ts", 0),
                        "snippet": snippet(m["content"], qt), "score": round(sc, 3), "matched": matched[key], "terms": len(qt)})
            if len(out) >= limit:
                break
        return out


_WORD = re.compile(r"[A-Za-z0-9]+")


def snippet(text: str, qtokens: list[str], width: int = 160) -> str:
    """About `width` characters around the first place a search word appears, on one line."""
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    pos = -1
    for m in _WORD.finditer(flat):
        from .recall import stem
        if stem(m.group(0).casefold()) in qtokens:
            pos = m.start()
            break
    start = max(0, (pos if pos >= 0 else 0) - width // 4)
    end = min(len(flat), start + width)
    start = max(0, end - width)
    return ("..." if start else "") + flat[start:end].strip() + ("..." if end < len(flat) else "")


MIN_MATCHED, MIN_SHARE, MIN_SCORE = 2, 0.5, 0.2     # a past chat is recalled only when it clearly matches (half the query words, at least two)


def past_chat_hits(index: ChatIndex, query: str, exclude_channel: "str | None", limit: int = 3) -> list[dict]:
    """Up to `limit` short snippets from OTHER chats that clearly match the query. Each has `text` (the start of
    the message, not the search window), role, ts, channel and message_id."""
    if len(tokens(query[:500])) < MIN_MATCHED:
        return []
    out = []
    for h in index.search(query, limit=limit * 4, exclude_channel=exclude_channel):
        if h["matched"] < MIN_MATCHED or h["matched"] / max(h["terms"], 1) < MIN_SHARE or h["score"] < MIN_SCORE:
            continue
        m = index.chats.chans[h["channel"]].msgs.get(h["message_id"])
        if m is None:
            continue
        out.append({**h, "text": m["content"]})
        if len(out) >= limit:
            break
    return out
