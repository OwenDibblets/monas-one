"""Spotting memories that say the same thing twice, in different words.

Cautious on purpose: two facts only count as the same when they share nearly all their meaningful words AND agree on
every number and on whether something is negated, so "Is vegetarian" never merges with "Is not vegetarian" and
"tires are 245/40" never merges with "tires are 255/40"."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .recall import tokens

THRESHOLD = 0.8
_NEG = re.compile(r"\b(?:not|no|never|none|isn't|aren't|doesn't|don't|didn't|won't|can't|cannot|without|dislike[sd]?|hate[sd]?|stopped|quit|no longer)\b|n't\b", re.I)
_NUM = re.compile(r"\d+(?:[.,/:-]\d+)*")


def _sig(text: str) -> tuple:
    t = text or ""
    return frozenset(tokens(t)), frozenset(_NUM.findall(t)), bool(_NEG.search(t)), re.sub(r"[^a-z0-9 ]", "", t.casefold())


def similarity(a: str, b: str) -> float:
    """0..1 how alike two facts are, 0 whenever their numbers or their negation disagree."""
    A, na, ga, ca = _sig(a)
    B, nb, gb, cb = _sig(b)
    if not A or not B or ga != gb or (na and nb and na != nb):
        return 0.0                                                  # different numbers, or one is negated: not the same fact
    inter = len(A & B)
    jac = inter / len(A | B)
    small = min(len(A), len(B))
    cont = inter / small if small >= 3 else 0.0                     # one says all of what the other says, and more
    seq = SequenceMatcher(None, ca, cb).ratio()
    return max(jac, 0.92 * cont, seq)


def find_similar(text: str, facts: list, threshold: float = THRESHOLD, skip: "str | None" = None) -> "tuple[dict, float] | None":
    best = None
    for f in facts:
        if f.get("id") == skip:
            continue
        s = similarity(text, f.get("text", ""))
        if s >= threshold and (best is None or s > best[1]):
            best = (f, s)
    return best


def richer(new: str, old: str) -> bool:
    """The new wording says everything the old did and clearly more."""
    A, B = set(tokens(new)), set(tokens(old))
    return bool(B) and B <= A and len(A) >= len(B) + 2


def groups(facts: list, threshold: float = THRESHOLD) -> list:
    """Clusters of live facts that are the same thing. Each cluster: facts, best first (the one to keep)."""
    n = len(facts)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if similarity(facts[i].get("text", ""), facts[j].get("text", "")) >= threshold:
                parent[root(i)] = root(j)
    out = {}
    for i in range(n):
        out.setdefault(root(i), []).append(facts[i])
    res = []
    for members in out.values():
        if len(members) > 1:
            members.sort(key=lambda f: (not f.get("pinned"), -len(set(tokens(f.get("text", "")))), -f.get("updated", f.get("created", 0)), f["id"]))
            res.append(members)
    res.sort(key=lambda g: -len(g))
    return res
