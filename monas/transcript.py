"""Turn per-screenshot readings of a text conversation into ONE transcript, deterministically.

The vision model is asked to read each screenshot on its own and to label every bubble only by the SIDE of the screen
it sits on ("R:" right, "L:" left). Everything else happens here, in plain code:

  parse_screenshot(text, img)  one model answer -> records [{img, side, text, kind, cut}]   (never raises)
  merge(raw, names, total)     all screenshots' records -> the merged conversation, a manifest and a discrepancy log
  render_txt / render_context / render_jsonl / render_report   views of that result

`merge` is a pure function of its input, so it can be run again at any time (for example after this file improves)
without reading a single image again. The side -> person mapping is applied here (R is me_name, L is them_name), so one
side can never produce two different speakers. Nothing is ever re-ordered, and nothing is dropped unless it is part of a
detected overlap between two screenshots; anything doubtful is kept and flagged for a human to check.
"""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

TAIL = 60               # how many merged items a new screenshot is compared with
SIMILAR = 0.85          # fuzzy match threshold on normalised text
LONG_UNIQUE = 25        # one matching message is enough for an overlap when its text is this long and unique
MIN_EXTEND = 8          # a cut message and its continuation must share at least this many characters
SHORT_EXACT = 8         # below this many normalised characters two texts must be equal to match
DUP_WINDOW = 4          # a repeat of the same text on the same side within this many messages is flagged
CONFLICT_MIN = 16       # side-conflict is only looked for in messages with at least this many normalised characters
GAP_FMT = "[GAP: screenshot {n} not read]"
FLAG_MARK = " \u2691"   # the flag sign shown after a message that needs a look

_SIDE = re.compile(r"^\s*[*_`]*([RL])[*_`]*\s*[:\uff1a]\s*[*_`]*\s*(.*)$")
_SEP = re.compile(r"^\s*-{2,}\s*(\S.*?)\s*-{2,}\s*$")
_REACT = re.compile(r"^\s*\[reaction\s*:\s*(.*?)\s*\]\s*$", re.I)
_CUT = re.compile(r"\s*\[cut\]\s*$", re.I)
_IMG_SEP = re.compile(r"^\s*={2,}\s*image\s+(\d+)\s*={2,}\s*$", re.I)
_UNCLEAR = re.compile(r"\[unclear\]", re.I)
_DIGITS = re.compile(r"\d+")


# ---- parsing ---------------------------------------------------------------------------------------------------
def parse_screenshot(text: str, img: int) -> tuple:
    """One model answer for one screenshot -> (records, stats). Lines that are not R:/L:/--- ---/[reaction: ] are glued to
    the previous message (flagged 'joined') or, when there is none yet, counted in stats['unparsed'] and kept in
    stats['junk'] (first few only). Never raises."""
    records: list = []
    unparsed, junk = 0, []
    for raw in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = _SIDE.match(line)
        if m:
            side, body = m.group(1), m.group(2).strip()
            if not body:
                continue
            r = _REACT.match(body)
            if r:
                records.append({"img": img, "side": side, "text": r.group(1), "kind": "reaction", "cut": False})
                continue
            cut = False
            c = _CUT.search(body)
            if c:
                cut, body = True, body[:c.start()].rstrip()
                if not body:
                    continue
            kind = "image" if body.lower() == "[image]" else "msg"
            records.append({"img": img, "side": side, "text": "[image]" if kind == "image" else body, "kind": kind, "cut": cut})
            continue
        s = _SEP.match(line)
        if s and not _IMG_SEP.match(line):
            records.append({"img": img, "side": None, "text": s.group(1), "kind": "sep", "cut": False})
            continue
        r = _REACT.match(line)
        if r:
            records.append({"img": img, "side": None, "text": r.group(1), "kind": "reaction", "cut": False})
            continue
        if _IMG_SEP.match(line):
            continue
        prev = next((x for x in reversed(records) if x["kind"] in ("msg", "image")), None)
        if prev is not None and records and records[-1] is prev:
            c = _CUT.search(line)
            if c:
                line = line[:c.start()].rstrip()
                prev["cut"] = True
            if line:
                prev["text"] = (prev["text"] + " " + line).strip() if prev["kind"] == "msg" else "[image] " + line
                prev["kind"] = "msg"
                prev["joined"] = True
        else:
            unparsed += 1
            if len(junk) < 3:
                junk.append(line[:120])
    unclear = sum(len(_UNCLEAR.findall(r["text"])) for r in records)
    return records, {"unparsed": unparsed, "junk": junk, "unclear": unclear}


def split_images(text: str, nums: list) -> "dict | None":
    """Answer for several screenshots -> {number: text}, or None unless every expected '=== image N ===' appears exactly once."""
    marks = []
    lines = str(text or "").split("\n")
    for i, line in enumerate(lines):
        m = _IMG_SEP.match(line)
        if m:
            marks.append((i, int(m.group(1))))
    if sorted(n for _, n in marks) != sorted(nums):
        return None
    out = {}
    for k, (i, n) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        out[n] = "\n".join(lines[i + 1:end])
    return out


# ---- text comparison -------------------------------------------------------------------------------------------
def norm(text: str) -> str:
    """Lowercase letters and digits only: punctuation, emoji and spaces are ignored. An emoji-only text keeps its emoji."""
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    n = "".join(ch for ch in t if ch.isalnum())
    return n or "".join(ch for ch in t if not ch.isspace())


@lru_cache(maxsize=200000)
def similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < SHORT_EXACT:
        return False
    if _DIGITS.findall(a) != _DIGITS.findall(b):      # a different number is a different message
        return False
    if abs(len(a) - len(b)) > 0.3 * max(len(a), len(b)):
        return False
    sm = SequenceMatcher(None, a, b, autojunk=False)
    return sm.real_quick_ratio() >= SIMILAR and sm.quick_ratio() >= SIMILAR and sm.ratio() >= SIMILAR


def _words_in(name: str, text: str) -> bool:
    return bool(name) and re.search(r"(?<![^\W_])" + re.escape(name) + r"(?![^\W_])", text, re.I) is not None


# ---- the merge ---------------------------------------------------------------------------------------------------
def _mk(rec: dict) -> dict:
    return {"kind": rec["kind"], "side": rec["side"], "text": rec["text"], "norm": norm(rec["text"]), "cut": bool(rec.get("cut")),
            "sources": [rec["img"]], "reactions": [], "flags": set(), "joined": bool(rec.get("joined"))}


def _shot_items(records: list) -> tuple:
    items, orphans = [], []
    for r in records:
        if r["kind"] == "reaction":
            last = items[-1] if items else None
            if last is not None and last["kind"] in ("msg", "image"):
                last["reactions"].append(r["text"])
            else:
                orphans.append(r["text"])
            continue
        if r["kind"] not in ("msg", "image", "sep"):
            continue
        items.append(_mk(r))
    return items, orphans


def _extends(a: dict, b: dict) -> bool:
    """b continues or completes a (or the other way round): same side and one text contains the other, or the end of a
    is the start of b. At least MIN_EXTEND characters in common."""
    if a["side"] != b["side"] or a["kind"] != "msg" or b["kind"] != "msg":
        return False
    x, y = a["norm"], b["norm"]
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    if len(short) >= MIN_EXTEND and short in long_:
        return True
    for lo, hi in ((x, y), (y, x)):
        top = min(len(lo), len(hi))
        for k in range(top, MIN_EXTEND - 1, -1):
            if lo[-k:] == hi[:k]:
                return True
    return False


def _match(a: dict, b: dict) -> bool:
    if a["kind"] == "gap" or b["kind"] == "gap":
        return False
    if (a["kind"] == "sep") != (b["kind"] == "sep"):
        return False
    if a["kind"] == "sep":
        return similar(a["norm"], b["norm"])
    if a["side"] != b["side"]:
        return False
    if (a["kind"] == "image") != (b["kind"] == "image"):
        return False
    if a["kind"] == "image":
        return True
    if similar(a["norm"], b["norm"]):
        return True
    return (a["cut"] or b["cut"]) and _extends(a, b)


def _strong(it: dict) -> bool:
    return it["kind"] != "image"


def _find_overlap(items: list, tail: list) -> "tuple | None":
    """(j, k): items[0:k] equal tail[j:j+k]. Longest valid run wins; ties prefer one that reaches the end of the tail."""
    best = None
    first = items[0]
    hits = [j for j, t in enumerate(tail) if _match(first, t)]
    for j in hits:
        k = 0
        while k < len(items) and j + k < len(tail) and _match(items[k], tail[j + k]):
            k += 1
        ok = False
        if k >= 2 and any(_strong(it) for it in items[:k]):
            ok = True
        elif k == 1 and first["kind"] == "msg" and len(first["norm"]) >= LONG_UNIQUE and len(hits) == 1:
            ok = True
        elif k == 1 and j == len(tail) - 1 and first["kind"] == "msg" and len(first["norm"]) >= MIN_EXTEND \
                and (first["cut"] or tail[j]["cut"] or first["norm"] != tail[j]["norm"]) and _extends(first, tail[j]):
            ok = True
        if ok:
            cand = (k, 1 if j + k == len(tail) else 0, j)
            if best is None or cand > best[0]:
                best = (cand, j, k)
    if best is None and len(first["norm"]) >= MIN_EXTEND and tail and first["kind"] == "msg":
        # a continuation that is not fuzzy-equal (a longer or a shorter piece of the same message)
        last = tail[-1]
        if last["kind"] == "msg" and _extends(first, last) and (first["cut"] or last["cut"] or first["norm"] != last["norm"]):
            return len(tail) - 1, 1
    return None if best is None else (best[1], best[2])


def _join_cut(a: str, b: str) -> "str | None":
    """The end of a equals the start of b (at least MIN_EXTEND characters): the two pieces of one message."""
    top = min(len(a), len(b))
    for k in range(top, MIN_EXTEND - 1, -1):
        if a[-k:].lower() == b[:k].lower():
            return a + b[k:]
    return None


def _upgrade(old: dict, new: dict, img: int) -> None:
    """The same message seen again: keep the longer text, drop the cut marker once it is complete, collect provenance."""
    if img not in old["sources"]:
        old["sources"].append(img)
    for r in new["reactions"]:
        if r not in old["reactions"]:
            old["reactions"].append(r)
    if old["kind"] != "msg" or new["kind"] != "msg":
        return
    o, n = old["norm"], new["norm"]
    if len(n) > len(o) and o in n:
        old["text"], old["norm"], old["cut"] = new["text"], n, new["cut"]
    elif len(o) >= len(n) and n in o:
        if n == o and old["cut"] and not new["cut"]:
            old["cut"] = False
    elif old["cut"] or new["cut"]:
        for a, b in ((old, new), (new, old)):
            j = _join_cut(a["text"], b["text"])
            if j:
                old["text"], old["norm"], old["cut"] = j, norm(j), new["cut"]
                return
        old["cut"] = old["cut"] and new["cut"]
    else:
        old["cut"] = old["cut"] and new["cut"]
    if old["joined"] or new["joined"]:
        old["joined"] = True


def merge(raw: list, names: "dict | None" = None, total: "int | None" = None) -> dict:
    """raw: one entry per screenshot, in order: {"img": n, "ok": True, "records": [...], "unclear": k, "unparsed": k, "junk": [...]}
    or {"img": n, "ok": False, "reason": "timeout", "detail": "..."}. names: {"me": ..., "them": ...} (empty means Me / Them).
    Returns {"messages": [...], "manifest": {...}, "discrepancies": [...], "names": {...}}. Pure: same input, same output."""
    names = names or {}
    me, them = (names.get("me") or "Me"), (names.get("them") or "Them")
    custom = {"me": bool(names.get("me")), "them": bool(names.get("them"))}
    shots: dict = {}
    for e in raw:
        if isinstance(e, dict) and isinstance(e.get("img"), int):
            shots[e["img"]] = e
    order = sorted(shots)
    seq: list = []
    disc: list = []
    failed: list = []
    unclear: dict = {}
    prev_failed = False

    def note(kind: str, item: "dict | None", img, detail: str) -> None:
        disc.append({"kind": kind, "item": item, "img": img, "detail": detail})

    for n in order:
        e = shots[n]
        if not e.get("ok"):
            failed.append({"img": n, "reason": e.get("reason") or "other", "detail": e.get("detail") or ""})
            seq.append({"kind": "gap", "side": None, "text": GAP_FMT.format(n=n), "norm": "", "cut": False, "sources": [n],
                        "reactions": [], "flags": {"gap"}, "joined": False})
            prev_failed = True
            continue
        items, orphans = _shot_items(e.get("records") or [])
        if e.get("unclear"):
            unclear[n] = int(e["unclear"])
        if e.get("unparsed"):
            note("unparsed", None, n, f"{e['unparsed']} line(s) were not in the R:/L: format and were left out: " + " | ".join(e.get("junk") or []))
        for o in orphans:
            note("orphan-reaction", None, n, f"a reaction at the top of the screenshot has no message above it in that screenshot: {o}")
        for it in items:
            if it["joined"]:
                it["flags"].add("joined-line")
        if not items:
            prev_failed = False
            continue
        tail = [t for t in seq[-TAIL:]]
        hit = _find_overlap(items, tail) if tail else None
        start = 0
        if hit:
            j, k = hit
            for t in range(k):
                _upgrade(tail[j + t], items[t], n)
            start = k
            if start < len(items) and j + k < len(tail):
                items[start]["flags"].add("partial-overlap")
        elif seq and not prev_failed:
            items[0]["flags"].add("no-overlap")
        for idx in range(start, len(items)):
            it = items[idx]
            if it["kind"] == "msg" and len(it["norm"]) >= 3:
                for back in seq[-DUP_WINDOW:]:
                    if back["kind"] == "msg" and back["side"] == it["side"] and similar(back["norm"], it["norm"]):
                        it["flags"].add("possible-duplicate")
                        back["flags"].add("possible-duplicate")
                        break
            seq.append(it)
        prev_failed = False

    # ---- checks on the finished sequence
    msgs = [x for x in seq if x["kind"] in ("msg", "image")]
    for it in msgs:
        if it["kind"] == "msg" and it["cut"]:
            it["flags"].add("truncated")
        if it["kind"] == "msg":
            who = me if it["side"] == "R" else them
            if (custom["me"] if it["side"] == "R" else custom["them"]) and _words_in(who, it["text"]):
                it["flags"].add("check-speaker")
    buckets: dict = {}
    for x in msgs:
        if x["kind"] == "msg" and len(x["norm"]) >= CONFLICT_MIN:
            buckets.setdefault(tuple(_DIGITS.findall(x["norm"])), []).append(x)      # a different number is a different message
    for group in buckets.values():
        grams = [{x["norm"][i:i + 5] for i in range(len(x["norm"]) - 4)} for x in group]
        index: dict = {}
        for gi, gs in enumerate(grams):
            for g in gs:
                index.setdefault(g, []).append(gi)
        common = max(40, len(group) // 20)                  # a piece found in many messages tells nothing
        kept = [{g for g in gs if len(index[g]) <= common} for gs in grams]
        for gi, a in enumerate(group):
            seen: dict = {}
            for g in kept[gi]:
                for gj in index[g]:
                    if gj > gi:
                        seen[gj] = seen.get(gj, 0) + 1
            for gj, shared in seen.items():
                b = group[gj]
                # near-identical texts share most of their 5-letter pieces; only those are compared closely
                if shared < 0.5 * min(len(kept[gi]), len(kept[gj])) or a["side"] == b["side"]:
                    continue
                if not (set(a["sources"]) & set(b["sources"])) and similar(a["norm"], b["norm"]):
                    a["flags"].add("side-conflict")
                    b["flags"].add("side-conflict")

    out, k = [], 0
    for it in seq:
        k += 1
        side = {"R": "right", "L": "left"}.get(it["side"])
        speaker = (me if it["side"] == "R" else them) if side else None
        flags = sorted(it["flags"])
        conf = 1.0
        if "side-conflict" in flags or "check-speaker" in flags:
            conf = 0.5
        elif [f for f in flags if f != "gap"]:
            conf = 0.8
        text = it["text"]
        out.append({"seq": k, "kind": {"msg": "message", "image": "message", "sep": "separator", "gap": "gap"}[it["kind"]],
                    "sources": sorted(it["sources"]), "speaker": speaker, "speaker_confidence": conf, "speaker_method": "alignment",
                    "side": side, "text": text, "image_placeholder": it["kind"] == "image" or "[image]" in text.lower(),
                    "reactions": list(it["reactions"]), "flags": flags, "cut": bool(it["cut"])})
        it["_seq"] = k
    for d in disc:
        if d["item"] is not None:
            d["seq"] = d["item"].get("_seq")
        d.pop("item", None)

    def where(it: dict) -> str:
        return f"message {it['_seq']} (screenshots {', '.join(map(str, sorted(it['sources'])))}): {it['text'][:70]}"
    for it in seq:
        for f in sorted(it["flags"]):
            if f in ("gap",):
                continue
            text = {"no-overlap": "no overlap with the previous screenshot, a screenshot may have been skipped",
                    "partial-overlap": "the overlap ended before the end of the transcript so far, check the join",
                    "possible-duplicate": "the same text from the same side appears again within a few messages",
                    "truncated": "cut off at the edge of the screen and never completed by another screenshot",
                    "check-speaker": "the text mentions the name of the person it is attributed to",
                    "side-conflict": "a near-identical message exists on the opposite side (the side may be misread)",
                    "joined-line": "a line without R:/L: was joined to this message"}.get(f, f)
            disc.append({"kind": f, "seq": it["_seq"], "img": it["sources"][0], "detail": f"{text}. {where(it)}"})
    disc.sort(key=lambda d: (d.get("seq") or 0, d["kind"], d.get("img") or 0))

    flagged = sum(1 for it in seq if it["flags"] - {"gap"})
    items_to_check = flagged + sum(1 for d in disc if d.get("seq") is None)
    read = sum(1 for n in order if shots[n].get("ok"))
    total = max(total or 0, max(order) if order else 0)
    unprocessed = max(0, total - len(order))
    manifest = {"total": total, "read": read, "failed": failed, "unprocessed": unprocessed, "items": items_to_check,
                "flagged": flagged, "unclear": unclear}
    return {"messages": out, "manifest": manifest, "discrepancies": disc, "names": {"me": me, "them": them}}


# ---- views ---------------------------------------------------------------------------------------------------------
def manifest_line(man: dict, with_items: bool = True) -> str:
    parts = [f"{man['total']} screenshot{'s' if man['total'] != 1 else ''}", f"{man['read']} read"]
    if man["failed"]:
        parts.append(f"{len(man['failed'])} unread ({', '.join(str(f['img']) for f in man['failed'])})")
    if man.get("unprocessed"):
        parts.append(f"{man['unprocessed']} not processed")
    if with_items:
        parts.append(f"{man['items']} item{'s' if man['items'] != 1 else ''} to check")
    return " \u00b7 ".join(parts)


def _body_lines(res: dict, flags: bool) -> list:
    lines = []
    for m in res["messages"]:
        if m["kind"] == "separator":
            lines.append(f"--- {m['text']} ---")
            continue
        if m["kind"] == "gap":
            lines.append(m["text"])
            continue
        mark = ""
        if flags:
            mark = (" [cut]" if m["cut"] else "") + (FLAG_MARK if m["flags"] else "")
        lines.append(f"{m['speaker']}: {m['text']}{mark}")
        for r in m["reactions"]:
            lines.append(f"  [reaction: {r}]")
    return lines


def render_txt(res: dict) -> str:
    """The transcript as shown to people: manifest header, then the messages; ' \u2691' marks a message that needs a look."""
    return manifest_line(res["manifest"]) + "\n\n" + "\n".join(_body_lines(res, True)) + "\n"


def render_context(res: dict) -> str:
    """The clean text pinned to a chat: manifest line, a short flag count, the messages, no flag marks."""
    man = res["manifest"]
    head = manifest_line(man, with_items=False)
    if man["items"]:
        head += f"\n({man['items']} item{'s' if man['items'] != 1 else ''} flagged)"
    return head + "\n\n" + "\n".join(_body_lines(res, False)) + "\n"


def render_jsonl(res: dict) -> str:
    keys = ("seq", "sources", "speaker", "speaker_confidence", "speaker_method", "side", "text", "image_placeholder", "reactions", "flags", "kind")
    return "".join(json.dumps({k: m[k] for k in keys}, ensure_ascii=False) + "\n" for m in res["messages"])


def render_report(res: dict) -> str:
    man, names = res["manifest"], res["names"]
    out = ["Import report", manifest_line(man), "",
           f"Speakers: bubbles on the right of the screen are {names['me']}, bubbles on the left are {names['them']}. "
           "The side is read from the screenshot and the name is added by the hub (method: alignment).", "", "Coverage",
           f"  screenshots: {man['total']}", f"  read: {man['read']}", f"  unread: {len(man['failed'])}"]
    for f in man["failed"]:
        out.append(f"    {f['img']}: {f['reason']}" + (f" ({f['detail']})" if f["detail"] else ""))
    if man.get("unprocessed"):
        out.append(f"  not processed (job stopped or cancelled): {man['unprocessed']}")
    out += ["", f"Items to check: {man['items']}"]
    for d in res["discrepancies"]:
        ref = f"message {d['seq']}" if d.get("seq") else f"screenshot {d.get('img')}"
        out.append(f"  - [{d['kind']}] {ref}: {d['detail']}")
    if not res["discrepancies"]:
        out.append("  (none)")
    if man["unclear"]:
        out += ["", "Unclear words ([unclear]) per screenshot"] + [f"  screenshot {n}: {c}" for n, c in sorted(man["unclear"].items())]
    return "\n".join(out) + "\n"
