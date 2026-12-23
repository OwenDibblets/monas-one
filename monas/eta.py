"""Reply-time estimates, learned from this hub's own history.

For every (computer, model) the hub remembers the last 40 finished replies: how big the prompt was, how fast the prompt
was read, how long the first word took, how long the reply was, how fast it was written, whether thinking was on, and
whether the model had to be loaded first. From those it predicts a new reply:

    time to first word  = prompt size / prompt speed + the usual fixed overhead (+ the usual load time if the model has
                          been idle for as long as it was before the replies that needed a load)
    reply length        = the middle of recent replies with the same thinking setting
    writing speed       = the middle of recent replies

The page then refines this while the reply streams, using the speed it actually sees. Only numbers are stored: no text,
no prompts, no names of chats. The file is <data>/eta.json.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

MAX_SAMPLES = 40
MAX_KEYS = 80
CHARS_PER_TOKEN = 3.6
IMAGE_TOKENS = 900              # a rough charge per attached image
COLD_EXTRA_S = 6.0              # a first word this much slower than the prompt explains counts as "had to load the model"
DEFAULT_COLD_IDLE_S = 20 * 60   # until we have seen a load, assume models stay loaded for 20 minutes


def prompt_tokens_estimate(messages) -> int:
    chars, images = 0, 0
    for m in messages if isinstance(messages, list) else []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("text"), str):
                    chars += len(part["text"])
                elif part.get("type") in ("image_url", "image"):
                    images += 1
    return int(chars / CHARS_PER_TOKEN) + images * IMAGE_TOKENS + 8 * (len(messages) if isinstance(messages, list) else 0)


def _med(values: list) -> "float | None":
    v = [x for x in values if isinstance(x, (int, float)) and x > 0]
    return float(statistics.median(v)) if v else None


class EtaModel:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = {}
        try:
            raw = json.loads(self.path.read_text())
            if isinstance(raw, dict):
                self.data = {k: [s for s in v if isinstance(s, dict)][-MAX_SAMPLES:] for k, v in raw.items() if isinstance(v, list)}
        except (OSError, ValueError, RecursionError):
            self.data = {}

    @staticmethod
    def key(device: str, model: str) -> str:
        return f"{str(device)[:60]}|{str(model)[:100]}"

    # ---- learning
    def add(self, device: str, model: str, timings: dict, thinking: bool = False, now: "float | None" = None) -> None:
        """Remember one finished reply. Ignores replies too short to say anything about speed."""
        try:
            ct = int(timings.get("completion_tokens") or 0)
            ttft = float(timings.get("ttft_ms") or 0) / 1000
            if ct < 4 or ttft <= 0:
                return
            now = time.time() if now is None else now
            k = self.key(device, model)
            rows = self.data.setdefault(k, [])
            pt = int(timings.get("prompt_tokens") or 0)
            ptps = timings.get("prompt_tps")
            read = (pt / ptps) if (pt and ptps) else 0.0
            gap = (now - rows[-1]["ts"]) if rows else None
            cold = bool(gap is not None and gap > 60 and ttft - read > COLD_EXTRA_S)
            rows.append({"ts": round(now, 1), "pt": pt, "ptps": ptps, "ttft": round(ttft, 2), "ct": ct, "gtps": timings.get("gen_tps"),
                         "think": bool(thinking), "cold": cold, "gap": round(gap, 0) if gap is not None else None})
            del rows[:-MAX_SAMPLES]
            while len(self.data) > MAX_KEYS:
                self.data.pop(min(self.data, key=lambda x: self.data[x][-1]["ts"] if self.data[x] else 0))
            self._save()
        except (TypeError, ValueError, KeyError):
            return

    def _save(self) -> None:
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, separators=(",", ":")))
            os.chmod(tmp, 0o600)
            tmp.replace(self.path)
        except OSError:
            pass

    # ---- predicting
    def predict(self, device: str, model: str, prompt_tokens: int, thinking: bool = False, now: "float | None" = None) -> "dict | None":
        """{ttft, tok, tps, n, cold} in seconds / tokens / tokens-per-second, or None when there is nothing to go on."""
        rows = self.data.get(self.key(device, model)) or []
        if not rows:
            return None
        now = time.time() if now is None else now
        recent = rows[-20:]
        warm = [r for r in recent if not r.get("cold")] or recent
        tps = _med([r.get("gtps") for r in recent])
        same = [r for r in recent if r.get("think") == bool(thinking)]
        tok = _med([r.get("ct") for r in (same if len(same) >= 3 else recent)])
        if tps is None or tok is None:
            return None
        ptps = _med([r.get("ptps") for r in warm])
        if ptps:
            overhead = _med([max(0.05, r["ttft"] - (r["pt"] / r["ptps"] if r.get("pt") and r.get("ptps") else 0)) for r in warm]) or 0.3
            ttft = prompt_tokens / ptps + overhead
        else:                                                   # no prompt speed recorded: scale the usual first-word time by size
            base = _med([r.get("ttft") for r in warm]) or 1.0
            sizes = _med([r.get("pt") for r in warm])
            ttft = base * (max(prompt_tokens, 1) / sizes) if sizes else base
        cold = False
        colds = [r for r in rows if r.get("cold")]
        if colds:
            idle = now - rows[-1]["ts"]
            gaps = [r["gap"] for r in colds if r.get("gap")]
            if idle > (min(gaps) if gaps else DEFAULT_COLD_IDLE_S):
                extra = _med([r["ttft"] - (r["pt"] / r["ptps"] if r.get("pt") and r.get("ptps") else 0) for r in colds]) or 0.0
                ttft, cold = ttft + max(0.0, extra - (_med([max(0.05, r["ttft"] - (r["pt"] / r["ptps"] if r.get("pt") and r.get("ptps") else 0)) for r in warm]) or 0)), True
        return {"ttft": round(max(ttft, 0.1), 2), "tok": int(tok), "tps": round(tps, 2), "n": len(rows), "cold": cold}
