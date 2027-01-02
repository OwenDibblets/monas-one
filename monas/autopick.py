"""Which of your ready models suits a task.

Only models that are already loaded on your own computers are considered, so choosing never makes an engine
load or swap a model, and never costs money. It goes by the model's name: a coder model for code, the biggest
one for long or careful work and for the agent, the smallest for a quick question.
"""

from __future__ import annotations

import re

_CODE = re.compile(r"```|\b(code|coding|script|function|bug|debug|refactor|python|swift|javascript|typescript|html|css|sql|"
                   r"regex|compile|stack trace|unit test)\b", re.I)
_HARD = re.compile(r"\b(plan|analy[sz]e|compare|research|design|explain why|step by step|in detail|essay|report|draft|"
                   r"strategy|prove|review|summari[sz]e)\b", re.I)
_CODER = re.compile(r"coder|code|devstral|starcoder", re.I)
_NOT_CHAT = re.compile(r"embed|rerank|whisper|tts", re.I)
_SIZE = re.compile(r"(?<![a-z0-9.])(\d{1,3}(?:\.\d+)?)b(?![a-z])", re.I)


def size(name: str) -> float:
    """Billions of parameters as written in the name; 0 when it doesn't say."""
    return max((float(m) for m in _SIZE.findall(name)), default=0.0)


def pick(prompt: str, models: list, agent: bool = False) -> "str | None":
    """The model for this task, or None to leave the usual automatic choice alone."""
    models = [m for m in dict.fromkeys(models) if not _NOT_CHAT.search(m)]
    if len(models) < 2:
        return None
    sized = sorted((m for m in models if size(m)), key=size)
    if not agent and _CODE.search(prompt):
        coders = [m for m in models if _CODER.search(m)]
        if coders:
            return max(coders, key=size)
    if not sized:
        return None
    if agent or len(prompt) > 600 or _HARD.search(prompt) or _CODE.search(prompt):
        return sized[-1]
    # A quick question: the smallest that isn't tiny (under 4B makes too many mistakes to trust unwatched).
    return next((m for m in sized if size(m) >= 4), sized[-1])
