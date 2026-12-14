"""Qwen tool-call and reasoning parser.

Qwen3.5 / 3.6 / 4 write tool calls as XML text:

    <tool_call>
    <function=terminal>
    <parameter=command>
    df -h
    </parameter>
    </function>
    </tool_call>

Several calls can follow each other in one reply. Some servers return that text
untouched. This module turns it into OpenAI-style `tool_calls`.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


@dataclass
class ParsedReply:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


def split_reasoning(text: str) -> tuple[str, str]:
    """Split `<think>...</think>` from the visible answer.

    A `<tool_call>` that starts inside an unclosed think block ends the
    reasoning at that point, so the call is not lost inside it.
    """
    start = text.find(THINK_OPEN)
    end = text.find(THINK_CLOSE)
    if start == -1 and end == -1:
        return "", text
    if end != -1:
        reasoning = text[:end].replace(THINK_OPEN, "", 1).strip()
        return reasoning, text[end + len(THINK_CLOSE):].lstrip("\n")
    # No closing tag: the model either never closed it, or went straight to a call.
    call = text.find(TOOL_OPEN)
    body = text.replace(THINK_OPEN, "", 1)
    if call == -1:
        return body.strip(), ""
    call_in_body = body.find(TOOL_OPEN)
    return body[:call_in_body].strip(), body[call_in_body:]


class StreamSplitter:
    """Split a stream of text pieces into reasoning and content pieces.

    Qwen chat templates often put `<think>` in the prompt, so the reply starts
    inside the think block. Pass `in_think=True` for that case.
    """

    def __init__(self, in_think: bool = False):
        self.in_think = in_think
        self.buf = ""
        self._strip_lead = False

    def _hold(self, tag: str) -> int:
        """Length of a buffer suffix that could be the start of `tag`."""
        for n in range(min(len(tag) - 1, len(self.buf)), 0, -1):
            if tag.startswith(self.buf[-n:]):
                return n
        return 0

    def feed(self, piece: str) -> list[tuple[str, str]]:
        self.buf += piece
        out: list[tuple[str, str]] = []
        while True:
            tag = THINK_CLOSE if self.in_think else THINK_OPEN
            kind = "reasoning" if self.in_think else "content"
            i = self.buf.find(tag)
            if i != -1:
                if self.buf[:i]:
                    out.append((kind, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.in_think = not self.in_think
                self._strip_lead = not self.in_think
                continue
            keep = self._hold(tag)
            emit = self.buf[: len(self.buf) - keep] if keep else self.buf
            self.buf = self.buf[len(emit):]
            if self._strip_lead and emit:
                emit = emit.lstrip("\n")
                if emit:
                    self._strip_lead = False
            if emit:
                out.append((kind, emit))
            return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        if not rest:
            return []
        return [("reasoning" if self.in_think else "content", rest)]


def _schema_types(tools: list[dict] | None, func: str, param: str) -> list[str]:
    for tool in tools or []:
        fn = tool.get("function", tool)
        if fn.get("name") != func:
            continue
        prop = (fn.get("parameters") or {}).get("properties", {}).get(param, {})
        t = prop.get("type", "string")
        return t if isinstance(t, list) else [t]
    return ["string"]


def _convert(value: str, types: list[str]):
    # The model wraps each value in one leading and one trailing newline.
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    if "string" in types and len(types) == 1:
        return value
    stripped = value.strip()
    if stripped == "null" and "null" in types:
        return None
    for t in types:
        try:
            if t == "integer":
                return int(stripped)
            if t == "number":
                return float(stripped)
            if t == "boolean" and stripped.lower() in ("true", "false"):
                return stripped.lower() == "true"
            if t in ("object", "array"):
                return json.loads(stripped)
        except ValueError:
            continue
    return value


def _call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def _parse_block(block: str, tools: list[dict] | None) -> dict | None:
    fn = _FUNCTION.search(block)
    if fn:
        name, body = fn.group(1), fn.group(2)
        args = {}
        for p_name, p_val in _PARAM.findall(body):
            args[p_name] = _convert(p_val, _schema_types(tools, name, p_name))
        return _make_call(name, args)
    # Older Qwen format: JSON inside <tool_call>.
    try:
        data = json.loads(block.strip())
        name = data["name"]
        args = data.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        return _make_call(name, args)
    except (ValueError, KeyError, TypeError):
        return None


def _make_call(name: str, args: dict) -> dict:
    return {
        "id": _call_id(),
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def parse_reply(text: str, tools: list[dict] | None = None, reasoning: str = "") -> ParsedReply:
    """Turn raw model text into reasoning, visible content and tool calls."""
    think, rest = split_reasoning(text)
    reasoning = "\n".join(p for p in (reasoning, think) if p)
    calls = []
    for block in _TOOL_BLOCK.findall(rest):
        call = _parse_block(block, tools)
        if call:
            calls.append(call)
    content = _TOOL_BLOCK.sub("", rest).strip() if calls else rest.strip()
    return ParsedReply(reasoning=reasoning.strip(), content=content, tool_calls=calls)
