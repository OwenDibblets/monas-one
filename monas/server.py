"""monas one hub: one address for apps and phones. It never loads a model.

It keeps the list of computers, decides which one answers each request, enforces local-only
channels, and serves the web app. Engines (qengine, Strata, LM Studio, cloud APIs) do the model work.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import re
import socket
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import unquote

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.datastructures import Headers, MutableHeaders

from . import __version__
from . import chatstore
from . import discovery
from .batch import BatchEngine, BatchError
from .blobs import MAX_BLOB, BlobError
from .chatstore import MAX_BODY, ChatError, ChatStore, norm_channel, sse_stream
from .devices import DeviceRegistry, normalize_url
from . import extract as mx
from . import ctxwin
from . import eta as etamod
from . import webtools
from . import agent
from . import autopick
from . import membackup
from . import memstore
from . import recall as rc
from .chatindex import ChatIndex, past_chat_hits
from .embed import Embedder
from .mine import MineJob
from .memwork import MemoryWorker
from .hub import (HubConfig, NoRoute, Router, _UNSET, bearer, flag_true, host_allowed, is_direct_loopback,
                  machine_host_names, needs_auth, sees_images, split_channel)
from .push import PushService, install as install_push
from .parser import StreamSplitter, parse_reply
from .projects import ProjectStore
from .schedules import ScheduleStore
from .tasks import PROPOSAL_STATES, TaskError, TaskStore, parse_proposals
from .updater import Updater
from .upstream import Completion, NoVision, Upstream, drop_old_images, has_images, last_turn_has_images

UI_DIR = Path(__file__).parent / "ui"
CHAT_BODY_LIMIT = 24 * 1024 * 1024   # /v1/chat/completions only: room for 4 pictures with their text and history
NO_VISION_TEXT = "This model can't read images. Pick a vision model."
_DATA_URL = re.compile(r"data:([A-Za-z0-9.+/-]{1,40});base64,([A-Za-z0-9+/=_-]{64,})")
LOG_MAX = 1000


def redact(text: str) -> str:
    """Make a string safe for the log: a data: URL becomes a short note and long text is cut."""
    text = _DATA_URL.sub(lambda m: f"data:{m.group(1)};base64,<{len(m.group(2))} chars>", text)
    return text if len(text) <= LOG_MAX else text[:LOG_MAX] + f"... ({len(text) - LOG_MAX} more characters)"


class BodyTooLarge(HTTPException):
    def __init__(self):
        super().__init__(413, "Request body is over 24 MB")
LOCAL_HEADER = "x-monas-local-only"
PLACEHOLDER = (
    "<!doctype html><title>monas one</title><body style='font-family:system-ui;padding:2rem'>"
    "<h1>monas one is running</h1><p>The UI files are missing. The API still works at "
    "<code>/v1</code> and <code>/api</code>.</p></body>"
)


def default_data_dir() -> Path:
    import os

    return Path(os.environ.get("MONAS_HOME", Path.home() / ".monas"))


class LogBuffer:
    """Ring buffer of log entries with increasing ids."""

    def __init__(self, size: int = 500):
        self._entries: deque[dict] = deque(maxlen=size)
        self._next = 1

    def add(self, level: str, msg: str) -> int:
        self._entries.append({"id": self._next, "ts": time.time(), "level": level, "msg": redact(str(msg))})
        self._next += 1
        return self._next - 1

    def since(self, since: int = 0) -> dict:
        return {"entries": [e for e in self._entries if e["id"] >= since], "next": self._next}


def _err(status: int, message: str, kind: str = "bad_request") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _chunk(cid: str, model: str, delta: dict, finish: str | None = None, usage: dict | None = None,
           timings: dict | None = None, extra: dict | None = None) -> str:
    body = {
        "id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        body["usage"] = usage
    if timings:
        body["timings"] = timings
    if extra:
        body.update(extra)
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def _rate(tokens, seconds):
    return round(tokens / seconds, 1) if tokens and seconds and seconds > 0 else None


def build_timings(start: float, first: "float | None", end: float, prompt_tokens: int,
                  completion_tokens: int, stats: "dict | None") -> dict:
    """Per-request numbers. The engine's own stats win; otherwise these are wall-clock estimates."""
    total = end - start
    ttft = (first - start) if first is not None else total
    gen_window = (end - first) if first is not None else total
    if stats:
        p_tok = int(stats.get("prompt_tokens") or prompt_tokens or 0)
        c_tok = int(stats.get("generation_tokens") or completion_tokens or 0)
        p_tps = round(stats["prompt_tps"], 1) if stats.get("prompt_tps") else None
        g_tps = round(stats["generation_tps"], 1) if stats.get("generation_tps") else _rate(c_tok, gen_window)
        estimated = False
    else:
        p_tok, c_tok = int(prompt_tokens or 0), int(completion_tokens or 0)
        p_tps = _rate(p_tok, ttft) if first is not None else None
        g_tps = _rate(c_tok, gen_window)
        estimated = True
    if c_tok < 4:
        g_tps = None
    return {"prompt_tokens": p_tok, "completion_tokens": c_tok, "ttft_ms": round(ttft * 1000, 1),
            "total_ms": round(total * 1000, 1), "prompt_tps": p_tps, "gen_tps": g_tps, "estimated": estimated}


def _finish(comp: Completion, tool_calls: list) -> str:
    if tool_calls:
        return "tool_calls"
    return comp.finish_reason if comp.finish_reason in ("stop", "length") else "stop"


KEEPALIVE = ": keep-alive\n\n"          # an SSE comment: ignored by clients, but bytes on the wire
KEEPALIVE_SECONDS = 10.0                # how long a stream may be silent before one is sent
SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


async def with_keepalive(agen, every: "float | None" = None):
    """Pass an async generator of SSE text through, adding a comment line whenever it is silent for `every` seconds."""
    every = KEEPALIVE_SECONDS if every is None else every
    it = agen.__aiter__()
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(it.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=every)
            if not done:
                yield KEEPALIVE
                continue
            try:
                item = pending.result()
            except StopAsyncIteration:
                pending = None
                break
            pending = None
            yield item
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
            try:
                await pending
            except BaseException:
                pass
        aclose = getattr(agen, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass


def _resolve(comp: Completion, tools) -> tuple[str, str, list]:
    """Return (reasoning, content, tool_calls), parsing raw text so tool calls always come out structured."""
    if comp.tool_calls:
        return comp.reasoning, comp.content, comp.tool_calls
    if comp.raw:
        parsed = parse_reply(comp.content, tools, reasoning=comp.reasoning)
        return parsed.reasoning, parsed.content, parsed.tool_calls
    return comp.reasoning, comp.content, []


def connect_failed(exc: BaseException) -> bool:
    """The engine could not be reached at all, so nothing was sent or received."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


def create_app(*, data_dir: "Path | None" = None, port: int = 1250, device_transport=None,
               health_watch: bool = False) -> FastAPI:
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    logs = LogBuffer()
    started = time.time()
    metrics: deque = deque(maxlen=200)
    total = {"n": 0}
    devices = DeviceRegistry(data_dir / "devices.json", transport=device_transport)
    hub = HubConfig(data_dir / "hub.json")
    router = Router(hub, devices)
    upstreams: dict = {}
    tasks = TaskStore(data_dir / "tasks.json")
    schedules = ScheduleStore(data_dir / "schedules.json")
    projects = ProjectStore(data_dir / "projects.json")
    chats = ChatStore(data_dir / "chat")
    pushsvc = PushService(data_dir, chats=chats, logs=logs)      # Web Push (monas/push.py)
    tasks.on_change = lambda: chats._publish(None, chatstore.sse_event("tasks", {"n": time.time()}))   # other devices refetch /api/tasks

    def _favs() -> list:
        """Favourite model ids from the synced settings (the first choice when a request names no model)."""
        try:
            v = json.loads((chats.prefs.get("values", {}).get("favs") or {}).get("v") or "[]")
            return [m for m in v if isinstance(m, str)] if isinstance(v, list) else []
        except ValueError:
            return []
    router.favs = _favs
    running: set = set()
    gen_jobs: dict = {}      # (channel id, reply id) -> the task writing that reply
    gen_stopped: set = set()  # replies you stopped: they keep what was written and count as finished
    store = memstore.MemoryStore(data_dir / "memory")      # built-in memory (monas/memstore.py), always on
    store.on_change = lambda what: chats._publish(None, chatstore.sse_event("memory", {"what": what, "n": time.time()}))
    chatindex = ChatIndex(chats)                          # search over every stored chat message (monas/chatindex.py)
    chats.on_emit = chatindex.touch
    app_seed = store.seed_once() if os.environ.get("MONAS_SEED", "1") != "0" else None                          # starter memory, once, on the first start with an empty store
    streaming: dict = {}     # device id -> replies being written right now (the memory worker waits for a free device)

    app = FastAPI(title="monas one", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.hub, app.state.devices, app.state.router, app.state.logs = hub, devices, router, logs
    app.state.chats = chats
    app.state.push = pushsvc

    def upstream_for(hit: dict) -> Upstream:
        dev = hit["device"]
        key = (dev["id"], hit["upstream_model"])
        up = upstreams.get(key)
        if up is None:
            url = dev["url"].rstrip("/")
            url = url if url.endswith("/v1") else f"{url}/v1"
            up = Upstream(url, hit["upstream_model"], headers=devices.auth_headers(dev["id"]),
                          transport=device_transport)
            upstreams[key] = up
        return up

    async def close_upstreams(device_id: str | None = None) -> None:
        for key in [k for k in upstreams if device_id is None or k[0] == device_id]:
            await upstreams.pop(key).close()

    async def find_device(name: str):
        devs = await router._snapshot()
        return router._find(devs, name)

    embedder = Embedder(store, find_device, devices.auth_headers, device_transport)
    app.state.store, app.state.embedder = store, embedder
    eta = etamod.EtaModel(data_dir / "eta.json")          # how long replies usually take on each computer/model (numbers only)
    learned_path = data_dir / "ctx_learned.json"
    try:
        ctx_learned = {k: v for k, v in json.loads(learned_path.read_text()).items() if isinstance(v, int)}
    except (OSError, ValueError, AttributeError):
        ctx_learned = {}

    props_tried: set = set()

    async def probe_props(hit_: dict, backend_) -> None:
        """Once per computer: a llama.cpp style server states its window on /props. Quiet and best-effort."""
        did = hit_["device"].get("id", "")
        if did in props_tried or hit_["device"].get("cloud") or hit_["device"].get("ctx"):
            return
        props_tried.add(did)
        try:
            root = str(backend_.base_url).rstrip("/")
            root = root[:-3] if root.endswith("/v1") else root
            r = await asyncio.wait_for(backend_.client.get(f"{root}/props"), timeout=5)
            n = ((r.json() or {}).get("default_generation_settings") or {}).get("n_ctx") if r.status_code == 200 else None
            if isinstance(n, int) and n >= 512:
                learn_ctx(hit_, f"n_ctx {n} context")
        except Exception:
            pass

    def learn_ctx(hit_: "dict | None", text: str) -> None:
        """A model said "too long, my window is N": remember N for that model (a number only, never the text)."""
        try:
            n = ctxwin.parse_overflow(text)
            if not n or not hit_:
                return
            key = f"{hit_['device'].get('id', '')}|{hit_.get('upstream_model') or ''}"
            if ctx_learned.get(key) != n:
                ctx_learned[key] = n
                if len(ctx_learned) > 200:
                    ctx_learned.pop(next(iter(ctx_learned)))
                tmp = learned_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(ctx_learned)); os.replace(tmp, learned_path)
        except Exception:
            pass

    summaries = ctxwin.SummaryCache()                         # folded-chat summaries, in memory only
    app.state.eta = eta

    # Which saved facts went into which reply, kept on the hub so every device (and a cleared browser) can show the
    # "Used N memories" chip. Ids only, never fact text. Newest 500 replies.
    used_path = data_dir / "memused.json"
    try:
        memused: dict = json.loads(used_path.read_text()) if used_path.exists() else {}
        if not isinstance(memused, dict):
            memused = {}
    except (OSError, ValueError):
        memused = {}

    def note_used(reply_id: str, ids: list, chat_n: int) -> None:
        if not reply_id or not (ids or chat_n) or len(reply_id) > 64:
            return
        memused[reply_id] = {"ids": [str(i)[:40] for i in ids[:20]], "n": len(ids), "chats": int(chat_n)}
        while len(memused) > 500:
            memused.pop(next(iter(memused)))
        try:
            tmp = used_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(memused))
            os.chmod(tmp, 0o600)
            tmp.replace(used_path)
        except OSError:
            pass

    async def fold_context(messages: list, backend, win: int):
        """Fold the oldest part of a long chat into a short summary made by the same model. Returns (messages, info) or None."""
        pl = ctxwin.plan(messages, win)
        if not pl:
            return None
        head, folded, kept = pl
        rest = messages[len(head):]
        cut = len(folded)
        hit_ = summaries.find(rest)
        if hit_:
            n, text = hit_
            cand = ctxwin.apply(head, text, rest[n:])
            if etamod.prompt_tokens_estimate(cand) <= win * ctxwin.TRIGGER:
                return cand, {"n": n, "id": ctxwin._hash(rest[:n]), "reused": True}
        req = ctxwin.summary_request(rest[hit_[0]:cut], hit_[1]) if hit_ and hit_[0] <= cut else ctxwin.summary_request(rest[:cut])
        comp = await asyncio.wait_for(backend.complete(req), timeout=180)
        text = (comp.content or "").strip()
        if not text:
            return None
        summaries.put(rest, cut, text)
        return ctxwin.apply(head, text, kept), {"n": cut, "id": ctxwin._hash(rest[:cut]), "reused": False}

    @app.get("/api/ctx/summary/{sid}")
    async def ctx_summary(sid: str, request: Request):
        _privileged(request)
        for h, (n, text) in summaries.items.items():
            if h == sid:
                return {"id": sid, "messages": n, "summary": text}
        raise HTTPException(404, "That summary is no longer kept. It is made again when the chat gets long.")

    web_client = httpx.AsyncClient()
    last_use: dict = {}              # the local model most recently used: {hit, ts, ping}
    frozen_mem: dict = {}            # conversation -> the memory message it was last given (see prepare_memory)
    FREEZE_SECONDS = 1500

    def conv_key(messages: list) -> "str | None":
        """A short fingerprint of how a conversation starts (and of the memory settings), so follow-up messages are
        recognised as the same chat, and changing a setting starts fresh."""
        for m in messages:
            if isinstance(m, dict) and m.get("role") != "system":
                sig = json.dumps(store.settings, sort_keys=True, default=str)
                return hashlib.sha256((sig + str(m.get("role")) + rc._content_text(m)[:600]).encode("utf-8", "ignore")).hexdigest()[:20]
        return None

    async def prepare_memory(messages: list, hit: "dict | None", exclude: "set | None" = None,
                             current: "str | None" = None) -> tuple:
        """Recall saved facts (and short snippets from other past chats) for this request.
        Returns (messages, status, fact ids, memory message or None, number of past-chat snippets).

        status: used | none | unavailable | skipped-cloud. Everything goes into ONE system message at the very front,
        for this request only (a copy: it is never stored in chat history, tasks or logs). A non-local route
        never receives it: with a cloud device the injection is skipped."""
        mode_all = store.settings.get("recall_mode", "all") == "all"
        key = (conv_key(messages) + "|" + str(current or "")) if mode_all and conv_key(messages) else None
        fz = frozen_mem.get(key) if key else None
        if fz and time.time() - fz["ts"] < FREEZE_SECONDS and not (exclude and exclude & set(fz["ids"])):
            # Same chat, a few minutes later: send the SAME memory text, so the model's prompt cache still matches the
            # start of the prompt and it only has to read what is new. (A new fact saved meanwhile appears after a pause,
            # in a new chat, or once something it names is forgotten.)
            try:
                live_ids = {f["id"] for f in store.live()}
            except Exception:
                live_ids = set()
            if set(fz["ids"]) <= live_ids:
                fz["ts"] = time.time()
                if hit is None or hit["device"].get("cloud"):
                    return messages, "skipped-cloud", [], None, 0
                out = rc.inject(messages, fz["content"])
                return out, "used", list(fz["ids"]), out[0], fz["chats"]
        try:
            live = store.live()
            res = rc.Recall()
            if live:
                cos = None
                if embedder.enabled():
                    cos = await embedder.scores(rc.last_user_text(messages), live)
                if store.settings.get("recall_mode", "all") == "all":
                    dev, um = ((hit or {}).get("device") or {}), ((hit or {}).get("upstream_model") or "")
                    win, _ = ctxwin.window_for(dev, um, "", store.settings.get("ctx_default", 32768), ctx_learned)
                    toks = min(int(store.settings.get("recall_tokens", 3000)), int(win * 0.15))
                    res = rc.recall(live, messages, exclude=exclude, cosine=cos, everything=True, budget=max(1500, int(toks * 3.5)))
                else:
                    res = rc.recall(live, messages, k=store.settings["max_recall"], exclude=exclude, cosine=cos)
            chat_hits = []
            if store.settings.get("use_past_chats", True):
                chat_hits = past_chat_hits(chatindex, rc.last_user_text(messages), current)
        except Exception as exc:
            logs.add("error", f"memory recall failed: {exc.__class__.__name__}")
            return messages, "unavailable", [], None, 0
        if not res.items and not chat_hits:
            return messages, "none", [], None, 0
        if hit is None or hit["device"].get("cloud"):
            return messages, "skipped-cloud", [], None, 0
        content = rc.format_block(res.items, chat_hits)
        if key:
            frozen_mem[key] = {"ts": time.time(), "content": content, "ids": list(res.ids), "chats": len(chat_hits)}
            while len(frozen_mem) > 60:
                frozen_mem.pop(next(iter(frozen_mem)))
        out = rc.inject(messages, content)
        return out, "used", res.ids, out[0], len(chat_hits)

    def memory_headers(status: str, ids: list, chat_n: int = 0) -> dict:
        h = {"X-Monas-Memory": status, "X-Monas-Memory-Count": str(len(ids)), "X-Monas-Memory-Chats": str(chat_n)}
        if ids:
            h["X-Monas-Memory-Ids"] = ",".join(ids[:20])
        return h

    def keep_memory_local(req: dict, hit: dict, mem_msg) -> bool:
        """Router-level guard: the memory message must never reach a non-local device (a failover can change the device).
        Removes it from the request when the chosen device is a cloud one. Returns True when it removed it."""
        if mem_msg is not None and hit["device"].get("cloud"):
            req["messages"] = [m for m in req["messages"] if m is not mem_msg]
            return True
        return False

    async def mem_call_model(channel: str, hint: "str | None", messages: list):
        """One local, non-streaming call for the extractor. Never a cloud device. None when no local model answers."""
        model = store.settings.get("memory_model") or hint or hub.default_model(channel) or None
        try:
            hit = await router.resolve(model, channel, force_local=True)
        except NoRoute:
            return None
        if hit["device"].get("cloud"):
            return None
        think = store.settings.get("memory_think", True)
        req = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 2400 if think else 700, "enable_thinking": bool(think)}
        use_auto(req, hit)
        comp = await upstream_for(hit).complete(req)
        return _resolve(comp, None)[1]

    async def mem_busy(hint: "str | None") -> bool:
        if not any(streaming.values()):
            return False
        try:
            model = store.settings.get("memory_model") or hint or None
            hit = await router.resolve(model, None, force_local=True)
            return streaming.get(hit["device"]["id"], 0) > 0
        except Exception:
            return True

    memwork = MemoryWorker(store, mem_call_model, mem_busy, logs.add)
    app.state.memwork = memwork
    mine = MineJob(store, chats, memwork, lambda: any(streaming.values()), logs.add)   # 'Learn from past chats'
    app.state.mine, app.state.chatindex = mine, chatindex

    def use_auto(req: dict, hit: dict, asked: "str | None" = None) -> None:
        """When the hub chose the model (the request named none), write the choice into the request.
        hit["asked"] remembers what was asked, so a failover chooses again instead of insisting on the same model."""
        if hit.get("auto_model"):
            hit["asked"] = req.get("model") if asked is None else asked
            req["model"] = hit["auto_model"]

    async def complete_with_failover(req: dict, hit: dict, channel: str | None, force_local: bool, mem_msg=None):
        """Complete on the chosen device; if it cannot be reached, drop the stale probe and try the next route once."""
        try:
            return await upstream_for(hit).complete(req), hit
        except Exception as exc:
            if not connect_failed(exc):
                raise
        logs.add("error", f"{hit['device']['name']}: could not connect; trying the next route")
        router.forget()
        asked = hit.get("asked") if hit.get("auto_model") else req.get("model")
        hit = await router.resolve(asked, channel, force=True, force_local=force_local, exclude={hit["device"]["id"]})
        use_auto(req, hit, asked)
        keep_memory_local(req, hit, mem_msg)
        return await upstream_for(hit).complete(req), hit

    async def suited_model(prompt: str, agent_task: bool, channel: "str | None") -> "str | None":
        """A task that names no model goes to the ready model that suits it (see monas/autopick.py)."""
        if hub.default_model(channel):
            return None
        ready = []
        for d in (await router._snapshot(False)).values():
            if d.get("state") == "online" and not d.get("cloud"):
                ready += d["loaded"] if d.get("loaded") is not None else d.get("models") or []
        favourites = [m for m in (router.favs() or [] if router.favs else []) if m in ready]
        name = autopick.pick(prompt, favourites or ready, agent=agent_task)    # a single favourite is left to auto
        if name:
            try:
                await router.resolve(name, channel, force_local=True)
            except NoRoute:
                return None
        return name

    async def run_completion(messages: list, model: str | None, channel: str | None, force_local: bool) -> dict:
        """One non-streaming completion through the router, used by tasks."""
        _, req = split_channel({"model": model, "messages": messages, "channel": channel}, {}, hub)
        hit = await router.resolve(req.get("model"), channel, force_local=force_local)
        use_auto(req, hit)
        req["messages"], _st, _ids, mem_msg, _n = await prepare_memory(req["messages"], hit)
        comp, hit = await complete_with_failover(req, hit, channel, force_local, mem_msg)
        reasoning, content, _calls = _resolve(comp, None)
        return {"content": content, "reasoning": reasoning, "device": hit["device"]["name"], "model": req.get("model")}

    async def run_agent(task_id: str, history: list, model: "str | None", channel: "str | None") -> dict:
        """The browse-only agent, on your own computers only and without memory (see monas/agent.py)."""
        used = {"device": ""}
        if not store.settings.get("web_access") or hub.is_local_only(channel):
            return {"content": "Web access is off here, so the agent can't browse. Turn it on in your hub's settings.",
                    "reasoning": "", "device": ""}

        async def ask(messages: list, tools: "list | None") -> tuple:
            _, req = split_channel({"model": model, "messages": messages, "channel": channel}, {}, hub)
            hit = await router.resolve(req.get("model"), channel, force_local=True)
            use_auto(req, hit)
            req["temperature"], req["chat_template_kwargs"] = 0.2, {"enable_thinking": False}
            if tools:
                req["tools"] = tools
            comp, hit = await complete_with_failover(req, hit, channel, True, None)
            used["device"], used["model"] = hit["device"]["name"], req.get("model")
            _reasoning, content, calls = _resolve(comp, tools)
            return content, calls

        answer, proposals = await agent.run(history, ask, lambda line: tasks.note(task_id, line), web_client,
                                          store.settings.get("web_search_url") or "")
        for text in proposals:
            tasks.create(text, channel, None, True, propose=True, source="browsing agent")
        return {"content": answer, "reasoning": "", "device": used["device"], "model": used.get("model")}

    async def run_task(task_id: str) -> None:
        t = tasks.get(task_id)
        if t is None:
            return
        history = [{"role": m["role"], "content": m["content"]} for m in t["messages"]]
        try:
            model = t["model"] or await suited_model(history[0]["content"], bool(t.get("agent")), t["channel"])
            if t.get("agent"):
                out = await run_agent(task_id, history, model, t["channel"])
            else:
                out = await run_completion(history, model, t["channel"], t["local_only"] or bool(model and not t["model"]))
            tasks.add_message(task_id, "assistant", out["content"], out["reasoning"], out["device"])
            if model and not t["model"]:       # say which one was chosen for you
                tasks.note(task_id, f"Answered by {out['model']} on {out['device']}")
            tasks.set_status(task_id, "ready", summary=out["content"])
            logs.add("info", f"task {task_id} ready via {out['device']}")
        except NoRoute as exc:
            tasks.set_status(task_id, "failed", error=str(exc))
            logs.add("error", f"task {task_id}: {exc}")
        except Exception as exc:
            tasks.set_status(task_id, "failed", error=f"{exc.__class__.__name__}: {exc}")
            logs.add("error", f"task {task_id}: {exc}")

    def start_task(task_id: str) -> None:
        job = asyncio.get_running_loop().create_task(run_task(task_id))
        running.add(job)
        job.add_done_callback(running.discard)


    # ---- batch screenshot import: the same routing and upstream as chat, never the memory recall ----
    async def batch_route(model: str, channel: "str | None", local_only: bool, exclude: "set | None" = None) -> dict:
        force_local = bool(local_only) or hub.is_local_only(channel)
        try:
            if model:
                return await router.resolve(model, channel, force_local=force_local, exclude=exclude)
            return await router.resolve_vision(channel, force_local=force_local, exclude=exclude)
        except NoRoute as exc:
            raise BatchError(exc.status, str(exc))

    async def batch_check(model: str, channel: "str | None", local_only: bool) -> None:
        await batch_route(model, channel, local_only)

    async def batch_call(messages: list, model: str, channel: "str | None", local_only: bool, opts: "dict | None" = None) -> dict:
        req = {"messages": messages, "temperature": 0, "stream": False, "enable_thinking": False, "max_tokens": 4096,
               "stop": ["<|end|>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>"]}
        if opts:      # a retry: a little randomness, a repetition penalty, and the plainest request this hub knows (see below)
            for k in ("temperature", "frequency_penalty", "repeat_penalty"):
                if k in opts:
                    req[k] = opts[k]
            if opts.get("plain"):
                req.pop("enable_thinking", None)
                req["max_tokens"] = 2048
        exclude: set = set()
        for attempt in (1, 2):
            try:
                hit = await router.resolve(model, channel, force_local=bool(local_only) or hub.is_local_only(channel), exclude=exclude) \
                    if model else await router.resolve_vision(channel, force_local=bool(local_only) or hub.is_local_only(channel), exclude=exclude)
            except NoRoute as exc:
                raise BatchError(exc.status, str(exc))
            req["model"] = hit.get("auto_model") or model
            try:
                try:
                    comp = await upstream_for(hit).complete(req)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 400:
                        raise
                    # some servers refuse extra fields or a big max_tokens: try once with the plainest request
                    logs.add("error", f"batch: {hit['device']['name']} said 400 ({exc}); retrying with a plain request")
                    plain = {k: v for k, v in req.items() if k != "enable_thinking"}
                    plain["max_tokens"] = 2048
                    comp = await upstream_for(hit).complete(plain)
                break
            except Exception as exc:
                if attempt == 1 and connect_failed(exc):
                    logs.add("error", f"{hit['device']['name']}: could not connect; trying the next route")
                    router.forget()
                    exclude.add(hit["device"]["id"])
                    continue
                raise
        _reasoning, content, _calls = _resolve(comp, None)
        return {"text": content, "finish": comp.finish_reason, "model": req["model"], "device": hit["device"]["name"]}

    batch = BatchEngine(data_dir / "batch", chats.blobs, batch_call, batch_check, chats.blob_refs, logs)
    app.state.batch = batch

    @app.on_event("startup")
    async def _batch_resume():
        batch.kick()          # a job that was running when the hub stopped continues with its next chunk

    @app.on_event("startup")
    async def _mine_resume():
        mine.resume()           # a 'Learn from past chats' job that was running when the hub stopped carries on

    @app.on_event("shutdown")
    async def _batch_stop():
        await batch.shutdown()
        await pushsvc.close()
        await web_client.aclose()

    def _import_ended(job: dict) -> None:       # push block: one call when an import job ends
        try:
            pushsvc.import_ended(job)
        except Exception as exc:
            logs.add("error", f"push: {exc.__class__.__name__}")
    batch.on_end = _import_ended
    tasks.on_proposed = pushsvc.task_proposed

    def _cross_site(request: Request) -> bool:
        """A browser page on another site is calling us (CSRF). Plain clients send neither header."""
        site = request.headers.get("sec-fetch-site")
        if site is not None and site.strip().lower() not in ("same-origin", "none"):
            return True
        origin = request.headers.get("origin")
        if origin is not None:
            from urllib.parse import urlparse
            try:
                netloc = urlparse(origin).netloc.lower()
            except ValueError:
                return True
            return netloc != (request.headers.get("host") or "").strip().lower()
        return False

    def _reject(request: Request, status: int, why: str, message: str, kind: str, headers: dict | None = None):
        logs.add("error", f"{request.method} {request.url.path} {status} ({why})")
        return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status, headers=headers)

    def _guard(request: Request):
        """Bearer-token check for /v1 and /api once a token is set. This computer's own window is exempt.
        Returns a rejection response, or None to let the request through."""
        has_token = hub.has_token and hub.check_token(bearer(request.headers))
        if not has_token and _cross_site(request):
            return _reject(request, 403, "cross-site request", "Cross-site requests are not allowed", "forbidden")
        host = request.client.host if request.client else None
        direct = is_direct_loopback(host, request.headers)
        has_valid_token = hub.has_token and hub.check_token(bearer(request.headers))
        if hub.has_token and not direct and not has_valid_token:
            return _reject(request, 401, "missing or wrong token", "Missing or wrong token", "unauthorized",
                           {"WWW-Authenticate": "Bearer"})
        # Loopback with no token is trusted only if the Host header names this machine (DNS rebinding).
        if direct and not has_valid_token and not host_allowed(request.headers.get("host"), machine_host_names()):
            return _reject(request, 403, "unexpected Host header", "Unexpected Host header", "forbidden")
        return None

    class HubMiddleware:
        """One pure-ASGI layer: the auth/CSRF/Host guard for /v1 and /api, the /v1 request log line, and the
        no-cache header on event streams. (Two BaseHTTPMiddleware layers cost about 1 ms plus ~36 us per streamed chunk.)"""

        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.inner(scope, receive, send)
            path = scope.get("path", "")
            guarded = needs_auth(path)
            if not path.startswith("/v1/"):
                if guarded:
                    denied = _guard(Request(scope))
                    if denied is not None:
                        return await denied(scope, receive, send)
                return await self.inner(scope, receive, send)
            request = Request(scope)
            t0 = time.perf_counter()
            started_response = False
            if path == "/v1/chat/completions" and scope.get("method") == "POST":
                declared = request.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > CHAT_BODY_LIMIT:
                    denied = _reject(request, 413, "body too large", "Request body is over 24 MB", "too_large")
                    return await denied(scope, receive, send)
                seen = 0
                inner_receive = receive

                async def receive(inner_receive=inner_receive):   # noqa: F811 - counts the bytes of a body with no length
                    nonlocal seen
                    msg = await inner_receive()
                    if msg["type"] == "http.request":
                        seen += len(msg.get("body", b""))
                        if seen > CHAT_BODY_LIMIT:
                            raise BodyTooLarge()
                    return msg

            async def send_logged(message):
                nonlocal started_response
                if message["type"] == "http.response.start" and not started_response:
                    started_response = True
                    state = request.state
                    headers = MutableHeaders(scope=message)
                    extra = ""
                    if hasattr(state, "tools"):
                        extra = f" tools={state.tools} calls={getattr(state, 'calls', 0)}"
                    if getattr(state, "via", None):
                        extra += f" via={state.via}"
                    if getattr(state, "gen_tps", None):
                        extra += f" {state.gen_tps} tok/s"
                    for k, v in (getattr(state, "resp_headers", None) or {}).items():
                        headers[k] = v
                    if headers.get("content-type", "").startswith("text/event-stream"):
                        headers["Cache-Control"] = "no-cache"
                        headers["X-Accel-Buffering"] = "no"
                    status = message["status"]
                    logs.add("error" if status >= 400 else "info",
                             f"{request.method} {path} {status} {int((time.perf_counter() - t0) * 1000)}ms{extra}")
                await send(message)

            try:
                denied = _guard(request)
                if denied is not None:
                    return await denied(scope, receive, send_logged)
                await self.inner(scope, receive, send_logged)
            except Exception as exc:
                if not started_response:
                    logs.add("error", f"{request.method} {path} 500 {exc.__class__.__name__}")
                raise

    app.add_middleware(HubMiddleware)

    # ---- the web app: gzip and cache headers for the UI only (never /api or /v1: that would delay streamed tokens)
    _static: dict = {}
    _versioned = re.compile(r"(/ui/(?:fonts|brand)/[A-Za-z0-9._-]+)(?![A-Za-z0-9._?-])")
    _squeeze = {".html", ".svg", ".webmanifest", ".css", ".js", ".json", ".txt"}

    def _static_entry(file: Path, is_index: bool = False):
        try:
            st = file.stat()
        except OSError:
            return None
        key = (str(file), is_index)
        hit = _static.get(key)
        if hit and hit[0] == (st.st_mtime_ns, st.st_size):
            return hit[1]
        raw = file.read_bytes()
        if is_index:   # fonts and brand files get ?v=<version> so they can be cached forever and still update
            raw = _versioned.sub(lambda m: f"{m.group(1)}?v={__version__}", raw.decode("utf-8")).encode("utf-8")
        tag = hashlib.sha1(raw).hexdigest()[:20]
        squeezed = gzip.compress(raw, 6, mtime=0) if (is_index or file.suffix.lower() in _squeeze) and len(raw) > 600 else None
        import mimetypes
        ctype = "text/html; charset=utf-8" if is_index or file.suffix == ".html" else (
            "image/svg+xml" if file.suffix == ".svg" else "application/manifest+json" if file.suffix == ".webmanifest" else mimetypes.guess_type(file.name)[0] or "application/octet-stream")
        entry = {"raw": raw, "gz": squeezed, "etag": tag, "type": ctype}
        _static[key] = ((st.st_mtime_ns, st.st_size), entry)
        return entry

    def _static_response(request: Request, entry: dict, immutable: bool):
        cache = "public, max-age=31536000, immutable" if immutable else "no-cache"
        wants_gzip = entry["gz"] is not None and "gzip" in request.headers.get("accept-encoding", "").lower()
        etag = f'"{entry["etag"]}{"-gz" if wants_gzip else ""}"'
        headers = {"ETag": etag, "Cache-Control": cache, "Vary": "Accept-Encoding"}
        if wants_gzip:
            headers["Content-Encoding"] = "gzip"
        theirs = request.headers.get("if-none-match")
        if theirs and (theirs.strip() == "*" or etag in [t.strip().removeprefix("W/") for t in theirs.split(",")]):
            return Response(status_code=304, headers=headers)
        body = entry["gz"] if wants_gzip else entry["raw"]
        headers["Content-Length"] = str(len(body))
        return Response(None if request.method == "HEAD" else body, media_type=entry["type"], headers=headers)

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def index(request: Request):
        entry = _static_entry(UI_DIR / "index.html", is_index=True)
        if entry is None:
            return HTMLResponse(PLACEHOLDER)
        return _static_response(request, entry, immutable=False)

    @app.api_route("/ui/{rel:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def ui_file(rel: str, request: Request):
        base = UI_DIR.resolve()
        try:
            file = (base / rel).resolve()
        except (OSError, ValueError):
            raise HTTPException(404, "Not Found")
        if base not in file.parents or not file.is_file():
            raise HTTPException(404, "Not Found")
        entry = _static_entry(file)
        if entry is None:
            raise HTTPException(404, "Not Found")
        top = file.relative_to(base).parts[0]
        return _static_response(request, entry, immutable=top in ("fonts", "brand") and "v" in request.query_params)

    @app.api_route("/sw.js", methods=["GET", "HEAD"], include_in_schema=False)
    async def service_worker(request: Request):
        """The push service worker. Root scope, never cached by the browser (so an update is picked up at once)."""
        entry = _static_entry(UI_DIR / "sw.js")
        if entry is None:
            raise HTTPException(404, "Not Found")
        resp = _static_response(request, dict(entry, type="text/javascript; charset=utf-8"), immutable=False)
        resp.headers["Service-Worker-Allowed"] = "/"
        return resp

    install_push(app, pushsvc, norm_channel)    # /api/push/* and /api/presence

    UI_DIR.mkdir(parents=True, exist_ok=True)

    # ---- updates ----------------------------------------------------------
    updater = Updater(data_dir, __version__)
    app.state.updater = updater

    def _privileged(request: Request) -> None:
        # Installing code or running commands needs the hub token, or the window on this computer.
        if not hub.has_token and not is_direct_loopback(request.client.host if request.client else None, request.headers):
            raise HTTPException(403, "Set an access token in Settings, or do this from the monas window on the hub computer.")

    _may_change_code = _privileged

    @app.get("/api/update")
    async def update_info():
        return updater.settings()

    @app.put("/api/update")
    async def update_source(payload: dict, request: Request):
        # The update source is pinned in code. Older clients may still send a repo; it is ignored.
        _may_change_code(request)
        return updater.settings()

    def _install_crypto() -> None:
        import subprocess, sys
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "cryptography"],
                           capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout)[-300:])
    app.state.push_installer = _install_crypto

    @app.post("/api/push/install")
    async def push_install(request: Request):
        """Notifications need the `cryptography` package, and updates install with --no-deps. This installs just that
        one package (fixed command, no input) and restarts the hub. Same permission as an update."""
        _may_change_code(request)
        from . import push as _push
        if _push.SUPPORTED:
            return {"ok": True, "already": True}
        try:
            await asyncio.to_thread(app.state.push_installer)
        except Exception as exc:
            return JSONResponse({"error": {"message": f"Could not install it: {str(exc)[-200:]}", "type": "install_failed"}}, status_code=500)
        if not request.headers.get("x-monas-no-restart"):
            updater._schedule_exit()
        return {"ok": True, "restart_in_s": 3}

    @app.post("/api/update/check")
    async def update_check(request: Request):
        _may_change_code(request)
        return await updater.check()

    @app.post("/api/update/apply")
    async def update_apply(request: Request, payload: dict | None = None):
        _may_change_code(request)
        return await updater.apply(restart=bool((payload or {}).get("restart", True)))

    @app.post("/api/update/rollback")
    async def update_rollback(request: Request, payload: dict | None = None):
        _may_change_code(request)
        return await updater.rollback(restart=bool((payload or {}).get("restart", True)))

    if health_watch:
        async def _status_answers() -> bool:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as c:
                return (await c.get(f"http://127.0.0.1:{port}/api/status")).status_code == 200

        @app.on_event("startup")
        async def _watch_start():
            out = await updater.begin_start()
            if out["action"] == "rolled_back":
                logs.add("error", f"start was not healthy twice; rolled back to {out['installed']}")
                return
            job = asyncio.get_running_loop().create_task(updater.watch_health(_status_answers))
            running.add(job)
            job.add_done_callback(running.discard)

    KEEP_WARM_EVERY = 600        # seconds between quiet pings
    KEEP_WARM_IDLE = 480         # only when the model has sat unused this long
    KEEP_WARM_WINDOW = 12 * 3600  # stop after half a day with no chat at all

    async def keep_warm_once(now: "float | None" = None) -> bool:
        """One tiny request (a single token) to the model you used last, so a local server that unloads idle models
        still has it ready. Off unless the setting is on; never a cloud computer; never while a chat is running."""
        now = time.time() if now is None else now
        hit = last_use.get("hit")
        if not store.settings.get("keep_warm") or not hit:
            return False
        idle = now - last_use.get("ts", 0)
        if idle < KEEP_WARM_IDLE or idle > KEEP_WARM_WINDOW or now - last_use.get("ping", 0) < KEEP_WARM_EVERY:
            return False
        last_use["ping"] = now
        try:
            await asyncio.wait_for(upstream_for(hit).complete({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}), timeout=180)
            return True
        except Exception:
            return False

    async def _keep_warm_loop():
        while True:
            await asyncio.sleep(60)
            try:
                await keep_warm_once()
            except Exception:
                pass

    @app.on_event("startup")
    async def _keep_warm_start():
        job = asyncio.get_running_loop().create_task(_keep_warm_loop())
        running.add(job)
        job.add_done_callback(running.discard)
    app.state.keep_warm_once = keep_warm_once

    def run_schedule(item: dict) -> dict:
        """One run of a scheduled task: your own computers only, so nothing is billed while you're away."""
        t = tasks.create(item["prompt"], None, None, True, agent=item["agent"])
        schedules.ran(item["id"], t["id"])
        start_task(t["id"])
        return t

    def run_due_schedules() -> None:
        for item in schedules.due():
            last = tasks.get(item.get("last_task") or "")
            if last and last["status"] == "running":
                schedules.ran(item["id"], None)      # the previous one is still going: skip this time
            else:
                run_schedule(item)

    async def _schedule_loop():
        while True:
            try:
                run_due_schedules()
            except Exception as exc:
                logs.add("error", f"schedules: {exc.__class__.__name__}")
            await asyncio.sleep(20)

    @app.on_event("startup")
    async def _schedules_start():
        job = asyncio.get_running_loop().create_task(_schedule_loop())
        running.add(job)
        job.add_done_callback(running.discard)
    app.state.run_due_schedules = run_due_schedules
    app.state.last_use = last_use

    @app.on_event("startup")
    async def _prime_router():
        # Probe the computers once now, so the first request does not pay for it.
        job = asyncio.get_running_loop().create_task(router.prime())
        running.add(job)
        job.add_done_callback(running.discard)

    @app.get("/health")
    async def health():
        return {"ok": True, "app": "monas one", "version": __version__}

    # ---- status, metrics, logs -----------------------------------------
    def _status_of(listed: list) -> dict:
        return {"version": __version__, "hostname": socket.gethostname(), "port": port,
                "uptime_s": round(time.time() - started, 1), "devices": len(listed),
                "online": sum(1 for d in listed if d["state"] == "online"), "routes": len(hub.routes)}

    def _model_list(names: list) -> dict:
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "monas"} for n in names]}

    def _json_tagged(request: Request, payload: dict, ignore: tuple = ()):
        """JSON with an ETag so a poll whose answer did not change gets a 304 and no body."""
        body = json.dumps(payload, separators=(",", ":"), default=str).encode()
        seen = json.loads(body) if ignore else None
        if seen is not None:
            for path in ignore:
                node = seen
                for key in path[:-1]:
                    node = node.get(key, {}) if isinstance(node, dict) else {}
                if isinstance(node, dict):
                    node.pop(path[-1], None)
        tag = '"' + hashlib.sha1(json.dumps(seen if seen is not None else payload, sort_keys=True, default=str).encode()).hexdigest()[:20] + '"'
        headers = {"ETag": tag, "Cache-Control": "no-cache"}
        theirs = request.headers.get("if-none-match")
        if theirs and tag in [t.strip().removeprefix("W/") for t in theirs.split(",")]:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    @app.get("/api/status")
    async def status():
        return _status_of(await devices.list())

    @app.get("/api/boot")
    async def boot(request: Request):
        """Everything the app needs for its first screen in one answer (status, hub, devices, models, tasks)."""
        listed = await devices.list()
        names = router.route_names()
        for d in listed:
            for m in d.get("models") or []:
                if m not in names:
                    names.append(m)
        return _json_tagged(request, {"status": _status_of(listed), "hub": hub.view(), "devices": listed,
                                      "models": _model_list(names), "tasks": tasks.listing()},
                            ignore=(("status", "uptime_s"),))

    @app.post("/api/warm")
    async def warm(payload: dict | None = None):
        """Open the connection to the computer that would answer, so the first message does not pay for it."""
        payload = payload or {}
        t0 = time.perf_counter()
        try:
            channel = payload.get("channel") if isinstance(payload.get("channel"), str) else None
            model = payload.get("model") if isinstance(payload.get("model"), str) else None
            if not model and channel:
                model = hub.default_model(channel)
            hit = await router.resolve(model, channel)
            await upstream_for(hit).warm()
            return {"ok": True, "device": hit["device"]["name"], "ms": int((time.perf_counter() - t0) * 1000)}
        except NoRoute as exc:
            return {"ok": False, "error": str(exc), "ms": int((time.perf_counter() - t0) * 1000)}
        except Exception as exc:
            return {"ok": False, "error": exc.__class__.__name__, "ms": int((time.perf_counter() - t0) * 1000)}

    @app.get("/api/metrics")
    async def metrics_view(limit: int = 60):
        records = list(metrics)
        gen = [r["timings"]["gen_tps"] for r in records if r["timings"].get("gen_tps") is not None]
        pre = [r["timings"]["prompt_tps"] for r in records if r["timings"].get("prompt_tps") is not None]
        avg = lambda v: round(sum(v) / len(v), 1) if v else None  # noqa: E731
        limit = max(1, min(int(limit), 200))
        return {"recent": records[-limit:], "summary": {
            "requests": total["n"], "avg_gen_tps": avg(gen), "last_gen_tps": gen[-1] if gen else None,
            "best_gen_tps": max(gen) if gen else None, "avg_prompt_tps": avg(pre)}}

    @app.get("/api/logs")
    async def logs_view(since: int = 0):
        return logs.since(since)

    # ---- computers ------------------------------------------------------
    @app.get("/api/devices")
    async def list_devices(request: Request):
        return _json_tagged(request, {"devices": await devices.list()})

    @app.post("/api/devices")
    async def add_device(payload: dict, request: Request):
        _privileged(request)
        try:
            device = devices.add(payload.get("name"), payload.get("url"), payload.get("kind"),
                                 cloud=bool(payload.get("cloud")), token=payload.get("token") or None,
                                 always_on=bool(payload.get("always_on")),
                                 only=payload.get("only") if isinstance(payload.get("only"), list) else None,
                                 workspace=payload.get("workspace") or None)
        except ValueError as exc:
            return _err(400, str(exc))
        router.forget()
        probed = [d for d in await devices.list(fresh=True, store=False) if d["id"] == device["id"]]
        return probed[0] if probed else device

    @app.get("/api/providers")
    async def providers():
        """Cloud services you can add with an API key. The key is stored on this hub only."""
        return {"providers": [
            {"id": "openrouter", "name": "OpenRouter", "url": "https://openrouter.ai/api/v1", "kind": "openai", "note": "One key, many models."},
            {"id": "openai", "name": "OpenAI", "url": "https://api.openai.com/v1", "kind": "openai", "note": ""},
            {"id": "gemini", "name": "Google Gemini", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "kind": "openai", "note": "Uses Google's OpenAI-compatible address."},
            {"id": "anthropic", "name": "Anthropic", "url": "https://api.anthropic.com/v1", "kind": "openai", "note": "Uses Anthropic's OpenAI-compatible address. If it says a workspace ID header must be included, paste your Workspace ID (starts with wrkspc_)."},
            {"id": "custom", "name": "Other (OpenAI-style)", "url": "", "kind": "openai", "note": "Any service with an OpenAI-style address."},
        ]}

    @app.post("/api/devices/test")
    async def test_device(payload: dict):
        """Probe an address without saving it."""
        return await devices.test(payload.get("url"), payload.get("kind"), payload.get("token") or None, payload.get("workspace") or None)

    @app.get("/api/devices/scan")
    async def scan_devices():
        from urllib.parse import urlparse

        def hostport(u: str):
            p = urlparse(normalize_url(u, lenient=True))
            host = "127.0.0.1" if p.hostname in ("localhost", "::1") else p.hostname
            return host, p.port or (443 if p.scheme == "https" else 80)

        have = {hostport(d["url"]) for d in await devices.list()}
        found = await discovery.scan(device_transport)
        for f in found:
            f["already_added"] = hostport(f["url"]) in have
        return {"found": found}

    @app.post("/api/devices/{device_id}/test")
    async def test_saved_device(device_id: str):
        out = await devices.test_saved(device_id)
        return out if out is not None else _err(404, "No such computer", "not_found")

    @app.patch("/api/devices/{device_id}")
    async def patch_device(device_id: str, payload: dict, request: Request):
        _privileged(request)
        out = devices.set_flags(device_id, payload.get("always_on"), payload.get("cloud"))
        if out is not None and any(k in payload for k in ("token", "clear_token", "only", "workspace")):
            out = devices.update(device_id, token=payload.get("token"), clear_token=bool(payload.get("clear_token")),
                                 only=payload.get("only") if isinstance(payload.get("only"), list) else None,
                                 workspace=payload.get("workspace") if "workspace" in payload else None)
        if out is None:
            return _err(404, "No such computer", "not_found")
        await close_upstreams(device_id)  # a changed token or model list must take effect now
        router.forget()
        return out

    @app.delete("/api/devices/{device_id}")
    async def remove_device(device_id: str, request: Request):
        _privileged(request)
        if not devices.remove(device_id):
            return _err(404, "No such computer", "not_found")
        hub.drop_device({device_id})
        await close_upstreams(device_id)
        router.forget()
        return {"ok": True}

    # ---- tasks ------------------------------------------------------------
    @app.get("/api/tasks")
    async def list_tasks(request: Request):
        return _json_tagged(request, {"tasks": tasks.listing(), "agent": True})   # this hub can run the browse agent

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str):
        t = tasks.get(task_id)
        return t if t else _err(404, "No such task", "not_found")

    @app.post("/api/tasks")
    async def add_task(payload: dict):
        if payload.get("channel") is not None and not isinstance(payload.get("channel"), str):
            return _err(400, "channel must be a text value")
        propose = flag_true(payload.get("propose"))
        try:
            t = tasks.create(payload.get("prompt"), payload.get("channel"), payload.get("model"),
                             flag_true(payload.get("local_only")), propose=propose,
                             source=payload.get("source") if isinstance(payload.get("source"), str) else None,
                             agent=flag_true(payload.get("agent")))
        except ValueError as exc:
            return _err(400, str(exc))
        if not propose:     # a proposal waits: only Approve then Start (both taps of yours) can run it
            start_task(t["id"])
        return t

    @app.exception_handler(TaskError)
    async def task_error(request: Request, exc: TaskError):
        return _err(exc.status, exc.message, "not_found" if exc.status == 404 else "conflict")

    async def task_move(task_id: str, verb: str):
        t, changed = tasks.move(task_id, verb)
        if verb == "start" and changed:
            start_task(task_id)
        return t

    @app.post("/api/tasks/{task_id}/approve")
    async def approve_task(task_id: str):
        return await task_move(task_id, "approve")

    @app.post("/api/tasks/{task_id}/decline")
    async def decline_task(task_id: str):
        return await task_move(task_id, "decline")

    @app.post("/api/tasks/{task_id}/dismiss")
    async def dismiss_task(task_id: str):
        return await task_move(task_id, "dismiss")

    @app.post("/api/tasks/{task_id}/start")
    async def start_approved_task(task_id: str):
        return await task_move(task_id, "start")

    @app.post("/api/tasks/{task_id}/reply")
    async def reply_task(task_id: str, payload: dict):
        t = tasks.get(task_id)
        if t is None:
            return _err(404, "No such task", "not_found")
        text = str(payload.get("content") or "").strip()
        if not text:
            return _err(400, "Write a reply first")
        if t["status"] == "running":
            return _err(409, "This task is still running", "busy")
        if t["status"] in PROPOSAL_STATES:
            return _err(409, f"This task is {t['status']}; approve and start it first", "conflict")
        tasks.add_message(task_id, "user", text)
        tasks.set_status(task_id, "running")
        start_task(task_id)
        return tasks.get(task_id)

    @app.patch("/api/tasks/{task_id}")
    async def patch_task(task_id: str, payload: dict):
        if payload.get("status") not in ("ready", "done"):
            return _err(400, "status must be ready or done")
        t = tasks.get(task_id)
        if t is None:
            return _err(404, "No such task", "not_found")
        if t["status"] == "running":
            return _err(409, "This task is still running", "busy")
        if t["status"] in PROPOSAL_STATES:
            return _err(409, f"This task is {t['status']}; use approve, decline, start or dismiss", "conflict")
        return tasks.set_status(task_id, payload["status"])

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: str):
        return {"ok": True} if tasks.delete(task_id) else _err(404, "No such task", "not_found")

    # ---- scheduled tasks ------------------------------------------------
    @app.get("/api/schedules")
    async def list_schedules():
        return {"schedules": schedules.items}

    @app.post("/api/schedules")
    async def add_schedule(payload: dict):
        try:
            return schedules.create(payload.get("prompt"), payload.get("time"), payload.get("days"),
                                    agent=flag_true(payload.get("agent")))
        except ValueError as exc:
            return _err(400, str(exc))

    @app.patch("/api/schedules/{sid}")
    async def patch_schedule(sid: str, payload: dict):
        if not isinstance(payload.get("enabled"), bool):
            return _err(400, "enabled must be true or false")
        return schedules.set_enabled(sid, payload["enabled"]) or _err(404, "No such schedule", "not_found")

    @app.post("/api/schedules/{sid}/run")
    async def run_schedule_now(sid: str):
        item = schedules.get(sid)
        return run_schedule(item) if item else _err(404, "No such schedule", "not_found")

    @app.delete("/api/schedules/{sid}")
    async def delete_schedule(sid: str):
        return {"ok": True} if schedules.delete(sid) else _err(404, "No such schedule", "not_found")

    # ---- projects: chats that share instructions and files --------------
    @app.get("/api/projects")
    async def list_projects(request: Request):
        return _json_tagged(request, {"projects": projects.items})

    @app.post("/api/projects")
    async def add_project(payload: dict):
        try:
            return projects.create(payload.get("name"))
        except ValueError as exc:
            return _err(400, str(exc))

    @app.patch("/api/projects/{pid}")
    async def patch_project(pid: str, payload: dict):
        try:
            out = projects.update(pid, payload)
        except ValueError as exc:
            return _err(400, str(exc))
        return out or _err(404, "No such project", "not_found")

    @app.post("/api/projects/{pid}/chats")
    async def place_chat(pid: str, payload: dict):
        try:
            out = projects.place(pid, payload.get("chat"), payload.get("add") is not False)
        except ValueError as exc:
            return _err(400, str(exc))
        return out or _err(404, "No such project", "not_found")

    @app.delete("/api/projects/{pid}")
    async def delete_project(pid: str):
        return {"ok": True} if projects.delete(pid) else _err(404, "No such project", "not_found")

    # ---- hub: model names, channels, token ------------------------------
    @app.get("/api/hub")
    async def hub_view():
        return hub.view()

    @app.put("/api/hub/routes")
    async def put_route(payload: dict):
        dev = devices.get(str(payload.get("device") or ""))
        if dev is None:
            return _err(400, f"No linked computer '{payload.get('device')}'. Add it under Computers first.")
        try:
            route = hub.set_route(payload.get("name"), dev["id"], payload.get("match"),
                                  payload.get("upstream_model"), payload.get("position"))
        except ValueError as exc:
            return _err(400, str(exc))
        router.forget()
        return route

    @app.delete("/api/hub/routes/{name}")
    async def delete_route(name: str, device: str | None = None):
        if hub.remove_route(name, device) == 0:
            return _err(404, "No such model name", "not_found")
        return {"ok": True}

    @app.put("/api/hub/channels/{name}")
    async def put_channel(name: str, payload: dict, request: Request):
        _privileged(request)
        try:
            return hub.set_channel(
                name, flag_true(payload["local_only"]) if "local_only" in payload else None,
                (payload.get("model") or None) if "model" in payload else _UNSET)   # an old client's "memory" is ignored
        except ValueError as exc:
            return _err(400, str(exc))

    @app.delete("/api/hub/channels/{name}")
    async def delete_channel(name: str, request: Request):
        _privileged(request)
        if not hub.remove_channel(name):
            return _err(404, "No such channel", "not_found")
        return {"ok": True}

    @app.post("/api/hub/token/rotate")
    async def rotate_token(request: Request):
        _privileged(request)
        token = hub.rotate_token()
        logs.add("info", "access token replaced")
        return {"token": token, "note": "Shown once. Clients send it as 'Authorization: Bearer <token>'."}

    @app.delete("/api/hub/token")
    async def clear_token(request: Request):
        _privileged(request)
        hub.clear_token()
        logs.add("info", "access token removed; the hub is open to the tailnet")
        return {"ok": True}

    @app.post("/api/hub/resolve")
    async def resolve(payload: dict):
        if payload.get("channel") is not None and not isinstance(payload.get("channel"), str):
            return _err(400, "channel must be a text value")
        return await router.dry_run(str(payload.get("model") or ""), payload.get("channel") or None)

    # ---- chat sync: the hub keeps every chat and your synced settings ----
    @app.exception_handler(BodyTooLarge)
    async def body_too_large(request: Request, exc: BodyTooLarge):
        return _err(413, "Request body is over 24 MB", "too_large")

    @app.exception_handler(ChatError)
    async def chat_error(request: Request, exc: ChatError):
        return _err(exc.status, exc.message, exc.kind)

    async def json_body(request: Request) -> dict:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BODY:
            raise ChatError(413, "Request body is over 1 MB")
        raw = bytearray()
        async for part in request.stream():
            raw += part
            if len(raw) > MAX_BODY:
                raise ChatError(413, "Request body is over 1 MB")
        try:
            body = chatstore.loads(bytes(raw) or b"{}")
        except (ValueError, RecursionError):   # includes NaN/Infinity and bad UTF-8
            raise ChatError(400, "Body must be JSON (no NaN or Infinity)")
        if not isinstance(body, dict):
            raise ChatError(400, "Body must be a JSON object")
        try:
            ok = chatstore.wellformed(body)
        except RecursionError:
            ok = False
        if not ok:
            raise ChatError(400, "Body has a lone surrogate, a number that is not finite, or is nested too deeply")
        return body

    def int_param(request: Request, name: str, default, low: int, high: "int | None" = None):
        raw = request.query_params.get(name)
        if raw is None or raw == "":
            return default
        try:
            v = int(raw)
        except ValueError:
            raise ChatError(400, f"{name} must be a whole number")
        if v < low:
            raise ChatError(400, f"{name} must be at least {low}")
        return min(v, high) if high else v

    @app.get("/api/chat/changes")
    async def chat_changes(request: Request):
        return chats.changes(int_param(request, "since", 0, 0), int_param(request, "limit", 500, 1, 1000))

    @app.get("/api/chat/events")
    async def chat_events(request: Request):
        since = int_param(request, "since", None, 0)
        if since is None and request.headers.get("last-event-id", "").isdigit():
            since = int(request.headers["last-event-id"])
        return StreamingResponse(sse_stream(chats, since), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/chat/search")
    async def chat_search(request: Request):
        q = (request.query_params.get("q") or "").strip()
        if not q:
            raise ChatError(400, "q is required")
        ch = request.query_params.get("channel")
        return {"q": q[:200], "results": [{k: v for k, v in r.items() if k not in ("matched", "terms")} for r in chatindex.search(
            q, norm_channel(ch) if ch else None, int_param(request, "limit", 20, 1, 50))]}

    @app.get("/api/chat/{ch}/messages")
    async def chat_messages(ch: str, request: Request):
        raw = request.query_params.get("before_seq")
        try:
            before = float(raw) if raw not in (None, "") else None
            if before is not None and before != before:
                raise ValueError
        except ValueError:
            raise ChatError(400, "before_seq must be a number")
        return chats.messages(norm_channel(ch), before, int_param(request, "limit", 200, 1, 500))

    @app.put("/api/chat/blob")
    async def blob_put(request: Request):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BLOB:
            raise ChatError(413, "Images can be at most 8 MB")
        raw = bytearray()
        async for part in request.stream():
            raw += part
            if len(raw) > MAX_BLOB:
                raise ChatError(413, "Images can be at most 8 MB")
        try:
            return chats.blobs.put(bytes(raw))
        except BlobError as exc:
            kind = {413: "too_large", 415: "unsupported_type"}.get(exc.status, "bad_request")
            return _err(exc.status, exc.message, kind)

    @app.get("/api/chat/blob/{blob_id}")
    async def blob_get(blob_id: str):
        hit = chats.blobs.get(blob_id)
        if hit is None:
            return _err(404, "No such image", "not_found")
        data, mime = hit
        return Response(data, media_type=mime, headers={
            "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'",
            "Cache-Control": "private, max-age=31536000, immutable", "Content-Disposition": "inline"})


    # ---- batch screenshot import ----
    @app.exception_handler(BatchError)
    async def batch_error(request: Request, exc: BatchError):
        return _err(exc.status, exc.message, exc.kind)

    @app.post("/api/batch/jobs")
    async def batch_create(request: Request):
        return {"id": (await batch.create(await json_body(request)))["id"]}

    @app.get("/api/batch/jobs")
    async def batch_list():
        return {"jobs": batch.listing()}

    @app.get("/api/batch/jobs/{jid}")
    async def batch_get(jid: str):
        job = batch.get(jid)
        return job if job else _err(404, "No such job", "not_found")

    @app.post("/api/batch/jobs/{jid}/cancel")
    async def batch_cancel(jid: str):
        return batch.cancel(jid)

    @app.delete("/api/batch/jobs/{jid}")
    async def batch_delete(jid: str):
        out = batch.delete(jid)
        out["unpinned"] = chats.drop_ctx_for(jid)
        return out

    @app.get("/api/batch/docs/{jid}")
    async def batch_doc(jid: str, download: str = "", format: str = "txt"):
        if format not in ("txt", "context", "jsonl", "report"):
            return _err(400, "format must be txt, context, jsonl or report", "bad_request")
        text = batch.doc_text(jid, format)
        if text is None:
            if format in ("jsonl", "report") and batch.exists(jid):
                return _err(404, "This import was made by an older version or is not a text-message import, so it has no merged data", "not_found")
            return _err(404, "No such transcript", "not_found")
        name = {"txt": f"transcript-{jid}.txt", "context": f"transcript-{jid}.txt", "jsonl": f"transcript-{jid}.jsonl",
                "report": f"report-{jid}.txt"}[format]
        headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'",
                   "Cache-Control": "no-store",
                   "Content-Disposition": f'attachment; filename="{name}"' if flag_true(download) else "inline"}
        return Response(text.encode("utf-8"), media_type="application/x-ndjson; charset=utf-8" if format == "jsonl" else "text/plain; charset=utf-8", headers=headers)

    @app.delete("/api/chat/blob/{blob_id}")
    async def blob_delete(blob_id: str):
        res = chats.delete_blob(blob_id)
        if res == "missing":
            return _err(404, "No such image", "not_found")
        if res == "in_use":
            return _err(409, "A chat message still shows this image", "busy")
        return {"ok": True, "deleted": 1}

    @app.get("/api/chat/{ch}/context")
    async def ctx_get(ch: str):
        return {"context": chats.get_ctx(ch)}

    @app.put("/api/chat/{ch}/context")
    async def ctx_put(ch: str, request: Request):
        body = await json_body(request)
        if not batch.exists(body.get("doc") if isinstance(body.get("doc"), str) else ""):
            raise ChatError(400, "That transcript does not exist")
        return {"context": chats.put_ctx(ch, body), "rev": chats.rev}

    @app.delete("/api/chat/{ch}/context")
    async def ctx_delete(ch: str):
        if not chats.del_ctx(ch):
            return _err(404, "No context is pinned here", "not_found")
        return {"ok": True, "rev": chats.rev}

    @app.put("/api/chat/{ch}/messages/{mid}")
    async def chat_put(ch: str, mid: str, request: Request):
        msg, created = chats.put(ch, mid, await json_body(request))
        return JSONResponse({"rev": msg["rev"], "msg": msg}, status_code=201 if created else 200)

    @app.post("/api/chat/{ch}/messages/{mid}/stop")
    async def chat_stop(ch: str, mid: str):
        """The Stop button: end a reply the hub is writing. What was written stays; nothing is marked failed."""
        key = (norm_channel(ch), mid)
        job = gen_jobs.get(key)
        if job is None or job.done():
            return {"stopped": False}
        gen_stopped.add(key)
        job.cancel()
        return {"stopped": True}

    @app.patch("/api/chat/{ch}/messages/{mid}")
    async def chat_patch(ch: str, mid: str, request: Request):
        msg = chats.patch(ch, mid, await json_body(request))
        return {"rev": msg["rev"], "msg": msg}

    @app.post("/api/chat/{ch}/clear")
    async def chat_clear(ch: str):
        n = chats.clear(ch)
        return {"rev": chats.rev, "cleared": n}

    @app.post("/api/chat/import")
    async def chat_import(request: Request):
        body = await json_body(request)
        threads, device = body.get("threads"), body.get("device", "")
        if not isinstance(threads, dict) or not isinstance(device, str):
            raise ChatError(400, "Send {device, threads: {channel: [messages]}}")
        return chats.import_threads(device[:64], threads)

    @app.get("/api/prefs")
    async def prefs_get():
        return chats.prefs

    @app.put("/api/prefs")
    async def prefs_put(request: Request):
        return chats.put_prefs(await json_body(request))

    # ---- built-in memory (monas/memstore.py): always on; token-guarded like the rest of /api ----
    @app.exception_handler(memstore.MemError)
    async def mem_error(request: Request, exc: memstore.MemError):
        return _err(exc.status, exc.message, exc.code)    # messages never contain fact text

    _KIND_VERB = {"prefers": "preference", "likes": "preference", "loves": "preference", "hates": "preference",
                  "dislikes": "preference", "enjoys": "preference", "plans": "plan", "wants": "plan"}

    def infer_kind(text: str) -> str:
        return _KIND_VERB.get(str(text).split(" ", 1)[0].lower(), "fact")

    def run_memory_command(cmd: dict) -> str:
        """Do 'remember that ...' / 'forget ...' now and return the short reply. The reply never repeats saved text."""
        try:
            if cmd["op"] == "remember":
                _, st = store.add(cmd["text"], infer_kind(cmd["text"]), None, "user")
                return "Saved to memory." if st == "created" else "That was already in memory."
            if cmd["op"] == "forget_all":
                return "To erase everything, open Settings, then Memory, then Forget everything. It asks you to type a confirmation."
            found = mx.match_for_forget(cmd["text"], store.live())
            if not found:
                return "I couldn't find a saved memory like that."
            if len(found) > 1:
                return f"{len(found)} memories match. Open Settings, then Memory, to pick which to remove."
            store.delete(found[0]["id"])
            return "Forgot it."
        except memstore.MemError as exc:
            if exc.code == "secret":
                return "I didn't save that: it looks like a password, key or ID number."
            if exc.code == "full":
                return "Memory is full. Delete some memories in Settings first."
            return "I couldn't save that."

    def _mem_int(request: Request, name: str, default: int, low: int, high: int) -> int:
        raw = request.query_params.get(name)
        if raw in (None, ""):
            return default
        try:
            v = int(raw)
        except ValueError:
            raise memstore.MemError(f"{name} must be a whole number")
        return max(low, min(v, high))

    @app.get("/api/memory")
    async def mem_list(request: Request):
        _privileged(request)
        kind = request.query_params.get("kind") or ""
        if kind and kind not in memstore.KINDS:
            raise memstore.MemError("kind must be one of " + ", ".join(memstore.KINDS))
        ids = [i for i in (request.query_params.get("ids") or "").split(",") if i][:50]
        return store.list(q=(request.query_params.get("q") or "")[:100], kind=kind, offset=_mem_int(request, "offset", 0, 0, 10**6),
                          limit=_mem_int(request, "limit", 50, 1, 200), history=request.query_params.get("history") in ("1", "true"),
                          ids=ids or None, recent=request.query_params.get("recent") in ("1", "true"))

    @app.post("/api/memory")
    async def mem_add(request: Request):
        _privileged(request)
        b = await json_body(request)
        text = mx.neutralize(b["text"]) if b.get("rewrite") is True and isinstance(b.get("text"), str) else b.get("text")
        kind = b.get("kind") or (infer_kind(text) if b.get("rewrite") is True and isinstance(text, str) else None)
        rec, st = store.add(text, kind, b.get("topic"), "user", pinned=b.get("pinned") is True, force=b.get("force") is True)
        return JSONResponse({"memory": rec, "status": st}, status_code=201 if st == "created" else 200)

    @app.get("/api/memory/duplicates")
    async def mem_duplicates(request: Request):
        _privileged(request)
        gs = await asyncio.to_thread(store.duplicate_groups)
        return {"groups": [[{k: f.get(k) for k in ("id", "text", "kind", "topic", "pinned", "created", "updated")} for f in g] for g in gs[:100]],
                "extra": sum(len(g) - 1 for g in gs)}

    @app.post("/api/memory/merge")
    async def mem_merge(request: Request):
        _privileged(request)
        b = await json_body(request)
        keep, drop = b.get("keep"), b.get("drop")
        if not isinstance(keep, str) or not isinstance(drop, list) or not 1 <= len(drop) <= 50 or not all(isinstance(d, str) for d in drop):
            raise memstore.MemError("Say which memory to keep and which to fold into it.")
        return await asyncio.to_thread(store.merge, keep, drop)

    @app.get("/api/memory/mine")
    async def mem_mine_status(request: Request):
        _privileged(request)
        return mine.status()

    @app.post("/api/memory/mine")
    async def mem_mine_start(request: Request):
        _privileged(request)
        b = await json_body(request)
        chs, since = b.get("channels"), b.get("since")
        if chs is not None and not (isinstance(chs, list) and len(chs) <= 200 and all(isinstance(c, str) for c in chs)):
            raise memstore.MemError("channels must be a list of chat names")
        if since is not None and (isinstance(since, bool) or not isinstance(since, (int, float)) or since < 0):
            raise memstore.MemError("since must be a time stamp")
        names = None
        if chs:
            try:
                names = [norm_channel(c) for c in chs]
            except ChatError as exc:
                raise memstore.MemError(exc.message)
        return mine.start(names, since)

    @app.post("/api/memory/mine/cancel")
    async def mem_mine_cancel(request: Request):
        _privileged(request)
        return await mine.cancel()

    @app.post("/api/memory/seed")
    async def mem_seed(request: Request):
        _privileged(request)
        return store.seed_import()

    @app.get("/api/memory/used")
    async def mem_used(request: Request, ids: str = ""):
        """Which memories each of these replies was given: {reply id: {ids, chats}}. Ids only."""
        _privileged(request)
        want = [i for i in ids.split(",") if i][:100]
        return {"used": {i: memused[i] for i in want if i in memused}}

    # ---- automatic backups of memory (monas/membackup.py) ----
    def _backup_error(exc: "membackup.BackupError") -> JSONResponse:
        return _err(exc.status, exc.message, exc.code)

    @app.get("/api/memory/backups")
    async def mem_backups(request: Request):
        _privileged(request)
        return {"backups": store.backups.list(), "recoverable": store.backups.recoverable(), "error": store.backups.last_error}

    @app.post("/api/memory/backups")
    async def mem_backup_now(request: Request):
        _privileged(request)
        try:
            made = store.backups.create("manual", force=True)
        except membackup.BackupError as exc:
            return _backup_error(exc)
        return {"backup": made, "empty": made is None}

    @app.post("/api/memory/backups/{bid}/restore")
    async def mem_backup_restore(request: Request, bid: str):
        _privileged(request)
        b = await json_body(request)
        if b.get("confirm") != "restore":
            raise memstore.MemError("Send {\"confirm\": \"restore\"} to replace the current memory with this backup")
        try:
            return {"ok": True, **store.backups.restore(bid)}
        except membackup.BackupError as exc:
            return _backup_error(exc)

    @app.delete("/api/memory/backups/{bid}")
    async def mem_backup_delete(request: Request, bid: str):
        _privileged(request)
        try:
            store.backups.delete(bid)
        except membackup.BackupError as exc:
            return _backup_error(exc)
        return {"ok": True}

    @app.post("/api/memory/backups/delete-all")
    async def mem_backups_delete_all(request: Request):
        _privileged(request)
        b = await json_body(request)
        if b.get("confirm") != "delete backups":
            raise memstore.MemError("Send {\"confirm\": \"delete backups\"} to remove every backup")
        return {"ok": True, "deleted": store.backups.delete_all()}

    @app.get("/api/memory/stats")
    async def mem_stats(request: Request):
        _privileged(request)
        return {**store.stats(), "extractor": dict(memwork.stats), "embeddings": embedder.enabled(), "mining": mine.state.get("status")}

    @app.get("/api/memory/settings")
    async def mem_settings_get(request: Request):
        _privileged(request)
        return {**store.settings, "modes": list(memstore.AUTO_MODES)}

    @app.put("/api/memory/settings")
    async def mem_settings_put(request: Request):
        _privileged(request)
        return store.put_settings(await json_body(request))

    @app.post("/api/memory/forget-all")
    async def mem_forget_all(request: Request):
        _privileged(request)
        b = await json_body(request)
        if b.get("confirm") != "forget everything":
            raise memstore.MemError("Send {\"confirm\": \"forget everything\"} to erase all memory")
        return {"ok": True, "deleted": store.forget_all(delete_backups=b.get("delete_backups") is True)}

    @app.get("/api/memory/export")
    async def mem_export(request: Request):
        _privileged(request)
        data = store.export()
        fmt = request.query_params.get("format", "json")
        head = {"Content-Disposition": f'attachment; filename="monas-memory.{"md" if fmt == "markdown" else "json"}"',
                "Cache-Control": "no-store"} if request.query_params.get("download") in ("1", "true") else {"Cache-Control": "no-store"}
        if fmt == "markdown":
            lines = ["# monas memory", ""]
            for kind in memstore.KINDS:
                rows = [r for r in data["memories"] if r["kind"] == kind]
                if rows:
                    lines += [f"## {kind}", ""] + [f"- {r['text']}" + (" (pinned)" if r.get("pinned") else "") for r in rows] + [""]
            return Response("\n".join(lines), media_type="text/markdown; charset=utf-8", headers=head)
        if fmt != "json":
            raise memstore.MemError("format must be json or markdown")
        return JSONResponse(data, headers=head)

    @app.post("/api/memory/import")
    async def mem_import(request: Request):
        _privileged(request)
        return store.import_(await json_body(request))

    @app.get("/api/memory/pending")
    async def mem_pending(request: Request):
        _privileged(request)
        return {"pending": store.pending()}

    @app.post("/api/memory/pending/{pid}/keep")
    async def mem_keep(pid: str, request: Request):
        _privileged(request)
        return {"memory": store.keep(pid)}

    @app.post("/api/memory/pending/{pid}/dismiss")
    async def mem_dismiss(pid: str, request: Request):
        _privileged(request)
        if not store.dismiss(pid):
            raise memstore.MemError("No such proposal", 404, "not_found")
        return {"ok": True}

    @app.post("/api/memory/recall")
    async def mem_recall(request: Request):
        """Debug: what would be recalled for this text. Ids and scores; the text too (this route is token-guarded)."""
        _privileged(request)
        b = await json_body(request)
        q = b.get("query")
        if not isinstance(q, str) or not q.strip():
            raise memstore.MemError("query must be text")
        live = store.live()
        cos = await embedder.scores(q, live) if embedder.enabled() else None
        res = rc.recall(live, [{"role": "user", "content": q[:1500]}], k=store.settings["max_recall"], cosine=cos)
        return {"ids": res.ids, "scores": res.scores, "count": len(res.items), "memories": [r["text"] for r in res.items]}

    @app.patch("/api/memory/{mid}")
    async def mem_patch(mid: str, request: Request):
        _privileged(request)
        return {"memory": store.update(mid, await json_body(request))}

    @app.delete("/api/memory/{mid}")
    async def mem_delete(mid: str, request: Request):
        _privileged(request)
        if not store.delete(mid):
            raise memstore.MemError("No such memory", 404, "not_found")
        return {"ok": True}

    # ---- the OpenAI-compatible address apps use --------------------------
    @app.get("/v1/models")
    async def models():
        return _model_list(await router.all_names())

    @app.post("/v1/chat/completions")
    async def chat(request: dict, http: Request):
        try:
            channel, request = split_channel(request, http.headers, hub)
        except ValueError as exc:
            return _err(400, str(exc))
        body_flag = request.pop("local_only", False)
        force_local = flag_true(body_flag) or flag_true(http.headers.get(LOCAL_HEADER, ""))
        resp_headers: dict = {}
        http.state.resp_headers = resp_headers
        if channel and hub.channel(channel) is None:
            resp_headers["X-Monas-Channel-Known"] = "false"  # an unknown channel is never treated as local-only
        synthetic, mem_msg, user_text = None, None, ""
        msgs = request.get("messages")
        cmd = None
        if isinstance(msgs, list) and msgs and not request.get("tools") and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "user":
            cmd = mx.parse_command(rc.last_user_text(msgs[-1:]))
        if cmd:       # "remember that ..." / "forget ...": the hub answers by itself, no model is called
            synthetic = run_memory_command(cmd)
            hit = {"device": {"id": "monas", "name": "monas", "cloud": False}, "upstream_model": None, "route": None}
            resp_headers.update(memory_headers("none", []))
        else:
            try:
                hit = await router.resolve(request.get("model"), channel, force_local=force_local)
                use_auto(request, hit)
            except NoRoute as exc:
                kind = {403: "forbidden", 404: "no_route"}.get(exc.status, "unavailable")
                return JSONResponse({"error": {"message": str(exc), "type": kind}}, status_code=exc.status)
            if not request.get("messages"):
                raise HTTPException(400, "messages is required")
            if isinstance(request["messages"], list):
                user_text = rc.last_user_text(request["messages"])
                skip = {x.strip() for x in http.headers.get("x-monas-memory-exclude", "").split(",") if x.strip()}
                cur = http.headers.get("x-monas-thread") or channel or ""
                if http.headers.get("x-monas-thread-enc") == "1":
                    cur = unquote(cur)
                try:
                    cur = norm_channel(cur)
                except ChatError:
                    cur = None
                request["messages"], mem_status, mem_ids, mem_msg, chat_n = await prepare_memory(
                    request["messages"], hit, set(list(skip)[:50]), cur)
                resp_headers.update(memory_headers(mem_status, mem_ids, chat_n))
                if mem_status == "used":
                    note_used(http.headers.get("x-monas-msg") or "", mem_ids, chat_n)
        if synthetic is None and isinstance(request.get("messages"), list) and not last_turn_has_images(request) and has_images(request) \
                and not sees_images(hit["device"], hit.get("upstream_model") or "", request.get("model") or ""):
            request["messages"] = drop_old_images(request["messages"])     # picture-free question to a text-only model: old pictures must not block it
        backend = None if synthetic is not None else upstream_for(hit)
        if synthetic is None and not hit["device"].get("cloud"):
            last_use.update(hit=hit, ts=time.time())       # for "keep my usual model warm"
        if synthetic is None and backend is not None and isinstance(request.get("messages"), list) and not request.get("tools") \
                and store.settings.get("web_access") and not hub.is_local_only(channel) and not last_turn_has_images(request) \
                and (flag_true(http.headers.get("x-monas-web", "")) or (store.settings.get("web_auto") and http.headers.get("x-monas-web", "") != "0"
                                                                           and webtools.needs_web(user_text))):
            try:     # the model looks things up first; the answer is then written with the findings in front of it
                wsteps, wmsgs = await webtools.gather(backend, request["messages"], store.settings.get("web_search_url") or "", web_client)
                request["messages"] = wmsgs
                packed = json.dumps(wsteps[:8], separators=(",", ":"))
                if len(packed) > 6000:       # headers stay small: drop the result lists, keep what it did
                    packed = json.dumps([{k: v for k, v in x.items() if k != "r"} for x in wsteps[:8]], separators=(",", ":"))
                resp_headers["X-Monas-Web"] = packed
            except Exception as exc:
                logs.add("error", f"web lookup failed: {exc.__class__.__name__}")
        elif synthetic is None and backend is not None and isinstance(request.get("messages"), list) and not request.get("tools") \
                and store.settings.get("web_access") and not hub.is_local_only(channel) and http.headers.get("x-monas-web", "") != "0" and http.headers.get("x-monas-thread"):   # only the monas app, not other apps using /v1
            request["messages"] = webtools.with_note(request["messages"], webtools.WEB_AVAILABLE_NOTE)     # so it never claims it has no web
        http.state.via = hit["device"]["name"]
        model = request.get("model") or "monas"
        if synthetic is None and isinstance(request.get("messages"), list):
            try:
                if backend is not None and not hit["device"].get("ctx"):
                    asyncio.get_running_loop().create_task(probe_props(hit, backend))
                win, known = ctxwin.window_for(hit["device"], hit.get("upstream_model") or "", model, store.settings.get("ctx_default", 32768), ctx_learned)
                cst = ctxwin.status(request["messages"], win, known)
                if store.settings.get("ctx_compress") and not request.get("tools") and backend is not None and cst["used"] > win * ctxwin.TRIGGER:
                    done = await fold_context(request["messages"], backend, win)
                    if done:
                        request["messages"], info = done
                        cst = {**ctxwin.status(request["messages"], win, known), "folded": {**info, "before": cst["used"]}}
                resp_headers["X-Monas-Ctx"] = json.dumps(cst, separators=(",", ":"))
            except Exception as exc:
                logs.add("error", f"context check failed: {exc.__class__.__name__}")
        tools = request.get("tools") or None
        http.state.tools = len(tools or [])
        stream = bool(request.get("stream"))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        if backend is not None:
            backend.last_stats = None
        t0 = time.perf_counter()
        if synthetic is None and isinstance(request.get("messages"), list):
            try:
                pred = eta.predict(hit["device"]["name"], model, etamod.prompt_tokens_estimate(request["messages"]), bool(request.get("enable_thinking")))
                if pred:
                    resp_headers["X-Monas-Eta"] = json.dumps(pred, separators=(",", ":"))
            except Exception:
                pass

        def record(timings: dict) -> None:
            total["n"] += 1
            metrics.append({"id": cid, "ts": time.time(), "model": model, "device": hit["device"]["name"], "timings": timings})
            if synthetic is None:
                eta.add(hit["device"]["name"], model, timings, bool(request.get("enable_thinking")))

        # Plain chat streams live. Tool requests are buffered so tool calls can be parsed.
        if stream and not tools:
            async def produce_raw():
                """The reply as (kind, text) pieces: reasoning, content, error, then ('end', timings)."""
                nonlocal hit, backend
                if synthetic is not None:
                    yield "content", synthetic
                    now = time.perf_counter()
                    timings = build_timings(t0, now, now, 0, 1, None)
                    record(timings)
                    yield "end", timings
                    return
                splitter = StreamSplitter(in_think=False)
                first, pieces, retried = None, 0, False
                while True:
                    try:
                        async for piece in backend.stream_text(request):
                            if piece:
                                pieces += 1
                                first = first or time.perf_counter()
                            for kind, text in splitter.feed(piece):
                                yield kind, text
                        break
                    except NoVision:
                        logs.add("error", f"{hit['device']['name']}: this model cannot read images")
                        yield "novision", NO_VISION_TEXT
                        break
                    except httpx.HTTPError as exc:
                        if connect_failed(exc) and not retried and pieces == 0:
                            # Could not connect, so no byte came back yet: try the next route once.
                            retried = True
                            logs.add("error", f"{hit['device']['name']}: could not connect; trying the next route")
                            router.forget()
                            try:
                                again = hit.get("asked") if hit.get("auto_model") else request.get("model")
                                hit = await router.resolve(again, channel, force=True, force_local=force_local,
                                                           exclude={hit["device"]["id"]})
                                use_auto(request, hit, again)
                                keep_memory_local(request, hit, mem_msg)   # a cloud failover never gets the memory message
                            except NoRoute as nr:
                                yield "error", f"\n[{nr}]"
                                break
                            backend = upstream_for(hit)
                            backend.last_stats = None
                            continue
                        logs.add("error", f"{hit['device']['name']}: {exc.__class__.__name__}")
                        learn_ctx(hit, str(exc))
                        yield "error", f"\n[{hit['device']['name']} stopped answering]"
                        break
                for kind, text in splitter.flush():
                    yield kind, text
                timings = build_timings(t0, first, time.perf_counter(), 0, pieces, backend.last_stats)
                record(timings)
                if timings["gen_tps"]:
                    logs.add("info", f"stream {cid[-6:]} {timings['gen_tps']} tok/s via {hit['device']['name']}")
                yield "end", timings

            async def produce():
                """produce_raw, counting this reply as running on its device while it streams."""
                did = hit["device"]["id"]
                streaming[did] = streaming.get(did, 0) + 1
                inner = produce_raw()
                try:
                    async for item in inner:
                        yield item
                finally:
                    streaming[did] = max(0, streaming.get(did, 1) - 1)
                    await inner.aclose()

            def as_chunk(kind: str, text) -> str:
                if kind == "end":
                    return _chunk(cid, model, {}, "stop", timings=text) + "data: [DONE]\n\n"
                if kind == "novision":
                    return _chunk(cid, model, {}, extra={"monas_error": {"type": "no_vision", "message": text}})
                return _chunk(cid, model, {"reasoning_content" if kind == "reasoning" else "content": text})

            async def live():
                yield _chunk(cid, model, {"role": "assistant", "content": ""})
                async for kind, text in produce():
                    yield as_chunk(kind, text)

            thread_id, msg_id = http.headers.get("x-monas-thread"), http.headers.get("x-monas-msg")
            if thread_id is not None and http.headers.get("x-monas-thread-enc") == "1":
                thread_id = unquote(thread_id)   # the browser percent-encodes names that headers cannot carry
            after_id = http.headers.get("x-monas-after")
            if thread_id is not None and msg_id is not None:
                # Hub-owned reply: a detached task writes it into the chat store; this response only reads a queue.
                # If the phone suspends the page and the connection drops, the task keeps going.
                try:
                    chan_id = norm_channel(thread_id)
                    chats.gen_start(chan_id, msg_id, hit["device"]["name"], after_id)
                except ChatError as exc:
                    return _err(exc.status, exc.message, exc.kind)
                out_q: asyncio.Queue = asyncio.Queue()
                reader = {"gone": False}

                async def write_reply():
                    status, error, timings = "done", None, None
                    reply_t0 = time.monotonic()
                    agen = produce()
                    try:
                        try:
                            async for kind, text in agen:
                                if kind == "end":
                                    timings = text
                                    continue
                                if kind == "novision":
                                    status, error = "failed", text
                                    if not reader["gone"]:
                                        out_q.put_nowait(as_chunk(kind, text))
                                    continue
                                if kind == "error":
                                    status, error = "failed", text.strip().strip("[]")
                                stop = chats.gen_append(chan_id, msg_id, kind, text)
                                if stop == "deleted":
                                    status = None
                                    break
                                if stop == "full":
                                    status, error = "failed", "The reply is over 256 KB"
                                    break
                                if not reader["gone"]:
                                    out_q.put_nowait(as_chunk(kind, text))
                        except asyncio.CancelledError:
                            if (chan_id, msg_id) in gen_stopped:     # the Stop button: keep the text so far, no error
                                status, error = "done", None
                                task = asyncio.current_task()
                                if task is not None and hasattr(task, "uncancel"):
                                    task.uncancel()
                            else:
                                try:
                                    chats.gen_finish(chan_id, msg_id, "failed", "The hub stopped before this reply finished")
                                except Exception:
                                    chats.gen_release(chan_id, msg_id)
                                raise
                        except Exception as exc:
                            logs.add("error", f"reply {msg_id[-6:]}: {exc.__class__.__name__}: {exc}")
                            status, error = "failed", f"{exc.__class__.__name__}: {exc}"
                        finally:
                            await agen.aclose()
                        try:
                            if status:
                                tps = (timings or {}).get("gen_tps")
                                chats.gen_finish(chan_id, msg_id, status, error, tps, timings)
                                if status == "done" and (chan_id, msg_id) not in gen_stopped:   # push block: reply notification
                                    try:
                                        pushsvc.reply_done(chan_id, time.monotonic() - reply_t0,
                                                           (chats.get(chan_id, msg_id) or {}).get("content", ""),
                                                           private=force_local or mem_msg is not None or hub.is_local_only(chan_id if chan_id != "_all" else ""))
                                    except Exception as exc:
                                        logs.add("error", f"push: {exc.__class__.__name__}")
                                if status == "done" and synthetic is None:    # automatic saving: off the request path
                                    try:
                                        memwork.submit(chan_id, msg_id, user_text, (chats.get(chan_id, msg_id) or {}).get("content", ""),
                                                       request.get("model"))
                                    except Exception as exc:
                                        logs.add("error", f"memory: {exc.__class__.__name__}")
                                if status == "done":
                                    try:
                                        for text in parse_proposals((chats.get(chan_id, msg_id) or {}).get("content", "")):
                                            tasks.create(text, chan_id if chan_id != "_all" else None, None, force_local,
                                                         propose=True, source="reply")   # a reply can only propose
                                    except Exception as exc:
                                        logs.add("error", f"task proposals: {exc.__class__.__name__}")
                            else:
                                chats.gen_release(chan_id, msg_id)   # cleared or deleted mid-reply: nothing to finish
                        except Exception as exc:
                            logs.add("error", f"reply {msg_id[-6:]}: could not save the finished reply: {exc.__class__.__name__}: {exc}")
                            chats.gen_release(chan_id, msg_id)
                            stuck = chats.get(chan_id, msg_id)
                            if stuck is not None and stuck["status"] == "streaming":   # memory only; disk repairs it on restart
                                stuck["status"], stuck["error"] = "failed", f"Could not save this reply: {exc.__class__.__name__}"
                        if not reader["gone"]:
                            out_q.put_nowait(as_chunk("end", timings or {}))
                    finally:
                        out_q.put_nowait(None)   # the response always ends, whatever happened above

                job = asyncio.get_running_loop().create_task(write_reply())
                running.add(job)
                gen_jobs[(chan_id, msg_id)] = job

                def _gen_done(t, key=(chan_id, msg_id)):
                    running.discard(t)
                    if gen_jobs.get(key) is t:
                        del gen_jobs[key]
                    gen_stopped.discard(key)
                job.add_done_callback(_gen_done)

                async def from_queue():
                    try:
                        yield _chunk(cid, model, {"role": "assistant", "content": ""})
                        while True:
                            try:
                                item = await asyncio.wait_for(out_q.get(), KEEPALIVE_SECONDS)
                            except asyncio.TimeoutError:
                                yield KEEPALIVE   # a model that is still loading: keep the phone's connection warm
                                continue
                            if item is None:
                                break
                            yield item
                    finally:
                        reader["gone"] = True

                return StreamingResponse(from_queue(), media_type="text/event-stream", headers=SSE_HEADERS)

            return StreamingResponse(with_keepalive(live()), media_type="text/event-stream", headers=SSE_HEADERS)

        if synthetic is not None:
            return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": synthetic}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        did = hit["device"]["id"]
        streaming[did] = streaming.get(did, 0) + 1
        try:
            try:
                comp, hit = await complete_with_failover(request, hit, channel, force_local, mem_msg)
            finally:
                streaming[did] = max(0, streaming.get(did, 1) - 1)
        except NoRoute as exc:
            kind = {403: "forbidden", 404: "no_route"}.get(exc.status, "unavailable")
            return JSONResponse({"error": {"message": str(exc), "type": kind}}, status_code=exc.status)
        except NoVision:
            logs.add("error", f"{hit['device']['name']}: this model cannot read images")
            return JSONResponse({"error": {"message": NO_VISION_TEXT, "type": "no_vision"}}, status_code=400)
        except Exception as exc:
            logs.add("error", f"{hit['device']['name']}: {exc}"); learn_ctx(hit, str(exc))
            return JSONResponse({"error": {"message": f"{hit['device']['name']} failed: {exc}", "type": "backend_error"}},
                                status_code=502)
        timings = build_timings(t0, None, time.perf_counter(), comp.prompt_tokens, comp.completion_tokens, comp.stats)
        record(timings)
        http.state.gen_tps = timings["gen_tps"]
        reasoning, content, calls = _resolve(comp, tools)
        finish = _finish(comp, calls)
        http.state.calls = len(calls)
        usage = {"prompt_tokens": comp.prompt_tokens, "completion_tokens": comp.completion_tokens,
                 "total_tokens": comp.prompt_tokens + comp.completion_tokens}

        if not stream:
            message = {"role": "assistant", "content": content or None}
            if reasoning:
                message["reasoning_content"] = reasoning
            if calls:
                message["tool_calls"] = calls
            return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage, "timings": timings}

        async def buffered():
            yield _chunk(cid, model, {"role": "assistant", "content": ""})
            if reasoning:
                yield _chunk(cid, model, {"reasoning_content": reasoning})
            if content:
                yield _chunk(cid, model, {"content": content})
            for i, call in enumerate(calls):
                yield _chunk(cid, model, {"tool_calls": [{"index": i, "id": call["id"], "type": "function",
                                                          "function": call["function"]}]})
            yield _chunk(cid, model, {}, finish, usage, timings)
            yield "data: [DONE]\n\n"

        return StreamingResponse(buffered(), media_type="text/event-stream")

    return app
