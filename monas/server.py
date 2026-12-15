"""monas one hub: one address for apps and phones. It never loads a model.

It keeps the list of computers, decides which one answers each request, enforces local-only
channels, and serves the web app. Engines (qengine, Strata, LM Studio, cloud APIs) do the model work.
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
import uuid
from collections import deque
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import discovery
from .devices import DeviceRegistry, normalize_url
from . import memory as mem
from .hub import (HubConfig, NoRoute, Router, _UNSET, bearer, flag_true, host_allowed, is_direct_loopback,
                  machine_host_names, needs_auth, split_channel)
from .parser import StreamSplitter, parse_reply
from .tasks import TaskStore
from .updater import Updater
from .upstream import Completion, Upstream

UI_DIR = Path(__file__).parent / "ui"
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
        self._entries.append({"id": self._next, "ts": time.time(), "level": level, "msg": msg})
        self._next += 1
        return self._next - 1

    def since(self, since: int = 0) -> dict:
        return {"entries": [e for e in self._entries if e["id"] >= since], "next": self._next}


def _err(status: int, message: str, kind: str = "bad_request") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _chunk(cid: str, model: str, delta: dict, finish: str | None = None, usage: dict | None = None,
           timings: dict | None = None) -> str:
    body = {
        "id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        body["usage"] = usage
    if timings:
        body["timings"] = timings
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
    running: set = set()

    app = FastAPI(title="monas one", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.hub, app.state.devices, app.state.router, app.state.logs = hub, devices, router, logs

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

    async def prepare_memory(messages: list, channel: str | None) -> tuple[list, str | None]:
        """For a memory channel: fetch notes and put them at the front. Returns (messages, status or None).

        The returned list is a copy used for this request only; the notes are never stored or logged.
        """
        if not hub.has_memory(channel):
            return messages, None
        res = await mem.fetch_notes(hub.memory, mem.last_user_text(messages))
        if res.status == "used":
            return mem.inject(messages, res.snippets), "used"
        return messages, res.status

    async def complete_with_failover(req: dict, hit: dict, channel: str | None, force_local: bool):
        """Complete on the chosen device; if it cannot be reached, drop the stale probe and try the next route once."""
        try:
            return await upstream_for(hit).complete(req), hit
        except Exception as exc:
            if not connect_failed(exc):
                raise
        logs.add("error", f"{hit['device']['name']}: could not connect; trying the next route")
        router.forget()
        hit = await router.resolve(req.get("model"), channel, force=True, force_local=force_local,
                                   exclude={hit["device"]["id"]})
        return await upstream_for(hit).complete(req), hit

    async def run_completion(messages: list, model: str | None, channel: str | None, force_local: bool) -> dict:
        """One non-streaming completion through the router, used by tasks."""
        _, req = split_channel({"model": model, "messages": messages, "channel": channel}, {}, hub)
        if not req.get("model"):
            names = await router.all_names()
            if not names:
                raise NoRoute("No models found yet. Link a computer under Computers.", 404)
            req["model"] = names[0]
        force_local = force_local or hub.has_memory(channel)
        hit = await router.resolve(req["model"], channel, force_local=force_local)
        req["messages"], _ = await prepare_memory(req["messages"], channel)
        comp, hit = await complete_with_failover(req, hit, channel, force_local)
        reasoning, content, _calls = _resolve(comp, None)
        return {"content": content, "reasoning": reasoning, "device": hit["device"]["name"]}

    async def run_task(task_id: str) -> None:
        t = tasks.get(task_id)
        if t is None:
            return
        history = [{"role": m["role"], "content": m["content"]} for m in t["messages"]]
        try:
            out = await run_completion(history, t["model"], t["channel"], t["local_only"])
            tasks.add_message(task_id, "assistant", out["content"], out["reasoning"], out["device"])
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

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """Bearer-token check for /v1 and /api once a token is set. This computer's own window is exempt."""
        if needs_auth(request.url.path):
            has_token = hub.has_token and hub.check_token(bearer(request.headers))
            if not has_token and _cross_site(request):
                logs.add("error", f"{request.method} {request.url.path} 403 (cross-site request)")
                return JSONResponse({"error": {"message": "Cross-site requests are not allowed", "type": "forbidden"}},
                                    status_code=403)
            host = request.client.host if request.client else None
            direct = is_direct_loopback(host, request.headers)
            has_valid_token = hub.has_token and hub.check_token(bearer(request.headers))
            if hub.has_token and not direct and not has_valid_token:
                logs.add("error", f"{request.method} {request.url.path} 401 (missing or wrong token)")
                return JSONResponse({"error": {"message": "Missing or wrong token", "type": "unauthorized"}},
                                    status_code=401, headers={"WWW-Authenticate": "Bearer"})
            # Loopback with no token is trusted only if the Host header names this machine (DNS rebinding).
            if direct and not has_valid_token and not host_allowed(request.headers.get("host"), machine_host_names()):
                logs.add("error", f"{request.method} {request.url.path} 403 (unexpected Host header)")
                return JSONResponse({"error": {"message": "Unexpected Host header", "type": "forbidden"}},
                                    status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def log_v1(request: Request, call_next):
        if not request.url.path.startswith("/v1/"):
            return await call_next(request)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logs.add("error", f"{request.method} {request.url.path} 500 {exc.__class__.__name__}")
            raise
        extra = ""
        if hasattr(request.state, "tools"):
            extra = f" tools={request.state.tools} calls={getattr(request.state, 'calls', 0)}"
        if getattr(request.state, "via", None):
            extra += f" via={request.state.via}"
        if getattr(request.state, "gen_tps", None):
            extra += f" {request.state.gen_tps} tok/s"
        for k, v in (getattr(request.state, "resp_headers", None) or {}).items():
            response.headers[k] = v
        level = "error" if response.status_code >= 400 else "info"
        logs.add(level, f"{request.method} {request.url.path} {response.status_code} {int((time.perf_counter() - t0) * 1000)}ms{extra}")
        return response

    @app.get("/", include_in_schema=False)
    async def index():
        page = UI_DIR / "index.html"
        return FileResponse(page) if page.is_file() else HTMLResponse(PLACEHOLDER)

    UI_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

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

    @app.get("/health")
    async def health():
        return {"ok": True, "app": "monas one", "version": __version__}

    # ---- status, metrics, logs -----------------------------------------
    @app.get("/api/status")
    async def status():
        listed = await devices.list()
        return {"version": __version__, "hostname": socket.gethostname(), "port": port,
                "uptime_s": round(time.time() - started, 1), "devices": len(listed),
                "online": sum(1 for d in listed if d["state"] == "online"), "routes": len(hub.routes)}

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
    async def list_devices():
        return {"devices": await devices.list()}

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
        probed = [d for d in await devices.list() if d["id"] == device["id"]]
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
    async def list_tasks():
        return {"tasks": tasks.listing()}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str):
        t = tasks.get(task_id)
        return t if t else _err(404, "No such task", "not_found")

    @app.post("/api/tasks")
    async def add_task(payload: dict):
        if payload.get("channel") is not None and not isinstance(payload.get("channel"), str):
            return _err(400, "channel must be a text value")
        try:
            t = tasks.create(payload.get("prompt"), payload.get("channel"), payload.get("model"),
                             flag_true(payload.get("local_only")))
        except ValueError as exc:
            return _err(400, str(exc))
        start_task(t["id"])
        return t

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
        return tasks.set_status(task_id, payload["status"])

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: str):
        return {"ok": True} if tasks.delete(task_id) else _err(404, "No such task", "not_found")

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
                (payload.get("model") or None) if "model" in payload else _UNSET,
                flag_true(payload["memory"]) if "memory" in payload else None)
        except ValueError as exc:
            return _err(400, str(exc))

    @app.delete("/api/hub/channels/{name}")
    async def delete_channel(name: str, request: Request):
        _privileged(request)
        if not hub.remove_channel(name):
            return _err(404, "No such channel", "not_found")
        return {"ok": True}

    @app.get("/api/hub/memory")
    async def get_memory(request: Request):
        _privileged(request)
        return hub.memory or {"command": [], "timeout": 8.0, "max_snippets": 5, "max_chars": 2000}

    @app.put("/api/hub/memory")
    async def put_memory(payload: dict, request: Request):
        _privileged(request)
        try:
            return hub.set_memory(payload)
        except ValueError as exc:
            return _err(400, str(exc))

    @app.get("/api/hub/memory/test")
    async def test_memory(request: Request):
        _privileged(request)
        res = await mem.fetch_notes(hub.memory, "test")  # snippet text is never returned
        out = {"ok": res.status != "unavailable", "count": len(res.snippets), "ms": res.ms}
        if res.error:
            out["error"] = res.error
        return out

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

    # ---- the OpenAI-compatible address apps use --------------------------
    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "monas"} for n in await router.all_names()]}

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
        if hub.has_memory(channel):
            force_local = True  # memory notes never leave this network
        try:
            hit = await router.resolve(request.get("model"), channel, force_local=force_local)
        except NoRoute as exc:
            kind = {403: "forbidden", 404: "no_route"}.get(exc.status, "unavailable")
            return JSONResponse({"error": {"message": str(exc), "type": kind}}, status_code=exc.status)
        if not request.get("messages"):
            raise HTTPException(400, "messages is required")
        if isinstance(request["messages"], list):
            request["messages"], mem_status = await prepare_memory(request["messages"], channel)
            if mem_status:
                resp_headers["X-Monas-Memory"] = mem_status
        backend = upstream_for(hit)
        http.state.via = hit["device"]["name"]
        model = request.get("model") or "monas"
        tools = request.get("tools") or None
        http.state.tools = len(tools or [])
        stream = bool(request.get("stream"))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        backend.last_stats = None
        t0 = time.perf_counter()

        def record(timings: dict) -> None:
            total["n"] += 1
            metrics.append({"id": cid, "ts": time.time(), "model": model, "device": hit["device"]["name"], "timings": timings})

        # Plain chat streams live. Tool requests are buffered so tool calls can be parsed.
        if stream and not tools:
            async def live():
                nonlocal hit, backend
                yield _chunk(cid, model, {"role": "assistant", "content": ""})
                splitter = StreamSplitter(in_think=False)
                first, pieces, retried = None, 0, False
                while True:
                    try:
                        async for piece in backend.stream_text(request):
                            if piece:
                                pieces += 1
                                first = first or time.perf_counter()
                            for kind, text in splitter.feed(piece):
                                yield _chunk(cid, model, {"reasoning_content" if kind == "reasoning" else "content": text})
                        break
                    except httpx.HTTPError as exc:
                        if connect_failed(exc) and not retried and pieces == 0:
                            # Could not connect, so no byte came back yet: try the next route once.
                            retried = True
                            logs.add("error", f"{hit['device']['name']}: could not connect; trying the next route")
                            router.forget()
                            try:
                                hit = await router.resolve(request.get("model"), channel, force=True,
                                                           force_local=force_local, exclude={hit["device"]["id"]})
                            except NoRoute as nr:
                                yield _chunk(cid, model, {"content": f"\n[{nr}]"})
                                break
                            backend = upstream_for(hit)
                            backend.last_stats = None
                            continue
                        logs.add("error", f"{hit['device']['name']}: {exc.__class__.__name__}")
                        yield _chunk(cid, model, {"content": f"\n[{hit['device']['name']} stopped answering]"})
                        break
                for kind, text in splitter.flush():
                    yield _chunk(cid, model, {"reasoning_content" if kind == "reasoning" else "content": text})
                timings = build_timings(t0, first, time.perf_counter(), 0, pieces, backend.last_stats)
                record(timings)
                if timings["gen_tps"]:
                    logs.add("info", f"stream {cid[-6:]} {timings['gen_tps']} tok/s via {hit['device']['name']}")
                yield _chunk(cid, model, {}, "stop", timings=timings)
                yield "data: [DONE]\n\n"

            return StreamingResponse(live(), media_type="text/event-stream")

        try:
            comp, hit = await complete_with_failover(request, hit, channel, force_local)
        except NoRoute as exc:
            kind = {403: "forbidden", 404: "no_route"}.get(exc.status, "unavailable")
            return JSONResponse({"error": {"message": str(exc), "type": kind}}, status_code=exc.status)
        except Exception as exc:
            logs.add("error", f"{hit['device']['name']}: {exc}")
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
