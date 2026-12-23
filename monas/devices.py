"""Registry of linked devices, saved on disk, probed in parallel."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .hub import is_cloud_url, write_private

KINDS = ("qengine", "lmstudio", "openai")

LMSTUDIO_HINT = ("In LM Studio open Developer, start the server and turn on Serve on Local Network "
                 "(and load a model).")


def normalize_url(url: str, lenient: bool = False) -> str:
    """Trim, drop a trailing slash. With lenient=True a bare host (lms.ts:1234, 100.64.0.5) gets http://.

    Add-time stays strict for odd inputs like 'a:1'; a bare host is accepted when it looks like one
    (has a dot, is localhost, or an IPv6 literal) or when lenient.
    """
    u = (url or "").strip()
    if u and "://" not in u:
        host = u.split("/", 1)[0]
        if lenient or "." in host or host.lower().startswith("localhost") or host.startswith("["):
            u = "http://" + u
    return u.rstrip("/")


def _origin_and_v1(base: str) -> tuple[str, str]:
    """Split a user URL into the server origin and the OpenAI-style /v1 base."""
    p = urlparse(base)
    origin = f"{p.scheme}://{p.netloc}"
    path = p.path.rstrip("/")
    for suffix in ("/api/v0", "/api/v1", "/v1"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return origin + path, origin + path + "/v1"


def _service_words(resp: httpx.Response) -> str:
    """What the service itself said, short, with anything key-shaped blanked out."""
    import re
    try:
        data = resp.json()
        err = data.get("error", data) if isinstance(data, dict) else data
        text = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        text = resp.text
    text = re.sub(r"(sk|key|AIza)[-_A-Za-z0-9]{8,}", "[hidden]", " ".join(str(text or "").split()))[:180]
    return f": {text}" if text else ""


def _describe(exc: Exception, url: str) -> str:
    """Human, specific text for a failed request."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return f"needs an access token ({code}); add the token for this computer"
        if code == 404:
            return "answered 404: that address is up but has no model list; check the port and the /v1 part"
        return f"answered with error {code}" + _service_words(exc.response)
    if isinstance(exc, httpx.TimeoutException):
        return "no answer in time; is it awake and on Tailscale?"
    if isinstance(exc, httpx.ConnectError):
        text = str(exc).lower()
        if "name or service" in text or "nodename" in text or "getaddrinfo" in text or "resolve" in text:
            return "cannot find that computer by name; check the address and that Tailscale is connected"
        return "connection refused or unreachable; check the address and port, and that the server is running"
    if isinstance(exc, ValueError):
        return "answered, but not with JSON; this is probably not a model server (wrong port?)"
    return "cannot reach it; check the address and that it is running"


def _ids_openai(data) -> list[str]:
    rows = data.get("data", []) if isinstance(data, dict) else data if isinstance(data, list) else []
    return [m["id"] for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)]


def _ids_native(data) -> list[str]:
    rows = data.get("data", []) if isinstance(data, dict) else []
    out = []
    for m in rows:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str):
            continue
        if str(m.get("type") or "").lower() in ("embeddings", "embedding"):
            continue
        out.append(m["id"])
    return out


def _loaded_native(data) -> list[str] | None:
    """LM Studio's native list marks each downloaded model 'loaded' or 'not-loaded'."""
    rows = data.get("data", []) if isinstance(data, dict) else []
    if not any(isinstance(m, dict) and "state" in m for m in rows):
        return None  # this server does not say what is loaded
    return [m["id"] for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)
            and str(m.get("state") or "").lower() == "loaded"
            and str(m.get("type") or "").lower() not in ("embeddings", "embedding")]


def _vision_native(data) -> dict:
    """LM Studio's native list says type 'vlm' for models that read images: {model id: True/False}."""
    rows = data.get("data", []) if isinstance(data, dict) else []
    return {m["id"]: str(m.get("type") or "").lower() == "vlm" for m in rows
            if isinstance(m, dict) and isinstance(m.get("id"), str) and m.get("type")}


CTX_KEYS = ("loaded_context_length", "context_length", "context_window", "n_ctx", "max_model_len", "max_context_length",
            "max_context", "ctx_len", "context_size", "max_seq_len", "n_ctx_train")


def _ctx_value(row: dict):
    """The context window one model-list row reports, whatever the server calls it (LM Studio, llama.cpp, vLLM, Strata ...)."""
    for box in (row, row.get("meta"), row.get("details"), row.get("model_info"), row.get("config"), row.get("limits")):
        if not isinstance(box, dict):
            continue
        for k in CTX_KEYS:
            v = box.get(k)
            if isinstance(v, str) and v.isdigit():
                v = int(v)
            if isinstance(v, int) and not isinstance(v, bool) and 512 <= v <= 64_000_000:
                return v
    return None


def _ctx_native(data) -> dict:
    """{model id: window in tokens} from any model list: LM Studio's native list, an OpenAI-style one with extras, llama.cpp, vLLM."""
    rows = data.get("data", []) if isinstance(data, dict) else data if isinstance(data, list) else []
    out = {}
    for m in rows:
        if isinstance(m, dict) and isinstance(m.get("id"), str):
            v = _ctx_value(m)
            if v:
                out[m["id"]] = v
    return out


def auth_for(url: str, token: str | None, workspace: str | None = None) -> dict:
    """Headers that carry a key. Anthropic's own host wants x-api-key and a version header as well."""
    if not token:
        return {}
    h = {"Authorization": f"Bearer {token}"}
    if "api.anthropic.com" in (url or ""):
        h.update({"x-api-key": token, "anthropic-version": "2023-06-01"})
        if workspace:
            h["anthropic-workspace-id"] = workspace
    return h


async def probe_endpoint(client: httpx.AsyncClient, url: str, kind: str, token: str | None = None, workspace: str | None = None) -> dict:
    """Probe one address without touching any saved state.

    Returns {ok, state, models, latency_ms, error, tried:[{url, status, note}]}.
    """
    headers = auth_for(url, token, workspace)
    tried: list[dict] = []
    base = normalize_url(url, lenient=True)
    p = urlparse(base)
    if p.scheme not in ("http", "https") or not p.netloc:
        return {"ok": False, "state": "offline", "models": [], "latency_ms": None,
                "error": "the address is not valid; use something like http://192.168.1.20:1234", "tried": tried}
    started = time.perf_counter()
    root, v1 = _origin_and_v1(base)
    if kind == "qengine":
        candidates = [(f"{root}/api/status", "status")]
    else:
        origin = f"{p.scheme}://{p.netloc}"
        candidates = [(f"{v1}/models", "openai")]
        asgiven = f"{base}/models"
        if base.endswith(("/v1", "/api/v0", "/api/v1")) and asgiven not in [c[0] for c in candidates]:
            candidates.append((asgiven, "openai"))
        candidates.append((f"{origin}/api/v0/models", "native"))
        # LM Studio only lists loaded models on /v1/models; its native list has every downloaded one.
        if kind == "lmstudio":
            candidates.insert(0, candidates.pop())
    models: list[str] = []
    loaded: list[str] | None = None
    vision: dict = {}
    ctx: dict = {}
    first_error: str | None = None
    answered = False
    for target, style in candidates:
        t0 = time.perf_counter()
        try:
            r = await client.get(target, headers=headers)
            r.raise_for_status()
            try:
                data = r.json()
            except ValueError:
                raise ValueError("not json")
            if style == "status":
                found = [data["model"]] if isinstance(data, dict) and data.get("model") else []
            elif style == "native":
                found = _ids_native(data)
                if found:
                    loaded = _loaded_native(data)
                    vision = _vision_native(data)
                    ctx = _ctx_native(data)
            else:
                found = _ids_openai(data)
                ctx = ctx or _ctx_native(data)
            answered = True
            tried.append({"url": target, "status": r.status_code,
                          "note": f"{len(found)} model(s)" if found else "answered but listed no models"})
            if found:
                models = found
                # a plain OpenAI list may hide models that are downloaded but not loaded; ask the native list too
                if style == "openai" and not token and loaded is None and kind == "openai":
                    try:
                        rn = await client.get(f"{origin}/api/v0/models", headers=headers)
                        rn.raise_for_status()
                        dn = rn.json()
                        more = _ids_native(dn)
                        if more:
                            models = more + [m for m in found if m not in more]
                            loaded = _loaded_native(dn)
                            vision = _vision_native(dn)
                            ctx = _ctx_native(dn)
                            tried.append({"url": f"{origin}/api/v0/models", "status": 200, "note": f"{len(more)} model(s), {len(loaded or [])} loaded"})
                    except Exception:
                        pass
                break
        except Exception as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            note = _describe(exc, target)
            tried.append({"url": target, "status": code, "note": note})
            # a 401/timeout/refused is more useful to show than a later 404
            if first_error is None or (code in (401, 403) and not first_error.startswith("needs")):
                first_error = note
    latency = int((time.perf_counter() - started) * 1000)
    if models:
        return {"ok": True, "state": "online", "models": models, "loaded": loaded, "vision": vision, "ctx": ctx, "latency_ms": latency, "error": None, "tried": tried}
    if answered:
        err = "the server is up but reports zero models. " + (
            LMSTUDIO_HINT if kind != "qengine" else "Load a model in qengine first.")
        return {"ok": False, "state": "online", "models": [], "latency_ms": latency, "error": err, "tried": tried}
    return {"ok": False, "state": "offline", "models": [], "latency_ms": None,
            "error": first_error or "cannot reach it", "tried": tried}


class DeviceRegistry:
    def __init__(self, path: Path, transport: httpx.AsyncBaseTransport | None = None, timeout: float = 4.0):
        self.path = Path(path)
        self.transport = transport
        self.timeout = timeout
        self._last_seen: dict[str, float] = {}
        self._known: dict[str, list[str]] = {}  # models each computer last reported
        self._devices: list[dict] = self._load()
        self.cache_ttl = 10.0                 # seconds a probe result is reused by list()
        self._cache: "tuple[float, list[dict]] | None" = None
        self._inflight: "asyncio.Task | None" = None
        self._gen = 0

    # ---- persistence -------------------------------------------------
    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text())
            return [d for d in data if {"id", "name", "url", "kind"} <= d.keys()]
        except (OSError, ValueError, TypeError):
            return []

    def _save(self) -> None:
        self._gen += 1
        self._cache = None   # any change to the device list makes the cached probe stale
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_private(self.path, json.dumps(self._devices, indent=2))  # may hold device tokens

    # ---- editing -----------------------------------------------------
    def add(self, name: str, url: str, kind: str, cloud: bool = False, token: str | None = None,
            always_on: bool = False, only: list[str] | None = None, workspace: str | None = None) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValueError("name is required")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        url = normalize_url(url or "")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("url must start with http:// or https://")
        device = {"id": uuid.uuid4().hex[:8], "name": name, "url": url, "kind": kind,
                  "cloud": bool(cloud) or is_cloud_url(url), "always_on": bool(always_on)}
        if token:
            device["token"] = str(token).strip()
        if workspace and str(workspace).strip():
            device["workspace"] = str(workspace).strip()
        if only:
            device["only"] = [str(m).strip() for m in only if str(m).strip()]
        self._devices.append(device)
        self._save()
        return self._public(device)

    @staticmethod
    def _public(device: dict) -> dict:
        """A device record that never carries its token."""
        out = {k: v for k, v in device.items() if k != "token"}
        out["cloud"] = bool(device.get("cloud")) or is_cloud_url(device.get("url"))  # known cloud hosts fail closed
        out["always_on"] = bool(device.get("always_on"))
        out["has_token"] = bool(device.get("token"))
        out["only"] = list(device.get("only") or [])
        return out

    def update(self, device_id: str, token: str | None = None, clear_token: bool = False,
               only: list[str] | None = None, workspace: str | None = None) -> dict | None:
        d = self.get(device_id)
        if d is None or d["id"] != device_id:
            return None
        if clear_token:
            d.pop("token", None)
        elif token is not None and str(token).strip():
            d["token"] = str(token).strip()
        if workspace is not None:
            if str(workspace).strip():
                d["workspace"] = str(workspace).strip()
            else:
                d.pop("workspace", None)
        if only is not None:
            names = [str(m).strip() for m in only if str(m).strip()]
            if names:
                d["only"] = names
            else:
                d.pop("only", None)
        self._known.pop(device_id, None)
        self._save()
        return self._public(d)

    def set_flags(self, device_id: str, always_on: bool | None = None, cloud: bool | None = None) -> dict | None:
        d = self.get(device_id)
        if d is None or d["id"] != device_id:
            return None
        if always_on is not None:
            d["always_on"] = bool(always_on)
        if cloud is not None:
            d["cloud"] = bool(cloud)
        self._save()
        return self._public(d)

    def get(self, ref: str) -> dict | None:
        """Full record (with token) by id or name. For the router only; never send it to a client."""
        for d in self._devices:
            if d["id"] == ref or d["name"].lower() == str(ref).lower():
                return d
        return None

    def auth_headers(self, ref: str) -> dict:
        d = self.get(ref)
        return auth_for(d["url"], d["token"], d.get("workspace")) if d and d.get("token") else {}

    def remove(self, device_id: str) -> bool:
        before = len(self._devices)
        self._devices = [d for d in self._devices if d["id"] != device_id]
        if len(self._devices) == before:
            return False
        self._last_seen.pop(device_id, None)
        self._known.pop(device_id, None)
        self._save()
        return True

    # ---- probing -----------------------------------------------------
    async def _probe(self, client: httpx.AsyncClient, device: dict) -> dict:
        out = {**self._public(device), "state": "offline", "models": list(self._known.get(device["id"], [])), "latency_ms": None,
               "last_seen": self._last_seen.get(device["id"]), "error": None}
        full = self.get(device["id"]) or {}
        res = await probe_endpoint(client, device["url"], device["kind"], full.get("token"), full.get("workspace"))
        out["tried"] = res["tried"]
        out["loaded"] = res.get("loaded")
        out["vision"] = {k: v for k, v in (res.get("vision") or {}).items() if k in res["models"]}
        out["ctx"] = {k: v for k, v in (res.get("ctx") or {}).items() if k in res["models"]}
        allowed = set(device.get("only") or [])
        if allowed:
            out["models_all"] = list(res["models"])
            res = {**res, "models": [m for m in res["models"] if m in allowed]}
        if res["state"] == "online" and res["models"]:
            now = time.time()
            self._last_seen[device["id"]] = now
            self._known[device["id"]] = res["models"]
            out.update(state="online", models=res["models"], latency_ms=res["latency_ms"], last_seen=now)
        elif res["state"] == "online":
            # up but empty: report it honestly, keep it reachable but with a hint
            out.update(state="online", models=[], latency_ms=res["latency_ms"], error=res["error"])
            self._last_seen[device["id"]] = out["last_seen"] = time.time()
            self._known[device["id"]] = []
        else:
            out["error"] = res["error"]
        return out

    async def test(self, url: str, kind: str, token: str | None = None, workspace: str | None = None) -> dict:
        """Probe an address without saving anything."""
        if kind not in KINDS:
            return {"ok": False, "state": "offline", "models": [], "latency_ms": None,
                    "error": f"kind must be one of {', '.join(KINDS)}", "tried": []}
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            return await probe_endpoint(client, url, kind, (token or "").strip() or None, (workspace or "").strip() or None)

    async def test_saved(self, ref: str) -> dict | None:
        d = self.get(ref)
        if d is None:
            return None
        return await self.test(d["url"], d["kind"], d.get("token"), d.get("workspace"))

    async def _probe_all(self, store: bool = True) -> list[dict]:
        gen = self._gen
        if not self._devices:
            return []
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            out = list(await asyncio.gather(*(self._probe(client, d) for d in self._devices)))
        if store and gen == self._gen:     # not if the device list changed while we were probing
            self._cache = (time.monotonic(), out)
        return out

    async def list(self, fresh: bool = False, store: bool = True) -> list[dict]:
        """Probe every device. The result is reused for `cache_ttl` seconds (and concurrent callers share one probe)
        so /api/status, /api/devices and /v1/models do not each re-probe. `fresh=True` always probes;
        `store=False` keeps that result out of the cache (used right after a change)."""
        if not self._devices:
            return []
        if not fresh and self._cache and time.monotonic() - self._cache[0] < self.cache_ttl:
            return [dict(d) for d in self._cache[1]]
        loop = asyncio.get_running_loop()
        task = self._inflight
        if not store:
            return [dict(d) for d in await self._probe_all(False)]
        if fresh or task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(self._probe_all())
            self._inflight = task
        return [dict(d) for d in await asyncio.shield(task)]
