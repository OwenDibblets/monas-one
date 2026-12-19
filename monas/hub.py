"""Hub: route requests to the right computer, keep local-only channels off cloud models, guard the API.

The hub config lives in hub.json inside the data folder:

    {"token_hash": "...", "routes": [{"name", "match", "device", "upstream_model"}],
     "channels": {"mindcorpus": {"local_only": true}}}

A route sends a model name (or a glob such as "qwen4*") to a device. Several routes with the
same name form a failover chain: the first one whose device is online wins.
"""

from __future__ import annotations

import fnmatch
import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

AUTO_NAMES = {"default", "auto"}   # a request for one of these (or none) lets the hub choose the model
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
CHANNEL_HEADER = "x-monas-channel"
CLOUD_HOSTS = ("api.anthropic.com", "api.openai.com", "openrouter.ai", "generativelanguage.googleapis.com",
               "api.groq.com", "api.together.xyz", "api.mistral.ai", "api.deepseek.com")
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


MAX_CHANNEL = 1024   # bytes in a channel name; the hub and the chat store share this rule


def check_channel_name(name: str) -> str:
    """The one rule for a channel name, used by hub channels and by chat sync. Returns the stripped name.

    Any text is fine (the chat store encodes it into a safe file name), but it must be real text
    (no lone surrogates) and no longer than MAX_CHANNEL bytes.
    """
    if not isinstance(name, str):
        raise ValueError("channel must be a text value")
    name = name.strip()
    try:
        size = len(name.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("That channel name is not valid text")
    if size > MAX_CHANNEL:
        raise ValueError(f"That channel name is over {MAX_CHANNEL} bytes")
    return name


def is_cloud_url(url: str | None) -> bool:
    """True when the address is a well-known cloud API (the host or a subdomain of it).

    The host is read the way httpx will read it (IDNA-normalised), and anything that cannot be
    parsed, or has no host, counts as cloud (fail closed).
    """
    import httpx

    u = (url or "").strip()
    if u and "://" not in u:
        u = "http://" + u
    try:
        host = (httpx.URL(u).host or "").lower().rstrip(".")
    except Exception:
        return True
    if not host:
        return True
    return any(host == h or host.endswith("." + h) for h in CLOUD_HOSTS)


def flag_true(value: Any) -> bool:
    """Truthiness for on/off settings that may arrive as text. Only clear 'off' words are false."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def host_allowed(host_header: str | None, machine_names: "set[str] | None" = None) -> bool:
    """DNS-rebinding defence: a request with no token must name this machine in its Host header."""
    h = (host_header or "").strip().lower()
    if not h:
        return False
    if h.startswith("["):
        end = h.find("]")
        name = h[1:end] if end > 0 else ""
    else:
        name = h.rsplit(":", 1)[0] if h.count(":") == 1 else h
    if name in LOOPBACK_HOSTS:
        return True
    return name in {n.lower() for n in (machine_names or set()) if n}


def machine_host_names() -> set[str]:
    import socket

    try:
        full = socket.gethostname().lower()
    except OSError:
        return set()
    return {full, full.split(".")[0]}


_UNSET: Any = object()


def _norm(name: str | None) -> str:
    return (name or "").strip().casefold()


MEMORY_LIMITS = {"max_snippets": (5, 1, 20), "max_chars": (2000, 100, 20000)}
MEMORY_TIMEOUT_DEFAULT, MEMORY_TIMEOUT_MAX = 1.5, 60.0


def clean_memory(raw: Any) -> dict:
    """Validate the memory lookup config. Raises ValueError. The command is a list, never a shell string."""
    import math

    if not isinstance(raw, dict):
        raise ValueError("memory config must be an object")
    cmd = raw.get("command")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) and c.strip() for c in cmd):
        raise ValueError("command must be a non-empty list of strings")
    out: dict[str, Any] = {"command": [str(c) for c in cmd]}
    t = raw.get("timeout", MEMORY_TIMEOUT_DEFAULT)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        raise ValueError("timeout must be a number of seconds")
    if t <= 0 or t > MEMORY_TIMEOUT_MAX:
        raise ValueError(f"timeout must be above 0 and at most {int(MEMORY_TIMEOUT_MAX)} seconds")
    out["timeout"] = float(t)
    for key, (default, lo, hi) in MEMORY_LIMITS.items():
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{key} must be a whole number")
        out[key] = min(max(val, lo), hi)
    return out


VISION_NAME = re.compile(r"(^|[^a-z0-9])vl([^a-z0-9]|$)|vision|llava|gemma-?3|pixtral|minicpm-v|gpt-4o|claude|gemini", re.I)


def sees_images(device: dict, upstream_model: str, name: str = "") -> bool:
    """Can this model read pictures? The computer's own list first (LM Studio says vlm), then the name."""
    vm = device.get("vision") or {}
    for key in (upstream_model, name):
        if key and isinstance(vm.get(key), bool):
            return vm[key]
    return bool(VISION_NAME.search(upstream_model or name or ""))


class NoRoute(Exception):
    """No device can serve this request. `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.status = status


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def write_private(path: Path, text: str) -> None:
    """Write a file only the owner can read (tokens live in these files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


class HubConfig:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.token_hash: str | None = None
        self.routes: list[dict] = []
        self.channels: dict[str, dict] = {}
        self.memory: dict | None = None
        self._load()

    # ---- persistence -------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        th = data.get("token_hash")
        self.token_hash = th if isinstance(th, str) and th else None
        self.routes = [r for r in data.get("routes", []) if isinstance(r, dict) and r.get("name") and r.get("device")]
        chans = data.get("channels", {})
        self.channels = {k: self._clean_channel(v) for k, v in chans.items()
                         if isinstance(v, dict)} if isinstance(chans, dict) else {}
        try:
            self.memory = clean_memory(data["memory"]) if data.get("memory") else None
        except ValueError:
            self.memory = None

    @staticmethod
    def _clean_channel(v: dict) -> dict:
        memory = bool(v.get("memory"))
        out = {"local_only": bool(v.get("local_only")) or memory, "memory": memory}
        if v.get("model"):
            out["model"] = str(v["model"]).strip()
        return out

    def _save(self) -> None:
        write_private(self.path, json.dumps(
            {"token_hash": self.token_hash, "routes": self.routes, "channels": self.channels,
             "memory": self.memory}, indent=2))

    # ---- token -------------------------------------------------------
    @property
    def has_token(self) -> bool:
        return self.token_hash is not None

    def rotate_token(self) -> str:
        """Make a new token. It is returned once; only its hash is stored."""
        token = "mo-" + secrets.token_urlsafe(32)
        self.token_hash = _hash(token)
        self._save()
        return token

    def clear_token(self) -> None:
        self.token_hash = None
        self._save()

    def check_token(self, candidate: str | None) -> bool:
        if not self.token_hash:
            return True
        if not candidate:
            return False
        return hmac.compare_digest(_hash(candidate), self.token_hash)

    # ---- routes ------------------------------------------------------
    def set_route(self, name: str, device: str, match: str | None = None, upstream_model: str | None = None,
                  position: int | None = None) -> dict:
        name, device = (name or "").strip(), (device or "").strip()
        if not name:
            raise ValueError("name is required")
        if not device:
            raise ValueError("device is required")
        route = {"name": name, "match": (match or name).strip(), "device": device}
        if upstream_model:
            route["upstream_model"] = str(upstream_model).strip()
        # Same name + same device replaces; the same name on another device adds a failover step.
        for i, existing in enumerate(self.routes):
            if existing["name"] == name and existing["device"] == device:
                self.routes[i] = route
                break
        else:
            if position is None or position >= len(self.routes):
                self.routes.append(route)
            else:
                self.routes.insert(max(0, position), route)
        self._save()
        return dict(route)

    def remove_route(self, name: str, device: str | None = None) -> int:
        before = len(self.routes)
        self.routes = [r for r in self.routes if not (r["name"] == name and (device is None or r["device"] == device))]
        removed = before - len(self.routes)
        if removed:
            self._save()
        return removed

    def drop_device(self, device_ids: set[str]) -> None:
        """Forget routes that point at a removed device."""
        before = len(self.routes)
        self.routes = [r for r in self.routes if r["device"] not in device_ids]
        if len(self.routes) != before:
            self._save()

    # ---- channels ----------------------------------------------------
    def _channel_key(self, name: str | None) -> str | None:
        want = _norm(name)
        if not want:
            return None
        return next((k for k in self.channels if _norm(k) == want), None)

    def channel(self, name: str | None) -> dict | None:
        """Channel settings by name, ignoring case and surrounding spaces."""
        key = self._channel_key(name)
        return self.channels[key] if key is not None else None

    def set_channel(self, name: str, local_only: "bool | None" = None, model: Any = _UNSET,
                    memory: bool | None = None) -> dict:
        """Create or update a channel. A field left out (None, or _UNSET for model) keeps its old value."""
        name = check_channel_name(name or "")
        if not name:
            raise ValueError("name is required")
        old_key = self._channel_key(name)
        old = self.channels[old_key] if old_key is not None else {}
        if memory is None:
            memory = bool(old.get("memory"))
        if local_only is None:
            local_only = bool(old.get("local_only"))
        if model is _UNSET:
            model = old.get("model")
        if old_key is not None:
            del self.channels[old_key]
        self.channels[name] = self._clean_channel({"local_only": local_only, "model": model, "memory": memory})
        self._save()
        return {"name": name, **self.channels[name]}

    def default_model(self, channel: str | None) -> str | None:
        return (self.channel(channel) or {}).get("model")

    def remove_channel(self, name: str) -> bool:
        key = self._channel_key(name)
        if key is None:
            return False
        del self.channels[key]
        self._save()
        return True

    def is_local_only(self, channel: str | None) -> bool:
        c = self.channel(channel)
        return bool(c and (c.get("local_only") or c.get("memory")))

    def has_memory(self, channel: str | None) -> bool:
        c = self.channel(channel)
        return bool(c and c.get("memory"))

    def set_memory(self, raw: Any) -> dict:
        self.memory = clean_memory(raw)
        self._save()
        return dict(self.memory)

    def view(self) -> dict:
        return {"has_token": self.has_token, "routes": list(self.routes),
                "channels": [{"name": k, **v} for k, v in sorted(self.channels.items())]}


def is_direct_loopback(client_host: str | None, headers) -> bool:
    """True only for a request made from this machine with no proxy in between.

    `tailscale serve` (and any reverse proxy) reaches us from 127.0.0.1, so a loopback
    address alone proves nothing. Proxies add forwarding headers; if any are present the
    request is treated as remote.
    """
    if client_host not in LOOPBACK:
        return False
    for key in headers.keys():
        k = key.lower()
        if k in ("x-forwarded-for", "forwarded", "x-real-ip", "x-forwarded-host") or k.startswith("tailscale-"):
            return False
    return True


def bearer(headers) -> str | None:
    value = headers.get("authorization") or ""
    if value.lower().startswith("bearer "):
        return value[7:].strip() or None
    return None


def needs_auth(path: str) -> bool:
    return path.startswith("/v1/") or path.startswith("/api/")


class Router:
    """Pick the device for a request. Probes are cached briefly so routing stays fast."""

    def __init__(self, config: HubConfig, registry, ttl: float = 10.0):
        self.config = config
        self.registry = registry
        self.ttl = ttl
        self._at = 0.0
        self._devices: dict[str, dict] = {}
        self._dirty = False                      # forget() was called: the next snapshot must be fresh
        self._inflight: "asyncio.Task | None" = None
        self.favs = None          # optional callable returning the favourite model ids (set by the server)

    async def _refresh(self) -> dict[str, dict]:
        listed = await self.registry.list(fresh=True)
        devices = {d["id"]: d for d in listed}
        self._devices, self._at, self._dirty = devices, time.monotonic(), False
        return devices

    def _start_refresh(self) -> "asyncio.Task":
        """One probe at a time: callers that arrive while one runs share it."""
        loop = asyncio.get_running_loop()
        task = self._inflight
        if task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(self._refresh())
            task.add_done_callback(lambda t: t.cancelled() or t.exception())   # never an unretrieved error
            self._inflight = task
        return task

    async def _snapshot(self, force: bool = False) -> dict[str, dict]:
        """Stale-while-revalidate: an old snapshot is answered at once and refreshed in the background.
        force=True (failover), a forget(), or no snapshot yet waits for a fresh probe."""
        if force:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._refresh())      # always a new probe, never a stale in-flight one
            self._inflight = task
            return await task
        if self._dirty or not self._devices:
            return await asyncio.shield(self._start_refresh())
        if time.monotonic() - self._at > self.ttl:
            self._start_refresh()
        return self._devices

    async def prime(self) -> None:
        """Probe once at startup so the first request finds a warm snapshot."""
        try:
            await asyncio.shield(self._start_refresh())
        except Exception:
            pass

    def forget(self) -> None:
        self._at = 0.0
        self._dirty = True

    def _find(self, devices: dict[str, dict], ref: str) -> dict | None:
        if ref in devices:
            return devices[ref]
        for d in devices.values():
            if d["name"].lower() == ref.lower():
                return d
        return None

    def candidates(self, model: str | None) -> list[dict]:
        out = []
        for r in self.config.routes:
            if model and (r["name"] == model or fnmatch.fnmatchcase(model, r.get("match") or r["name"])):
                out.append(r)
        return out

    def is_auto(self, model: "str | None", devices: "dict[str, dict] | None" = None) -> bool:
        """True when the request asks for no particular model: nothing, "", "default" or "auto".
        A model really called "default"/"auto" (a route or one a computer reports) still counts as a name."""
        if model is not None and not isinstance(model, str):
            return False
        if model and model.strip().lower() not in AUTO_NAMES:
            return False
        if model:
            if self.candidates(model):
                return False
            if any(model in (d.get("models") or []) for d in (devices or self._devices).values()):
                return False
        return True

    async def resolve(self, model: str | None, channel: str | None = None, force: bool = False,
                      force_local: bool = False, exclude: "set[str] | None" = None) -> dict:
        """Return {"device", "upstream_model", "route"} (plus "auto_model" when the request asked for no particular model).

        With no model (or "default"/"auto") the best available choice is made: see resolve_auto.
        """
        devices = await self._snapshot(force)
        if self.is_auto(model, devices):
            return await self.resolve_auto(channel, force=force, force_local=force_local, exclude=exclude)
        return await self._resolve_named(model, channel, force, force_local, exclude)

    async def resolve_auto(self, channel: str | None = None, force: bool = False, force_local: bool = False,
                           exclude: "set[str] | None" = None) -> dict:
        """Pick a model when the caller did not name one.

        Order: a favourite on an online computer, else a model that is loaded right now on an online computer,
        else any model on an online computer. Local-only rules and the failover `exclude` set apply as for a named model.
        Only if nothing can serve does it raise, and then it says which computers are offline.
        """
        devices = await self._snapshot(force)
        names = self.route_names()
        for d in devices.values():
            for m in d.get("models") or []:
                if m not in names:
                    names.append(m)
        offline = sorted(d.get("name") or d.get("id") for d in devices.values() if d.get("state") != "online")
        if not names:
            if devices and not any(d.get("state") == "online" for d in devices.values()):
                raise NoRoute("No computer is online, so no model can answer." + (f" Offline: {', '.join(offline)}." if offline else ""), 503)
            raise NoRoute("No models found yet. Link a computer under Computers; its models appear on their own.", 404)
        favs = []
        try:
            favs = list(self.favs() or []) if self.favs else []
        except Exception:
            favs = []
        loaded: set[str] = set()
        for d in devices.values():
            if d.get("state") == "online":
                loaded.update(d.get("loaded") or [])
        tiers = [[m for m in favs if m in names],
                 [m for m in names if m in loaded],
                 names]
        tried: set[str] = set()
        worst: "NoRoute | None" = None
        for tier in tiers:
            for name in tier:
                if name in tried:
                    continue
                tried.add(name)
                try:
                    hit = await self._resolve_named(name, channel, False, force_local, exclude, devices=devices)
                except NoRoute as exc:
                    if worst is None or exc.status == 403 and worst.status != 403:
                        worst = exc
                    continue
                hit["auto_model"] = name
                return hit
        online = [d for d in devices.values() if d.get("state") == "online"]
        if not online:
            where = f" Offline: {', '.join(offline)}." if offline else ""
            raise NoRoute("No computer is online, so no model can answer." + where, 503)
        if worst is not None and worst.status == 403:
            raise NoRoute(str(worst), 403)
        if exclude and all((d.get("id") in exclude) for d in online):
            raise NoRoute("Every online computer failed to answer." + (f" Offline: {', '.join(offline)}." if offline else ""), 503)
        raise NoRoute("No online computer can serve a model right now." + (f" Offline: {', '.join(offline)}." if offline else ""), 503)

    async def resolve_vision(self, channel: "str | None" = None, force: bool = False, force_local: bool = False,
                             exclude: "set[str] | None" = None) -> dict:
        """Pick a model that can read pictures when the caller named none (batch import).
        Order: favourites, then models loaded now, then the rest; only vision-capable ones on an online computer.
        The result carries "auto_model" like resolve_auto."""
        devices = await self._snapshot(force)
        names = self.route_names()
        for d in devices.values():
            for m in d.get("models") or []:
                if m not in names:
                    names.append(m)
        online = [d for d in devices.values() if d.get("state") == "online"]
        if not online:
            offline = sorted(d.get("name") or d.get("id") for d in devices.values())
            raise NoRoute("No computer is online, so no vision model can answer." + (f" Offline: {', '.join(offline)}." if offline else ""), 503)
        try:
            favs = list(self.favs() or []) if self.favs else []
        except Exception:
            favs = []
        loaded: set = set()
        for d in online:
            loaded.update(d.get("loaded") or [])
        worst: "NoRoute | None" = None
        tried: set = set()
        for tier in ([m for m in favs if m in names], [m for m in names if m in loaded], names):
            for name in tier:
                if name in tried:
                    continue
                tried.add(name)
                try:
                    hit = await self._resolve_named(name, channel, False, force_local, exclude, devices=devices)
                except NoRoute as exc:
                    if exc.status == 403:
                        worst = exc
                    continue
                if sees_images(hit["device"], hit["upstream_model"] or name, name):
                    hit["auto_model"] = name
                    return hit
        if worst is not None:
            raise NoRoute(str(worst), 403)
        raise NoRoute("No model that can read images was found on an online computer. Load a vision model "
                      "(for example a Qwen VL model), or pick one by name.", 404)

    async def _resolve_named(self, model: str | None, channel: str | None = None, force: bool = False,
                             force_local: bool = False, exclude: "set[str] | None" = None,
                             devices: "dict[str, dict] | None" = None) -> dict:
        """Return {"device", "upstream_model", "route"} for a named model.

        A model name you set up (a route) wins. Otherwise any model a computer reported by itself is
        used by its own name, so nothing has to be added by hand.
        Raises NoRoute when nothing knows this model (404) or nothing may serve it (403/503).
        """
        if devices is None:
            devices = await self._snapshot(force)
        options: list[tuple[dict, str | None, dict | None]] = []
        for r in self.candidates(model):
            dev = self._find(devices, r["device"])
            if dev is not None:
                options.append((dev, r.get("upstream_model"), r))
            else:
                options.append(({"id": r["device"], "name": r["device"], "state": "offline"}, r.get("upstream_model"), r))
        if not options and model:
            options = [(d, None, None) for d in devices.values() if model in (d.get("models") or [])]
        if not options:
            raise NoRoute(f"No computer has a model called '{model or ''}'. Link a computer under Computers; its models appear on their own.", 404)
        local_only = force_local or self.config.is_local_only(channel)
        who = f"Channel '{channel}'" if channel and self.config.is_local_only(channel) else "This request"
        blocked = skipped = 0
        for dev, upstream, route in options:
            if dev.get("state") != "online" or (exclude and dev.get("id") in exclude):
                skipped += 1
                continue
            if local_only and dev.get("cloud"):
                blocked += 1
                continue
            return {"device": dev, "upstream_model": upstream, "route": route}
        if blocked and not skipped:
            raise NoRoute(f"{who} is local-only and every route for '{model}' is a cloud device", 403)
        if blocked:
            raise NoRoute(f"{who} is local-only; the local routes for '{model}' are offline", 503)
        raise NoRoute(f"Every device routed for '{model}' is offline", 503)

    async def dry_run(self, model: str, channel: str | None) -> dict:
        try:
            hit = await self.resolve(model, channel, force=True)
        except NoRoute as exc:
            return {"ok": False, "status": exc.status, "error": str(exc)}
        d = hit["device"]
        return {"ok": True, "routed": True, "device": d["name"], "device_id": d["id"],
                "upstream_model": hit["upstream_model"] or hit.get("auto_model") or model, "cloud": bool(d.get("cloud"))}

    def route_names(self) -> list[str]:
        seen: list[str] = []
        for r in self.config.routes:
            if r["name"] not in seen:
                seen.append(r["name"])
        return seen

    async def all_names(self) -> list[str]:
        """Names you set up first, then every model the computers reported by themselves."""
        names = self.route_names()
        for d in (await self._snapshot()).values():
            for m in d.get("models") or []:
                if m not in names:
                    names.append(m)
        return names


def split_channel(request: dict, headers, config: "HubConfig | None" = None) -> tuple[str | None, dict]:
    """Take the channel from the header or the body and remove it from what gets forwarded.

    If the request names no model (or asks for "default"), the channel's default model is used.
    """
    body: dict[str, Any] = dict(request)
    from_body = body.pop("channel", None)
    if from_body is not None and not isinstance(from_body, str):
        raise ValueError("channel must be a text value")
    channel = headers.get(CHANNEL_HEADER) or from_body
    channel = str(channel).strip() if channel else None
    channel = channel or None
    if config is not None and channel and body.get("model") in (None, "", "default", "auto"):
        default = config.default_model(channel)
        if default:
            body["model"] = default
    return channel, body
