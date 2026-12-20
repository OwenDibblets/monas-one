"""Web Push: notifications on a phone that has the app on its Home Screen, straight from the hub to the browser vendor's push service.

No third-party service and no extra app. The hub signs each request with its own VAPID key (RFC 8292), encrypts the payload for one
device (RFC 8291, aes128gcm) and posts it to the endpoint the device registered (Apple, Google, Mozilla or Microsoft).
Only the `cryptography` package is needed; without it the hub still starts and reports `supported: false`.

Privacy: the text is generic by default ("monas . reply ready"). A message preview is opt-in per device and is never used for a
channel that is local-only or has memory on. Nothing the model wrote reaches a push service for those channels.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import struct
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

from .hub import write_private

try:   # guarded: the hub must still start when the package is missing
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    _CRYPTO_ERROR = ""
except Exception as _exc:   # noqa: BLE001 - any import problem means "not supported here"
    ec = serialization = hashes = AESGCM = HKDF = decode_dss_signature = None   # type: ignore[assignment]
    _CRYPTO_ERROR = f"{_exc.__class__.__name__}: {_exc}"

SUPPORTED = ec is not None

# Push services we will talk to. A host matches when it is one of these or a subdomain of one (never a look-alike).
PUSH_HOST_SUFFIXES = ("web.push.apple.com", "push.apple.com", "fcm.googleapis.com",
                      "updates.push.services.mozilla.com", "notify.windows.com")
MAX_SUBSCRIPTIONS = 20
MAX_BODY = 16 * 1024          # request bodies on /api/push/* and /api/presence
MAX_ENDPOINT = 1000
TTL_SECONDS = 3600
JWT_LIFETIME = 11 * 3600      # RFC 8292 allows at most 24 h; Apple is strict, so stay well under 12 h
RECORD_SIZE = 4096
MAX_PAYLOAD = 2000            # bytes of JSON; far below the 4096 a push service takes
COALESCE_SECONDS = 20.0
LONG_REPLY_SECONDS = 8.0
PRESENCE_FRESH = 60.0         # a visible report counts as "watching" for this long
PRESENCE_HIDDEN_KEEP = 6 * 3600
DEFAULT_SUBJECT = "mailto:monas@example.com"
DEFAULT_PREFS = {"replies": True, "tasks": True, "imports": True, "preview": False}
KINDS = {"reply": "replies", "task": "tasks", "import": "imports"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SUB_ID = re.compile(r"^[0-9a-f]{16}$")


class PushError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ---- encoding helpers --------------------------------------------------------------------------------------------
def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_\-+/=]*", text):
        raise ValueError("not base64")
    return base64.urlsafe_b64decode(text.replace("+", "-").replace("/", "_") + "=" * (-len(text) % 4))


def _need_crypto() -> None:
    if not SUPPORTED:
        raise PushError(501, f"Push needs the 'cryptography' package ({_CRYPTO_ERROR})")


# ---- RFC 8291: message encryption (aes128gcm) --------------------------------------------------------------------
def encrypt_payload(plaintext: bytes, ua_public: bytes, auth_secret: bytes, *, as_private=None, salt: "bytes | None" = None) -> bytes:
    """The body to POST: header (salt, record size, sender key) followed by one encrypted record.
    as_private and salt are only given by tests (the RFC's example); the hub always uses fresh random ones."""
    _need_crypto()
    if len(plaintext) > RECORD_SIZE - 103:   # header 86 + tag 16 + delimiter 1: the whole body must fit in 4096
        raise PushError(413, "Payload too large")
    if len(auth_secret) != 16:
        raise ValueError("auth secret must be 16 bytes")
    peer = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    as_private = as_private or ec.generate_private_key(ec.SECP256R1())
    as_public = as_private.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    salt = salt if salt is not None else os.urandom(16)
    shared = as_private.exchange(ec.ECDH(), peer)
    ikm = HKDF(hashes.SHA256(), 32, auth_secret, b"WebPush: info\x00" + ua_public + as_public).derive(shared)
    prk_args = dict(algorithm=hashes.SHA256(), salt=salt)
    cek = HKDF(length=16, info=b"Content-Encoding: aes128gcm\x00", **prk_args).derive(ikm)
    nonce = HKDF(length=12, info=b"Content-Encoding: nonce\x00", **prk_args).derive(ikm)
    record = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)     # 0x02 closes the only (last) record
    return salt + struct.pack(">IB", RECORD_SIZE, len(as_public)) + as_public + record


# ---- RFC 8292: VAPID ---------------------------------------------------------------------------------------------
class Vapid:
    """The hub's P-256 signing key. Created on first use, kept owner-only in the data folder, never logged or returned."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._key = None

    def _load(self):
        _need_crypto()
        if self._key is not None:
            return self._key
        try:
            self._key = serialization.load_pem_private_key(self.path.read_bytes(), None)
            if not isinstance(self._key, ec.EllipticCurvePrivateKey) or self._key.curve.name != "secp256r1":
                raise ValueError("wrong key type")
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
            return self._key
        except FileNotFoundError:
            pass
        except Exception:   # unreadable or damaged: set it aside, make a new one (devices will need to turn push on again)
            try:
                self.path.replace(self.path.with_suffix(".bad"))
            except OSError:
                pass
        key = ec.generate_private_key(ec.SECP256R1())
        pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem)
        os.replace(tmp, self.path)
        self._key = key
        return key

    @property
    def public_bytes(self) -> bytes:
        return self._load().public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)

    @property
    def public_b64(self) -> str:
        return b64u(self.public_bytes)

    def authorization(self, audience: str, subject: str, now: "float | None" = None) -> str:
        key = self._load()
        head = b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
        claims = b64u(json.dumps({"aud": audience, "exp": int((now or time.time()) + JWT_LIFETIME), "sub": subject},
                                 separators=(",", ":")).encode())
        signing = f"{head}.{claims}".encode("ascii")
        r, s = decode_dss_signature(key.sign(signing, ec.ECDSA(hashes.SHA256())))
        sig = b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        return f"vapid t={signing.decode('ascii')}.{sig}, k={self.public_b64}"


# ---- validation --------------------------------------------------------------------------------------------------
def check_endpoint(url, extra_hosts: "frozenset | set" = frozenset()) -> str:
    """Only https URLs on a known push service (or, in tests, an exact host:port from MONAS_PUSH_TEST_HOSTS). Stops SSRF."""
    if not isinstance(url, str) or not url or len(url) > MAX_ENDPOINT or any(c in url for c in " \r\n\t\\"):
        raise PushError(400, "Subscription endpoint is not valid")
    try:
        u = urlparse(url)
        host, port = (u.hostname or "").lower(), u.port
    except ValueError:
        raise PushError(400, "Subscription endpoint is not valid")
    if u.username or u.password or u.fragment or not host:
        raise PushError(400, "Subscription endpoint is not valid")
    if u.scheme == "http" and f"{host}:{port}" in extra_hosts:
        return url          # test-only override, set by an environment variable at startup
    if u.scheme != "https" or port not in (None, 443):
        raise PushError(400, "Subscription endpoint must be https on a known push service")
    if not any(host == s or host.endswith("." + s) for s in PUSH_HOST_SUFFIXES):
        raise PushError(400, "That is not a known push service (Apple, Google, Mozilla or Microsoft)")
    return url


def check_subject(value) -> str:
    if not isinstance(value, str):
        raise PushError(400, "Contact must be text")
    v = value.strip()
    ok = (re.fullmatch(r"mailto:[^@\s]+@[^@\s]+\.[^@\s]+", v) or re.fullmatch(r"https://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(:\d+)?(/\S*)?", v))
    if not ok or len(v) > 200:
        raise PushError(400, "Use mailto:you@example.com or an https:// address")
    return v


def clean_prefs(raw, base: "dict | None" = None) -> dict:
    out = dict(base or DEFAULT_PREFS)
    if raw is None:
        return out
    if not isinstance(raw, dict):
        raise PushError(400, "prefs must be an object")
    for k, v in raw.items():
        if k not in DEFAULT_PREFS:
            raise PushError(400, f"Unknown preference: {str(k)[:30]}")
        if not isinstance(v, bool):
            raise PushError(400, f"{k} must be true or false")
        out[k] = v
    return out


def sub_id(endpoint: str) -> str:
    return hashlib.sha256(endpoint.encode()).hexdigest()[:16]


def _label(raw) -> str:
    if not isinstance(raw, str):
        return "Device"
    text = "".join(c for c in raw if c.isprintable()).strip()
    return text[:40] or "Device"


def preview_text(text: str, limit: int = 100) -> str:
    """The start of a reply as plain text for a notification (only used where the channel allows it)."""
    t = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    t = re.sub(r"[`*_#>~\[\]]+", "", t)
    t = " ".join("".join(c for c in t if c.isprintable() or c.isspace()).split())
    return t if len(t) <= limit else t[:limit - 1].rstrip() + "\u2026"


class PushService:
    def __init__(self, data_dir: Path, *, chats=None, logs=None, transport=None, clock=time.monotonic):
        self.dir = Path(data_dir) / "push"
        self.vapid = Vapid(self.dir / "vapid.pem")
        self.chats, self.logs, self.transport, self.now = chats, logs, transport, clock
        env = os.environ.get("MONAS_PUSH_TEST_HOSTS", "")      # read once at startup; a request can never change it
        self.extra_hosts = frozenset(h.strip().lower() for h in env.split(",") if h.strip())
        self.subs: list = []
        self.subject = DEFAULT_SUBJECT
        self._client: "httpx.AsyncClient | None" = None
        self._recent: dict = {}        # (kind, channel) -> time of the last notification (coalescing)
        self._presence: dict = {}      # client id -> {visible, channel, sub, at}
        self._tasks: set = set()
        self._test_at = 0.0
        self._load()

    # ---- state on disk (owner-only: it holds the devices' push addresses and keys) ----
    def _load(self) -> None:
        try:
            data = json.loads((self.dir / "subs.json").read_text())
            for s in data if isinstance(data, list) else []:
                if isinstance(s, dict) and {"endpoint", "p256dh", "auth"} <= s.keys():
                    s["id"] = sub_id(s["endpoint"])
                    s["prefs"] = clean_prefs(s.get("prefs"))
                    self.subs.append(s)
        except (OSError, ValueError, PushError):
            pass
        try:
            self.subject = check_subject(json.loads((self.dir / "settings.json").read_text()).get("subject"))
        except (OSError, ValueError, PushError, AttributeError):
            pass

    def _save(self) -> None:
        write_private(self.dir / "subs.json", json.dumps(self.subs))

    def set_subject(self, value) -> str:
        self.subject = check_subject(value)
        write_private(self.dir / "settings.json", json.dumps({"subject": self.subject}))
        return self.subject

    def _log(self, level: str, text: str) -> None:
        if self.logs is not None:
            self.logs.add(level, text)

    def info(self) -> dict:
        if not SUPPORTED:
            return {"public_key": None, "supported": False, "reason": f"The 'cryptography' package is missing ({_CRYPTO_ERROR}). Install it with: pip install cryptography"}
        try:
            return {"public_key": self.vapid.public_b64, "supported": True, "reason": ""}
        except OSError as exc:
            return {"public_key": None, "supported": False, "reason": f"Cannot store the push key: {exc.__class__.__name__}"}

    # ---- subscriptions ----
    def find(self, endpoint) -> "dict | None":
        return next((s for s in self.subs if s["endpoint"] == endpoint), None) if isinstance(endpoint, str) else None

    def subscribe(self, body: dict) -> dict:
        _need_crypto()
        sub = body.get("subscription")
        if not isinstance(sub, dict) or not isinstance(sub.get("keys"), dict):
            raise PushError(400, "Send {subscription: {endpoint, keys: {p256dh, auth}}}")
        endpoint = check_endpoint(sub.get("endpoint"), self.extra_hosts)
        try:
            p256dh, auth = b64u_decode(sub["keys"].get("p256dh")), b64u_decode(sub["keys"].get("auth"))
            if len(p256dh) != 65 or p256dh[0] != 4 or len(auth) != 16:
                raise ValueError
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), p256dh)
        except Exception:
            raise PushError(400, "Subscription keys are not valid")
        cur = self.find(endpoint)
        prefs = clean_prefs(body.get("prefs"), cur["prefs"] if cur else None)
        if cur is None:
            if len(self.subs) >= MAX_SUBSCRIPTIONS:
                raise PushError(409, f"At most {MAX_SUBSCRIPTIONS} devices; turn one off first")
            cur = {"endpoint": endpoint, "id": sub_id(endpoint), "created": time.time()}
            self.subs.append(cur)
        cur.update(p256dh=b64u(p256dh), auth=b64u(auth), prefs=prefs, label=_label(body.get("device_label")),
                   vapid=self.vapid.public_b64, fails=0, last_error=None)
        self._save()
        return self.view(cur)

    def remove(self, endpoint) -> bool:
        s = self.find(endpoint)
        if s is None:
            return False
        self.subs.remove(s)
        self._save()
        return True

    def view(self, s: dict) -> dict:
        host = urlparse(s["endpoint"]).hostname or ""
        return {"id": s["id"], "label": s.get("label", "Device"), "prefs": dict(s["prefs"]), "created": s.get("created"),
                "last_ok": s.get("last_ok"), "last_error": s.get("last_error"), "host": host}

    def listing(self) -> list:
        return [self.view(s) for s in self.subs]

    # ---- presence: who is looking right now ----
    def set_presence(self, cid: str, visible: bool, channel: str, sub: "str | None") -> None:
        t = time.time()
        if len(self._presence) >= 100 and cid not in self._presence:
            for k in sorted(self._presence, key=lambda k: self._presence[k]["at"])[:20]:
                del self._presence[k]
        self._presence[cid] = {"visible": bool(visible), "channel": channel, "sub": sub, "at": t}

    def _watching(self, s: dict, channel: "str | None") -> bool:
        """This device has the app open and visible (on that channel, when one is named) and the hub's event stream is connected."""
        if self.chats is not None and not getattr(self.chats, "subs", None):
            return False
        t = time.time()
        return any(p["visible"] and p["sub"] == s["id"] and t - p["at"] <= PRESENCE_FRESH and (channel is None or p["channel"] == channel)
                   for p in self._presence.values())

    def _known_hidden(self, s: dict) -> bool:
        t = time.time()
        return any(not p["visible"] and p["sub"] == s["id"] and t - p["at"] <= PRESENCE_HIDDEN_KEEP for p in self._presence.values())

    # ---- events ----
    def _coalesce(self, kind: str, channel: str) -> bool:
        """True when this should be sent; at most one per kind and channel in 20 s."""
        t = self.now()
        for k in [k for k, at in self._recent.items() if t - at > COALESCE_SECONDS]:
            del self._recent[k]
        if (kind, channel) in self._recent:
            return False
        self._recent[(kind, channel)] = t
        return True

    def reply_done(self, channel: str, took: float, text: str = "", private: bool = True) -> int:
        """A hub-written reply just finished on `channel`. Returns how many devices were asked to notify."""
        targets = []
        for s in self.subs:
            if not s["prefs"]["replies"] or self._watching(s, channel):
                continue
            if took < LONG_REPLY_SECONDS and not self._known_hidden(s):
                continue        # a quick answer and nothing says the person looked away
            targets.append(s)
        if not targets or not self._coalesce("reply", channel):
            return 0
        slug = quote(channel, safe="") if channel != "_all" else ""
        for s in targets:
            body = "Open monas to read it"
            if s["prefs"]["preview"] and not private and preview_text(text):
                body = preview_text(text)
            self._spawn(s, {"kind": "reply", "title": "monas \u00b7 reply ready", "body": body,
                            "channel": channel, "tag": f"reply-{channel}"[:80], "url": f"/#chat/{slug}" if slug else "/#chat"},
                        "reply", channel)
        return len(targets)

    def task_proposed(self, task: dict) -> int:
        channel = task.get("channel") or "_all"
        targets = [s for s in self.subs if s["prefs"]["tasks"] and not self._watching(s, None)]
        if not targets or not self._coalesce("task", channel):
            return 0
        for s in targets:
            self._spawn(s, {"kind": "task", "title": "monas \u00b7 task needs approval", "body": "Open monas to approve or decline it",
                            "channel": channel, "tag": f"task-{task.get('id', '')}"[:80], "url": f"/#task={task.get('id', '')}", "renotify": True},
                        "task", task.get("id", ""))
        return len(targets)

    def import_ended(self, job: dict) -> int:
        status = job.get("status")
        if status not in ("done", "failed"):
            return 0
        targets = [s for s in self.subs if s["prefs"]["imports"] and not self._watching(s, None)]
        if not targets:
            return 0
        total = len(job.get("images") or [])
        unread = sum(max(0, int(e.get("to", 0)) - int(e.get("from", 0)) + 1) for e in (job.get("errors") or []) if isinstance(e, dict))
        if status == "done":
            title = f"monas \u00b7 import finished: {max(0, total - unread)} of {total} read"
        else:
            title = "monas \u00b7 import failed"
        for s in targets:
            self._spawn(s, {"kind": "import", "title": title, "body": "Open monas to see the transcript" if status == "done" else "Open monas to see what went wrong",
                            "channel": "", "tag": f"import-{job.get('id', '')}"[:80], "url": "/#settings"}, "import", job.get("id", ""))
        return len(targets)

    async def send_test(self, endpoint) -> dict:
        s = self.find(endpoint)
        if s is None:
            raise PushError(404, "This device is not registered")
        t = self.now()
        if t - self._test_at < 3:
            raise PushError(429, "Wait a few seconds between tests")
        self._test_at = t
        return await self._deliver(s, {"kind": "test", "title": "monas \u00b7 test", "body": "Notifications are working",
                                       "channel": "", "tag": "test", "url": "/"}, "test", "test")

    # ---- sending ----
    def _spawn(self, s: dict, payload: dict, kind: str, key: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._deliver(s, payload, kind, key))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for sends in flight (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        await self.drain()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=8.0), follow_redirects=False, transport=self.transport)
        return self._client

    async def _deliver(self, s: dict, payload: dict, kind: str, key: str) -> dict:
        host = urlparse(s["endpoint"]).hostname or "?"
        try:
            check_endpoint(s["endpoint"], self.extra_hosts)
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(body) > MAX_PAYLOAD:
                body = json.dumps({**payload, "body": "", "title": payload["title"][:80]}, separators=(",", ":")).encode("utf-8")
            data = encrypt_payload(body, b64u_decode(s["p256dh"]), b64u_decode(s["auth"]))
            u = urlparse(s["endpoint"])
            headers = {"Authorization": self.vapid.authorization(f"{u.scheme}://{u.netloc}", self.subject),
                       "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream", "TTL": str(TTL_SECONDS),
                       "Urgency": "normal", "Topic": f"{kind}-{hashlib.sha256(key.encode()).hexdigest()[:20]}"[:32]}
            r = await self._http().post(s["endpoint"], content=data, headers=headers)
        except PushError as exc:
            return {"ok": False, "status": exc.status, "reason": exc.message}
        except Exception as exc:   # network trouble: keep the device, try again with the next event
            s["last_error"] = f"{exc.__class__.__name__}"
            self._log("error", f"push to {host}: {exc.__class__.__name__}")
            return {"ok": False, "status": 0, "reason": "Could not reach the push service"}
        if r.status_code in (404, 410):      # the device is gone (app deleted, permission revoked)
            if s in self.subs:
                self.subs.remove(s)
                self._save()
            self._log("info", f"push: {host} said {r.status_code}; device removed")
            return {"ok": False, "status": r.status_code, "reason": "The device is no longer registered", "removed": True}
        if 200 <= r.status_code < 300:
            s["last_ok"], s["last_error"], s["fails"] = time.time(), None, 0
            self._save()
            return {"ok": True, "status": r.status_code, "reason": ""}
        reason = ""
        try:
            reason = str(r.json().get("reason") or "")[:60]
        except Exception:
            pass
        s["last_error"], s["fails"] = f"{r.status_code} {reason}".strip(), s.get("fails", 0) + 1
        self._log("error", f"push to {host}: {r.status_code} {reason}")
        return {"ok": False, "status": r.status_code, "reason": reason or f"The push service answered {r.status_code}"}


# ---- routes ---------------------------------------------------------------------------------------------------
async def _read(request: Request) -> dict:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY:
        raise PushError(413, "Request body is too large")
    raw = bytearray()
    async for part in request.stream():
        raw += part
        if len(raw) > MAX_BODY:
            raise PushError(413, "Request body is too large")
    try:
        body = json.loads(bytes(raw) or b"{}")
    except (ValueError, RecursionError):
        raise PushError(400, "Body must be JSON")
    if not isinstance(body, dict):
        raise PushError(400, "Body must be a JSON object")
    return body


def install(app, svc: PushService, norm_channel) -> None:
    """Add the /api/push/* and /api/presence routes. They sit under /api, so the usual token, CSRF and Host rules apply."""

    @app.exception_handler(PushError)
    async def _push_error(request: Request, exc: PushError):
        return JSONResponse({"error": {"message": exc.message, "type": "push_error"}}, status_code=exc.status)

    @app.get("/api/push/key")
    async def push_key():
        return svc.info()

    @app.post("/api/push/subscribe")
    async def push_subscribe(request: Request):
        return svc.subscribe(await _read(request))

    @app.patch("/api/push/subscribe")
    async def push_prefs(request: Request):
        body = await _read(request)
        s = svc.find(body.get("endpoint"))
        if s is None:
            raise PushError(404, "This device is not registered")
        s["prefs"] = clean_prefs(body.get("prefs"), s["prefs"])
        if "device_label" in body:
            s["label"] = _label(body["device_label"])
        svc._save()
        return svc.view(s)

    @app.delete("/api/push/subscribe")
    async def push_unsubscribe(request: Request):
        body = await _read(request)
        if not isinstance(body.get("endpoint"), str):
            raise PushError(400, "Send {endpoint}")
        return {"ok": True, "removed": svc.remove(body["endpoint"])}

    @app.post("/api/push/status")
    async def push_status(request: Request):
        s = svc.find((await _read(request)).get("endpoint"))
        return {"subscribed": s is not None, "device": svc.view(s) if s else None,
                "current_key": bool(s and s.get("vapid") == svc.vapid.public_b64) if (s and SUPPORTED) else False}

    @app.get("/api/push/subscriptions")
    async def push_list():
        return {"subscriptions": svc.listing(), "max": MAX_SUBSCRIPTIONS}

    @app.post("/api/push/test")
    async def push_test(request: Request):
        return await svc.send_test((await _read(request)).get("endpoint"))

    @app.get("/api/push/settings")
    async def push_settings_get():
        return {"subject": svc.subject, "default_subject": DEFAULT_SUBJECT}

    @app.put("/api/push/settings")
    async def push_settings_put(request: Request):
        body = await _read(request)
        return {"subject": svc.set_subject(body.get("subject") if body.get("subject") else DEFAULT_SUBJECT)}

    @app.post("/api/presence")
    async def presence(request: Request):
        body = await _read(request)
        cid, visible = body.get("cid"), body.get("visible")
        if not isinstance(cid, str) or not ID_RE.match(cid) or not isinstance(visible, bool):
            raise PushError(400, "Send {cid, visible: true|false, channel?, sub?}")
        sid = body.get("sub")
        if sid is not None and not (isinstance(sid, str) and _SUB_ID.match(sid)):
            raise PushError(400, "sub is not valid")
        try:
            ch = norm_channel(body.get("channel") or "")
        except Exception:
            raise PushError(400, "channel is not valid")
        svc.set_presence(cid, visible, ch, sid)
        return {"ok": True}
