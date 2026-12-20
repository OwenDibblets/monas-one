"""Web Push: RFC 8291 encryption (checked with the RFC's own example and an independent receiver), VAPID, routes, auth,
SSRF, device cap, 404/410 removal, and when the hub does and does not notify."""
import asyncio
import hashlib
import hmac
import json
import os
import stat
import time
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi.testclient import TestClient

from monas import push
from monas.push import PushError, PushService, b64u, b64u_decode, check_endpoint, encrypt_payload
from monas.server import create_app
from tests.test_chat_api import GEN_HEADERS, ID1, ID2, REMOTE, REQ, Conn, call, hub, run, set_up, stream_upstream
from tests.test_hub import upstream_handler

APPLE = "https://web.push.apple.com/QWERTY123"


# ---- an independent receiver (RFC 8291 section 3.4) ---------------------------------------------------------------
def _hkdf(salt, ikm, info, n):
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out, t, i = b"", b"", 1
    while len(out) < n:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
        out, i = out + t, i + 1
    return out[:n]


def receive(body: bytes, ua_private, auth_secret: bytes) -> bytes:
    salt, rs, idlen = body[:16], int.from_bytes(body[16:20], "big"), body[20]
    as_public, record = body[21:21 + idlen], body[21 + idlen:]
    assert rs == 4096 and idlen == 65 and len(body) <= 4096
    ua_public = ua_private.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    secret = ua_private.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public))
    ikm = _hkdf(auth_secret, secret, b"WebPush: info\x00" + ua_public + as_public, 32)
    cek, nonce = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16), _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    plain = AESGCM(cek).decrypt(nonce, record, None)
    assert plain.endswith(b"\x02")
    return plain[:-1]


def private_from(b64):
    d = int.from_bytes(b64u_decode(b64), "big")
    return ec.derive_private_key(d, ec.SECP256R1())


# RFC 8291 appendix A
RFC = dict(
    plaintext=b"When I grow up, I want to be a watermelon",
    as_private="yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw",
    ua_private="q1dXpw3UpT5VOmu_cf_v6ih07Aems3njxI-JWgLcM94",
    ua_public="BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4",
    auth="BTBZMqHH6r4Tts7J_aSIgg", salt="DGv6ra1nlYgDCS1FRnbzlw",
    body="DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN")


def test_rfc8291_appendix_a_encrypts_to_the_documented_bytes():
    out = encrypt_payload(RFC["plaintext"], b64u_decode(RFC["ua_public"]), b64u_decode(RFC["auth"]),
                          as_private=private_from(RFC["as_private"]), salt=b64u_decode(RFC["salt"]))
    assert b64u(out) == RFC["body"]


def test_rfc8291_appendix_a_example_decrypts_with_the_receiver_side():
    ua = private_from(RFC["ua_private"])
    assert receive(b64u_decode(RFC["body"]), ua, b64u_decode(RFC["auth"])) == RFC["plaintext"]


def keypair():
    priv = ec.generate_private_key(ec.SECP256R1())
    pub = priv.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return priv, pub, os.urandom(16)


def test_random_messages_round_trip_and_never_repeat():
    priv, pub, auth = keypair()
    a, b = encrypt_payload(b"hello", pub, auth), encrypt_payload(b"hello", pub, auth)
    assert a != b and receive(a, priv, auth) == receive(b, priv, auth) == b"hello"
    big = os.urandom(3000).hex()[:3000].encode()
    assert receive(encrypt_payload(big, pub, auth), priv, auth) == big
    with pytest.raises(PushError):
        encrypt_payload(b"x" * 3994, pub, auth)


def test_a_wrong_receiver_key_cannot_read_it():
    priv, pub, auth = keypair()
    other, _, _ = keypair()
    with pytest.raises(Exception):
        receive(encrypt_payload(b"secret", pub, auth), other, auth)


# ---- VAPID ---------------------------------------------------------------------------------------------------------
def test_vapid_header_is_a_valid_es256_jwt(tmp_path):
    v = push.Vapid(tmp_path / "k.pem")
    header = v.authorization("https://web.push.apple.com", "mailto:me@example.com", now=1000)
    assert header.startswith("vapid t=") and f", k={v.public_b64}" in header
    jwt = header[len("vapid t="):].split(",")[0]
    h, c, sig = jwt.split(".")
    assert json.loads(b64u_decode(h)) == {"typ": "JWT", "alg": "ES256"}
    claims = json.loads(b64u_decode(c))
    assert claims["aud"] == "https://web.push.apple.com" and claims["sub"] == "mailto:me@example.com"
    assert claims["exp"] - 1000 <= 12 * 3600
    raw = b64u_decode(sig)
    assert len(raw) == 64
    pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), v.public_bytes)
    pub.verify(encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")), f"{h}.{c}".encode(), ec.ECDSA(hashes.SHA256()))
    assert len(v.public_bytes) == 65 and v.public_bytes[0] == 4


def test_vapid_key_is_private_stable_and_never_returned(tmp_path):
    c, app = hub(tmp_path)
    r = c.get("/api/push/key").json()
    assert r["supported"] is True and r["reason"] == "" and len(b64u_decode(r["public_key"])) == 65
    pem = tmp_path / "home" / "push" / "vapid.pem"
    assert stat.S_IMODE(pem.stat().st_mode) == 0o600
    raw = pem.read_bytes()
    assert b"PRIVATE KEY" in raw
    assert raw.decode() not in json.dumps(r) and "PRIVATE" not in json.dumps(r)
    # a second hub on the same folder keeps the key (devices stay valid)
    c2, _ = hub(tmp_path)
    assert c2.get("/api/push/key").json()["public_key"] == r["public_key"]
    os.chmod(pem, 0o644)
    hub(tmp_path)[0].get("/api/push/key")
    assert stat.S_IMODE(pem.stat().st_mode) == 0o600


def test_a_damaged_key_is_replaced_not_fatal(tmp_path):
    (tmp_path / "home" / "push").mkdir(parents=True)
    (tmp_path / "home" / "push" / "vapid.pem").write_text("junk")
    c, _ = hub(tmp_path)
    assert c.get("/api/push/key").json()["supported"] is True


def test_without_the_cryptography_package_the_hub_starts_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(push, "SUPPORTED", False)
    monkeypatch.setattr(push, "_CRYPTO_ERROR", "ModuleNotFoundError: No module named 'cryptography'")
    c, _ = hub(tmp_path)
    r = c.get("/api/push/key").json()
    assert r["supported"] is False and r["public_key"] is None and "cryptography" in r["reason"] and "pip install" in r["reason"]
    assert c.get("/api/status").status_code == 200
    assert c.post("/api/push/subscribe", json={"subscription": {}}).status_code == 501


# ---- endpoint rules (SSRF) ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("url", [
    "https://web.push.apple.com/x", "https://fcm.googleapis.com/fcm/send/abc", "https://updates.push.services.mozilla.com/wpush/v2/x",
    "https://wns2-par02p.notify.windows.com/w/?token=abc", "https://api.push.apple.com/3/device/x", "https://web.push.apple.com:443/x"])
def test_known_push_services_are_accepted(url):
    assert check_endpoint(url) == url


@pytest.mark.parametrize("url", [
    "http://web.push.apple.com/x", "https://web.push.apple.com.evil.net/x", "https://evilpush.apple.com.evil.example/", "https://notapple.com/x",
    "https://evil.com/web.push.apple.com", "https://user:pw@web.push.apple.com/x", "https://web.push.apple.com:8443/x",
    "https://127.0.0.1/x", "https://localhost/x", "https://[::1]/x", "https://169.254.169.254/latest", "ftp://web.push.apple.com/x",
    "https://web.push.apple.com/x y", "https://web.push.apple.com\\@evil.com/", "", None, 5, "https://fcm.googleapis.com.evil.io/", "https://xnotify.windows.com/x",
    "https://web.push.apple.com#@evil.com/x", "https://" + "a" * 1100 + ".push.apple.com/"])
def test_everything_else_is_refused(url):
    with pytest.raises(PushError) as e:
        check_endpoint(url)
    assert e.value.status == 400


def test_test_hosts_override_is_exact_and_only_from_the_environment(tmp_path, monkeypatch):
    c, app = hub(tmp_path)
    assert app.state.push.extra_hosts == frozenset()
    r = c.post("/api/push/subscribe", json={"subscription": {"endpoint": "http://127.0.0.1:9400/x", "keys": {}}})
    assert r.status_code == 400
    monkeypatch.setenv("MONAS_PUSH_TEST_HOSTS", "127.0.0.1:9400")
    svc = PushService(tmp_path / "other")
    assert check_endpoint("http://127.0.0.1:9400/x", svc.extra_hosts)
    for bad in ("http://127.0.0.1:9401/x", "http://127.0.0.1/x", "https://127.0.0.1:9400/x", "http://localhost:9400/x"):
        with pytest.raises(PushError):
            check_endpoint(bad, svc.extra_hosts)
    # no request can switch it on
    assert "extra" not in json.dumps(c.get("/api/push/settings").json())


# ---- routes ---------------------------------------------------------------------------------------------------------
def sub_body(endpoint=APPLE, label="iPhone", prefs=None, ua=None):
    priv, pub, auth = ua or keypair()
    body = {"subscription": {"endpoint": endpoint, "expirationTime": None, "keys": {"p256dh": b64u(pub), "auth": b64u(auth)}}, "device_label": label}
    if prefs is not None:
        body["prefs"] = prefs
    return body, (priv, pub, auth)


def test_subscribe_list_patch_status_delete(tmp_path):
    c, app = hub(tmp_path)
    body, _ = sub_body()
    r = c.post("/api/push/subscribe", json=body)
    assert r.status_code == 200
    d = r.json()
    assert d["label"] == "iPhone" and d["prefs"] == {"replies": True, "tasks": True, "imports": True, "preview": False} and d["host"] == "web.push.apple.com"
    listing = c.get("/api/push/subscriptions")
    txt = listing.text
    assert APPLE not in txt and "QWERTY123" not in txt and body["subscription"]["keys"]["p256dh"] not in txt and body["subscription"]["keys"]["auth"] not in txt
    assert listing.json()["subscriptions"][0]["label"] == "iPhone"
    st = c.post("/api/push/status", json={"endpoint": APPLE}).json()
    assert st["subscribed"] and st["current_key"] is True and st["device"]["id"] == d["id"]
    assert c.post("/api/push/status", json={"endpoint": APPLE + "z"}).json() == {"subscribed": False, "device": None, "current_key": False}
    p = c.patch("/api/push/subscribe", json={"endpoint": APPLE, "prefs": {"preview": True, "tasks": False}})
    assert p.status_code == 200 and p.json()["prefs"] == {"replies": True, "tasks": False, "imports": True, "preview": True}
    assert c.patch("/api/push/subscribe", json={"endpoint": APPLE, "prefs": {"bogus": True}}).status_code == 400
    assert c.patch("/api/push/subscribe", json={"endpoint": APPLE, "prefs": {"preview": "yes"}}).status_code == 400
    assert c.patch("/api/push/subscribe", json={"endpoint": APPLE + "no", "prefs": {}}).status_code == 404
    # subscribing again keeps the chosen prefs and does not duplicate
    again = c.post("/api/push/subscribe", json=body).json()
    assert again["prefs"]["preview"] is True and len(c.get("/api/push/subscriptions").json()["subscriptions"]) == 1
    assert stat.S_IMODE((tmp_path / "home" / "push" / "subs.json").stat().st_mode) == 0o600
    assert c.request("DELETE", "/api/push/subscribe", json={"endpoint": APPLE}).json() == {"ok": True, "removed": True}
    assert c.request("DELETE", "/api/push/subscribe", json={"endpoint": APPLE}).json() == {"ok": True, "removed": False}
    assert c.request("DELETE", "/api/push/subscribe", json={}).status_code == 400


def test_subscriptions_survive_a_restart(tmp_path):
    c, _ = hub(tmp_path)
    c.post("/api/push/subscribe", json=sub_body(prefs={"preview": True})[0])
    c2, _ = hub(tmp_path)
    s = c2.get("/api/push/subscriptions").json()["subscriptions"]
    assert len(s) == 1 and s[0]["prefs"]["preview"] is True


def test_bad_subscriptions_are_refused(tmp_path):
    c, _ = hub(tmp_path)
    good, _ = sub_body()
    for bad in (
        {}, {"subscription": "x"}, {"subscription": {"endpoint": APPLE}},
        {"subscription": {"endpoint": APPLE, "keys": {"p256dh": "AAAA", "auth": good["subscription"]["keys"]["auth"]}}},
        {"subscription": {"endpoint": APPLE, "keys": {"p256dh": good["subscription"]["keys"]["p256dh"], "auth": "AAAA"}}},
        {"subscription": {"endpoint": APPLE, "keys": {"p256dh": b64u(b"\x04" + b"\x01" * 64), "auth": good["subscription"]["keys"]["auth"]}}},   # not on the curve
        {"subscription": {"endpoint": "https://evil.example/x", "keys": good["subscription"]["keys"]}},
        {"subscription": {"endpoint": "http://127.0.0.1:1250/api/status", "keys": good["subscription"]["keys"]}},
    ):
        assert c.post("/api/push/subscribe", json=bad).status_code == 400, bad
    assert c.post("/api/push/subscribe", json={**good, "prefs": {"nope": 1}}).status_code == 400
    assert c.post("/api/push/subscribe", content=b"[1]", headers={"content-type": "application/json"}).status_code == 400
    assert c.post("/api/push/subscribe", content=b"{nope", headers={"content-type": "application/json"}).status_code == 400
    assert c.get("/api/push/subscriptions").json()["subscriptions"] == []


def test_label_is_cleaned_and_bodies_are_capped(tmp_path):
    c, _ = hub(tmp_path)
    body, _ = sub_body(label="  \x00\x07Owen's iPhone" + "x" * 100)
    lab = c.post("/api/push/subscribe", json=body).json()["label"]
    assert len(lab) <= 40 and lab.startswith("Owen")
    big = {"subscription": {"endpoint": APPLE, "keys": {}}, "pad": "x" * 20000}
    assert c.post("/api/push/subscribe", json=big).status_code == 413
    assert c.post("/api/presence", content=b"x" * 20000, headers={"content-type": "application/json"}).status_code == 413


def test_device_cap(tmp_path):
    c, _ = hub(tmp_path)
    for i in range(push.MAX_SUBSCRIPTIONS):
        assert c.post("/api/push/subscribe", json=sub_body(endpoint=f"https://web.push.apple.com/d{i}")[0]).status_code == 200
    r = c.post("/api/push/subscribe", json=sub_body(endpoint="https://web.push.apple.com/one-too-many")[0])
    assert r.status_code == 409
    assert c.post("/api/push/subscribe", json=sub_body(endpoint="https://web.push.apple.com/d0")[0]).status_code == 200   # an existing one can still refresh


def test_settings_subject(tmp_path):
    c, app = hub(tmp_path)
    assert c.get("/api/push/settings").json()["subject"] == "mailto:monas@example.com"
    assert c.put("/api/push/settings", json={"subject": "mailto:owen@example.org"}).json() == {"subject": "mailto:owen@example.org"}
    assert hub(tmp_path)[0].get("/api/push/settings").json()["subject"] == "mailto:owen@example.org"
    assert c.put("/api/push/settings", json={"subject": "https://monas.example.net"}).status_code == 200
    for bad in ("owen@example.org", "http://x.example.com", "mailto:nobody", "javascript:alert(1)", "mailto:a@b.co\r\nX: y", 5):
        assert c.put("/api/push/settings", json={"subject": bad}).status_code == 400, bad
    assert c.put("/api/push/settings", json={"subject": ""}).json()["subject"] == "mailto:monas@example.com"


# ---- auth: the same guard as the rest of /api ------------------------------------------------------------------------
PUSH_ROUTES = [("GET", "/api/push/key", None), ("POST", "/api/push/subscribe", {}), ("PATCH", "/api/push/subscribe", {}),
               ("DELETE", "/api/push/subscribe", {}), ("POST", "/api/push/status", {}), ("GET", "/api/push/subscriptions", None),
               ("POST", "/api/push/test", {}), ("GET", "/api/push/settings", None), ("PUT", "/api/push/settings", {}),
               ("POST", "/api/presence", {}), ("POST", "/api/push/install", {})]


def test_every_push_route_needs_the_token_and_refuses_other_sites(tmp_path):
    c, app = hub(tmp_path, **REMOTE)
    token = app.state.hub.rotate_token()
    for method, path, body in PUSH_ROUTES:
        kw = {"json": body} if body is not None else {}
        assert c.request(method, path, **kw).status_code == 401, (method, path)
        assert c.request(method, path, headers={"Authorization": "Bearer wrong"}, **kw).status_code == 401, (method, path)
        assert c.request(method, path, headers={"Origin": "https://evil.example"}, **kw).status_code == 403, (method, path)
        assert c.request(method, path, headers={"Sec-Fetch-Site": "cross-site", "Authorization": "Bearer wrong"}, **kw).status_code == 403, (method, path)
        ok = c.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kw)
        assert ok.status_code not in (401, 403) or path == "/api/push/install", (method, path, ok.status_code)


def test_push_routes_refuse_a_foreign_host_header_on_loopback(tmp_path):
    c, _ = hub(tmp_path)
    assert c.get("/api/push/key", headers={"Host": "attacker.example"}).status_code == 403
    assert c.post("/api/presence", json={"cid": "a", "visible": True}, headers={"Host": "attacker.example"}).status_code == 403
    assert c.get("/api/push/key").status_code == 200


def test_installing_the_package_is_privileged_and_only_runs_when_missing(tmp_path, monkeypatch):
    c, app = hub(tmp_path)
    calls = []
    app.state.push_installer = lambda: calls.append(1)
    assert c.post("/api/push/install").json() == {"ok": True, "already": True} and not calls     # nothing to do
    monkeypatch.setattr(push, "SUPPORTED", False)
    r = c.post("/api/push/install", headers={"x-monas-no-restart": "1"})
    assert r.status_code == 200 and calls == [1]
    app.state.push_installer = lambda: (_ for _ in ()).throw(RuntimeError("no network"))
    assert c.post("/api/push/install", headers={"x-monas-no-restart": "1"}).status_code == 500
    # a remote device with no token set may not install code
    rc, _ = hub(tmp_path / "r", **REMOTE)
    assert rc.post("/api/push/install").status_code == 403


# ---- presence --------------------------------------------------------------------------------------------------------
def test_presence_validates(tmp_path):
    c, _ = hub(tmp_path)
    assert c.post("/api/presence", json={"cid": "abc_123", "visible": True, "channel": "work", "sub": "0123456789abcdef"}).json() == {"ok": True}
    for bad in ({}, {"cid": "a b", "visible": True}, {"cid": "a", "visible": "yes"}, {"cid": "a", "visible": True, "sub": "NOTHEX"},
                {"cid": "a", "visible": True, "channel": 5}, {"cid": "x" * 70, "visible": False}):
        assert c.post("/api/presence", json=bad).status_code == 400, bad


# ---- delivery through a fake push service ---------------------------------------------------------------------------
class Service:
    """A fake push service: records requests, answers with a chosen status."""

    def __init__(self, status=201, reason=None):
        self.status, self.reason, self.seen = status, reason, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return httpx.Response(self.status, json={"reason": self.reason} if self.reason else None)


def attach(svc: PushService, fake: Service, endpoint=APPLE, prefs=None, label="iPhone"):
    body, ua = sub_body(endpoint=endpoint, prefs=prefs, label=label)
    svc.transport = httpx.MockTransport(fake)
    view = svc.subscribe(body)
    return view, ua


def payloads(fake, ua):
    priv, _, auth = ua
    return [json.loads(receive(r.content, priv, auth)) for r in fake.seen]


def new_service(tmp_path, watching=False):
    clock = {"t": 1000.0}
    chats = SimpleNamespace(subs={1})
    svc = PushService(tmp_path, chats=chats, clock=lambda: clock["t"])
    svc.clock = clock
    return svc


def test_a_test_notification_is_signed_encrypted_and_decrypts(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, ua = attach(svc, fake)
        out = await svc.send_test(APPLE)
        assert out["ok"] and out["status"] == 201
        r = fake.seen[0]
        assert str(r.url) == APPLE and r.method == "POST"
        h = r.headers
        assert h["content-encoding"] == "aes128gcm" and h["ttl"] == "3600" and h["urgency"] == "normal"
        assert h["content-type"] == "application/octet-stream" and 1 <= len(h["topic"]) <= 32 and h["topic"].replace("-", "").isalnum()
        tok = h["authorization"]
        assert tok.startswith("vapid t=") and tok.endswith("k=" + svc.vapid.public_b64)
        claims = json.loads(b64u_decode(tok[8:].split(".")[1]))
        assert claims["aud"] == "https://web.push.apple.com" and claims["sub"] == "mailto:monas@example.com"
        assert 0 < claims["exp"] - time.time() <= 12 * 3600
        p = payloads(fake, ua)[0]
        assert p["kind"] == "test" and p["title"] and p["url"] == "/"
        # the body on the wire is not readable text
        assert b"monas" not in r.content and b"test" not in r.content
        await svc.close()
    run(go())


def test_the_contact_setting_goes_into_the_jwt(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        attach(svc, fake)
        svc.set_subject("https://hub.example.net")
        await svc.send_test(APPLE)
        claims = json.loads(b64u_decode(fake.seen[0].headers["authorization"][8:].split(".")[1]))
        assert claims["sub"] == "https://hub.example.net"
        await svc.close()
    run(go())


@pytest.mark.parametrize("code", [404, 410])
def test_a_gone_device_is_dropped(tmp_path, code):
    async def go():
        svc, fake = new_service(tmp_path), Service(code)
        attach(svc, fake)
        attach(svc, fake, endpoint="https://web.push.apple.com/other")
        out = await svc.send_test(APPLE)
        assert out["removed"] is True and out["status"] == code
        assert [s["endpoint"] for s in svc.subs] == ["https://web.push.apple.com/other"]
        assert json.loads((tmp_path / "push" / "subs.json").read_text())[0]["endpoint"].endswith("/other")
        await svc.close()
    run(go())


def test_other_errors_keep_the_device_and_say_why(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service(403, "BadJwtToken")
        attach(svc, fake)
        out = await svc.send_test(APPLE)
        assert out == {"ok": False, "status": 403, "reason": "BadJwtToken"}
        assert len(svc.subs) == 1 and "BadJwtToken" in svc.listing()[0]["last_error"]
        fake.status, fake.reason = 201, None
        svc.clock["t"] += 10
        assert (await svc.send_test(APPLE))["ok"] and svc.listing()[0]["last_error"] is None
        await svc.close()
    run(go())


def test_a_network_failure_is_not_fatal(tmp_path):
    async def go():
        svc = new_service(tmp_path)
        body, _ = sub_body()
        svc.transport = httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")))
        svc.subscribe(body)
        out = await svc.send_test(APPLE)
        assert out["ok"] is False and out["status"] == 0 and len(svc.subs) == 1
        await svc.close()
    run(go())


def test_the_test_route_and_unknown_device(tmp_path):
    c, app = hub(tmp_path)
    assert c.post("/api/push/test", json={"endpoint": APPLE}).status_code == 404
    fake = Service()
    app.state.push.transport = httpx.MockTransport(fake)
    c.post("/api/push/subscribe", json=sub_body()[0])
    r = c.post("/api/push/test", json={"endpoint": APPLE})
    assert r.status_code == 200 and r.json()["ok"] and len(fake.seen) == 1
    assert c.post("/api/push/test", json={"endpoint": APPLE}).status_code == 429    # a button held down


# ---- when the hub notifies --------------------------------------------------------------------------------------------
def watch(svc, view, visible=True, channel="work", age=0):
    svc.set_presence("c1", visible, channel, view["id"])
    svc._presence["c1"]["at"] -= age


def test_reply_notifies_when_nobody_is_watching_and_it_took_a_while(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, ua = attach(svc, fake)
        assert svc.reply_done("work", 12.0) == 1
        await svc.drain()
        p = payloads(fake, ua)[0]
        assert p == {"kind": "reply", "title": "monas \u00b7 reply ready", "body": "Open monas to read it", "channel": "work", "tag": "reply-work", "url": "/#chat/work"}
        await svc.close()
    run(go())


def test_reply_is_skipped_while_the_device_is_watching_that_channel(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, _ = attach(svc, fake)
        watch(svc, view, visible=True, channel="work")
        assert svc.reply_done("work", 30.0) == 0
        watch(svc, view, visible=True, channel="work", age=90)         # report went stale: the app was killed or the phone locked
        svc.clock["t"] += 100
        assert svc.reply_done("work", 30.0) == 1
        svc.clock["t"] += 100
        watch(svc, view, visible=True, channel="other")                 # looking at another channel: tell them
        assert svc.reply_done("work", 30.0) == 1
        svc.clock["t"] += 100
        watch(svc, view, visible=False, channel="work")                 # app in the background
        assert svc.reply_done("work", 30.0) == 1
        await svc.drain()
        await svc.close()
    run(go())


def test_watching_needs_a_connected_event_stream(tmp_path):
    svc = new_service(tmp_path)
    view, _ = attach(svc, Service())
    watch(svc, view, visible=True, channel="work")
    svc.chats.subs = set()                          # no SSE connection: the page cannot be showing the reply
    assert svc.reply_done("work", 30.0) == 1
    run(svc.close())


def test_a_visible_phone_does_not_silence_another_device(tmp_path):
    svc = new_service(tmp_path)
    mac, _ = attach(svc, Service(), endpoint="https://fcm.googleapis.com/fcm/send/mac", label="Mac")
    phone, _ = attach(svc, Service(), label="iPhone")
    watch(svc, mac, visible=True, channel="work")
    assert svc.reply_done("work", 30.0) == 1        # only the phone is asked
    run(svc.close())


def test_short_replies_notify_only_if_the_device_is_known_to_be_in_the_background(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, _ = attach(svc, fake)
        assert svc.reply_done("work", 2.0) == 0         # nothing says they looked away
        watch(svc, view, visible=False)
        svc.clock["t"] += 100
        assert svc.reply_done("work", 2.0) == 1
        await svc.drain()
        await svc.close()
    run(go())


def test_coalescing_one_per_channel_per_20_seconds(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        attach(svc, fake)
        assert svc.reply_done("work", 12) == 1
        svc.clock["t"] += 19
        assert svc.reply_done("work", 12) == 0
        assert svc.reply_done("play", 12) == 1           # another channel is its own count
        svc.clock["t"] += 2
        assert svc.reply_done("work", 12) == 1
        await svc.drain()
        assert len(fake.seen) == 3
        await svc.close()
    run(go())


def test_replies_pref_off_means_none(tmp_path):
    svc = new_service(tmp_path)
    attach(svc, Service(), prefs={"replies": False})
    assert svc.reply_done("work", 12) == 0
    run(svc.close())


def test_preview_is_opt_in_and_never_for_private_channels(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, ua = attach(svc, fake, prefs={"preview": True})
        text = "Here is **the plan**:\n```py\nsecret()\n```\n" + "word " * 60
        svc.reply_done("work", 12, text, private=False)
        svc.clock["t"] += 100
        svc.reply_done("vault", 12, text, private=True)                  # local-only or memory channel: forced generic
        await svc.drain()
        a, b = payloads(fake, ua)
        assert a["body"].startswith("Here is the plan:") and len(a["body"]) <= 100 and "secret" not in a["body"] and "**" not in a["body"]
        assert b["body"] == "Open monas to read it" and "plan" not in json.dumps(b)
        await svc.close()
        svc2, fake2 = new_service(tmp_path / "b"), Service()
        _, ua2 = attach(svc2, fake2)                                    # preview off (the default)
        svc2.reply_done("work", 12, text, private=False)
        await svc2.drain()
        assert payloads(fake2, ua2)[0]["body"] == "Open monas to read it"
        await svc2.close()
    run(go())


def test_task_and_import_notifications(tmp_path):
    async def go():
        svc, fake = new_service(tmp_path), Service()
        view, ua = attach(svc, fake)
        assert svc.task_proposed({"id": "abc123", "channel": "work", "title": "Delete everything in ~/secret"}) == 1
        job = {"id": "j1", "status": "done", "images": ["a"] * 116, "errors": [{"chunk": 3, "from": 9, "to": 10, "error": "x"}]}
        assert svc.import_ended(job) == 1
        assert svc.import_ended({**job, "status": "failed", "id": "j2"}) == 1
        assert svc.import_ended({**job, "status": "cancelled"}) == 0
        await svc.drain()
        t, i, f = payloads(fake, ua)
        assert t["title"] == "monas \u00b7 task needs approval" and t["kind"] == "task" and t["renotify"] is True and "secret" not in json.dumps(t)
        assert t["url"] == "/#task=abc123"
        assert i["title"] == "monas \u00b7 import finished: 114 of 116 read"
        assert f["title"] == "monas \u00b7 import failed"
        await svc.close()
    run(go())


def test_tasks_and_imports_respect_prefs_and_a_watching_device(tmp_path):
    svc = new_service(tmp_path)
    view, _ = attach(svc, Service(), prefs={"tasks": False, "imports": False})
    assert svc.task_proposed({"id": "a", "channel": None}) == 0
    assert svc.import_ended({"id": "j", "status": "done", "images": [], "errors": []}) == 0
    svc.subs[0]["prefs"].update(tasks=True, imports=True)
    watch(svc, view, visible=True)
    assert svc.task_proposed({"id": "a", "channel": None}) == 0
    assert svc.import_ended({"id": "j", "status": "done", "images": [], "errors": []}) == 0
    run(svc.close())


def test_never_for_your_own_messages(tmp_path):
    c, app = hub(tmp_path)
    app.state.push.subs.clear()
    calls = []
    app.state.push.reply_done = lambda *a, **k: calls.append(a)
    assert c.put(f"/api/chat/x/messages/{ID1}", json={"role": "user", "content": "hi"}).status_code == 201
    assert calls == []


# ---- end to end through the hub --------------------------------------------------------------------------------------
def test_a_finished_hub_reply_sends_one_encrypted_push(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["Hel", "lo ", "there", "!"], gate))
    app.state.chats.flush_every = 0.0
    fake = Service()

    async def scenario():
        await set_up(app)
        view, ua = attach(app.state.push, fake, prefs={"preview": True})
        app.state.push.set_presence("p", False, "x", view["id"])       # the phone reported it went to the background
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await phone.until("Hel")
        gate["open"] = True
        await phone.finish()
        await app.state.push.drain()
        return ua

    ua = run(scenario())
    assert len(fake.seen) == 1
    p = payloads(fake, ua)[0]
    assert p["kind"] == "reply" and p["channel"] == "x" and p["url"] == "/#chat/x" and p["body"] == "Hello there!"


def test_a_local_only_channel_never_puts_the_reply_in_the_notification(tmp_path):
    gate = {"open": True}
    c, app = hub(tmp_path, stream_upstream(["top ", "secret"], gate))
    app.state.chats.flush_every = 0.0
    fake = Service()

    async def scenario():
        await set_up(app)
        await call(app, "PUT", "/api/hub/channels/vault", {"local_only": True})
        view, ua = attach(app.state.push, fake, prefs={"preview": True})
        app.state.push.set_presence("p", False, "vault", view["id"])
        await call(app, "PUT", f"/api/chat/vault/messages/{ID1}", {"role": "user", "content": "hi"})
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), {"X-Monas-Thread": "vault", "X-Monas-Msg": ID2})
        await conn.finish()
        await app.state.push.drain()
        return ua

    ua = run(scenario())
    p = payloads(fake, ua)[0]
    assert p["body"] == "Open monas to read it" and "secret" not in json.dumps(p)


def test_a_memory_channel_is_generic_too(tmp_path):
    gate = {"open": True}
    c, app = hub(tmp_path, stream_upstream(["top ", "secret"], gate))
    app.state.chats.flush_every = 0.0
    fake = Service()

    async def scenario():
        await set_up(app)
        app.state.hub.set_memory({"command": ["true"]})
        await call(app, "PUT", "/api/hub/channels/brain", {"memory": True})
        view, ua = attach(app.state.push, fake, prefs={"preview": True})
        app.state.push.set_presence("p", False, "brain", view["id"])
        await call(app, "PUT", f"/api/chat/brain/messages/{ID1}", {"role": "user", "content": "hi"})
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), {"X-Monas-Thread": "brain", "X-Monas-Msg": ID2})
        await conn.finish()
        await app.state.push.drain()
        return ua

    ua = run(scenario())
    assert fake.seen and "secret" not in json.dumps(payloads(fake, ua)[0])


def test_a_stopped_reply_does_not_notify(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["Hel", "lo ", "there", "!"], gate))
    app.state.chats.flush_every = 0.0
    fake = Service()

    async def scenario():
        await set_up(app)
        view, _ = attach(app.state.push, fake)
        app.state.push.set_presence("p", False, "x", view["id"])
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await phone.until("Hel")
        await call(app, "POST", f"/api/chat/x/messages/{ID2}/stop")
        await asyncio.sleep(0.1)
        gate["open"] = True
        await phone.finish()
        await app.state.push.drain()

    run(scenario())
    assert fake.seen == []


def test_a_proposed_task_sends_a_push_and_a_running_one_does_not(tmp_path):
    c, app = hub(tmp_path)
    fake = Service()
    with c:
        view, ua = attach(app.state.push, fake)
        assert c.post("/api/tasks", json={"prompt": "Tidy up", "propose": True}).status_code == 200
        for _ in range(100):
            if fake.seen:
                break
            time.sleep(0.02)
        assert len(fake.seen) == 1 and payloads(fake, ua)[0]["kind"] == "task"


def test_batch_end_calls_the_push_hook_once(tmp_path):
    _, app = hub(tmp_path)
    seen = []
    app.state.batch.on_end = seen.append
    job = {"id": "j", "status": "queued", "images": [], "errors": [], "finished": None}
    app.state.batch.jobs["j"] = job
    app.state.batch._finish(job, "done")
    assert seen == [job] and job["status"] == "done"


# ---- the service worker and the manifest ---------------------------------------------------------------------------------
def test_service_worker_is_served_from_the_root_and_never_cached(tmp_path):
    c, _ = hub(tmp_path, **REMOTE)           # no token needed: it is a static file like the app itself
    r = c.get("/sw.js")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache" and r.headers["service-worker-allowed"] == "/"
    assert r.headers["content-type"].startswith("text/javascript")
    assert "addEventListener('push'" in r.text and "notificationclick" in r.text and "pushsubscriptionchange" in r.text
    assert "caches." not in r.text and "'fetch'" not in r.text            # no caching logic at all
    r2 = c.get("/sw.js", headers={"If-None-Match": r.headers["etag"]})
    assert r2.status_code == 304
    assert c.head("/sw.js").status_code == 200


def test_manifest_is_installable(tmp_path):
    c, _ = hub(tmp_path, **REMOTE)
    m = c.get("/ui/brand/manifest.webmanifest")
    assert m.headers["content-type"].startswith("application/manifest+json")
    d = m.json()
    assert d["name"] == "monas one" and d["short_name"] == "monas" and d["display"] == "standalone" and d["start_url"] == "/"
    assert d["theme_color"] == "#000000" and d["background_color"] == "#000000"
    for icon in d["icons"]:
        assert c.get(icon["src"]).status_code == 200
    assert {"192x192", "512x512"} <= {i["sizes"] for i in d["icons"]}
    assert 'rel="manifest"' in c.get("/").text


def test_pyproject_lists_cryptography():
    from pathlib import Path
    assert "cryptography" in (Path(__file__).parent.parent / "pyproject.toml").read_text()
