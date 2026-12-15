import socket

import httpx
from fastapi.testclient import TestClient

from monas.hub import host_allowed, is_cloud_url
from monas.server import create_app
from tests.test_hub import add, ask, make_hub, upstream_handler


def hub_with(tmp_path, handler=None, **kw):
    seen = []
    base = upstream_handler(seen)

    def h(req):
        return handler(req, base) if handler else base(req)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(h))
    kw.setdefault("base_url", "http://127.0.0.1")
    kw.setdefault("client", ("127.0.0.1", 5000))
    return TestClient(app, **kw), app, seen


# ---- Host header (DNS rebinding)
def test_host_allowed_rules():
    names = {"mybox.local", "mybox"}
    for ok in ("localhost", "localhost:1250", "127.0.0.1:1250", "[::1]:1250", "[::1]", "MyBox:1250", "mybox.local"):
        assert host_allowed(ok, names), ok
    for bad in ("evil.com", "evil.com:1250", "127.0.0.1.evil.com", "", None, "localhost.evil.com"):
        assert not host_allowed(bad, names), bad


def test_loopback_without_token_needs_a_local_host_header(tmp_path):
    c, app, _ = hub_with(tmp_path, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    assert c.get("/api/status").status_code == 200
    assert c.get("/api/status", headers={"Host": "localhost:1250"}).status_code == 200
    assert c.get("/api/status", headers={"Host": "[::1]:1250"}).status_code == 200
    assert c.get("/api/status", headers={"Host": socket.gethostname()}).status_code == 200
    r = c.get("/api/status", headers={"Host": "attacker.example:1250"})
    assert r.status_code == 403
    assert c.get("/v1/models", headers={"Host": "attacker.example"}).status_code == 403
    assert c.get("/health", headers={"Host": "attacker.example"}).status_code == 200  # not an API path
    # with a token set, a request that carries the valid token is not held to the Host rule
    token = app.state.hub.rotate_token()
    assert c.get("/api/status", headers={"Host": "attacker.example"}).status_code == 403
    r = c.get("/api/status", headers={"Host": "attacker.example", "Authorization": f"Bearer {token}"})
    assert r.status_code == 200


def test_remote_clients_are_not_host_checked(tmp_path):
    c, app, _ = hub_with(tmp_path, base_url="http://testserver", client=("testclient", 5000))  # not loopback
    assert c.get("/api/status", headers={"Host": "hub.tailnet.ts.net"}).status_code == 200


# ---- local-only fails closed
def test_channel_names_match_case_insensitively_and_trimmed(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    c.put("/api/hub/channels/MindCorpus", json={"local_only": True})
    for label in ("mindcorpus", "  MINDCORPUS ", "MindCorpus"):
        r = ask(c, model="big", headers={"X-Monas-Channel": label})
        assert r.status_code == 403
        assert "x-monas-channel-known" not in r.headers
    assert ask(c, model="big", channel=" mindcorpus ").status_code == 403 and not seen
    # saving again with other casing replaces rather than duplicates; delete works case-insensitively
    c.put("/api/hub/channels/MINDCORPUS", json={"local_only": True})
    assert [x["name"] for x in c.get("/api/hub").json()["channels"]] == ["MINDCORPUS"]
    assert c.delete("/api/hub/channels/mindcorpus").status_code == 200


def test_known_cloud_hosts_are_cloud_by_default_and_cannot_be_unflagged(tmp_path):
    assert is_cloud_url("https://api.openai.com/v1") and is_cloud_url("https://eu.api.groq.com/x.api.groq.com")
    assert not is_cloud_url("http://pc.ts:8080") and not is_cloud_url("https://api.openai.com.evil.net/v1")
    c, rt, seen = make_hub(tmp_path)
    d = add(c, "oa", "https://api.openai.com/v1")  # caller omitted the flag
    assert d["cloud"] is True
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "big", "device": "oa"})
    assert c.patch(f"/api/devices/{d['id']}", json={"cloud": False}).json()["cloud"] is True
    assert ask(c, model="big", channel="x").status_code == 200  # an unknown channel is allowed (and flagged)
    c.put("/api/hub/channels/priv", json={"local_only": True})
    assert ask(c, model="big", channel="priv").status_code == 403
    assert [e for e in c.get("/api/devices").json()["devices"] if e["name"] == "oa"][0]["cloud"] is True


def test_unknown_channel_still_works_but_says_so(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/channels/known", json={"local_only": False})
    r = ask(c, model="pc.ts-model", channel="typo-channel")
    assert r.status_code == 200 and r.headers["x-monas-channel-known"] == "false"
    r = ask(c, model="pc.ts-model", headers={"X-Monas-Channel": "typo"})
    assert r.headers["x-monas-channel-known"] == "false"
    assert "x-monas-channel-known" not in ask(c, model="pc.ts-model", channel="KNOWN").headers
    assert "x-monas-channel-known" not in ask(c, model="pc.ts-model").headers
    # the error path carries it too
    assert ask(c, model="nope", channel="typo").headers["x-monas-channel-known"] == "false"


def test_patch_device_token_takes_effect_on_the_next_request(tmp_path):
    c, app, seen = hub_with(tmp_path)
    d = add(c, "pc", "http://pc.ts:8080", token="old")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    ask(c, model="q")
    assert seen[-1][2] == "Bearer old"
    c.patch(f"/api/devices/{d['id']}", json={"token": "new"})
    ask(c, model="q")
    assert seen[-1][2] == "Bearer new"


# ---- stale probe failover
def flaky_handler(req, base):
    if req.url.host == "flaky.ts" and req.url.path.endswith("/chat/completions"):
        raise httpx.ConnectError("refused", request=req)
    return base(req)


def two_routes(c, first="flaky", second="pc.ts"):
    add(c, "flaky", "http://flaky.ts:1")
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": first})
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})


def test_connect_failure_retries_the_next_route_once(tmp_path):
    c, app, seen = hub_with(tmp_path, flaky_handler)
    two_routes(c)
    r = ask(c, model="q")
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "from pc.ts"
    assert [h for h, *_ in seen] == ["pc.ts"]


def test_connect_failure_with_no_other_route_is_an_error(tmp_path):
    c, app, seen = hub_with(tmp_path, flaky_handler)
    add(c, "flaky", "http://flaky.ts:1")
    c.put("/api/hub/routes", json={"name": "q", "device": "flaky"})
    assert ask(c, model="q").status_code == 503 and not seen


def test_failover_never_falls_through_to_cloud_when_local_only(tmp_path):
    c, app, seen = hub_with(tmp_path, flaky_handler)
    add(c, "flaky", "http://flaky.ts:1")
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "q", "device": "flaky"})
    c.put("/api/hub/routes", json={"name": "q", "device": "cloud"})
    c.put("/api/hub/channels/priv", json={"local_only": True})
    r = ask(c, model="q", channel="priv")
    assert r.status_code == 503 and not seen
    assert ask(c, model="q", **{"local_only": True}).status_code == 503 and not seen
    assert ask(c, model="q").status_code == 200 and seen[-1][0] == "cloud.ts"  # unrestricted requests may use it


def test_streaming_connect_failure_retries_before_the_first_byte(tmp_path):
    def h(req, base):
        if req.url.host == "flaky.ts" and req.url.path.endswith("/chat/completions"):
            raise httpx.ConnectError("refused", request=req)
        if req.url.path.endswith("/chat/completions"):
            body = 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=body.encode())
        return base(req)
    c, app, seen = hub_with(tmp_path, h)
    two_routes(c)
    r = ask(c, model="q", stream=True)
    assert r.status_code == 200 and '"content": "hello"' in r.text and "stopped answering" not in r.text
