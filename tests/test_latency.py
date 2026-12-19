"""Latency work: connection reuse, stale-while-revalidate routing, one ASGI middleware, static caching, boot, warm."""
import asyncio
import json
import sys
import time

import httpx
from fastapi.testclient import TestClient

from monas.devices import DeviceRegistry
from monas.hub import HubConfig, Router
from monas.server import create_app
from monas.upstream import Upstream
from tests.test_hub import add, ask, make_hub, upstream_handler
from tests.test_memory import cfg


# ---- fix 1 + 7: the stream is read to EOF, and the engine is asked not to compress
class CountingStream(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts, self.read = parts, 0

    async def __aiter__(self):
        for p in self.parts:
            self.read += 1
            yield p


def test_stream_is_drained_to_eof_after_done_and_asks_for_identity():
    stream = CountingStream([b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b"data: [DONE]\n\n",
                             b": trailing keepalive\n\n", b"data: {}\n\n"])
    seen = {}

    def handler(request):
        seen["enc"] = request.headers.get("accept-encoding")
        return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    async def go():
        up = Upstream("http://x/v1", transport=httpx.MockTransport(handler))
        out = [p async for p in up.stream_text({"messages": []})]
        await up.close()
        return out

    assert asyncio.run(go()) == ["a"]
    assert stream.read == 4 and seen["enc"] == "identity"


# ---- fix 2: stale-while-revalidate router
class SlowRegistry:
    def __init__(self):
        self.calls, self.delay = 0, 0.0
        self.models = ["m1"]

    async def list(self, fresh=False, store=True):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return [{"id": "d1", "name": "pc", "url": "http://pc", "state": "online", "models": list(self.models)}]


def test_router_serves_a_stale_snapshot_and_refreshes_in_the_background(tmp_path):
    async def go():
        reg = SlowRegistry()
        r = Router(HubConfig(tmp_path / "hub.json"), reg, ttl=0.05)
        await r.resolve("m1")                       # first snapshot is waited for
        assert reg.calls == 1
        await asyncio.sleep(0.08)                   # now stale
        reg.delay, reg.models = 0.3, ["m2"]
        t0 = time.perf_counter()
        hit = await r.resolve("m1")                 # answered from the stale snapshot, no waiting
        assert time.perf_counter() - t0 < 0.1 and hit["device"]["id"] == "d1"
        await asyncio.sleep(0)
        await r.resolve("m1"); await r.resolve("m1")
        assert reg.calls == 2                       # one background probe however many requests arrive (single flight)
        await asyncio.sleep(0.4)
        assert (await r._snapshot())["d1"]["models"] == ["m2"]
        # force=True and forget() wait for fresh data
        reg.delay, reg.models = 0.05, ["m3"]
        assert (await r._snapshot(force=True))["d1"]["models"] == ["m3"]
        reg.models = ["m4"]
        r.forget()
        assert (await r._snapshot())["d1"]["models"] == ["m4"]
    asyncio.run(go())


def test_router_prime_and_failed_refresh_keeps_the_old_snapshot(tmp_path):
    async def go():
        reg = SlowRegistry()
        r = Router(HubConfig(tmp_path / "hub.json"), reg, ttl=0.01)
        await r.prime()
        assert reg.calls == 1 and r._devices
        await asyncio.sleep(0.03)

        async def boom(**kw):
            raise RuntimeError("probe failed")
        reg.list = boom
        assert "d1" in await r._snapshot()          # stale answer; the failed refresh does not raise
        await asyncio.sleep(0.05)
        assert "d1" in await r._snapshot()
    asyncio.run(go())


def test_slow_device_does_not_stall_requests_after_the_first_snapshot(tmp_path):
    state = {"slow": False}

    async def handler(request):
        if state["slow"] and request.url.path.endswith("/models"):
            await asyncio.sleep(0.5)
        return upstream_handler([])(request)

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    assert ask(c, "q").status_code == 200
    app.state.router._at -= 60                      # snapshot is now stale
    app.state.devices._cache = None
    state["slow"] = True
    t0 = time.perf_counter()
    assert ask(c, "q").status_code == 200
    assert time.perf_counter() - t0 < 0.3


# ---- R3 fix 1: device probes are cached
def test_device_list_is_cached_and_invalidated_by_changes(tmp_path):
    probes = {"n": 0}

    def handler(request):
        if request.url.path.endswith("/models"):
            probes["n"] += 1
        return upstream_handler([])(request)

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    dev = add(c, "pc", "http://pc.ts:8080")
    c.get("/api/devices"); c.get("/v1/models"); n = probes["n"]
    for _ in range(3):
        c.get("/api/status"); c.get("/api/devices"); c.get("/v1/models")
    assert probes["n"] == n                         # no extra probes inside the TTL
    c.patch(f"/api/devices/{dev['id']}", json={"always_on": True})
    c.get("/api/devices")
    assert probes["n"] > n                          # a change drops the cache


def test_concurrent_device_lists_share_one_probe(tmp_path):
    probes = {"n": 0}

    def handler(request):
        probes["n"] += 1
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    async def go():
        reg = DeviceRegistry(tmp_path / "d.json", transport=httpx.MockTransport(handler))
        reg.add("a", "http://a.ts:1234", "openai")
        before = probes["n"]
        await asyncio.gather(*(reg.list() for _ in range(5)))
        return probes["n"] - before
    assert asyncio.run(go()) <= 3                   # one probe round (1-3 GETs), not five


# ---- fix 3: one middleware, same guard and log behaviour
def test_single_pure_asgi_middleware(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    mw = c.app.user_middleware
    assert len(mw) == 1 and mw[0].cls.__name__ == "HubMiddleware"


def test_rejections_on_v1_are_logged_and_sse_is_marked_no_cache(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    assert c.get("/v1/models", headers={"Host": "evil.example"}).status_code == 403
    rt.hub.rotate_token()
    r = c.get("/v1/models", headers={"X-Forwarded-For": "100.1.1.1"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    msgs = [e["msg"] for e in c.get("/api/logs", headers={"Authorization": "Bearer " + _tok(rt)}).json()["entries"]]
    assert any("GET /v1/models 403 (unexpected Host header)" in m for m in msgs)
    assert any("GET /v1/models 401 (missing or wrong token)" in m for m in msgs)
    assert any(m.startswith("GET /v1/models 401 ") and m.endswith("ms") for m in msgs)  # the request log line too


def _tok(rt):
    return rt.hub.rotate_token()


def test_event_stream_has_no_cache_and_no_gzip(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    r = ask(c, "q", headers={"Accept-Encoding": "gzip"}, stream=True)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache" and "content-encoding" not in r.headers
    assert "[DONE]" in r.text
    j = c.get("/api/devices", headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in j.headers


# ---- fix 7: static UI only
def test_ui_is_gzipped_etagged_and_fonts_are_immutable_when_versioned(tmp_path):
    from monas import __version__
    c, rt, _ = make_hub(tmp_path)
    plain = c.get("/", headers={"Accept-Encoding": "identity"})
    assert plain.status_code == 200 and "content-encoding" not in plain.headers
    assert plain.headers["cache-control"] == "no-cache" and f"/ui/fonts/manrope-400.woff2?v={__version__}" in plain.text
    gz = c.get("/", headers={"Accept-Encoding": "gzip"})
    assert gz.headers["content-encoding"] == "gzip" and gz.text == plain.text
    assert int(gz.headers["content-length"]) < len(plain.content) / 2
    tag = gz.headers["etag"]
    assert c.get("/", headers={"Accept-Encoding": "gzip", "If-None-Match": tag}).status_code == 304
    assert c.head("/").status_code == 200
    f = c.get(f"/ui/fonts/manrope-400.woff2?v={__version__}")
    assert f.headers["cache-control"] == "public, max-age=31536000, immutable" and "content-encoding" not in f.headers
    assert c.get("/ui/fonts/manrope-400.woff2").headers["cache-control"] == "no-cache"
    svg = c.get("/ui/brand/mark-black.svg", headers={"Accept-Encoding": "gzip"})
    assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg")
    for bad in ("/ui/../server.py", "/ui/%2e%2e/server.py", "/ui/nothing.css", "/ui/fonts"):
        assert c.get(bad).status_code == 404, bad


# ---- boot + warm
def test_boot_returns_everything_in_one_answer_and_supports_etag(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    d = c.get("/api/boot").json()
    assert set(d) == {"status", "hub", "devices", "models", "tasks"}
    assert d["status"]["devices"] == 1 and d["hub"]["routes"][0]["name"] == "q"
    assert d["devices"][0]["state"] == "online" and d["tasks"] == []
    assert d["models"] == c.get("/v1/models").json()
    r = c.get("/api/boot")
    again = c.get("/api/boot", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
    c.post("/api/tasks", json={"prompt": "x", "model": "q"})
    assert c.get("/api/boot", headers={"If-None-Match": r.headers["etag"]}).status_code == 200


def test_boot_is_guarded_like_the_rest_of_api(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    assert c.get("/api/boot", headers={"Host": "evil.example"}).status_code == 403
    rt.hub.rotate_token()
    assert c.get("/api/boot", headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 401


def test_warm_resolves_and_touches_the_upstream(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    assert c.post("/api/warm").json()["ok"] is False        # nothing linked yet: an answer, not an error
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    r = c.post("/api/warm", json={"model": "q"})
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["device"] == "pc"
    assert c.post("/api/warm").json()["ok"] is True          # no model given: the first one
    assert c.post("/api/warm", json={"model": "nope"}).json()["ok"] is False
    assert seen == []                                        # no completion was generated


# ---- fix 4: memory timeout default and circuit breaker
def test_memory_default_timeout_is_short_and_failures_trip_a_breaker(tmp_path):
    from tests.test_memory import setup
    c, app, seen = setup(tmp_path, "fail")
    assert c.get("/api/hub/memory").json()["timeout"] == 1.5   # no timeout saved: the short default
    from monas.hub import clean_memory
    assert clean_memory({"command": ["x"]})["timeout"] == 1.5
    r = c.post("/v1/chat/completions", headers={"X-Monas-Channel": "brain"},
               json={"model": "local", "messages": [{"role": "user", "content": "hi"}]})
    assert r.headers["x-monas-memory"] == "unavailable"
    # break the command for real: if the breaker works the second request never runs it
    counter = tmp_path / "ran"
    counter.write_text("")
    script = tmp_path / "count.py"
    script.write_text(f"import sys\nopen({str(counter)!r}, 'a').write('x')\nsys.exit(3)\n")
    assert c.put("/api/hub/memory", json={"command": [sys.executable, str(script)]}).status_code == 200
    for _ in range(3):
        c.post("/v1/chat/completions", headers={"X-Monas-Channel": "brain"},
               json={"model": "local", "messages": [{"role": "user", "content": "hi"}]})
    assert counter.read_text() == "x"                          # ran once, then the breaker held for 30 s
    # saving the config clears it
    c.put("/api/hub/memory", json={"command": [sys.executable, str(script)]})
    c.post("/v1/chat/completions", headers={"X-Monas-Channel": "brain"},
           json={"model": "local", "messages": [{"role": "user", "content": "hi"}]})
    assert counter.read_text() == "xx"
