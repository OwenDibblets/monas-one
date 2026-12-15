import json
import time

import httpx
from fastapi.testclient import TestClient

from monas.server import create_app


def mk(tmp_path, handler=None):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler) if handler else None)
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))


def probe_handler(request: httpx.Request) -> httpx.Response:
    host, path = request.url.host, request.url.path
    if host == "mac.ts" and path == "/api/status":
        return httpx.Response(200, json={"model": "qwen4", "backend": "mlx"})
    if host == "lms.ts" and path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-mlx"}, {"id": "embed"}]})
    if host == "sick.ts":
        return httpx.Response(500)
    raise httpx.ConnectError("unreachable")


def devices(c):
    return {d["id"]: d for d in c.get("/api/devices").json()["devices"]}


def test_devices_are_probed_and_reported(tmp_path):
    c = mk(tmp_path, probe_handler)
    mac = c.post("/api/devices", json={"name": "M2 Air", "url": "http://mac.ts:1240", "kind": "qengine"}).json()
    c.post("/api/devices", json={"name": "LM Studio PC", "url": "http://lms.ts:1235/v1", "kind": "lmstudio"})
    c.post("/api/devices", json={"name": "Plain OpenAI", "url": "http://lms.ts:1235", "kind": "openai"})
    c.post("/api/devices", json={"name": "Down", "url": "http://gone.ts:1", "kind": "qengine"})
    c.post("/api/devices", json={"name": "Sick", "url": "http://sick.ts:1", "kind": "openai"})
    assert mac["state"] == "online" and mac["models"] == ["qwen4"] and mac["latency_ms"] is not None
    by_name = {d["name"]: d for d in c.get("/api/devices").json()["devices"]}
    assert by_name["LM Studio PC"]["models"] == ["qwen4-35b-a3b-mlx", "embed"]
    assert by_name["LM Studio PC"]["state"] == "online"
    assert by_name["Plain OpenAI"]["state"] == "online"  # /v1 is added when missing
    assert by_name["Down"]["state"] == "offline" and by_name["Down"]["models"] == []
    assert by_name["Down"]["latency_ms"] is None and by_name["Down"]["last_seen"] is None
    assert by_name["Sick"]["state"] == "offline"


def test_probes_run_in_parallel_with_a_short_timeout(tmp_path):
    import asyncio

    async def slow(request):
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={"data": []})

    c = mk(tmp_path, slow)
    for i in range(6):
        c.post("/api/devices", json={"name": f"d{i}", "url": f"http://h{i}.ts/v1", "kind": "lmstudio"})
    started = time.perf_counter()
    listed = c.get("/api/devices").json()["devices"]
    assert time.perf_counter() - started < 1.2  # six 0.3 s probes in series would take 1.8 s
    assert len(listed) == 6


def test_offline_device_keeps_its_last_seen_time(tmp_path):
    state = {"up": True}

    def handler(request):
        if state["up"]:
            return httpx.Response(200, json={"model": None})
        raise httpx.ConnectError("down")

    c = mk(tmp_path, handler)
    dev = c.post("/api/devices", json={"name": "A", "url": "http://a.ts:1240", "kind": "qengine"}).json()
    seen = dev["last_seen"]
    assert seen
    state["up"] = False
    after = devices(c)[dev["id"]]
    assert after["state"] == "offline" and after["last_seen"] == seen


def test_devices_persist_across_restarts_and_can_be_removed(tmp_path):
    c = mk(tmp_path, probe_handler)
    dev = c.post("/api/devices", json={"name": "M2 Air", "url": "http://mac.ts:1240/", "kind": "qengine"}).json()
    saved = json.loads((tmp_path / "home" / "devices.json").read_text())
    assert saved == [{"id": dev["id"], "name": "M2 Air", "url": "http://mac.ts:1240", "kind": "qengine", "cloud": False, "always_on": False}]
    c2 = mk(tmp_path, probe_handler)
    assert dev["id"] in devices(c2)
    assert c2.delete(f"/api/devices/{dev['id']}").json() == {"ok": True}
    assert dev["id"] not in devices(c2)
    assert json.loads((tmp_path / "home" / "devices.json").read_text()) == []
    assert c2.delete(f"/api/devices/{dev['id']}").status_code == 404


def test_bad_device_input_is_rejected(tmp_path):
    c = mk(tmp_path)
    for body in [
        {"name": "", "url": "http://a:1", "kind": "qengine"},
        {"name": "x", "url": "a:1", "kind": "qengine"},
        {"name": "x", "url": "ftp://a", "kind": "qengine"},
        {"name": "x", "url": "http://a:1", "kind": "ollama"},
        {},
    ]:
        assert c.post("/api/devices", json=body).status_code == 400, body
    assert c.get("/api/devices").json()["devices"] == []


def test_corrupt_devices_file_is_ignored(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "devices.json").write_text("{not json")
    c = mk(tmp_path)
    assert c.get("/api/devices").json()["devices"] == []


# ---- discovery and self-diagnosis ----------------------------------------
def lms_native_handler(request: httpx.Request) -> httpx.Response:
    host, path = request.url.host, request.url.path
    if host == "lms.ts" and path == "/api/v0/models":
        return httpx.Response(200, json={"data": [
            {"id": "qwen3-14b", "state": "loaded", "type": "llm"},
            {"id": "nomic-embed", "state": "not-loaded", "type": "embeddings"}]})
    if host == "lms.ts" and path == "/v1/models":
        return httpx.Response(200, json={"data": []})
    if host == "empty.ts":
        return httpx.Response(200, json={"data": []})
    if host == "locked.ts":
        return httpx.Response(401)
    if host == "html.ts":
        return httpx.Response(200, text="<html>hi</html>")
    if host == "slow.ts":
        raise httpx.ReadTimeout("slow")
    if host == "nf.ts":
        return httpx.Response(404)
    raise httpx.ConnectError("Connection refused")


def test_lmstudio_native_fallback_skips_embeddings(tmp_path):
    c = mk(tmp_path, lms_native_handler)
    d = c.post("/api/devices", json={"name": "PC", "url": "http://lms.ts:1234", "kind": "lmstudio"}).json()
    assert d["state"] == "online" and d["models"] == ["qwen3-14b"]
    r = c.post("/api/devices/test", json={"url": "http://lms.ts:1234/v1", "kind": "lmstudio"}).json()
    assert r["ok"] and r["models"] == ["qwen3-14b"]
    assert [t["url"] for t in r["tried"]][0] == "http://lms.ts:1234/api/v0/models"  # native first: it lists every downloaded model


def test_url_without_scheme_and_trailing_slash(tmp_path):
    c = mk(tmp_path, lms_native_handler)
    r = c.post("/api/devices/test", json={"url": "lms.ts:1234/", "kind": "lmstudio"}).json()
    assert r["ok"] and r["models"] == ["qwen3-14b"]
    d = c.post("/api/devices", json={"name": "PC", "url": "lms.ts:1234/", "kind": "lmstudio"})
    assert d.status_code == 200 and d.json()["url"] == "http://lms.ts:1234"


def test_zero_models_gives_a_hint(tmp_path):
    c = mk(tmp_path, lms_native_handler)
    r = c.post("/api/devices/test", json={"url": "http://empty.ts:1234", "kind": "lmstudio"}).json()
    assert not r["ok"] and r["state"] == "online" and r["models"] == []
    assert "zero models" in r["error"] and "Serve on Local Network" in r["error"]
    d = c.post("/api/devices", json={"name": "E", "url": "http://empty.ts:1234", "kind": "lmstudio"}).json()
    assert "Serve on Local Network" in d["error"]


def test_specific_errors(tmp_path):
    c = mk(tmp_path, lms_native_handler)
    def err(host):
        return c.post("/api/devices/test", json={"url": f"http://{host}:1", "kind": "lmstudio"}).json()["error"]
    assert "token" in err("locked.ts")
    assert "refused" in err("gone.ts")
    assert "no answer in time" in err("slow.ts")
    assert "JSON" in err("html.ts")
    assert "404" in err("nf.ts")


def test_test_endpoint_does_not_save_and_hides_tokens(tmp_path):
    c = mk(tmp_path, lms_native_handler)
    r = c.post("/api/devices/test", json={"url": "http://lms.ts:1234", "kind": "lmstudio", "token": "s3cret"})
    assert r.json()["ok"] and "s3cret" not in r.text
    assert c.get("/api/devices").json()["devices"] == []
    assert not (tmp_path / "home" / "devices.json").exists()
    d = c.post("/api/devices", json={"name": "PC", "url": "http://lms.ts:1234", "kind": "lmstudio", "token": "s3cret"}).json()
    saved = c.post(f"/api/devices/{d['id']}/test").json()
    assert saved["ok"] and "s3cret" not in json.dumps(saved) and "s3cret" not in c.get("/api/devices").text
    assert c.post("/api/devices/nope/test").status_code == 404
    assert (tmp_path / "home" / "devices.json").stat().st_mode & 0o777 == 0o600


def test_cloud_key_filter_and_update(tmp_path):
    import httpx
    from fastapi.testclient import TestClient
    from monas.server import create_app
    seen = []

    def handler(req):
        seen.append(req.headers.get("authorization"))
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": f"m{i}"} for i in range(5)]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}})

    c = TestClient(create_app(data_dir=tmp_path / "h", device_transport=httpx.MockTransport(handler)), base_url="http://127.0.0.1", client=("127.0.0.1", 1))
    r = c.post("/api/devices", json={"name": "OpenRouter", "url": "https://x.ai/v1", "kind": "openai", "cloud": True, "token": "sk-secret", "only": ["m1", "m3"]}).json()
    assert r["cloud"] and r["models"] == ["m1", "m3"] and r["models_all"] and "token" not in r and r["has_token"]
    assert "sk-secret" not in c.get("/api/devices").text
    assert "Bearer sk-secret" in seen
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["m1", "m3"]
    assert c.post("/v1/chat/completions", json={"model": "m1", "messages": [{"role": "user", "content": "x"}]}, headers={"X-Monas-Local-Only": "1"}).status_code == 403
    out = c.patch(f"/api/devices/{r['id']}", json={"only": ["m0"], "token": "sk-new"}).json()
    assert out["only"] == ["m0"] and "token" not in out
    assert any(p["id"] == "openrouter" for p in c.get("/api/providers").json()["providers"])
    assert oct((tmp_path / "h" / "devices.json").stat().st_mode & 0o777) == "0o600"


def test_anthropic_host_gets_its_own_headers(tmp_path):
    import httpx
    from fastapi.testclient import TestClient
    from monas.server import create_app
    seen = []

    def handler(req):
        seen.append(dict(req.headers))
        ok = req.headers.get("x-api-key") == "k" and req.headers.get("anthropic-version")
        return httpx.Response(200, json={"data": [{"id": "claude-x"}]}) if ok else httpx.Response(400, json={"error": "anthropic-version header is required"})

    c = TestClient(create_app(data_dir=tmp_path / "h", device_transport=httpx.MockTransport(handler)), base_url="http://127.0.0.1", client=("127.0.0.1", 1))
    r = c.post("/api/devices/test", json={"url": "https://api.anthropic.com/v1", "kind": "openai", "token": "k"}).json()
    assert r["ok"] and r["models"] == ["claude-x"]
    plain = c.post("/api/devices/test", json={"url": "https://other.example/v1", "kind": "openai", "token": "k"}).json()
    assert not plain["ok"]
    assert "x-api-key" not in seen[-1]  # the key is only sent as a header Anthropic asked for


def test_anthropic_workspace_header_is_sent_and_never_returned(tmp_path):
    import httpx
    from fastapi.testclient import TestClient
    from monas.server import create_app
    seen = []

    def handler(req):
        seen.append(dict(req.headers))
        if req.headers.get("anthropic-workspace-id") != "wrkspc_1":
            return httpx.Response(400, json={"error": {"message": "workspace id header must be included"}})
        return httpx.Response(200, json={"data": [{"id": "claude-x"}]})

    c = TestClient(create_app(data_dir=tmp_path / "h", device_transport=httpx.MockTransport(handler)), base_url="http://127.0.0.1", client=("127.0.0.1", 1))
    body = {"url": "https://api.anthropic.com/v1", "kind": "openai", "token": "k"}
    bad = c.post("/api/devices/test", json=body).json()
    assert not bad["ok"] and "workspace id header must be included" in bad["error"]
    good = c.post("/api/devices/test", json={**body, "workspace": "wrkspc_1"}).json()
    assert good["ok"]
    d = c.post("/api/devices", json={"name": "Anthropic", "cloud": True, "workspace": "wrkspc_1", **body}).json()
    assert d["state"] == "online" and "token" not in d


def all_models_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/api/v0/models":
        return httpx.Response(200, json={"data": [
            {"id": "qwen3-14b", "state": "not-loaded", "type": "llm"},
            {"id": "gemma-27b", "state": "loaded", "type": "llm"},
            {"id": "nomic-embed", "state": "not-loaded", "type": "embeddings"}]})
    if path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "gemma-27b"}]})  # only what is loaded
    return httpx.Response(404)


def test_models_not_loaded_still_listed_and_marked(tmp_path):
    c = mk(tmp_path, all_models_handler)
    for kind in ("lmstudio", "openai"):
        r = c.post("/api/devices/test", json={"url": "http://pc.ts:1234/v1", "kind": kind}).json()
        assert r["ok"] and set(r["models"]) == {"qwen3-14b", "gemma-27b"}, kind
        assert r["loaded"] == ["gemma-27b"], kind
    d = c.post("/api/devices", json={"name": "PC", "url": "http://pc.ts:1234", "kind": "lmstudio"}).json()
    assert set(d["models"]) == {"qwen3-14b", "gemma-27b"} and d["loaded"] == ["gemma-27b"]


def test_openai_server_without_native_list_still_works(tmp_path):
    def h(request):
        return httpx.Response(200, json={"data": [{"id": "a"}]}) if request.url.path == "/v1/models" else httpx.Response(404)
    c = mk(tmp_path, h)
    r = c.post("/api/devices/test", json={"url": "http://x.ts:9/v1", "kind": "openai"}).json()
    assert r["ok"] and r["models"] == ["a"] and r["loaded"] is None
