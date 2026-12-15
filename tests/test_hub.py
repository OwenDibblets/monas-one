import json
import os
import stat

import httpx
from fastapi.testclient import TestClient

from monas.hub import HubConfig, is_direct_loopback
from monas.server import create_app


def upstream_handler(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path.endswith("/models") and host == "down.ts":
            return httpx.Response(500)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": f"{host}-model"}]})
        if request.url.path.endswith("/api/status"):
            return httpx.Response(200, json={"model": "x"})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            seen.append((host, body, request.headers.get("authorization")))
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": f"from {host}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4}})
        return httpx.Response(404)
    return handler


def make_hub(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)), app.state, seen


def add(c, name, url, **kw):
    return c.post("/api/devices", json={"name": name, "url": url, "kind": "lmstudio", **kw}).json()


def ask(c, model="qwen4", headers=None, **extra):
    return c.post("/v1/chat/completions", headers=headers or {},
                  json={"model": model, "messages": [{"role": "user", "content": "hi"}], **extra})


def test_route_sends_request_to_the_device_and_renames_the_model(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    pc = add(c, "pc", "http://pc.ts:8080")
    assert c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc", "upstream_model": "strata-q4"}).status_code == 200
    r = ask(c)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "from pc.ts"
    host, body, _ = seen[0]
    assert body["model"] == "strata-q4" and body["messages"]
    assert pc["id"] in json.dumps(c.get("/api/hub").json())


def test_models_list_your_names_first_then_what_computers_report(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    assert c.get("/v1/models").json()["data"] == []
    add(c, "pc", "http://pc.ts:8080")
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["pc.ts-model"]  # found on its own
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["qwen4", "pc.ts-model"]


def test_failover_skips_offline_devices(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "dead", "http://down.ts:1")
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "dead"})
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    assert ask(c).json()["choices"][0]["message"]["content"] == "from pc.ts"


def test_all_offline_gives_503(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "dead", "http://down.ts:1")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "dead"})
    r = ask(c)
    assert r.status_code == 503 and r.json()["error"]["type"] == "unavailable"


def test_glob_match(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen", "match": "qwen4*", "device": "pc"})
    assert ask(c, model="qwen4-35b").status_code == 200 and seen


def test_local_only_channel_never_reaches_cloud(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    c.put("/api/hub/channels/mindcorpus", json={"local_only": True})
    r = ask(c, model="big", headers={"X-Monas-Channel": "mindcorpus"})
    assert r.status_code == 403 and not seen
    r = ask(c, model="big", channel="mindcorpus")
    assert r.status_code == 403 and not seen
    assert ask(c, model="big").status_code == 200  # other channels may use it
    assert "channel" not in seen[-1][1]  # never forwarded


def test_local_only_channel_falls_through_to_a_local_route(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    c.put("/api/hub/routes", json={"name": "big", "device": "pc"})
    c.put("/api/hub/channels/mindcorpus", json={"local_only": True})
    r = ask(c, model="big", headers={"X-Monas-Channel": "mindcorpus"})
    assert r.json()["choices"][0]["message"]["content"] == "from pc.ts"


def test_device_token_is_sent_and_never_listed(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    d = add(c, "pc", "http://pc.ts:8080", token="secret-1")
    assert "token" not in d and d["has_token"] is True
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    ask(c)
    assert seen[0][2] == "Bearer secret-1"
    assert "secret-1" not in json.dumps(c.get("/api/devices").json())
    path = tmp_path / "home" / "devices.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_route_to_unknown_device_is_rejected_and_removed_device_drops_routes(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    assert c.put("/api/hub/routes", json={"name": "a", "device": "nope"}).status_code == 400
    d = add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "a", "device": "pc"})
    c.delete(f"/api/devices/{d['id']}")
    assert c.get("/api/hub").json()["routes"] == []


def test_resolve_dry_run(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    c.put("/api/hub/channels/private", json={"local_only": True})
    ok = c.post("/api/hub/resolve", json={"model": "big"}).json()
    assert ok["device"] == "cloud" and ok["cloud"] is True
    blocked = c.post("/api/hub/resolve", json={"model": "big", "channel": "private"}).json()
    assert blocked["ok"] is False and blocked["status"] == 403
    assert c.post("/api/hub/resolve", json={"model": "other"}).json()["status"] == 404


def test_hub_config_persists(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    c.put("/api/hub/channels/gateway", json={"local_only": False})
    cfg = HubConfig(tmp_path / "home" / "hub.json")
    assert [r["name"] for r in cfg.routes] == ["qwen4"] and "gateway" in cfg.channels
    assert c.delete("/api/hub/channels/nope").status_code == 404
    assert c.delete("/api/hub/routes/nope").status_code == 404


# ------------------------------------------------------------------ auth

def test_token_guards_api_and_v1_but_not_health_or_ui(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    assert c.get("/v1/models").status_code == 200  # open until a token exists
    token = c.post("/api/hub/token/rotate", json={}).json()["token"]
    assert token.startswith("mo-")
    c = TestClient(c.app, base_url="http://testserver", client=("testclient", 5000))  # a remote client from here on
    assert c.get("/v1/models").status_code == 401
    assert c.get("/api/status").status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert c.get("/health").status_code == 200 and c.get("/").status_code == 200
    stored = (tmp_path / "home" / "hub.json").read_text()
    assert token not in stored and stat.S_IMODE(os.stat(tmp_path / "home" / "hub.json").st_mode) == 0o600
    assert c.delete("/api/hub/token", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert c.get("/v1/models").status_code == 200


def test_loopback_rules():
    assert is_direct_loopback("127.0.0.1", {}) is True
    assert is_direct_loopback("::1", {}) is True
    assert is_direct_loopback("100.64.0.9", {}) is False
    assert is_direct_loopback("127.0.0.1", {"X-Forwarded-For": "100.64.0.9"}) is False
    assert is_direct_loopback("127.0.0.1", {"Tailscale-User-Login": "a@b"}) is False
    assert is_direct_loopback("127.0.0.1", {"Forwarded": "for=1.2.3.4"}) is False


def test_loopback_client_skips_the_token(tmp_path):
    app = create_app(data_dir=tmp_path / "home")
    app.state.hub.rotate_token()
    local = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    assert local.get("/v1/models").status_code == 200
    assert local.get("/v1/models", headers={"X-Forwarded-For": "100.1.1.1"}).status_code == 401


# ------------------------------------------------------------ channel defaults

def test_channel_default_model_is_used_when_request_names_none(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4-fast", "device": "pc", "upstream_model": "m1"})
    r = c.put("/api/hub/channels/mindcorpus", json={"local_only": True, "model": "qwen4-fast"}).json()
    assert r == {"name": "mindcorpus", "local_only": True, "memory": False, "model": "qwen4-fast"}
    resp = c.post("/v1/chat/completions", headers={"X-Monas-Channel": "mindcorpus"},
                  json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 200 and seen[-1][1]["model"] == "m1"
    assert ask(c, model="default", channel="mindcorpus").status_code == 200 and seen[-1][1]["model"] == "m1"
    assert ask(c, model="other", channel="mindcorpus").status_code == 404  # an explicit model still wins
    assert len(seen) == 2


def test_channel_without_default_is_unchanged(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    c.put("/api/hub/channels/gateway", json={"local_only": False})
    assert c.get("/api/hub").json()["channels"] == [{"name": "gateway", "local_only": False, "memory": False}]
    assert ask(c, model="default", channel="gateway").status_code == 404  # nothing named 'default' and no channel model


# ------------------------------------------------- per-request local-only, device flags

def test_request_level_local_only_blocks_cloud(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    r = ask(c, model="big", headers={"X-Monas-Local-Only": "true"})
    assert r.status_code == 403 and "local-only" in r.json()["error"]["message"] and not seen
    r = ask(c, model="big", local_only=True)
    assert r.status_code == 403 and not seen
    assert ask(c, model="big").status_code == 200  # off by default
    assert "local_only" not in seen[-1][1]


def test_device_always_on_flag_and_patch(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    d = add(c, "pc", "http://pc.ts:8080", always_on=True)
    assert d["always_on"] is True
    other = add(c, "mbp", "http://mbp.ts:1240")
    assert other["always_on"] is False
    out = c.patch(f"/api/devices/{other['id']}", json={"always_on": True, "cloud": True}).json()
    assert out["always_on"] is True and out["cloud"] is True
    listed = {x["name"]: x for x in c.get("/api/devices").json()["devices"]}
    assert listed["mbp"]["always_on"] is True and "local" not in [x["id"] for x in listed.values()]
    assert c.patch("/api/devices/nope", json={"always_on": True}).status_code == 404


# ------------------------------------------------------------ tool calls and streaming

def raw_tool_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": [{"id": "m"}]})
    body = json.loads(request.content)
    if body.get("stream"):
        lines = ['data: {"choices":[{"delta":{"content":"<think>plan</think>hello"}}]}', "data: [DONE]"]
        return httpx.Response(200, content=("\n\n".join(lines) + "\n\n").encode(), headers={"content-type": "text/event-stream"})
    text = ("<tool_call>\n<function=terminal>\n<parameter=command>\ndf -h\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>")
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 5, "completion_tokens": 9}})


def test_raw_tool_calls_from_an_engine_come_out_structured(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(raw_tool_handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    tools = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
    r = ask(c, tools=tools).json()
    calls = r["choices"][0]["message"]["tool_calls"]
    assert r["choices"][0]["finish_reason"] == "tool_calls" and len(calls) == 2
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "df -h"}


def test_plain_stream_is_relayed_and_split_into_reasoning_and_content(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(raw_tool_handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    r = ask(c, stream=True)
    text = r.text
    assert '"reasoning_content": "plan"' in text and '"content": "hello"' in text and text.rstrip().endswith("[DONE]")
    m = c.get("/api/metrics").json()
    assert m["summary"]["requests"] == 1 and m["recent"][0]["device"] == "pc"
    assert any("via=pc" in e["msg"] or "stream" in e["msg"] for e in c.get("/api/logs").json()["entries"])


def test_missing_messages_is_a_400_and_root_serves_the_app(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc"})
    assert c.post("/v1/chat/completions", json={"model": "qwen4"}).status_code == 400
    page = c.get("/")
    assert page.status_code == 200 and "monas one" in page.text
    assert c.get("/ui/fonts/manrope-800.woff2").status_code == 200
    assert c.get("/ui/brand/mark-black.svg").status_code == 200
    assert c.get("/api/status").json()["devices"] == 1


# ------------------------------------------------------------------ tasks

def wait_for(c, task_id, want, tries=60):
    import time as _t

    for _ in range(tries):
        t = c.get(f"/api/tasks/{task_id}").json()
        if t["status"] == want:
            return t
        _t.sleep(0.05)
    return c.get(f"/api/tasks/{task_id}").json()


def test_task_runs_in_the_background_then_waits_for_review(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        c.put("/api/hub/routes", json={"name": "qwen4", "device": "pc", "upstream_model": "m1"})
        t = c.post("/api/tasks", json={"prompt": "Plan my week"}).json()
        assert t["status"] == "running" and t["title"] == "Plan my week"
        done = wait_for(c, t["id"], "ready")
        assert done["status"] == "ready" and done["summary"] == "from pc.ts"
        assert [m["role"] for m in done["messages"]] == ["user", "assistant"] and done["messages"][1]["device"] == "pc"
        assert seen[0][1]["model"] == "m1"  # no model named: the first model name was used
        assert c.patch(f"/api/tasks/{t['id']}", json={"status": "done"}).json()["status"] == "done"
        # replying reopens it and sends the whole thread
        c.post(f"/api/tasks/{t['id']}/reply", json={"content": "shorter"})
        wait_for(c, t["id"], "ready")
        assert [m["content"] for m in seen[-1][1]["messages"]] == ["Plan my week", "from pc.ts", "shorter"]
        listing = c.get("/api/tasks").json()["tasks"]
        assert listing[0]["id"] == t["id"] and "messages" not in listing[0] and listing[0]["steps"] == 4
        assert c.delete(f"/api/tasks/{t['id']}").json() == {"ok": True} and c.get("/api/tasks").json()["tasks"] == []


def test_task_in_a_local_only_channel_never_reaches_cloud(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "cloud", "http://cloud.ts", cloud=True)
        c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
        c.put("/api/hub/channels/mindcorpus", json={"local_only": True})
        t = c.post("/api/tasks", json={"prompt": "private", "model": "big", "channel": "mindcorpus"}).json()
        failed = wait_for(c, t["id"], "failed")
        assert failed["status"] == "failed" and "local-only" in failed["error"] and not seen


def test_task_input_errors_and_persistence(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        assert c.post("/api/tasks", json={"prompt": "  "}).status_code == 400
        assert c.get("/api/tasks/nope").status_code == 404 and c.delete("/api/tasks/nope").status_code == 404
        t = c.post("/api/tasks", json={"prompt": "no models set up"}).json()  # nothing to run it on
        assert wait_for(c, t["id"], "failed")["status"] == "failed"
        assert c.post(f"/api/tasks/{t['id']}/reply", json={"content": ""}).status_code == 400
        assert c.patch(f"/api/tasks/{t['id']}", json={"status": "bogus"}).status_code == 400
    path = tmp_path / "home" / "tasks.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    from monas.tasks import TaskStore

    store = TaskStore(path)
    store.create("left running")
    assert TaskStore(path).tasks[-1]["status"] == "failed"  # a restart cannot resume it


# ------------------------------------------------------------- models found automatically

def test_a_computers_own_models_work_with_no_setup(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    r = ask(c, model="pc.ts-model")
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "from pc.ts"
    assert seen[0][1]["model"] == "pc.ts-model"  # the engine gets its own name back, unchanged


def test_discovered_models_respect_local_only_and_remember_offline(tmp_path):
    state = {"up": True}

    def handler(request):
        if not state["up"]:
            raise httpx.ConnectError("down")
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "big-cloud"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "cloud", "http://cloud.ts", cloud=True)
    assert ask(c, model="big-cloud").status_code == 200
    assert ask(c, model="big-cloud", local_only=True).status_code == 403
    state["up"] = False
    app.state.router.forget()
    c.get("/api/devices")  # probe while it is down: the model list is remembered
    app.state.router.forget()
    r = ask(c, model="big-cloud")
    assert r.status_code == 503 and "offline" in r.json()["error"]["message"]
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["big-cloud"]


def test_task_with_no_model_uses_the_first_one_found(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        t = c.post("/api/tasks", json={"prompt": "hello"}).json()
        assert wait_for(c, t["id"], "ready")["status"] == "ready" and seen[0][1]["model"] == "pc.ts-model"
