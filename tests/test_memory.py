import json
import sys
import textwrap

import httpx
from fastapi.testclient import TestClient

from monas import memory as M
from monas.server import create_app
from tests.test_hub import add, upstream_handler, wait_for

SCRIPT = textwrap.dedent('''
    import json, sys, time
    mode = sys.argv[1]
    q = json.load(sys.stdin)["query"]
    if mode == "ok":
        print(json.dumps({"snippets": [{"text": "Owen likes Latin", "source": "profile"}, {"text": "second note"}]}))
    elif mode == "echo":
        print(json.dumps({"snippets": [{"text": "Q=" + q}]}))
    elif mode == "sleep":
        time.sleep(30)
    elif mode == "badjson":
        print('{"snippets": [')
    elif mode == "text":
        print("first line\\n\\nsecond line")
    elif mode == "empty":
        print(json.dumps({"snippets": []}))
    elif mode == "fail":
        sys.exit(3)
    elif mode == "many":
        print(json.dumps({"snippets": [{"text": "x" * 300} for _ in range(10)]}))
''')


def cfg(tmp_path, mode, **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "fake_mem.py"
    script.write_text(SCRIPT)
    return {"command": [sys.executable, str(script), mode], **kw}


def setup(tmp_path, mode="ok", **kw):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    assert c.put("/api/hub/memory", json=cfg(tmp_path, mode, **kw)).status_code == 200
    add(c, "pc", "http://pc.ts:8080")
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "local", "device": "pc"})
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    assert c.put("/api/hub/channels/brain", json={"memory": True}).json() == {
        "name": "brain", "local_only": True, "memory": True}
    return c, app, seen


def chat(c, model="local", channel="brain", **extra):
    return c.post("/v1/chat/completions", headers={"X-Monas-Channel": channel} if channel else {},
                  json={"model": model, "messages": [{"role": "user", "content": "what do I study?"}], **extra})


# ---- pure pieces
def test_parse_and_shape():
    assert M.parse_output('{"snippets":[{"text":"a","source":"s"},"b",{"nope":1}]}') == [("a", "s"), ("b", "")]
    assert M.parse_output("one\n\n two \n") == [("one", ""), ("two", "")]
    assert M.parse_output("{broken") is None and M.parse_output('{"other": 1}') is None
    assert M.parse_output("") == []
    rows = [("x" * 50, "")] * 10
    assert len(M.shape(rows, 3, 1000)) == 3
    out = M.shape(rows, 10, 120)
    assert sum(len(s) for s in out) <= 120
    assert M.last_user_text([{"role": "user", "content": "a" * 900}]) == "a" * 500
    assert M.last_user_text([{"role": "user", "content": [{"type": "text", "text": "hi"}]}, {"role": "assistant", "content": "x"}]) == "hi"


def test_memory_config_validation_and_guard(tmp_path):
    c, app, _ = setup(tmp_path)
    for bad in ({}, {"command": []}, {"command": "ssh host"}, {"command": ["ok", 3]}, {"command": ["ok", ""]},
                {"command": ["x"], "timeout": "soon"}):
        assert c.put("/api/hub/memory", json=bad).status_code == 400, bad
    got = c.put("/api/hub/memory", json={"command": ["ssh", "u@h", "search"], "timeout": 60, "max_snippets": 0}).json()
    assert got == {"command": ["ssh", "u@h", "search"], "timeout": 60.0, "max_snippets": 1, "max_chars": 2000}
    assert c.get("/api/hub/memory").json()["command"] == ["ssh", "u@h", "search"]
    fwd = {"X-Forwarded-For": "100.1.1.1"}  # not the local window and no token set
    assert c.get("/api/hub/memory", headers=fwd).status_code == 403
    assert c.put("/api/hub/memory", json=cfg(tmp_path, "ok"), headers=fwd).status_code == 403
    assert c.get("/api/hub/memory/test", headers=fwd).status_code == 403
    # persisted with the hub config
    assert json.loads((tmp_path / "home" / "hub.json").read_text())["memory"]["command"][0] == "ssh"


def test_memory_channel_forces_local_only(tmp_path):
    c, app, _ = setup(tmp_path)
    r = c.put("/api/hub/channels/other", json={"memory": True, "local_only": False}).json()
    assert r["local_only"] is True and r["memory"] is True
    assert c.put("/api/hub/channels/plain", json={}).json()["memory"] is False
    # toggling local_only without mentioning memory keeps memory (and so local-only)
    assert c.put("/api/hub/channels/brain", json={"local_only": False}).json() == {
        "name": "brain", "local_only": True, "memory": True}


# ---- request path
def test_notes_are_injected_and_marked_used(tmp_path):
    c, app, seen = setup(tmp_path)
    r = chat(c)
    assert r.status_code == 200 and r.headers["x-monas-memory"] == "used"
    msgs = seen[-1][1]["messages"]
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith("Notes from the user's memory (may be incomplete")
    assert "- Owen likes Latin (profile)" in msgs[0]["content"] and "- second note" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "what do I study?"} and len(msgs) == 2


def test_query_is_the_last_user_message_cut_to_500(tmp_path):
    c, app, seen = setup(tmp_path, "echo")
    c.post("/v1/chat/completions", headers={"X-Monas-Channel": "brain"}, json={"model": "local", "messages": [
        {"role": "user", "content": "first"}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": "z" * 800}]})
    assert seen[-1][1]["messages"][0]["content"].endswith("- Q=" + "z" * 500)


def test_limits_apply(tmp_path):
    c, app, seen = setup(tmp_path, "many", max_snippets=2, max_chars=400)
    chat(c)
    note = seen[-1][1]["messages"][0]["content"]
    assert note.count("\n- ") == 2 and len(note.split("\n", 1)[1]) <= 400 + 10


def test_timeout_is_killed_and_request_continues_locally(tmp_path):
    c, app, seen = setup(tmp_path, "sleep", timeout=1)
    r = chat(c)
    assert r.status_code == 200 and r.headers["x-monas-memory"] == "unavailable"
    assert len(seen[-1][1]["messages"]) == 1 and seen[-1][0] == "pc.ts"
    res = c.get("/api/hub/memory/test").json()
    assert res["ok"] is False and "timed out" in res["error"] and res["ms"] < 5000


def test_bad_json_failure_and_missing_command_are_unavailable(tmp_path):
    for mode in ("badjson", "fail"):
        c, app, seen = setup(tmp_path / mode, mode)
        r = chat(c)
        assert r.status_code == 200 and r.headers["x-monas-memory"] == "unavailable" and len(seen[-1][1]["messages"]) == 1
    c.put("/api/hub/memory", json={"command": ["/no/such/binary-xyz"]})
    r = chat(c)
    assert r.status_code == 200 and r.headers["x-monas-memory"] == "unavailable"


def test_plain_text_fallback_and_empty(tmp_path):
    c, app, seen = setup(tmp_path, "text")
    assert chat(c).headers["x-monas-memory"] == "used"
    note = seen[-1][1]["messages"][0]["content"]
    assert "- first line\n- second line" in note
    c.put("/api/hub/memory", json=cfg(tmp_path, "empty"))
    r = chat(c)
    assert r.headers["x-monas-memory"] == "none" and len(seen[-1][1]["messages"]) == 1


def test_no_header_or_lookup_on_ordinary_channels(tmp_path):
    c, app, seen = setup(tmp_path)
    assert "x-monas-memory" not in chat(c, channel=None).headers
    assert "x-monas-memory" not in chat(c, channel="unknown").headers
    assert len(seen[-1][1]["messages"]) == 1


def test_memory_channel_is_forced_local_even_for_a_cloud_only_route(tmp_path):
    c, app, seen = setup(tmp_path)
    n = len(seen)
    r = chat(c, model="big")
    assert r.status_code == 403 and len(seen) == n
    # channel names match without regard to case
    assert chat(c, model="big", channel="BRAIN").status_code == 403
    # a hub-level memory channel with no explicit local_only flag set on the request
    assert chat(c, model="local", channel=" Brain ").headers["x-monas-memory"] == "used"


def test_streaming_path_has_the_header_and_notes(tmp_path):
    seen = []

    def h(req):
        if req.url.path.endswith("/chat/completions"):
            seen.append(json.loads(req.content))
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"hey"}}]}\n\ndata: [DONE]\n\n')
        return upstream_handler([])(req)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(h))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    c.put("/api/hub/memory", json=cfg(tmp_path, "ok"))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/channels/brain", json={"memory": True})
    r = chat(c, model="pc.ts-model", stream=True)
    assert r.status_code == 200 and r.headers["x-monas-memory"] == "used" and "hey" in r.text
    assert seen[-1]["messages"][0]["role"] == "system"
    c.put("/api/hub/memory", json=cfg(tmp_path, "fail"))
    r = chat(c, model="pc.ts-model", stream=True)
    assert r.headers["x-monas-memory"] == "unavailable" and "hey" in r.text
    # tools make the reply buffered; the header and notes still apply
    r = chat(c, model="pc.ts-model", stream=True, tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
    assert r.headers["x-monas-memory"] == "unavailable"


def test_task_path_injects_notes_stays_local_and_stores_none(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        c.put("/api/hub/memory", json=cfg(tmp_path, "ok"))
        add(c, "pc", "http://pc.ts:8080")
        add(c, "cloud", "http://cloud.ts", cloud=True)
        c.put("/api/hub/routes", json={"name": "local", "device": "pc"})
        c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
        c.put("/api/hub/channels/brain", json={"memory": True})
        t = c.post("/api/tasks", json={"prompt": "plan my week", "model": "local", "channel": "brain"}).json()
        done = wait_for(c, t["id"], "ready")
        assert done["status"] == "ready"
        sent = seen[-1][1]["messages"]
        assert sent[0]["role"] == "system" and "Owen likes Latin" in sent[0]["content"]
        # a cloud-only model on a memory channel is refused even though the task did not ask for local_only
        bad = c.post("/api/tasks", json={"prompt": "secret", "model": "big", "channel": "brain"}).json()
        failed = wait_for(c, bad["id"], "failed")
        assert failed["status"] == "failed" and "local-only" in failed["error"]
        assert all(h != "cloud.ts" for h, *_ in seen)
    stored = (tmp_path / "home" / "tasks.json").read_text()
    assert "Owen likes Latin" not in stored and "second note" not in stored and "Notes from the user" not in stored
    logs = json.dumps(app.state.logs.since(0))
    assert "Owen likes Latin" not in logs and "plan my week" not in logs


def test_memory_test_endpoint_never_returns_snippet_text(tmp_path):
    c, app, _ = setup(tmp_path)
    r = c.get("/api/hub/memory/test")
    assert r.json()["ok"] is True and r.json()["count"] == 2 and isinstance(r.json()["ms"], int)
    assert "Latin" not in r.text and "snippet" not in r.text
    c.put("/api/hub/memory", json=cfg(tmp_path, "badjson"))
    r = c.get("/api/hub/memory/test").json()
    assert r["ok"] is False and r["count"] == 0 and "valid JSON" in r["error"]


def test_logs_do_not_contain_query_or_notes(tmp_path):
    c, app, _ = setup(tmp_path)
    chat(c)
    dump = json.dumps(c.get("/api/logs").json())
    assert "what do I study" not in dump and "Owen likes Latin" not in dump
