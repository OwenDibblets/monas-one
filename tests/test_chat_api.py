import asyncio
import json
import os
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from monas.server import create_app
from tests.test_hub import add, upstream_handler

ID1, ID2, ID3 = "01JFX8Q4M2Z7K3N9V5T1B6C0D1", "01JFX8Q4M2Z7K3N9V5T1B6C0D2", "01JFX8Q4M2Z7K3N9V5T1B6C0D3"
REMOTE = dict(base_url="http://hub.tailnet.ts.net", client=("100.64.0.9", 5000))
ROUTES = [("GET", "/api/chat/changes"), ("GET", "/api/chat/events"), ("GET", "/api/chat/x/messages"),
          ("PUT", f"/api/chat/x/messages/{ID1}"), ("PATCH", f"/api/chat/x/messages/{ID1}"),
          ("POST", "/api/chat/x/clear"), ("POST", "/api/chat/import"), ("GET", "/api/prefs"), ("PUT", "/api/prefs")]


def hub(tmp_path, handler=None, **kw):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler or upstream_handler([])))
    kw.setdefault("base_url", "http://127.0.0.1")
    kw.setdefault("client", ("127.0.0.1", 5000))
    return TestClient(app, **kw), app


def put(c, mid, text="hi", ch="x", **kw):
    return c.put(f"/api/chat/{ch}/messages/{mid}", json={"role": "user", "content": text, **kw})


# ---- auth: everything inherits the guard
def test_every_chat_route_needs_the_token_once_one_is_set(tmp_path):
    c, app = hub(tmp_path, **REMOTE)
    token = app.state.hub.rotate_token()
    for method, path in ROUTES:
        assert c.request(method, path, json={}).status_code == 401, (method, path)
        assert c.request(method, path, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.request(method, path, json={}, headers={"Origin": "https://evil.example"}).status_code == 403, path
    ok = c.get("/api/chat/changes", headers={"Authorization": f"Bearer {token}"})
    assert ok.status_code == 200
    r = c.put(f"/api/chat/x/messages/{ID1}", json={"role": "user", "content": "a"}, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 201
    assert not c.get("/api/chat/x/messages").is_success  # still no anonymous reads of chats


def test_loopback_with_a_wrong_host_header_is_refused(tmp_path):
    c, _ = hub(tmp_path)
    assert c.get("/api/chat/changes", headers={"Host": "attacker.example"}).status_code == 403
    assert c.get("/api/prefs", headers={"Host": "attacker.example"}).status_code == 403


# ---- messages
def test_put_patch_and_read_back(tmp_path):
    c, _ = hub(tmp_path)
    r = put(c, ID1, "hello", device="iphone", ts=1765800000.1)
    assert r.status_code == 201
    body = r.json()
    assert body["rev"] == 1 and body["msg"]["id"] == ID1 and body["msg"]["seq"] == 1
    assert set(body["msg"]) >= {"id", "role", "content", "reasoning", "seq", "rev", "ts", "status", "sent", "seen", "tps",
                                "timings", "react", "error", "device", "deleted", "legacy", "channel"}
    assert put(c, ID1, "hello").status_code == 200 and put(c, ID1, "hello").json()["rev"] == 1
    r = c.patch(f"/api/chat/x/messages/{ID1}", json={"react": "up", "seen": True, "tps": 12.5})
    assert r.status_code == 200 and r.json()["msg"]["react"] == "up" and r.json()["rev"] == 2
    assert c.patch(f"/api/chat/x/messages/{ID2}", json={"seen": True}).status_code == 404
    assert c.patch(f"/api/chat/x/messages/{ID1}", json={"content": "x"}).status_code == 400
    assert c.patch(f"/api/chat/x/messages/{ID1}", json={}).status_code == 400
    assert c.put(f"/api/chat/x/messages/{ID1}", content=b"not json").status_code == 400
    assert c.put(f"/api/chat/x/messages/{ID1}", json=[1]).status_code == 400
    assert c.put("/api/chat/x/messages/bad", json={"role": "user"}).status_code == 400
    assert put(c, ID2, "two").status_code == 201
    got = c.get("/api/chat/x/messages").json()
    assert [m["id"] for m in got["msgs"]] == [ID1, ID2] and got["more"] is False
    assert c.get("/api/chat/x/messages?before_seq=2").json()["msgs"][0]["id"] == ID1
    assert c.get("/api/chat/x/messages?before_seq=abc").status_code == 400
    r = c.patch(f"/api/chat/x/messages/{ID1}", json={"deleted": True})
    assert r.json()["msg"]["deleted"] is True
    assert [m["id"] for m in c.get("/api/chat/x/messages").json()["msgs"]] == [ID2]
    assert put(c, ID1, "revive").json()["msg"]["deleted"] is True
    err = put(c, ID3, "x", role="nope")
    assert err.status_code == 400 and err.json()["error"]["type"] == "bad_request"


def test_changes_since_and_the_all_channel(tmp_path):
    c, _ = hub(tmp_path)
    put(c, ID1, "a", ch="x")
    c.put(f"/api/chat/_all/messages/{ID2}", json={"role": "user", "content": "b"})
    out = c.get("/api/chat/changes?since=0").json()
    assert out["rev"] == 2 and out["more"] is False and out["prefs"] == {"rev": 0, "values": {}}
    assert {(m["channel"], m["id"]) for m in out["msgs"]} == {("x", ID1), ("_all", ID2)}
    assert [m["id"] for m in c.get("/api/chat/changes?since=1").json()["msgs"]] == [ID2]
    assert c.get("/api/chat/changes?since=2").json()["msgs"] == []
    assert c.get("/api/chat/changes?since=-1").status_code == 400
    assert c.get("/api/chat/changes?since=x").status_code == 400
    assert len(c.get("/api/chat/changes?limit=1").json()["msgs"]) == 1
    cl = c.post("/api/chat/x/clear").json()
    assert cl == {"rev": 3, "cleared": 1}
    gone = c.get("/api/chat/changes?since=2").json()["msgs"]
    assert gone[0]["id"] == ID1 and gone[0]["deleted"] is True


def test_limits_return_413(tmp_path):
    c, _ = hub(tmp_path)
    assert put(c, ID1, "a" * (256 * 1024 + 1)).status_code == 413
    big = c.put(f"/api/chat/x/messages/{ID1}", content=b'{"role":"user","content":"' + b"a" * (1024 * 1024) + b'"}')
    assert big.status_code == 413 and big.json()["error"]["type"] == "too_large"
    chunked = c.post("/api/chat/import", content=iter([b"x" * 600000, b"y" * 600000]))
    assert chunked.status_code == 413
    assert c.put("/api/prefs", json={"model": "x" * 9000}).status_code == 413
    assert put(c, ID1, "ok").status_code == 201


def test_import_route(tmp_path):
    c, _ = hub(tmp_path)
    thread = [{"role": "user", "content": "hi", "sent": True, "seen": False}, {"role": "assistant", "content": "yo", "tps": 3.1}]
    r = c.post("/api/chat/import", json={"device": "iphone", "threads": {"x": thread, "": thread[:1]}})
    assert r.status_code == 200 and r.json() == {"imported": 3, "skipped": 0, "rev": 3}
    again = c.post("/api/chat/import", json={"device": "mac", "threads": {"x": thread}}).json()
    assert again["imported"] == 0 and again["skipped"] == 2
    msgs = c.get("/api/chat/x/messages").json()["msgs"]
    assert [m["content"] for m in msgs] == ["hi", "yo"] and msgs[0]["legacy"] and msgs[1]["tps"] == 3.1
    assert c.post("/api/chat/import", json={"threads": []}).status_code == 400
    assert c.post("/api/chat/import", json={"threads": {"x": "no"}}).status_code == 400
    assert c.post("/api/chat/import", json={"device": 5, "threads": {}}).status_code == 400


def test_prefs_routes(tmp_path):
    c, _ = hub(tmp_path)
    assert c.get("/api/prefs").json() == {"rev": 0, "values": {}}
    out = c.put("/api/prefs", json={"model": "qwen3"}).json()
    assert out == {"rev": 1, "values": {"model": {"v": "qwen3", "rev": 1}}}
    assert c.put("/api/prefs", json={"think": "1", "local": "0"}).json()["rev"] == 3
    for bad in ({"channel": "x"}, {"wi": "1"}, {"token": "secret"}, {"model": ["a"]}):
        assert c.put("/api/prefs", json=bad).status_code == 400, bad
    assert c.get("/api/prefs").json()["values"]["model"]["v"] == "qwen3"
    assert c.get("/api/chat/changes?since=0").json()["prefs"]["rev"] == 3
    assert "secret" not in json.dumps(c.get("/api/prefs").json())
    c2 = TestClient(create_app(data_dir=tmp_path / "home"), base_url="http://127.0.0.1", client=("127.0.0.1", 1))
    assert c2.get("/api/prefs").json()["rev"] == 3  # stored on disk


def test_data_folder_is_private(tmp_path):
    c, _ = hub(tmp_path)
    put(c, ID1)
    c.put("/api/prefs", json={"model": "m"})
    root = tmp_path / "home" / "chat"
    assert root.is_dir() and (root / "x.jsonl").is_file() and (root / "meta.json").is_file()
    if os.name != "nt":
        assert oct(root.stat().st_mode & 0o777) == "0o700"
        assert all(oct(f.stat().st_mode & 0o777) == "0o600" for f in root.iterdir())


# ---- raw ASGI client: lets a test hold a stream open and then hang up
class Conn:
    def __init__(self, app, method, path, body=b"", headers=None, client=("127.0.0.1", 5000)):
        hdrs = {"host": "127.0.0.1", **{k.lower(): v for k, v in (headers or {}).items()}}
        if body:
            hdrs.setdefault("content-type", "application/json")
        self.scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": method,
                      "path": path.split("?")[0], "raw_path": path.split("?")[0].encode(), "query_string": path.partition("?")[2].encode(),
                      "headers": [(k.encode(), v.encode()) for k, v in hdrs.items()], "client": client, "server": ("127.0.0.1", 1250),
                      "scheme": "http", "root_path": ""}
        self.body, self.sent_body, self.hangup = body, False, asyncio.Event()
        self.status, self.headers, self.chunks, self.done = None, {}, [], asyncio.Event()
        self.task = asyncio.get_running_loop().create_task(app(self.scope, self.receive, self.send))
        self.task.add_done_callback(lambda _t: self.done.set())

    async def receive(self):
        if not self.sent_body:
            self.sent_body = True
            return {"type": "http.request", "body": self.body, "more_body": False}
        await self.hangup.wait()
        return {"type": "http.disconnect"}

    async def send(self, msg):
        if msg["type"] == "http.response.start":
            self.status = msg["status"]
            self.headers = {k.decode().lower(): v.decode() for k, v in msg["headers"]}
        elif msg["type"] == "http.response.body" and msg.get("body"):
            self.chunks.append(msg["body"].decode())

    @property
    def text(self):
        return "".join(self.chunks)

    async def until(self, needle, timeout=3.0):
        end = time.monotonic() + timeout
        while needle not in self.text:
            assert time.monotonic() < end, f"never saw {needle!r} in {self.text!r}"
            await asyncio.sleep(0.01)

    async def finish(self, timeout=3.0):
        await asyncio.wait_for(self.done.wait(), timeout)
        return self


async def call(app, method, path, payload=None, headers=None):
    conn = Conn(app, method, path, json.dumps(payload).encode() if payload is not None else b"", headers)
    await conn.finish()
    return conn


def run(coro):
    return asyncio.run(coro)


def test_event_stream_headers_replay_and_live_events(tmp_path):
    _, app = hub(tmp_path)

    async def scenario():
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "one"})
        sse = Conn(app, "GET", "/api/chat/events?since=0")
        await sse.until("event: msg")
        assert sse.status == 200 and sse.headers["content-type"].startswith("text/event-stream")
        assert sse.headers["cache-control"] == "no-cache" and sse.headers["x-accel-buffering"] == "no"
        assert sse.text.startswith(": hello") and "id: 1\nevent: msg\ndata: " in sse.text
        await call(app, "PUT", f"/api/chat/x/messages/{ID2}", {"role": "user", "content": "two"})
        await call(app, "PUT", "/api/prefs", {"model": "q"})
        await sse.until("event: prefs")
        assert "id: 2\nevent: msg" in sse.text and '"content":"two"' in sse.text
        sse.hangup.set()
        await sse.finish()
        assert not app.state.chats.subs

    run(scenario())


def test_event_stream_last_event_id_heartbeat_and_auth(tmp_path):
    _, app = hub(tmp_path)
    app.state.chats.heartbeat = 0.05

    async def scenario():
        for mid in (ID1, ID2):
            await call(app, "PUT", f"/api/chat/x/messages/{mid}", {"role": "user", "content": mid})
        sse = Conn(app, "GET", "/api/chat/events", headers={"Last-Event-ID": "1"})
        await sse.until(": hb")
        assert f'"id":"{ID2}"' in sse.text and f'"id":"{ID1}"' not in sse.text
        sse.hangup.set()
        await sse.finish()
        app.state.hub.rotate_token()
        denied = await call(app, "GET", "/api/chat/events", headers={"x-forwarded-for": "100.64.0.9"})
        assert denied.status == 401
        remote = Conn(app, "GET", "/api/chat/events", client=("100.64.0.9", 1), headers={"host": "hub.tailnet.ts.net"})
        await remote.finish()
        assert remote.status == 401

    run(scenario())


# ---- hub-owned generation
def stream_upstream(pieces, gate):
    """An upstream whose reply streams `pieces`, one per step, and waits for `gate` before the last one."""
    base = upstream_handler([])

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i, text in enumerate(pieces):
                if i == len(pieces) - 1:
                    while not gate["open"]:
                        await asyncio.sleep(0.005)
                chunk = {"choices": [{"delta": {"content": text}}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                await asyncio.sleep(0.005)
            yield b'data: {"usage":{"prompt_tokens":3,"completion_tokens":9},"choices":[]}\n\n'
            yield b"data: [DONE]\n\n"

    def handler(request):
        if request.url.path.endswith("/chat/completions") and json.loads(request.content).get("stream"):
            return httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})
        return base(request)
    return handler


async def set_up(app, client_ip=("127.0.0.1", 5000)):
    out = await call(app, "POST", "/api/devices", {"name": "pc", "url": "http://pc.ts:8080", "kind": "lmstudio"})
    assert out.status == 200
    out = await call(app, "PUT", "/api/hub/routes", {"name": "big", "device": "pc"})
    assert out.status == 200


GEN_HEADERS = {"X-Monas-Thread": "x", "X-Monas-Msg": ID2}
REQ = {"model": "big", "stream": True, "messages": [{"role": "user", "content": "hi"}]}


def test_reply_is_written_by_the_hub_and_survives_the_client_hanging_up(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["Hel", "lo ", "there", "!"], gate))
    app.state.chats.flush_every = 0.0

    async def scenario():
        await set_up(app)
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        viewer = Conn(app, "GET", "/api/chat/events?since=0")
        await viewer.until("event: msg")
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await phone.until("Hel")
        await viewer.until('"s":"Hel"')               # another device watches the reply stream in
        assert '"status":"streaming"' in viewer.text
        phone.hangup.set()                             # iOS suspends the page: the connection dies mid-reply
        await phone.finish()
        mid = app.state.chats.get("x", ID2)
        assert mid["status"] == "streaming" and mid["content"].startswith("Hel")
        gate["open"] = True                            # the engine keeps going
        await viewer.until('"content":"Hello there!"')
        await asyncio.sleep(0.05)
        m = app.state.chats.get("x", ID2)
        assert m["content"] == "Hello there!" and m["status"] == "done" and m["role"] == "assistant" and m["seq"] == 2
        assert m["device"] == "pc" and m["timings"]["completion_tokens"] >= 1 and m["error"] is None
        assert f'"id":"{ID2}","k":"content","at":3,"s":"lo "' in viewer.text
        got = await call(app, "GET", "/api/chat/x/messages")
        assert [x["content"] for x in json.loads(got.text)["msgs"]] == ["hi", "Hello there!"]
        viewer.hangup.set()
        await viewer.finish()

    run(scenario())
    assert json.loads((tmp_path / "home" / "chat" / "x.jsonl").read_text().splitlines()[-1])["status"] == "done"


def test_a_connected_client_gets_the_normal_stream_too(tmp_path):
    gate = {"open": True}
    _, app = hub(tmp_path, stream_upstream(["a", "b", "c"], gate))

    async def scenario():
        await set_up(app)
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await conn.finish()
        return conn

    conn = run(scenario())
    events = [json.loads(l[6:]) for l in conn.text.splitlines() if l.startswith("data: {")]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == "abc"
    assert events[-1]["choices"][0]["finish_reason"] == "stop" and events[-1]["timings"]["completion_tokens"] == 9
    assert conn.text.rstrip().endswith("data: [DONE]")
    assert app.state.chats.get("x", ID2)["content"] == "abc"


def test_without_the_headers_nothing_is_stored(tmp_path):
    gate = {"open": True}
    _, app = hub(tmp_path, stream_upstream(["a", "b"], gate))

    async def scenario():
        await set_up(app)
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode())
        await conn.finish()
        half = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), {"X-Monas-Thread": "x"})
        await half.finish()
        return conn, half

    conn, half = run(scenario())
    assert "data: [DONE]" in conn.text and "data: [DONE]" in half.text
    assert app.state.chats.changes(0)["msgs"] == []


def test_bad_generation_headers_are_refused_before_anything_is_stored(tmp_path):
    _, app = hub(tmp_path, stream_upstream(["a"], {"open": True}))

    async def scenario():
        await set_up(app)
        bad = await call(app, "POST", "/v1/chat/completions", REQ, {"X-Monas-Thread": "x", "X-Monas-Msg": "no"})
        user_msg = await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "q"})
        clash = await call(app, "POST", "/v1/chat/completions", REQ, {"X-Monas-Thread": "x", "X-Monas-Msg": ID1})
        return bad, clash

    bad, clash = run(scenario())
    assert bad.status == 400 and clash.status == 400
    assert app.state.chats.get("x", ID1)["content"] == "q"


def test_an_upstream_failure_marks_the_reply_failed_and_keeps_partial_text(tmp_path):
    base = upstream_handler([])

    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
            raise httpx.ReadError("boom")

    def handler(request):
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, stream=Broken())
        return base(request)

    _, app = hub(tmp_path, handler)

    async def scenario():
        await set_up(app)
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await conn.finish()

    run(scenario())
    m = app.state.chats.get("x", ID2)
    assert m["status"] == "failed" and m["content"].startswith("part") and "stopped answering" in m["error"]


def test_local_only_and_unroutable_requests_still_refuse_and_store_nothing(tmp_path):
    _, app = hub(tmp_path, stream_upstream(["a"], {"open": True}))

    async def scenario():
        await set_up(app)
        await call(app, "POST", "/api/devices", {"name": "cloud", "url": "http://cloud.ts", "kind": "lmstudio", "cloud": True})
        await call(app, "PUT", "/api/hub/routes", {"name": "cl", "device": "cloud"})
        await call(app, "PUT", "/api/hub/channels/secret", {"local_only": True})
        h = {**GEN_HEADERS, "X-Monas-Channel": "secret"}
        r1 = await call(app, "POST", "/v1/chat/completions", {**REQ, "model": "cl"}, h)
        r2 = await call(app, "POST", "/v1/chat/completions", {**REQ, "model": "nope-model"}, GEN_HEADERS)
        return r1, r2

    r1, r2 = run(scenario())
    assert r1.status == 403 and r2.status in (404, 503)
    assert app.state.chats.get("x", ID2) is None


def test_restart_marks_a_streaming_reply_failed(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["one ", "two"], gate))

    async def scenario():
        await set_up(app)
        conn = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await conn.until("one")
        assert app.state.chats.get("x", ID2)["status"] == "streaming"
        # the process dies here: nothing is closed or finished, and the files are left as they are
        return conn

    conn = run(scenario())  # asyncio.run cancels the detached task as the loop shuts down
    first = app.state.chats.get("x", ID2)
    assert first["status"] == "failed"
    # simulate a hard kill: put back a streaming line, then start the hub again
    path = tmp_path / "home" / "chat" / "x.jsonl"
    rec = json.loads(path.read_text().splitlines()[-1])
    rec.update(status="streaming", error=None, rev=rec["rev"] + 1)
    path.write_text(path.read_text() + json.dumps(rec) + "\n")
    app2 = create_app(data_dir=tmp_path / "home")
    m = app2.state.chats.get("x", ID2)
    assert m["status"] == "failed" and "restarted" in m["error"] and m["content"].startswith("one")
    assert app2.state.chats.rev > rec["rev"]
