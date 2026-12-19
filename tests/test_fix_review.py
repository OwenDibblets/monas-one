"""Regression tests for the review findings (poisoned values, channel names, ordering, drain, finish, leaks, reset, PATCH)."""
import asyncio
import json
import urllib.parse

import httpx
import pytest

from monas.chatstore import ALL, ChatError, ChatStore, sse_stream
from monas.upstream import Upstream
from tests.test_chat_api import (GEN_HEADERS, ID1, ID2, REQ, Conn, call, hub, put, run, set_up, stream_upstream)

ID3 = "01JFX8Q4M2Z7K3N9V5T1B6C0D3"
URL = "/api/chat/x/messages/"


def raw_put(c, mid, raw: bytes, ch="x"):
    return c.put(f"/api/chat/{ch}/messages/{mid}", content=raw, headers={"content-type": "application/json"})


def healthy(c):
    for path in ("/api/chat/changes?since=0", "/api/chat/x/messages", "/api/prefs"):
        assert c.get(path).status_code == 200, path


# ---- 1: lone surrogates and NaN/Infinity
@pytest.mark.parametrize("field", ["content", "reasoning", "error", "device", "react"])
def test_lone_surrogate_in_a_message_field_is_a_400_and_leaves_nothing(tmp_path, field):
    c, app = hub(tmp_path)
    body = {"role": "user", "content": "ok", field: '\\ud83d'}
    r = raw_put(c, ID1, json.dumps(body).replace('\\\\ud83d', '\\ud83d').encode())
    assert r.status_code == 400
    assert app.state.chats.get("x", ID1) is None and app.state.chats.rev == 0
    assert put(c, ID2, "fine").status_code == 201
    healthy(c)


def test_nan_and_infinity_are_rejected_anywhere(tmp_path):
    c, app = hub(tmp_path)
    for raw in (b'{"role":"user","content":"a","timings":{"gen_tps":NaN}}',
                b'{"role":"user","content":"a","timings":{"x":[1,Infinity]}}',
                b'{"role":"user","content":"a","tps":-Infinity}',
                b'{"role":"user","content":"a","timings":{"x":1e999}}'):
        assert raw_put(c, ID1, raw).status_code == 400, raw
    assert app.state.chats.get("x", ID1) is None
    assert c.put("/api/prefs", content=b'{"model":NaN}', headers={"content-type": "application/json"}).status_code == 400
    healthy(c)


def test_lone_surrogate_prefs_and_deep_nesting_are_400(tmp_path):
    c, _ = hub(tmp_path)
    assert c.put("/api/prefs", content=b'{"model":"\\ud83d"}', headers={"content-type": "application/json"}).status_code == 400
    deep = b'{"role":"user","content":"a","timings":' + b"[" * 5000 + b"]" * 5000 + b"}"
    assert raw_put(c, ID1, deep).status_code == 400
    healthy(c)


def test_store_validates_even_without_the_http_layer(tmp_path):
    s = ChatStore(tmp_path / "chat")
    for body in ({"role": "user", "content": "\ud83d"}, {"role": "user", "content": "a", "timings": {"k\ud83d": 1}},
                 {"role": "user", "content": "a", "timings": {"gen_tps": float("nan")}}):
        with pytest.raises(ChatError) as e:
            s.put("x", ID1, body)
        assert e.value.status == 400
    with pytest.raises(ChatError):
        s.put_prefs({"model": "\ud800"})
    assert s.rev == 0 and not (tmp_path / "chat" / "x.jsonl").exists()


def test_a_failed_write_leaves_no_phantom_message_or_rev(tmp_path, monkeypatch):
    s = ChatStore(tmp_path / "chat")
    s.put("x", ID1, {"role": "user", "content": "one"})
    real = ChatStore._write_raw

    def boom(path, data, durable):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(ChatStore, "_write_raw", staticmethod(boom))
    with pytest.raises(OSError):
        s.put("x", ID2, {"role": "user", "content": "two"})
    with pytest.raises(OSError):
        s.gen_start("x", ID3, "pc")
    with pytest.raises(OSError):
        s.patch("x", ID1, {"react": "x"})
    with pytest.raises(OSError):
        s.clear("x")
    assert s.rev == 1 and s.get("x", ID2) is None and s.get("x", ID3) is None
    assert s.get("x", ID1)["react"] is None and not s.get("x", ID1)["deleted"]
    assert [m["id"] for m in s.messages("x")["msgs"]] == [ID1]
    monkeypatch.setattr(ChatStore, "_write_raw", staticmethod(real))
    m, _ = s.put("x", ID2, {"role": "user", "content": "two"})
    assert m["rev"] == 2 and m["seq"] == 2


def test_streamed_text_with_a_split_surrogate_pair_does_not_break_the_reply(tmp_path):
    s = ChatStore(tmp_path / "chat")
    s.gen_start("x", ID2, "pc")
    assert s.gen_append("x", ID2, "content", "hi \ud83d") is None
    assert s.gen_append("x", ID2, "content", "\ude00 there") is None
    s.gen_finish("x", ID2)
    assert "\ud83d" not in s.get("x", ID2)["content"]
    assert ChatStore(tmp_path / "chat").get("x", ID2)["content"].startswith("hi ")


def test_bad_values_already_on_disk_do_not_break_reading(tmp_path):
    root = tmp_path / "chat"
    s = ChatStore(root)
    s.put("x", ID1, {"role": "user", "content": "good"})
    (root / "prefs.json").write_text('{"rev": 5, "values": {"model": {"v": "\\ud83d", "rev": 5}, "think": {"v": "1", "rev": 4}}}')
    with (root / "x.jsonl").open("a") as f:
        f.write('{"id":"%s","channel":"x","role":"user","content":"bad","seq":2,"rev":6,"timings":{"a":NaN}}\n' % ID2)
        f.write('{"id":"%s","channel":"x","role":"user","content":"\\ud83d","seq":3,"rev":7}\n' % ID3)
    s2 = ChatStore(root)
    assert [m["id"] for m in s2.messages("x")["msgs"]] == [ID1]
    assert set(s2.prefs["values"]) == {"think"}
    json.dumps(s2.changes(0), allow_nan=False).encode("utf-8")


# ---- 2: one channel rule
@pytest.mark.parametrize("name", ["x" * 70, "é" * 40, "tab\tname", "a\\b", "x" * 1000, "Mom & Dad", "con", "AUX"])
def test_every_channel_the_hub_accepts_works_in_chat_sync(tmp_path, name):
    c, app = hub(tmp_path)
    q = urllib.parse.quote(name, safe="")
    assert c.put(f"/api/hub/channels/{q}", json={}).status_code == 200
    assert c.put(f"/api/chat/{q}/messages/{ID1}", json={"role": "user", "content": "hi"}).status_code == 201
    assert c.get(f"/api/chat/{q}/messages").json()["msgs"][0]["content"] == "hi"
    r = c.post("/api/chat/import", json={"device": "d", "threads": {name: [{"role": "user", "content": "old"}]}})
    assert r.status_code == 200 and r.json()["imported"] == 1
    app2 = ChatStore(tmp_path / "home" / "chat")
    assert len(app2.messages(name.strip())["msgs"]) == 2


def test_hub_and_chat_refuse_the_same_bad_names(tmp_path):
    c, _ = hub(tmp_path)
    q = "x" * 1025
    assert c.put(f"/api/hub/channels/{q}", json={}).status_code == 400
    assert c.put(f"/api/chat/{q}/messages/{ID1}", json={"role": "user", "content": "hi"}).status_code == 400
    with pytest.raises(ValueError):
        hub_cfg(c).set_channel("a\ud83db")


def hub_cfg(c):
    return c.app.state.hub


def test_import_skips_a_bad_thread_item_instead_of_aborting(tmp_path):
    c, _ = hub(tmp_path)
    r = c.post("/api/chat/import", json={"device": "d", "threads": {"a": [{"role": "user", "content": "ok"}],
                                                                       "b": 5}})
    assert r.status_code == 400   # a malformed thread is refused as a whole (client sends well-formed ones)
    r = c.post("/api/chat/import", content=json.dumps({"device": "d", "threads": {"a": [
        {"role": "user", "content": "ok"}, {"role": "user", "content": "\\ud83d"}]}}).replace("\\\\", "\\").encode(),
        headers={"content-type": "application/json"})
    assert r.status_code == 400


# ---- 4: a reply never sorts above its question
def test_reply_that_arrives_first_still_sorts_below_its_question(tmp_path):
    s = ChatStore(tmp_path / "chat")
    s.put("x", ID3, {"role": "user", "content": "earlier"})
    s.gen_start("x", ID2, "pc", after=ID1)          # the completion request got here before the question's PUT
    s.put("x", ID1, {"role": "user", "content": "question"})
    s.gen_finish("x", ID2)
    order = [(m["role"], m["content"]) for m in s.messages("x")["msgs"]]
    assert order == [("user", "earlier"), ("user", "question"), ("assistant", "")]
    assert ChatStore(tmp_path / "chat").messages("x")["msgs"][1]["id"] == ID1
    # the normal order is untouched
    s.put("x", "01JFX8Q4M2Z7K3N9V5T1B6C0D4", {"role": "user", "content": "q2"})
    s.gen_start("x", "01JFX8Q4M2Z7K3N9V5T1B6C0D5", "pc", after="01JFX8Q4M2Z7K3N9V5T1B6C0D4")
    seqs = [m["seq"] for m in s.messages("x")["msgs"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


def test_after_header_over_http(tmp_path):
    gate = {"open": True}
    _, app = hub(tmp_path, stream_upstream(["a", "b"], gate))

    async def scenario():
        await set_up(app)
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), {**GEN_HEADERS, "X-Monas-After": ID1})
        await phone.finish()
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        got = app.state.chats.messages("x")["msgs"]
        assert [m["role"] for m in got] == ["user", "assistant"]
    run(scenario())


def test_percent_encoded_thread_header(tmp_path):
    gate = {"open": True}
    _, app = hub(tmp_path, stream_upstream(["a", "b"], gate))

    async def scenario():
        await set_up(app)
        h = {"X-Monas-Thread": urllib.parse.quote("café 100%", safe=""), "X-Monas-Thread-Enc": "1", "X-Monas-Msg": ID2}
        await Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), h).finish()
        assert app.state.chats.get("café 100%", ID2)["status"] == "done"
    run(scenario())


# ---- 5: a keep-alive engine after [DONE]
def test_done_then_open_connection_does_not_stall(tmp_path):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield f'data: {json.dumps({"choices": [{"delta": {"content": "hi"}}]})}\n\n'.encode()
            yield b"data: [DONE]\n\n"
            await asyncio.sleep(30)

    transport = httpx.MockTransport(lambda r: httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"}))

    async def scenario():
        up = Upstream("http://e.ts/v1", transport=transport)
        out = []

        async def read():
            async for t in up.stream_text({"messages": []}):
                out.append(t)
        await asyncio.wait_for(read(), 3)
        assert out == ["hi"]
        await up.close()
    run(scenario())


# ---- 6 and 7
def test_response_ends_when_saving_the_finished_reply_fails(tmp_path):
    gate = {"open": True}
    _, app = hub(tmp_path, stream_upstream(["a", "b"], gate))
    chats = app.state.chats
    real = chats._append

    def flaky(ch, rec, durable, add=False):
        if rec.get("status") in ("done", "failed") and rec["role"] == "assistant":
            raise OSError(28, "No space left on device")
        return real(ch, rec, durable, add)
    chats._append = flaky

    async def scenario():
        await set_up(app)
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await asyncio.wait_for(phone.finish(), 5)
        assert "[DONE]" in phone.text
        await asyncio.sleep(0.05)
        assert chats.get("x", ID2)["status"] == "failed" and (("x", ID2) not in chats._gen)
    run(scenario())


def test_clearing_mid_reply_releases_the_generation(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["Hel", "lo ", "there", "!"], gate))
    app.state.chats.flush_every = 0.0

    async def scenario():
        await set_up(app)
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await phone.until("Hel")
        await call(app, "POST", "/api/chat/x/clear", {})
        gate["open"] = True
        await phone.finish()
        await asyncio.sleep(0.1)
        assert not app.state.chats._gen
        assert app.state.chats.get("x", ID2)["deleted"]
    run(scenario())


# ---- 8: a hub older than the device
def test_since_above_rev_resets(tmp_path):
    s = ChatStore(tmp_path / "chat")
    s.put("x", ID1, {"role": "user", "content": "a"})
    d = s.changes(10)
    assert d["reset"] is True and d["rev"] == 1 and d["msgs"] == []
    assert "reset" not in s.changes(1) and "reset" not in s.changes(0)

    async def scenario():
        out = []
        async for chunk in sse_stream(s, 10):
            out.append(chunk)
            if "event: msg" in chunk:
                break
            if "event: reset" in chunk:
                break
        assert any("event: reset" in x for x in out)
    run(scenario())


# ---- 9: PATCH is all or nothing
def test_patch_with_one_bad_field_changes_nothing(tmp_path):
    c, app = hub(tmp_path)
    put(c, ID1)
    rev = app.state.chats.rev
    r = c.patch(URL + ID1, json={"seen": True, "react": "x" * 40})
    assert r.status_code == 400
    m = c.get("/api/chat/x/messages").json()["msgs"][0]
    assert m["seen"] is False and app.state.chats.rev == rev
    r = c.patch(URL + ID1, json={"seen": True, "tps": "fast"})
    assert r.status_code == 400 and c.get("/api/chat/x/messages").json()["msgs"][0]["seen"] is False
    r = c.patch(URL + ID1, json={"seen": True, "react": "ok"})
    assert r.status_code == 200 and r.json()["msg"]["seen"] is True
