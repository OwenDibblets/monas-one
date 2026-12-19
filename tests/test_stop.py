"""The Stop button: the hub ends a reply it is writing and keeps what was written."""
import asyncio
import json

from tests.test_chat_api import GEN_HEADERS, ID1, ID2, REQ, Conn, call, hub, run, set_up, stream_upstream


def test_stop_keeps_the_text_so_far_and_is_not_an_error(tmp_path):
    gate = {"open": False}
    _, app = hub(tmp_path, stream_upstream(["Hel", "lo ", "there", "!"], gate))
    app.state.chats.flush_every = 0.0

    async def scenario():
        await set_up(app)
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "hi"})
        phone = Conn(app, "POST", "/v1/chat/completions", json.dumps(REQ).encode(), GEN_HEADERS)
        await phone.until("Hel")
        none = await call(app, "POST", f"/api/chat/x/messages/{ID1}/stop")
        assert json.loads(none.text) == {"stopped": False}               # nothing is being written for that id
        out = await call(app, "POST", f"/api/chat/x/messages/{ID2}/stop")
        assert out.status == 200 and json.loads(out.text) == {"stopped": True}
        await asyncio.sleep(0.1)
        gate["open"] = True
        await asyncio.sleep(0.1)
        m = app.state.chats.get("x", ID2)
        assert m["status"] == "done" and m["error"] is None and m["content"].startswith("Hel") and m["content"] != "Hello there!"
        again = await call(app, "POST", f"/api/chat/x/messages/{ID2}/stop")
        assert json.loads(again.text) == {"stopped": False}
        phone.hangup.set()
        await phone.finish()

    run(scenario())


def test_stop_needs_the_guard(tmp_path):
    from tests.test_chat_api import REMOTE
    c, app = hub(tmp_path, **REMOTE)
    token = app.state.hub.rotate_token()
    path = f"/api/chat/x/messages/{ID2}/stop"
    assert c.post(path).status_code == 401
    assert c.post(path, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post(path, headers={"Authorization": f"Bearer {token}"}).json() == {"stopped": False}
