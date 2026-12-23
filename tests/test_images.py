"""Pictures in chat: the blob store, the images field, list content through the hub, vision errors, log truncation."""
import asyncio
import base64
import hashlib
import json
import os
import stat
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from monas.blobs import BlobStore, MAX_BLOB, sniff
from monas.chatstore import ChatError, ChatStore
from monas.devices import _vision_native
from monas.server import LogBuffer, create_app, redact
from monas.upstream import NoVision, Upstream
from tests.test_chat_api import (GEN_HEADERS, ID1, ID2, REMOTE, Conn, call, hub, put, run, set_up, stream_upstream)
from tests.test_hub import add, upstream_handler

JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + os.urandom(64)
PNG = b"\x89PNG\r\n\x1a\n" + os.urandom(64)
GIF = b"GIF89a" + os.urandom(32)
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + os.urandom(32)
B64 = "A" * 4000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def up(c, data, **kw):
    return c.put("/api/chat/blob", content=data, **kw)


def user_with(c, ids, mid=ID1, ch="x", **kw):
    return c.put(f"/api/chat/{ch}/messages/{mid}", json={"role": "user", "content": "look", "images": ids, **kw})


# ---- magic-byte sniffing
def test_sniff_accepts_exactly_four_kinds():
    assert [sniff(b) for b in (JPEG, PNG, GIF, WEBP)] == ["image/jpeg", "image/png", "image/gif", "image/webp"]
    assert sniff(b"GIF87a....") == "image/gif"
    for bad in (b"", b"<html><script>alert(1)</script>", b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"/>',
                b"<svg onload=alert(1)>", b"MZ\x90\x00\x03\x00\x00\x00", b"\x7fELF\x02\x01", b"PK\x03\x04", b"RIFF\x00\x00\x00\x00WAVEfmt ",
                b"%PDF-1.7", b"\xff\xd8", b"\x89PNG\r\n"):
        assert sniff(bad) is None, bad


@pytest.mark.parametrize("data", [b"<html><body>hi</body></html>", b'<svg xmlns="http://www.w3.org/2000/svg"><script>1</script></svg>',
                                  b"MZ\x90\x00" + b"\0" * 100, b"hello", b""])
def test_non_images_renamed_jpg_are_refused_whatever_the_client_says(tmp_path, data):
    c, _ = hub(tmp_path)
    r = c.put("/api/chat/blob", content=data, headers={"Content-Type": "image/jpeg", "X-Filename": "cat.jpg"})
    assert r.status_code in (400, 415)
    assert not (tmp_path / "home" / "chat" / "blobs").exists() or not list((tmp_path / "home" / "chat" / "blobs").iterdir())


def test_upload_returns_id_size_type_and_stores_a_private_content_addressed_file(tmp_path):
    c, _ = hub(tmp_path)
    r = up(c, PNG, headers={"Content-Type": "image/jpeg"})   # the client says jpeg; the bytes say png
    assert r.status_code == 200 and r.json() == {"id": sha(PNG), "size": len(PNG), "type": "image/png"}
    f = tmp_path / "home" / "chat" / "blobs" / f"{sha(PNG)}.png"
    assert f.read_bytes() == PNG
    if os.name != "nt":
        assert stat.S_IMODE(f.stat().st_mode) == 0o600 and stat.S_IMODE(f.parent.stat().st_mode) == 0o700


def test_same_bytes_are_stored_once(tmp_path):
    c, _ = hub(tmp_path)
    a, b = up(c, JPEG).json(), up(c, JPEG).json()
    assert a == b
    assert len(list((tmp_path / "home" / "chat" / "blobs").iterdir())) == 1
    assert up(c, JPEG + b"x").json()["id"] != a["id"]


def test_size_limit_is_8mb_with_and_without_a_length(tmp_path):
    c, _ = hub(tmp_path)
    big = JPEG + b"\0" * (MAX_BLOB - len(JPEG) + 1)
    assert len(big) == MAX_BLOB + 1
    r = up(c, big)
    assert r.status_code == 413 and r.json()["error"]["type"] == "too_large"
    chunked = c.put("/api/chat/blob", content=(big[i:i + 65536] for i in range(0, len(big), 65536)))
    assert chunked.status_code == 413
    ok = JPEG + b"\0" * (MAX_BLOB - len(JPEG))
    assert up(c, ok).status_code == 200 and len(ok) == MAX_BLOB


def test_get_serves_the_sniffed_type_with_safe_headers(tmp_path):
    c, _ = hub(tmp_path)
    blob = up(c, PNG).json()["id"]
    # someone renames the file on disk: the response still follows the bytes
    d = tmp_path / "home" / "chat" / "blobs"
    (d / f"{blob}.png").rename(d / f"{blob}.jpg")
    r = c.get(f"/api/chat/blob/{blob}")
    assert r.status_code == 200 and r.content == PNG
    assert r.headers["content-type"] == "image/png"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-security-policy"] == "default-src 'none'"
    # a file that is no longer an image is not served at all
    (d / f"{blob}.jpg").write_bytes(b"<html>")
    assert c.get(f"/api/chat/blob/{blob}").status_code == 404


@pytest.mark.parametrize("bad", ["../meta", "..%2Fmeta.json", "%2e%2e%2f%2e%2e%2fhub.json", "a" * 64, "0" * 63, "0" * 65,
                                 "F" * 64, "g" * 64, "nothex", "meta.json", "..", "%00", "0" * 64 + ".jpg", "0" * 64 + "/x"])
def test_blob_ids_that_are_not_64_lowercase_hex_find_nothing(tmp_path, bad):
    c, _ = hub(tmp_path)
    (tmp_path / "home" / "chat" / "meta.json").write_text('{"rev": 1}')
    up(c, JPEG)
    r = c.get(f"/api/chat/blob/{bad}")
    assert r.status_code in (404, 422) and b"rev" not in r.content


def test_store_refuses_traversal_ids_directly(tmp_path):
    s = BlobStore(tmp_path / "chat" / "blobs")
    (tmp_path / "chat").mkdir(parents=True, exist_ok=True)
    (tmp_path / "chat" / "secret.jpg").write_bytes(JPEG)
    for bad in ("../secret", "../secret.jpg", "/etc/passwd", "", None, 5, "A" * 64, ("0" * 64) + "\n"):
        assert s.get(bad) is None and not s.exists(bad)


def test_unknown_blob_is_404(tmp_path):
    c, _ = hub(tmp_path)
    r = c.get("/api/chat/blob/" + "0" * 64)
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found"


def test_a_channel_called_blob_still_works(tmp_path):
    c, _ = hub(tmp_path)
    assert put(c, ID1, "hi", ch="blob").status_code == 201
    assert [m["id"] for m in c.get("/api/chat/blob/messages").json()["msgs"]] == [ID1]
    assert c.put("/api/chat/blob/messages/" + ID2, json={"role": "user", "content": "b"}).status_code == 201


# ---- auth: both blob routes sit behind the guard
def test_blob_routes_need_the_token_once_one_is_set(tmp_path):
    c, app = hub(tmp_path, **REMOTE)
    token = app.state.hub.rotate_token()
    auth = {"Authorization": f"Bearer {token}"}
    blob = up(c, JPEG, headers=auth).json()["id"]
    for method, path in (("PUT", "/api/chat/blob"), ("GET", f"/api/chat/blob/{blob}")):
        assert c.request(method, path, content=JPEG).status_code == 401, path
        assert c.request(method, path, content=JPEG, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.request(method, path, content=JPEG, headers={"Origin": "https://evil.example"}).status_code == 403, path
        assert c.request(method, path, content=JPEG, headers={"Host": "attacker.example"}).status_code in (401, 403)
    assert c.get(f"/api/chat/blob/{blob}", headers=auth).content == JPEG


def test_loopback_with_a_wrong_host_header_cannot_read_blobs(tmp_path):
    c, _ = hub(tmp_path)
    blob = up(c, JPEG).json()["id"]
    assert c.get(f"/api/chat/blob/{blob}", headers={"Host": "attacker.example"}).status_code == 403
    assert up(c, JPEG, headers={"Host": "attacker.example"}).status_code == 403


# ---- the images field on messages
def test_a_message_can_name_up_to_four_uploaded_images(tmp_path):
    c, _ = hub(tmp_path)
    ids = [up(c, JPEG + bytes([i])).json()["id"] for i in range(4)]
    r = user_with(c, ids)
    assert r.status_code == 201 and r.json()["msg"]["images"] == ids
    assert c.get("/api/chat/x/messages").json()["msgs"][0]["images"] == ids
    assert c.get("/api/chat/changes?since=0").json()["msgs"][0]["images"] == ids
    assert user_with(c, [], mid=ID2).json()["msg"]["images"] == []
    # an ordinary message has the field too
    assert put(c, "01JFX8Q4M2Z7K3N9V5T1B6C0D3").json()["msg"]["images"] == []


def test_message_images_are_validated(tmp_path):
    c, _ = hub(tmp_path)
    good = up(c, JPEG).json()["id"]
    five = [up(c, JPEG + bytes([i])).json()["id"] for i in range(5)]
    for bad in (five, [good] * 5, "abc", {"a": 1}, [5], [None], [good.upper()], [good[:63]], [good + "0"], ["../meta"], [["x"]],
                ["0" * 64], [good, "1" * 64], 7):
        r = user_with(c, bad, mid=ID1)
        assert r.status_code == 400, (bad, r.status_code)
    assert c.get("/api/chat/x/messages").json()["msgs"] == []
    # only user messages carry pictures
    r = c.put(f"/api/chat/x/messages/{ID2}", json={"role": "assistant", "content": "x", "images": [good]})
    assert r.status_code == 400
    assert user_with(c, [good, good], mid="01JFX8Q4M2Z7K3N9V5T1B6C0D4").status_code == 201


def test_images_are_immutable_and_disappear_with_the_message(tmp_path):
    c, _ = hub(tmp_path)
    a, b = (up(c, JPEG + bytes([i])).json()["id"] for i in range(2))
    user_with(c, [a])
    again = user_with(c, [b])        # a replayed PUT with other pictures changes nothing
    assert again.status_code == 200 and again.json()["msg"]["images"] == [a]
    assert c.patch(f"/api/chat/x/messages/{ID1}", json={"images": [b]}).status_code == 400
    assert c.get("/api/chat/x/messages").json()["msgs"][0]["images"] == [a]
    c.patch(f"/api/chat/x/messages/{ID1}", json={"deleted": True})
    tomb = c.get("/api/chat/changes?since=1").json()["msgs"][0]
    assert tomb["deleted"] is True and tomb["images"] == [] and tomb["content"] == ""


def test_images_survive_a_restart_and_old_lines_without_the_field_load(tmp_path):
    root = tmp_path / "chat"
    s = ChatStore(root)
    blob = s.blobs.put(JPEG)["id"]
    s.put("x", ID1, {"role": "user", "content": "a", "images": [blob]})
    s.put("x", ID2, {"role": "user", "content": "b"})
    f = next(root.glob("x.jsonl"))
    lines = [json.loads(l) for l in f.read_text().splitlines()]
    del lines[1]["images"]           # a record written before this feature
    lines[0]["images"] = [blob, "nonsense", 5]
    f.write_text("".join(json.dumps(l) + "\n" for l in lines))
    again = ChatStore(root)
    assert again.get("x", ID1)["images"] == [blob] and again.get("x", ID2)["images"] == []


def test_import_and_generation_still_work_with_the_new_field(tmp_path):
    s = ChatStore(tmp_path / "chat")
    assert s.import_threads("pc", {"x": [{"role": "user", "content": "old"}]})["imported"] == 1
    s.gen_start("x", ID2, "pc")
    assert s.get("x", ID2)["images"] == []
    with pytest.raises(ChatError):
        s.put("x", ID1, {"role": "user", "content": "a", "images": ["0" * 64]})


# ---- list content through the hub
IMG_MSG = {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + B64}}]}


def test_list_content_reaches_the_engine_unchanged(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "vl", "device": "pc"})
    r = c.post("/v1/chat/completions", json={"model": "vl", "messages": [IMG_MSG]})
    assert r.status_code == 200 and seen[-1][1]["messages"] == [IMG_MSG]


def test_failover_and_local_only_handle_list_content(tmp_path):
    seen = []
    base = upstream_handler(seen)

    def h(req):
        if req.url.host == "flaky.ts" and req.url.path.endswith("/chat/completions"):
            raise httpx.ConnectError("refused", request=req)
        return base(req)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(h))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "flaky", "http://flaky.ts:1")
    add(c, "pc", "http://pc.ts:8080")
    add(c, "cloud", "http://cloud.ts", cloud=True)
    for name, dev in (("q", "flaky"), ("q", "pc")):
        c.put("/api/hub/routes", json={"name": name, "device": dev})
    r = c.post("/v1/chat/completions", json={"model": "q", "messages": [IMG_MSG]})
    assert r.status_code == 200 and seen[-1][0] == "pc.ts" and seen[-1][1]["messages"] == [IMG_MSG]
    c.put("/api/hub/routes", json={"name": "cloudy", "device": "cloud"})
    r = c.post("/v1/chat/completions", json={"model": "cloudy", "messages": [IMG_MSG], "local_only": True})
    assert r.status_code == 403   # pictures never reach a cloud model on a local-only request


def test_memory_is_added_in_front_of_list_content(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "local", "device": "pc"})
    assert c.post("/api/memory", json={"text": "Owns two cats"}).status_code == 201
    c.put("/api/memory/settings", json={"recall_mode": "relevant"})
    msg = {"role": "user", "content": [{"type": "text", "text": "which cats are in this picture?"}, IMG_MSG["content"][1]]}
    r = c.post("/v1/chat/completions", json={"model": "local", "messages": [msg]})
    assert r.status_code == 200 and r.headers["x-monas-memory"] == "used"
    msgs = seen[-1][1]["messages"]
    assert msgs[0]["role"] == "system" and "Owns two cats" in msgs[0]["content"]   # the query is the text part only
    assert msgs[1] == msg and B64 not in msgs[0]["content"]
    # a message with only a picture: an empty query, no crash, nothing recalled
    only = {"role": "user", "content": [IMG_MSG["content"][1]]}
    r = c.post("/v1/chat/completions", json={"model": "local", "messages": [only]})
    assert r.status_code == 200 and seen[-1][1]["messages"][-1] == only and r.headers["x-monas-memory"] == "none"


def test_last_user_text_for_parts():
    from monas.recall import last_user_text
    assert last_user_text([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}]) == ""
    assert last_user_text([IMG_MSG, {"role": "assistant", "content": "x"}]) == "what is this?"


def test_hub_owned_generation_works_with_list_content(tmp_path):
    seen = []
    base = stream_upstream(["It ", "is ", "a cat"], {"open": True})

    def spy(req):
        if req.url.path.endswith("/chat/completions"):
            seen.append(json.loads(req.content))
        return base(req)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(spy))
    app.state.chats.flush_every = 0.0
    app.state.store.put_settings({"auto_save": "off"})   # no background extraction request in this test
    body = json.dumps({"model": "big", "stream": True, "messages": [IMG_MSG]}).encode()

    async def scenario():
        await set_up(app)
        blob = app.state.chats.blobs.put(JPEG)["id"]
        await call(app, "PUT", f"/api/chat/x/messages/{ID1}", {"role": "user", "content": "what is this?", "images": [blob]})
        conn = Conn(app, "POST", "/v1/chat/completions", body, GEN_HEADERS)
        await conn.finish()
        return conn
    conn = run(scenario())
    assert seen[-1]["messages"] == [IMG_MSG]
    m = app.state.chats.get("x", ID2)
    assert m["content"] == "It is a cat" and m["status"] == "done" and m["role"] == "assistant"
    assert app.state.chats.get("x", ID1)["images"] and B64 not in json.dumps(app.state.chats.get("x", ID1))


def test_the_chat_route_takes_a_24mb_body_and_other_routes_keep_1mb(tmp_path):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(upstream_handler(seen)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "vl", "device": "pc"})
    four = [{"role": "user", "content": [{"type": "text", "text": "t"}] +
             [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 1_500_000}}] * 4}]
    assert c.post("/v1/chat/completions", json={"model": "vl", "messages": four}).status_code == 200
    huge = [{"role": "user", "content": "x" * (25 * 1024 * 1024)}]
    r = c.post("/v1/chat/completions", json={"model": "vl", "messages": huge})
    assert r.status_code == 413 and r.json()["error"]["type"] == "too_large"
    # no declared length: counted as it arrives
    pieces = [b'{"model":"vl","messages":[{"role":"user","content":"'] + [b"x" * (1 << 20)] * 25 + [b'"}]}']
    r = c.post("/v1/chat/completions", content=iter(pieces), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    # chat sync routes keep their 1 MB limit
    assert c.put(f"/api/chat/x/messages/{ID1}", json={"role": "user", "content": "a", "reasoning": "b" * 200_000, "timings": {}}).status_code == 201
    r = c.put(f"/api/chat/x/messages/{ID2}", content=b'{"role":"user","content":"' + b"x" * (1024 * 1024 + 10) + b'"}',
              headers={"Content-Type": "application/json"})
    assert r.status_code == 413


# ---- friendly failure when the model cannot read pictures
def refuse_images(status=400, text="image input is not supported by this model"):
    def h(req):
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content)
            if any(isinstance(m["content"], list) for m in body["messages"]):
                return httpx.Response(status, json={"error": {"message": text}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})
        return upstream_handler([])(req)
    return h


@pytest.mark.parametrize("status,text", [(400, "image input is not supported"), (422, "Model does not support vision"),
                                         (400, "multimodal content is not allowed"), (400, "Invalid content type: image_url")])
def test_non_stream_refusal_becomes_a_clear_400(tmp_path, status, text):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(refuse_images(status, text)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    r = c.post("/v1/chat/completions", json={"model": "q", "messages": [IMG_MSG]})
    assert r.status_code == 400 and r.json()["error"] == {"message": "This model can't read images. Pick a vision model.", "type": "no_vision"}
    assert c.post("/v1/chat/completions", json={"model": "q", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200


def test_unrelated_400_with_images_is_not_called_a_vision_problem(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(refuse_images(400, "context length exceeded")))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    r = c.post("/v1/chat/completions", json={"model": "q", "messages": [IMG_MSG]})
    assert r.status_code == 502 and r.json()["error"]["type"] == "backend_error"


def test_streamed_refusal_marks_the_reply_failed_with_the_friendly_text(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(refuse_images()))
    app.state.store.put_settings({"auto_save": "off"})
    body = json.dumps({"model": "big", "stream": True, "messages": [IMG_MSG]}).encode()

    async def scenario():
        await set_up(app)
        conn = Conn(app, "POST", "/v1/chat/completions", body, GEN_HEADERS)
        await conn.finish()
        plain = Conn(app, "POST", "/v1/chat/completions", body, {})
        await plain.finish()
        return conn, plain
    conn, plain = run(scenario())
    m = app.state.chats.get("x", ID2)
    assert m["status"] == "failed" and m["error"] == "This model can't read images. Pick a vision model." and m["content"] == ""
    for c in (conn, plain):
        frames = [json.loads(l[6:]) for l in c.text.splitlines() if l.startswith("data: {")]
        assert any(f.get("monas_error", {}).get("type") == "no_vision" for f in frames)
        assert "stopped answering" not in c.text


def test_upstream_raises_novision_only_for_picture_requests():
    h = refuse_images()
    up_ = Upstream("http://e.ts/v1", transport=httpx.MockTransport(h))

    async def scenario():
        with pytest.raises(NoVision):
            await up_.complete({"messages": [IMG_MSG]})
        with pytest.raises(NoVision):
            async for _ in up_.stream_text({"messages": [IMG_MSG]}):
                pass
        with pytest.raises(httpx.HTTPStatusError):
            await Upstream("http://e.ts/v1", transport=httpx.MockTransport(lambda r: httpx.Response(400, text="image"))).complete(
                {"messages": [{"role": "user", "content": "no pictures here"}]})
    run(scenario())


# ---- logs never carry picture bytes
def test_redact_and_log_buffer_truncate_base64():
    url = "data:image/jpeg;base64," + B64
    out = redact(f"upstream said {url} and more")
    assert B64 not in out and "data:image/jpeg;base64,<4000 chars>" in out
    assert len(redact("x" * 100_000)) < 1100
    logs = LogBuffer()
    logs.add("error", json.dumps({"messages": [IMG_MSG]}))
    entry = logs.since(0)["entries"][-1]["msg"]
    assert B64 not in entry and len(entry) < 1100


def test_a_failing_picture_request_leaves_no_base64_in_the_hub_log(tmp_path):
    def boom(req):
        if req.url.path.endswith("/chat/completions"):
            return httpx.Response(500, text="boom " + "data:image/jpeg;base64," + B64)
        return upstream_handler([])(req)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(boom))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "q", "device": "pc"})
    assert c.post("/v1/chat/completions", json={"model": "q", "messages": [IMG_MSG]}).status_code in (500, 502)
    c.post("/v1/chat/completions", json={"model": "q", "stream": True, "messages": [IMG_MSG]})
    entries = list(app.state.logs._entries)
    assert entries and all(B64 not in e["msg"] for e in entries)
    assert B64 not in json.dumps(c.get("/api/logs").json())


# ---- LM Studio's list says which models read images
def test_vision_from_the_native_model_list():
    data = {"data": [{"id": "a", "type": "llm"}, {"id": "b", "type": "vlm"}, {"id": "c", "type": "embeddings"}, {"id": "d"}]}
    assert _vision_native(data) == {"a": False, "b": True, "c": False}
    assert _vision_native([]) == {} and _vision_native({"data": "x"}) == {}


def test_probe_reports_vision_per_model(tmp_path):
    def h(req):
        if req.url.path.endswith("/api/v0/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3-vl-8b", "type": "vlm", "state": "loaded"},
                                                      {"id": "plain-7b", "type": "llm", "state": "not-loaded"}]})
        return httpx.Response(404)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(h))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    d = add(c, "pc", "http://pc.ts:1234")
    assert d["vision"] == {"qwen3-vl-8b": True, "plain-7b": False}
    assert [x for x in c.get("/api/devices").json()["devices"] if x["name"] == "pc"][0]["vision"]["qwen3-vl-8b"] is True
