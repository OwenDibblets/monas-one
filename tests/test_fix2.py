"""Favorite models (synced `favs` setting), hub-side auto model choice, stream keep-alive."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from monas import server
from monas.chatstore import ChatError, ChatStore
from monas.server import create_app, with_keepalive


# ---------------------------------------------------------------- favs setting
def test_favs_are_validated_canonicalised_and_stored(tmp_path):
    s = ChatStore(tmp_path / "chat")
    out = s.put_prefs({"favs": ["a", "b", "a"]})
    assert json.loads(out["values"]["favs"]["v"]) == ["a", "b"]            # duplicates dropped, order kept
    assert s.put_prefs({"favs": '["a", "b"]'})["rev"] == out["rev"]       # same list as text: no new rev
    assert json.loads(s.put_prefs({"favs": "[]"})["values"]["favs"]["v"]) == []
    assert json.loads(s.put_prefs({"favs": ""})["values"]["favs"]["v"]) == []
    s.put_prefs({"favs": ["x/y:7b"]})
    assert json.loads(ChatStore(tmp_path / "chat").prefs["values"]["favs"]["v"]) == ["x/y:7b"]


@pytest.mark.parametrize("bad", [
    "not json", '{"a": 1}', 5, [1, 2], [["a"]], [""], ["  "], ["x" * 161], [f"m{i}" for i in range(65)], ["bad\ud800"], None,
])
def test_favs_rejects_bad_values(tmp_path, bad):
    s = ChatStore(tmp_path / "chat")
    s.put_prefs({"model": "keep"})
    with pytest.raises(ChatError) as e:
        s.put_prefs({"favs": bad})
    assert e.value.status in (400, 413)
    assert "favs" not in s.prefs["values"] and s.prefs["values"]["model"]["v"] == "keep"


def test_favs_max_is_64_and_stays_under_the_prefs_cap(tmp_path):
    s = ChatStore(tmp_path / "chat")
    ids = ["org/" + "m" * 60 + f"-{i:02d}" for i in range(64)]
    out = s.put_prefs({"favs": ids})
    assert len(json.loads(out["values"]["favs"]["v"])) == 64
    assert len(json.dumps(out).encode()) < 8 * 1024
    s.put_prefs({"model": "x" * 200, "local": "1", "think": "0"})          # the others still fit beside it
    with pytest.raises(ChatError) as e:                                    # 64 maximum-length ids would not: refused, nothing stored
        s.put_prefs({"favs": ["m" * 150 + f"{i:02d}" for i in range(64)]})
    assert e.value.status == 413 and json.loads(s.prefs["values"]["favs"]["v"]) == ids


def test_favs_over_http_with_other_keys_untouched(tmp_path):
    app = create_app(data_dir=tmp_path / "home")
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    r = c.put("/api/prefs", json={"favs": json.dumps(["a", "b"])})
    assert r.status_code == 200 and json.loads(r.json()["values"]["favs"]["v"]) == ["a", "b"]
    assert c.put("/api/prefs", json={"favs": "nope"}).status_code == 400
    assert c.put("/api/prefs", json={"favs": ["a"] * 70 + [str(i) for i in range(70)]}).status_code == 400
    assert c.put("/api/prefs", json={"channel": "x"}).status_code == 400
    assert json.loads(c.get("/api/prefs").json()["values"]["favs"]["v"]) == ["a", "b"]
    assert "favs" in c.get("/api/chat/changes?since=0").json()["prefs"]["values"]


# ---------------------------------------------------------------- auto model
def lm_handler(spec, seen):
    """spec: {host: {"models": [...], "loaded": [...]}}; a host missing from spec is down."""
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        info = spec.get(host)
        if request.url.path.endswith("/models"):
            if info is None:
                return httpx.Response(500)
            if request.url.path.endswith("/api/v0/models"):
                return httpx.Response(200, json={"data": [
                    {"id": m, "state": "loaded" if m in info["loaded"] else "not-loaded", "type": "llm"} for m in info["models"]]})
            return httpx.Response(200, json={"data": [{"id": m} for m in info["models"]]})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            seen.append((host, body))
            if info is None:
                raise httpx.ConnectError("down")
            if body.get("stream"):
                data = [{"choices": [{"delta": {"content": "hi"}}]}]
                text = "".join(f"data: {json.dumps(d)}\n\n" for d in data) + "data: [DONE]\n\n"
                return httpx.Response(200, content=text.encode(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": f"from {host}"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        return httpx.Response(404)
    return handler


def make(tmp_path, spec):
    seen = []
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(lm_handler(spec, seen)))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    return c, app, seen


def link(c, name, host, **kw):
    r = c.post("/api/devices", json={"name": name, "url": f"http://{host}:1234", "kind": "lmstudio", **kw})
    assert r.status_code == 200, r.text
    return r.json()


def chat(c, model="__omit__", **extra):
    body = {"messages": [{"role": "user", "content": "hi"}], **extra}
    if model != "__omit__":
        body["model"] = model
    return c.post("/v1/chat/completions", json=body, headers=extra.pop("headers", {}))


SPEC = {"pc.ts": {"models": ["big", "small", "tiny"], "loaded": ["small"]},
        "mac.ts": {"models": ["mac-a", "mac-b"], "loaded": ["mac-b"]}}


@pytest.mark.parametrize("asked", ["__omit__", None, "", "default", "auto", "AUTO"])
def test_auto_prefers_a_loaded_model(tmp_path, asked):
    c, _, seen = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts")
    r = chat(c, asked)
    assert r.status_code == 200, r.text
    assert seen[-1][1]["model"] == "small"                                 # the loaded one, never the literal "default"


def test_auto_prefers_a_favorite_over_loaded(tmp_path):
    c, _, seen = make(tmp_path, SPEC)
    link(c, "pc", "pc.ts"); link(c, "mac", "mac.ts")
    c.put("/api/prefs", json={"favs": ["gone-model", "mac-a"]})            # first favorite is not on any computer
    assert chat(c, "default").status_code == 200
    assert seen[-1][0] == "mac.ts" and seen[-1][1]["model"] == "mac-a"


def test_auto_without_favorites_or_loaded_info_takes_any_online_model(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": {"models": ["big", "tiny"], "loaded": []}})
    link(c, "pc", "pc.ts")
    assert chat(c).status_code == 200 and seen[-1][1]["model"] in ("big", "tiny")


def test_auto_skips_offline_favorite_and_uses_loaded_elsewhere(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})                  # mac.ts is down
    link(c, "pc", "pc.ts"); link(c, "mac", "mac.ts")
    c.put("/api/prefs", json={"favs": ["mac-a"]})
    assert chat(c).status_code == 200 and seen[-1][1]["model"] == "small"


def test_auto_honours_local_only_and_cloud_devices(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": {"models": ["cloudy"], "loaded": ["cloudy"]}, "mac.ts": {"models": ["local-m"], "loaded": []}})
    link(c, "api", "pc.ts", cloud=True); link(c, "mac", "mac.ts")
    c.put("/api/prefs", json={"favs": ["cloudy"]})
    assert chat(c).status_code == 200 and seen[-1][1]["model"] == "cloudy"
    r = chat(c, "default", local_only=True)
    assert r.status_code == 200 and seen[-1][1]["model"] == "local-m"       # a cloud favorite is skipped when local-only
    c2, _, _ = make(tmp_path / "b", {"pc.ts": {"models": ["cloudy"], "loaded": []}})
    link(c2, "api", "pc.ts", cloud=True)
    r = chat(c2, local_only=True)
    assert r.status_code == 403 and "local-only" in r.json()["error"]["message"]


def test_auto_error_names_offline_computers_only_when_nothing_is_online(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts"); link(c, "mac", "mac.ts")
    assert chat(c).status_code == 200
    c2, _, _ = make(tmp_path / "b", {})
    link(c2, "pc", "pc.ts"); link(c2, "mac", "mac.ts")
    r = chat(c2, "default")
    assert r.status_code == 503
    msg = r.json()["error"]["message"]
    assert "No computer is online" in msg and "mac" in msg and "pc" in msg and "called 'default'" not in msg
    c3, _, _ = make(tmp_path / "c", {})
    r = chat(c3, "default")
    assert r.status_code == 404 and "Link a computer" in r.json()["error"]["message"]


def test_auto_fails_over_to_another_computer_when_the_pick_cannot_connect(tmp_path):
    seen = []
    spec = {"pc.ts": SPEC["pc.ts"], "mac.ts": SPEC["mac.ts"]}
    base = lm_handler(spec, seen)

    def handler(request):
        if request.url.host == "pc.ts" and request.url.path.endswith("/chat/completions"):
            seen.append(("pc.ts", json.loads(request.content)))
            raise httpx.ConnectError("refused")
        return base(request)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    link(c, "pc", "pc.ts"); link(c, "mac", "mac.ts")
    c.put("/api/prefs", json={"favs": ["small"]})
    r = chat(c, "default")
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "from mac.ts"
    assert [h for h, _ in seen] == ["pc.ts", "mac.ts"] and seen[-1][1]["model"] in ("mac-b", "mac-a")


def test_a_model_really_called_default_is_still_a_name(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": {"models": ["default", "other"], "loaded": ["other"]}})
    link(c, "pc", "pc.ts")
    assert chat(c, "default").status_code == 200 and seen[-1][1]["model"] == "default"


def test_explicit_unknown_model_is_still_404(tmp_path):
    c, _, _ = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts")
    r = chat(c, "nope")
    assert r.status_code == 404 and "'nope'" in r.json()["error"]["message"]


def test_auto_streaming_through_the_chat_sync_path(tmp_path):
    c, _, seen = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts")
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
               headers={"X-Monas-Thread": "everything", "X-Monas-Msg": "reply0001xx", "X-Monas-After": "user00001xx"})
    assert r.status_code == 200 and "hi" in r.text and seen[-1][1]["model"] == "small"


def test_dry_run_resolve_accepts_auto(tmp_path):
    c, _, _ = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts")
    r = c.post("/api/hub/resolve", json={"model": "auto"}).json()
    assert r.get("ok") and r["upstream_model"] == "small", r


# ---------------------------------------------------------------- keep-alive
def test_with_keepalive_inserts_comments_while_silent_and_passes_everything():
    async def slow():
        yield "a"
        await asyncio.sleep(0.35)
        yield "b"

    async def run():
        return [x async for x in with_keepalive(slow(), every=0.1)]
    out = asyncio.run(run())
    assert out[0] == "a" and out[-1] == "b" and out.count(server.KEEPALIVE) >= 2
    assert server.KEEPALIVE.startswith(":") and server.KEEPALIVE.endswith("\n\n")


def test_with_keepalive_is_quiet_for_a_fast_stream_and_closes_the_source():
    closed = []

    async def fast():
        try:
            yield "1"
            yield "2"
        finally:
            closed.append(True)

    async def run():
        return [x async for x in with_keepalive(fast(), every=5)]
    assert asyncio.run(run()) == ["1", "2"] and closed == [True]


def test_slow_first_token_streams_role_chunk_at_once_then_keepalives(tmp_path, monkeypatch):
    """A model that is still loading: the response starts with the role chunk and `: keep-alive` lines follow."""
    monkeypatch.setattr(server, "KEEPALIVE_SECONDS", 0.05)
    c, app, seen = make(tmp_path, {"pc.ts": SPEC["pc.ts"]})
    link(c, "pc", "pc.ts")
    real = server.Upstream.stream_text

    async def slow(self, request):
        await asyncio.sleep(0.4)
        async for x in real(self, request):
            yield x
    monkeypatch.setattr(server.Upstream, "stream_text", slow)
    for headers in ({}, {"X-Monas-Thread": "everything", "X-Monas-Msg": "reply0002xx", "X-Monas-After": "user00002xx"}):
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}, headers=headers)
        assert r.status_code == 200 and r.headers["cache-control"].startswith("no-cache")
        body = r.text
        assert body.startswith("data:") and '"role": "assistant"' in body.split("\n\n")[0] or '"role":"assistant"' in body.split("\n\n")[0]
        assert body.count(": keep-alive") >= 2 and "hi" in body and body.rstrip().endswith("[DONE]")


def test_auto_streaming_fails_over_to_another_computer(tmp_path):
    seen = []
    base = lm_handler({"pc.ts": SPEC["pc.ts"], "mac.ts": SPEC["mac.ts"]}, seen)

    def handler(request):
        if request.url.host == "pc.ts" and request.url.path.endswith("/chat/completions"):
            seen.append(("pc.ts", json.loads(request.content)))
            raise httpx.ConnectError("refused")
        return base(request)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    link(c, "pc", "pc.ts"); link(c, "mac", "mac.ts")
    c.put("/api/prefs", json={"favs": ["small"]})
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.status_code == 200 and '"hi"' in r.text and "stopped answering" not in r.text
    assert [h for h, _ in seen] == ["pc.ts", "mac.ts"]
