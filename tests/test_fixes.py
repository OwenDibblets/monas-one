import asyncio
import json
import os
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from monas import memory as M
from monas import updater as U
from monas.hub import HubConfig, clean_memory, is_cloud_url
from monas.server import create_app
from monas.updater import Updater
from tests.test_hub import add, ask, make_hub
from tests.test_updater import SHA, WHEEL, applied, mk, release, run, transport

LOCAL = dict(base_url="http://127.0.0.1", client=("127.0.0.1", 5000))


def mem_cfg(code, **kw):
    return {"command": [sys.executable, "-c", code], **kw}


# ---- 1, 2: memory command limits
def test_endless_stdout_is_cut_and_killed():
    t0 = time.time()
    res = asyncio.run(M.fetch_notes(mem_cfg("while True: print('y'*1000)", timeout=20), "q"))
    assert res.status == "unavailable" and "too much" in res.error and time.time() - t0 < 10


def test_endless_stderr_is_cut_and_killed():
    res = asyncio.run(M.fetch_notes(mem_cfg("import sys\nwhile True: sys.stderr.write('e'*1000)", timeout=20), "q"))
    assert res.status == "unavailable" and "too much" in res.error


def test_timeout_kills_grandchildren(tmp_path):
    pidfile = tmp_path / "pid"
    code = ("import subprocess,sys,time\n"
            f"p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
            f"open({str(pidfile)!r},'w').write(str(p.pid))\n"
            "time.sleep(60)")
    res = asyncio.run(M.fetch_notes(mem_cfg(code, timeout=1.5), "q"))
    assert res.status == "unavailable" and "timed out" in res.error
    pid = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        # a killed child lingers as a zombie until reaped by init; treat that as dead
        try:
            if "Z" in open(f"/proc/{pid}/stat").read().split(")")[-1][:3]:
                break
        except OSError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("grandchild survived")


def test_fetch_notes_never_raises_on_deep_json():
    code = "import sys; sys.stdout.write('[' * 200000)"
    res = asyncio.run(M.fetch_notes(mem_cfg(code), "q"))
    assert res.status == "unavailable"


def test_deep_json_does_not_500_chat(tmp_path):
    code = "import sys; sys.stdout.write('{\"snippets\":' + '[' * 200000)"
    app = create_app(data_dir=tmp_path / "h", device_transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    c = TestClient(app, **LOCAL)
    assert c.put("/api/hub/memory", json=mem_cfg(code)).status_code == 200
    c.put("/api/hub/channels/brain", json={"memory": True})
    r = c.post("/v1/chat/completions", headers={"X-Monas-Channel": "brain"},
               json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code != 500


# ---- 3: CSRF
def test_cross_site_requests_are_refused_without_a_token(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    assert c.get("/api/status", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert c.get("/api/status", headers={"Sec-Fetch-Site": "same-site"}).status_code == 403
    assert c.post("/api/hub/token/rotate", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert not rt.hub.has_token
    assert c.get("/api/hub/memory/test", headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.get("/api/status", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert c.get("/api/status", headers={"Sec-Fetch-Site": "none"}).status_code == 200
    assert c.get("/api/status", headers={"Origin": "http://127.0.0.1"}).status_code == 200


def test_cross_site_with_a_valid_token_is_allowed(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    token = c.post("/api/hub/token/rotate").json()["token"]
    assert c.get("/api/status", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    ok = c.get("/api/status", headers={"Sec-Fetch-Site": "cross-site", "Authorization": f"Bearer {token}"})
    assert ok.status_code == 200


def test_changing_endpoints_need_the_token_or_the_local_window(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    dev = add(c, "pc", "http://pc.ts:8080")
    remote = TestClient(c.app, base_url="http://testserver", client=("testclient", 5000))
    for r in (remote.post("/api/hub/token/rotate"), remote.delete("/api/hub/token"),
              remote.put("/api/hub/channels/x", json={"local_only": True}), remote.delete("/api/hub/channels/x"),
              remote.patch(f"/api/devices/{dev['id']}", json={"always_on": True}),
              remote.post("/api/devices", json={"name": "b", "url": "http://b.ts", "kind": "lmstudio"}),
              remote.delete(f"/api/devices/{dev['id']}"), remote.put("/api/hub/memory", json={"command": ["x"]}),
              remote.post("/api/update/check")):
        assert r.status_code == 403, r.request.url
    assert c.delete(f"/api/devices/{dev['id']}").status_code == 200


# ---- 4: cloud detection
def test_cloud_detection_uses_the_host_httpx_resolves():
    assert is_cloud_url("https://api.anthropic。com/v1")
    assert is_cloud_url("https://API.OPENAI.COM./v1")
    assert is_cloud_url("https://eu.api.openai.com/v1")
    assert not is_cloud_url("http://192.168.1.5:8080")
    assert not is_cloud_url("https://api.anthropic.com.evil.test/v1")
    assert is_cloud_url("http://")       # no host: fail closed
    assert is_cloud_url("http://x:abc")  # unparseable: fail closed


# ---- 5: boot marker
@pytest.mark.parametrize("bad", ["x", [1], None, {"a": 1}, True, -3, 1.5])
def test_wrong_typed_marker_values_count_as_zero_and_are_rewritten(tmp_path, bad):
    (tmp_path).mkdir(exist_ok=True)
    (tmp_path / "boot.json").write_text(json.dumps({"version": "0.4.0", "healthy": False, "unhealthy_starts": bad}))
    u = Updater(tmp_path, "0.4.0", installer=lambda w: None)
    assert run(u.begin_start(restart=False))["action"] == "started"
    assert json.loads((tmp_path / "boot.json").read_text())["unhealthy_starts"] == 1
    (tmp_path / "boot.json").write_text(json.dumps({"version": ["x"], "healthy": {}, "started_at": None,
                                                    "unhealthy_starts": bad}))
    assert run(u.begin_start(restart=False))["action"] == "started"


# ---- 6: memory config
@pytest.mark.parametrize("bad", [{"timeout": float("nan")}, {"timeout": float("inf")}, {"timeout": 0}, {"timeout": -1},
                                 {"timeout": 61}, {"max_snippets": 2.5}, {"max_snippets": "3"}, {"max_chars": None},
                                 {"max_chars": True}])
def test_bad_memory_numbers_are_rejected_and_not_saved(tmp_path, bad):
    c, rt, _ = make_hub(tmp_path)
    assert c.put("/api/hub/memory", json={"command": ["ok"]}).status_code == 200
    # json cannot carry NaN/Infinity strictly, but python's encoder (and many clients) send them anyway
    r = c.put("/api/hub/memory", content=json.dumps({"command": ["bad"], **bad}),
              headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert c.get("/api/hub/memory").json()["command"] == ["ok"]
    with pytest.raises(ValueError):
        clean_memory({"command": ["x"], **bad})


# ---- 7, 8: local-only and channel
def test_any_non_off_local_only_value_locks(tmp_path):
    c, rt, seen = make_hub(tmp_path)
    add(c, "cloud", "http://cloud.ts", cloud=True)
    c.put("/api/hub/routes", json={"name": "big", "device": "cloud"})
    for v in ("on", "yes", "1", "true", "TRUE", "anything"):
        assert ask(c, model="big", headers={"X-Monas-Local-Only": v}).status_code == 403, v
    for v in ("0", "false", "no", "off", ""):
        assert ask(c, model="big", headers={"X-Monas-Local-Only": v}).status_code == 200, v
    assert ask(c, model="big", local_only="on").status_code == 403
    assert ask(c, model="big", local_only="false").status_code == 200
    assert ask(c, model="big", local_only="0").status_code == 200


@pytest.mark.parametrize("bad", [["a"], {"a": 1}, 5, True])
def test_non_text_channel_is_a_400(tmp_path, bad):
    c, rt, seen = make_hub(tmp_path)
    add(c, "pc", "http://pc.ts:8080")
    c.put("/api/hub/routes", json={"name": "m", "device": "pc"})
    assert ask(c, model="m", channel=bad).status_code == 400
    assert c.post("/api/tasks", json={"prompt": "hi", "channel": bad}).status_code == 400
    assert c.post("/api/hub/resolve", json={"model": "m", "channel": bad}).status_code == 400
    assert not seen


# ---- 9, 10, 11: updater
def test_malformed_release_json_gives_a_calm_error(tmp_path):
    for rel in ([], "x", {"assets": "nope"}, {"assets": [1, None, "x"]}, {"assets": {"a": 1}}):
        u = Updater(tmp_path, "0.3.0", transport=httpx.MockTransport(lambda r, rel=rel: httpx.Response(200, json=rel)))
        out = run(u.check())
        assert out["error"] and not out["available"], rel
    u = Updater(tmp_path, "0.3.0", transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"[" * 100000)))
    assert run(u.check())["error"]


def test_download_cap_is_enforced_while_streaming(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "MAX_WHEEL_BYTES", 1000)
    sent = []

    async def chunks():
        for _ in range(100):
            sent.append(1)
            yield b"x" * 500

    def h(req):
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=release("0.4.0", digest="sha256:" + SHA))
        return httpx.Response(200, content=chunks())

    u = Updater(tmp_path, "0.3.0", transport=httpx.MockTransport(h), installer=lambda w: None)
    r = run(u.apply())
    assert not r["ok"] and "too large" in r["error"] and len(sent) < 10


def test_version_order():
    p = U.parse_version
    assert p("0.6.0.post1") > p("0.6.0") > p("0.6.0rc1") > p("0.6.0b2") > p("0.6.0a1") > p("0.6.0.dev1")
    assert p("0.6.0") == p("0.6")
    assert p("0.6.1") > p("0.6.0.post9") and p("0.10.0") > p("0.9.0")
    assert U.is_newer("0.6.0.post1", "0.6.0") and not U.is_newer("0.6.0rc1", "0.6.0")
    with pytest.raises(U.UpdateError):
        p("banana")


def test_auto_rollback_only_to_a_lower_version(tmp_path):
    u, inst = applied(tmp_path)
    assert u._can_auto_rollback()
    d = json.loads((tmp_path / "update.json").read_text())
    higher = "monas_one-0.9.0-py3-none-any.whl"
    (tmp_path / "update" / higher).write_bytes(b"x")
    (tmp_path / "update.json").write_text(json.dumps({**d, "previous_wheel": higher}))
    assert not u._can_auto_rollback()


def test_health_check_ignores_proxy_env():
    import inspect
    from monas import server
    assert "trust_env=False" in inspect.getsource(server.create_app)


# ---- 12, 13: channels keep omitted fields; docs off
def test_omitted_channel_fields_are_unchanged(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    c.put("/api/hub/channels/g", json={"local_only": True, "model": "m1"})
    got = c.put("/api/hub/channels/g", json={}).json()
    assert got["local_only"] is True and got["model"] == "m1"
    got = c.put("/api/hub/channels/g", json={"model": ""}).json()
    assert got["local_only"] is True and "model" not in got
    assert c.put("/api/hub/channels/g", json={"local_only": False}).json()["local_only"] is False
    assert c.put("/api/hub/channels/fresh", json={}).json()["local_only"] is False


def test_docs_are_off(tmp_path):
    c, rt, _ = make_hub(tmp_path)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert c.get(path).status_code == 404


# ---- 14: UI
def test_ui_pins_the_update_source_and_keeps_memory_limits():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "monas" / "ui" / "index.html").read_text()
    assert 'id="upsave"' not in html and "<input class=\"field\" id=\"uprepo\"" not in html
    assert "max_snippets" in html and "max_chars" in html
