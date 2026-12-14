import asyncio
import hashlib
import json
import stat

import httpx
import pytest

from monas import updater as U
from monas.updater import Updater

WHEEL = b"fake wheel bytes"
SHA = hashlib.sha256(WHEEL).hexdigest()


def release(ver="0.4.0", sums=True, digest=None, host="github.com"):
    name = f"monas_one-{ver}-py3-none-any.whl"
    assets = [{"name": name, "browser_download_url": f"https://{host}/o/r/releases/download/v{ver}/{name}"}]
    if digest:
        assets[0]["digest"] = digest
    if sums:
        assets.append({"name": "SHA256SUMS", "browser_download_url": f"https://github.com/o/r/releases/download/v{ver}/SHA256SUMS"})
    return {"tag_name": f"v{ver}", "body": "notes", "assets": assets}


def transport(rel, wheel=WHEEL, sums_hash=SHA, seen=None):
    def h(req):
        if seen is not None:
            seen.append(str(req.url))
        p = req.url.path
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=rel)
        if p.endswith("SHA256SUMS"):
            return httpx.Response(200, text=f"{sums_hash}  {rel['assets'][0]['name']}\n")
        if p.endswith(".whl"):
            return httpx.Response(200, content=wheel)
        return httpx.Response(404)
    return httpx.MockTransport(h)


def mk(tmp_path, rel, cur="0.3.1", installed=None, **kw):
    inst = installed if installed is not None else []
    u = Updater(tmp_path, cur, transport=transport(rel, **kw), installer=inst.append)
    u.set_source("o/r")
    return u, inst


def run(c):
    return asyncio.run(c)


def test_versions():
    assert U.is_newer("0.10.0", "0.9.9") and U.is_newer("1.0", "0.99") and not U.is_newer("0.3.1", "0.3.1")
    assert not U.is_newer("0.3.0", "0.3.1") and not U.is_newer("1.0.0", "1.0") and U.is_newer("v0.4", "0.3.9")


def test_settings_validation_and_perms(tmp_path):
    u = Updater(tmp_path, "0.3.1")
    for bad in ["x", "a/b/c", "../x/y", "o/r; rm", "https://github.com/o/r", "o/"]:
        with pytest.raises(ValueError):
            u.set_source(bad)
    assert u.set_source("owner/my-repo.x")["repo"] == "owner/my-repo.x"
    assert stat.S_IMODE((tmp_path / "update.json").stat().st_mode) == 0o600


def test_check_newer_and_digest_field(tmp_path):
    u, _ = mk(tmp_path, release())
    r = run(u.check())
    assert r["available"] and r["latest"] == "0.4.0" and r["sha256"] == SHA and r["error"] is None and r["notes"] == "notes"
    u2, _ = mk(tmp_path / "b", release(sums=False, digest="sha256:" + SHA))
    assert run(u2.check())["sha256"] == SHA


def test_check_older_equal(tmp_path):
    assert not run(mk(tmp_path, release("0.3.1"))[0].check())["available"]
    assert not run(mk(tmp_path / "b", release("0.2.0"))[0].check())["available"]


def test_check_errors(tmp_path):
    assert "no update source" in run(Updater(tmp_path, "0.3.1").check())["error"]
    r = run(mk(tmp_path / "b", release(sums=False))[0].check())
    assert "SHA256SUMS" in r["error"]


def test_apply_installs(tmp_path):
    u, inst = mk(tmp_path, release())
    r = run(u.apply())
    assert r["ok"] and r["installed"] == "0.4.0" and r["restart_in_s"] is None
    assert len(inst) == 1 and inst[0].read_bytes() == WHEEL


def test_apply_hash_mismatch_refused(tmp_path):
    u, inst = mk(tmp_path, release(), wheel=b"tampered")
    r = run(u.apply())
    assert not r["ok"] and "checksum" in r["error"] and not inst


def test_apply_not_newer_refused(tmp_path):
    u, inst = mk(tmp_path, release("0.3.1"))
    r = run(u.apply())
    assert not r["ok"] and not inst


def test_wrong_host_refused(tmp_path):
    seen = []
    u, inst = mk(tmp_path, release(host="evil.example.com"), seen=seen)
    r = run(u.apply())
    assert not r["ok"] and not inst
    assert not any("evil" in s for s in seen)


def test_redirect_to_bad_host_refused(tmp_path):
    def h(req):
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=release())
        if req.url.path.endswith("SHA256SUMS"):
            return httpx.Response(200, text=f"{SHA}  monas_one-0.4.0-py3-none-any.whl\n")
        return httpx.Response(302, headers={"location": "https://evil.example.com/x.whl"})
    inst = []
    u = Updater(tmp_path, "0.3.1", transport=httpx.MockTransport(h), installer=inst.append)
    u.set_source("o/r")
    assert not run(u.apply())["ok"] and not inst


def test_rollback(tmp_path):
    inst = []
    u = Updater(tmp_path, "0.3.1", transport=transport(release("0.4.0")), installer=inst.append)
    u.set_source("o/r")
    assert not run(u.rollback())["ok"]
    run(u.apply())
    u.current = "0.4.0"
    u.transport = transport(release("0.5.0"))
    run(u.apply())
    r = run(u.rollback())
    assert r["ok"] and r["installed"] == "0.4.0" and inst[-1].name.startswith("monas_one-0.4.0")


def test_restart_flag_schedules_exit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(U.Updater, "_schedule_exit", lambda self: calls.append(1))
    u, _ = mk(tmp_path, release())
    r = run(u.apply(restart=True))
    assert r["ok"] and r["restart_in_s"] == 1.5 and calls == [1]


def test_update_endpoints_exist_and_guard_code_changes(tmp_path):
    import httpx
    from fastapi.testclient import TestClient
    from monas.server import create_app
    c = TestClient(create_app(data_dir=tmp_path / "h", device_transport=httpx.MockTransport(lambda r: httpx.Response(404))), client=("127.0.0.1", 5000))
    assert "repo" in c.get("/api/update").json()
    assert c.put("/api/update", json={"repo": "not a repo"}).status_code == 400
    assert c.put("/api/update", json={"repo": "owen/monas-one"}).json()["repo"] == "owen/monas-one"
    # a request that came through Tailscale Serve is not the local window
    r = c.put("/api/update", json={"repo": "evil/x"}, headers={"X-Forwarded-For": "100.1.1.1"})
    assert r.status_code == 403
    assert c.post("/api/update/apply", json={"restart": False}, headers={"X-Forwarded-For": "100.1.1.1"}).status_code == 403


def test_release_assets_host_is_allowed():
    from monas.updater import _check_url, UpdateError
    _check_url("https://release-assets.githubusercontent.com/github-production-release-asset/1/x?sig=1")
    import pytest
    with pytest.raises(UpdateError):
        _check_url("https://evil.example/x")
    with pytest.raises(UpdateError):
        _check_url("http://release-assets.githubusercontent.com/x")
