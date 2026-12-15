import asyncio

import httpx
from fastapi.testclient import TestClient

from monas import discovery
from monas.server import create_app


def handler(request: httpx.Request) -> httpx.Response:
    port, path = request.url.port, request.url.path
    if port == 1234 and path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "qwen3-14b"}]})
    if port == 11434 and path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "llama3"}]})
    if port == 1240 and path == "/api/status":
        return httpx.Response(200, json={"model": "qwen4"})
    raise httpx.ConnectError("refused")


def test_scan_shape_and_only_answering_ports():
    found = asyncio.run(discovery.scan(httpx.MockTransport(handler)))
    assert {f["port"] for f in found} == {1234, 1240, 11434}
    lms = next(f for f in found if f["port"] == 1234)
    assert lms == {"name": "LM Studio", "url": "http://127.0.0.1:1234", "kind": "lmstudio",
                   "models": ["qwen3-14b"], "port": 1234}


def test_scan_endpoint_marks_already_added(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(handler))
    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    c.post("/api/devices", json={"name": "me", "url": "http://localhost:1234", "kind": "lmstudio"})
    found = {f["port"]: f for f in c.get("/api/devices/scan").json()["found"]}
    assert found[1234]["already_added"] is True
    assert found[11434]["already_added"] is False
