"""A task with no model goes to the ready model that suits it; nothing gets loaded for it."""
import json

import httpx
from fastapi.testclient import TestClient

from monas.autopick import pick, size
from monas.server import create_app
from tests.test_hub import add
from tests.test_task_approval import wait

READY = ["qwen4-8b", "qwen4-35b-a3b-ud-q4_k_xl", "qwen3-coder-14b", "text-embedding-nomic"]


def test_pick_by_kind_of_task():
    assert size("qwen4-35b-a3b-ud-q4_k_xl") == 35 and size("gemma-2b-it") == 2 and size("mystery") == 0
    assert pick("Fix this python bug", READY) == "qwen3-coder-14b"
    assert pick("What's a synonym for happy?", READY) == "qwen4-8b"
    assert pick("Research the best routers and compare them", READY) == "qwen4-35b-a3b-ud-q4_k_xl"
    assert pick("anything", READY, agent=True) == "qwen4-35b-a3b-ud-q4_k_xl"
    assert pick("hi", ["only-one-7b"]) is None and pick("hi", ["alpha", "beta"]) is None


def test_hub_sends_a_task_to_the_suited_model_and_says_which(tmp_path):
    asked = []

    def model(request: httpx.Request):
        if request.url.path.endswith("/chat/completions"):
            asked.append(json.loads(request.content)["model"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, json={"data": [{"id": "small-8b"}, {"id": "big-35b"}]})

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(model))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        t = c.post("/api/tasks", json={"prompt": "Write an essay plan"}).json()
        wait(c, t["id"], "ready")
        assert asked[-1] == "big-35b"
        assert c.get(f"/api/tasks/{t['id']}").json()["activity"] == ["Answered by big-35b on pc"]


def test_a_channels_own_model_is_not_overridden(tmp_path):
    asked = []

    def model(request: httpx.Request):
        if request.url.path.endswith("/chat/completions"):
            asked.append(json.loads(request.content)["model"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, json={"data": [{"id": "small-8b"}, {"id": "big-35b"}]})

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(model))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        assert c.put("/api/hub/channels/work", json={"model": "small-8b"}).status_code == 200
        t = c.post("/api/tasks", json={"prompt": "Write an essay plan", "channel": "work"}).json()
        wait(c, t["id"], "ready")
        assert asked[-1] == "small-8b"
