"""The browse-only agent: runs tools the model asks for, only proposes tasks, and never gets memory."""
import json

import httpx
from fastapi.testclient import TestClient

from monas import webtools
from monas.server import create_app
from tests.test_hub import add
from tests.test_task_approval import wait


def call(name, **args):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_agent_browses_answers_and_only_proposes(tmp_path, monkeypatch):
    steps = [call("web_search", query="python release"), call("add_task", task="Update Python"), call("finish", answer="It is 3.x")]
    asked = []

    def model(request: httpx.Request):
        if request.url.path.endswith("/chat/completions"):
            asked.append(json.loads(request.content))
            msg = {"content": "", "tool_calls": [steps.pop(0)]}
            return httpx.Response(200, json={"choices": [{"message": msg}]})
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    async def fake_tool(client, name, args, searx):
        return "1. python.org", {"tool": "search", "text": args["query"]}

    monkeypatch.setattr(webtools, "run_tool", fake_tool)
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(model))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        assert c.put("/api/memory/settings", json={"web_access": True}).status_code == 200
        assert c.get("/api/tasks").json()["agent"] is True
        t = c.post("/api/tasks", json={"prompt": "Latest Python?", "agent": True}).json()
        wait(c, t["id"], "ready")
        done = c.get(f"/api/tasks/{t['id']}").json()
        assert done["messages"][-1]["content"] == "It is 3.x"
        assert done["activity"] == ["Searching: python release", "Suggested a task: Update Python"]
        follow = [x for x in c.get("/api/tasks").json()["tasks"] if x["id"] != t["id"]]
        assert [(x["status"], x["source"]) for x in follow] == [("proposed", "browsing agent")]
        assert [m["role"] for m in asked[0]["messages"]] == ["system", "user"]


def test_a_task_written_on_one_line_is_still_read():
    from monas.tasks import parse_proposals
    assert parse_proposals("Sure:\n\n```task Water the plants ```\nDone.") == ["Water the plants"]
    assert parse_proposals("```task\nA\n```\n```task B```") == ["A", "B"]
