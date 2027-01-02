"""Scheduled tasks run once when due, on your own computers, and only a person makes them."""
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from monas.schedules import ScheduleStore, next_run
from monas.server import create_app
from tests.test_hub import add
from tests.test_task_approval import wait

NOON = datetime(2027, 1, 2, 12, 0).timestamp()      # a Saturday


def test_next_run_picks_the_next_allowed_day():
    assert datetime.fromtimestamp(next_run("13:00", [], NOON)) == datetime(2027, 1, 2, 13, 0)
    assert datetime.fromtimestamp(next_run("12:00", [], NOON)) == datetime(2027, 1, 3, 12, 0)
    assert datetime.fromtimestamp(next_run("08:00", [0, 1, 2, 3, 4], NOON)) == datetime(2027, 1, 4, 8, 0)
    assert datetime.fromtimestamp(next_run("08:00", [5], NOON)) == datetime(2027, 1, 9, 8, 0)


def test_store_checks_input_persists_and_does_not_catch_up_twice(tmp_path):
    now = [NOON]
    s = ScheduleStore(tmp_path / "s.json", clock=lambda: now[0])
    for bad in (("", "08:00"), ("x", "8:00"), ("x", "25:00")):
        with pytest.raises(ValueError):
            s.create(*bad)
    with pytest.raises(ValueError):
        s.create("x", "08:00", [7])
    item = s.create("Morning news", "08:00")
    now[0] += 5 * 86400                                  # the hub was off for five days
    assert [i["id"] for i in s.due()] == [item["id"]]
    s.ran(item["id"], "t1")
    assert s.due() == [] and ScheduleStore(s.path).get(item["id"])["last_task"] == "t1"
    now[0] += 3 * 86400
    s.set_enabled(item["id"], False)
    assert s.due() == []
    assert s.set_enabled(item["id"], True)["next_run"] > now[0]


def test_hub_runs_a_due_schedule_as_a_task(tmp_path):
    def model(request: httpx.Request):
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "Here is your summary"}}]})
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(model))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        add(c, "pc", "http://pc.ts:8080")
        made = c.post("/api/schedules", json={"prompt": "Summarize", "time": "08:00", "days": [0, 2]}).json()
        assert made["enabled"] and c.get("/api/tasks").json()["tasks"] == []
        assert c.post("/api/schedules", json={"prompt": "Summarize", "time": "nope"}).status_code == 400
        run = c.post(f"/api/schedules/{made['id']}/run").json()
        wait(c, run["id"], "ready")
        assert c.get("/api/schedules").json()["schedules"][0]["last_task"] == run["id"]
        assert c.delete(f"/api/schedules/{made['id']}").json() == {"ok": True}
        assert c.delete(f"/api/schedules/{made['id']}").status_code == 404
