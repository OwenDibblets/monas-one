"""Projects are kept by the hub: a chat is in one at a time, and sizes are limited."""
import httpx
import pytest
from fastapi.testclient import TestClient

from monas.projects import MAX_FILE_TEXT, ProjectStore
from monas.server import create_app


def test_store_checks_sizes_moves_chats_and_persists(tmp_path):
    s = ProjectStore(tmp_path / "p.json")
    with pytest.raises(ValueError):
        s.create("  ")
    a, b = s.create("A")["id"], s.create("B")["id"]
    with pytest.raises(ValueError):
        s.update(a, {"files": [{"name": "x", "text": "y" * (MAX_FILE_TEXT + 1)}]})
    with pytest.raises(ValueError):
        s.update(a, {"files": [{"name": "x"}]})
    s.place(a, "chat-1", True)
    s.place(b, "chat-1", True)
    assert s.get(a)["chats"] == [] and ProjectStore(s.path).get(b)["chats"] == ["chat-1"]
    s.place(b, "chat-1", False)
    assert s.get(b)["chats"] == [] and s.delete(a) and not s.delete(a)


def test_routes(tmp_path):
    app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as c:
        p = c.post("/api/projects", json={"name": "School"}).json()
        assert c.patch(f"/api/projects/{p['id']}", json={"instructions": "Be brief"}).json()["instructions"] == "Be brief"
        assert c.post(f"/api/projects/{p['id']}/chats", json={"chat": "chat-9"}).json()["chats"] == ["chat-9"]
        assert c.get("/api/projects").json()["projects"][0]["name"] == "School"
        assert c.patch("/api/projects/nope", json={"name": "x"}).status_code == 404
        assert c.post("/api/projects", json={"name": ""}).status_code == 400
        assert c.delete(f"/api/projects/{p['id']}").json() == {"ok": True}
