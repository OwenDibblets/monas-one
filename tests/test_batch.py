"""Batch screenshot import: the job engine, its routes, pinned context, picture deletion."""
import asyncio
import base64
import hashlib
import json
import os
import stat
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from monas.batch import MAX_JOB_IMAGES, clean_output, system_prompt, user_text
from monas.chatstore import ChatStore
from monas.hub import sees_images
from monas.server import create_app
from tests.test_chat_api import ID1, ID2, REMOTE
from tests.test_hub import add

MODELS = [{"id": "seer-vl", "type": "vlm", "state": "loaded"}, {"id": "plain-7b", "type": "llm", "state": "loaded"}]


def jpeg(n):
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + f"shot-{n}".encode() + os.urandom(24)


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Fake:
    """A vision engine: image number i becomes 'L: hello i' and 'R: reply i' (the side of each bubble, never a name).
    `shots` maps an image number to the exact lines it answers; `fail_times` makes the first k requests for an image fail."""

    def __init__(self, models=None):
        self.models = models or MODELS
        self.index = {}          # image bytes -> number
        self.calls = []          # request bodies of chat completions
        self.fail_first = set()  # a chunk whose first image number is here answers 500
        self.delay = 0.0
        self.repeat_tail = False
        self.status = None       # (code, text) for every chat call
        self.hits = 0
        self.empty = False
        self.max_imgs = None     # more pictures than this in one call answers 400 (a small context)
        self.shots = {}          # image number -> list of lines to answer instead of the default two
        self.fail_times = {}     # image number -> how many requests for it fail (500) before one works
        self.seen = {}           # image number -> requests so far
        self.answer = None       # a fixed answer text for every request (overrides everything)

    def img_no(self, part):
        raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        return self.index[raw]

    async def __call__(self, req: httpx.Request):
        path = req.url.path
        if path.endswith("/models"):
            if "/api/v0/" in path:
                return httpx.Response(200, json={"data": self.models})
            return httpx.Response(200, json={"data": [{"id": m["id"]} for m in self.models if m["state"] == "loaded"]})
        if path.endswith("/chat/completions"):
            body = json.loads(req.content)
            self.calls.append(body)
            self.hits += 1
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.empty:
                return httpx.Response(200, json={"choices": [{"message": {"content": "  "}, "finish_reason": "stop"}]})
            if self.status:
                return httpx.Response(self.status[0], text=self.status[1])
            user = body["messages"][-1]["content"]
            nums = [self.img_no(p) for p in user if isinstance(p, dict) and p.get("type") == "image_url"]
            if self.max_imgs is not None and len(nums) > self.max_imgs:
                return httpx.Response(400, json={"error": {"message": "context length exceeded"}})
            if nums and nums[0] in self.fail_first:
                return httpx.Response(500, text="boom")
            for n in nums:
                self.seen[n] = self.seen.get(n, 0) + 1
            if len(nums) == 1 and self.seen[nums[0]] <= self.fail_times.get(nums[0], 0):
                return httpx.Response(500, text="boom")
            lines = []
            for n in nums:
                if len(nums) > 1:
                    lines.append(f"=== image {n} ===")
                lines += self.shots.get(n, [f"L: hello {n}", f"R: reply {n}"])
            if self.answer is not None:
                lines = self.answer.split("\n")
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "\n".join(lines)},
                                                          "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})
        return httpx.Response(404)


class Hub:
    def __init__(self, tmp_path, fake=None, remote=False, **client_kw):
        self.fake = fake or Fake()
        self.app = create_app(data_dir=tmp_path / "home", device_transport=httpx.MockTransport(self.fake))
        self.app.state.batch.retry_delay = 0.0
        kw = dict(REMOTE) if remote else dict(base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
        kw.update(client_kw)
        self.c = TestClient(self.app, **kw)
        self.root = tmp_path / "home"

    def __enter__(self):
        self.c.__enter__()
        return self

    def __exit__(self, *a):
        self.c.__exit__(*a)

    def device(self, name="pc", **kw):
        return add(self.c, name, f"http://{name}.ts:8080", **kw)

    def upload(self, n):
        data = jpeg(n)
        r = self.c.put("/api/chat/blob", content=data)
        assert r.status_code == 200, r.text
        self.fake.index[data] = n
        return r.json()["id"]

    def images(self, count, start=1):
        return [self.upload(i) for i in range(start, start + count)]

    def job(self, ids, **kw):
        r = self.c.post("/api/batch/jobs", json={"images": ids, **kw})
        assert r.status_code == 200, r.text
        return r.json()["id"]

    def wait(self, jid, status=("done", "failed", "cancelled"), timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            j = self.c.get(f"/api/batch/jobs/{jid}").json()
            if j["status"] in status:
                return j
            time.sleep(0.02)
        raise AssertionError(f"job stuck: {j}")

    def doc(self, jid, fmt="txt"):
        return self.c.get(f"/api/batch/docs/{jid}?format={fmt}").text

    def body(self, jid):
        """The merged messages without the manifest header and without flag marks."""
        lines = self.doc(jid, "context").split("\n")
        return [l for l in lines[1:] if l.strip() and not l.startswith("(") and not l.startswith("  [reaction")]


@pytest.fixture
def hub(tmp_path):
    with Hub(tmp_path) as h:
        h.device()
        yield h


# ---- auth: every route sits behind the guard
def test_every_batch_route_needs_the_token_once_one_is_set(tmp_path):
    h = Hub(tmp_path, remote=True)
    token = h.app.state.hub.rotate_token()
    routes = [("POST", "/api/batch/jobs"), ("GET", "/api/batch/jobs"), ("GET", "/api/batch/jobs/abc"),
              ("POST", "/api/batch/jobs/abc/cancel"), ("DELETE", "/api/batch/jobs/abc"), ("GET", "/api/batch/docs/abc"),
              ("GET", "/api/chat/x/context"), ("PUT", "/api/chat/x/context"), ("DELETE", "/api/chat/x/context"),
              ("DELETE", f"/api/chat/blob/{'a' * 64}")]
    for method, path in routes:
        assert h.c.request(method, path, json={}).status_code == 401, (method, path)
        assert h.c.request(method, path, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert h.c.request(method, path, json={}, headers={"Origin": "https://evil.example"}).status_code == 403, path
    ok = h.c.get("/api/batch/jobs", headers={"Authorization": f"Bearer {token}"})
    assert ok.status_code == 200 and ok.json() == {"jobs": []}


def test_loopback_with_a_wrong_host_header_is_refused(tmp_path):
    h = Hub(tmp_path)
    assert h.c.get("/api/batch/jobs", headers={"Host": "attacker.example"}).status_code == 403


# ---- creating a job
def test_create_validates_everything(hub):
    ids = hub.images(2)
    post = lambda **kw: hub.c.post("/api/batch/jobs", json=kw)   # noqa: E731
    assert post().status_code == 400
    assert post(images=[]).status_code == 400
    assert post(images="x").status_code == 400
    assert post(images=[ids[0], "f" * 64]).status_code == 400                   # not uploaded
    assert post(images=[ids[0], "../etc/passwd"]).status_code == 400
    assert post(images=[ids[0], 5]).status_code == 400
    assert "Screenshot 2" in post(images=[ids[0], "f" * 64]).json()["error"]["message"]
    assert post(images=ids, preset="poems").status_code == 400
    for bad in (0, 11, "6", True, 2.5):
        assert post(images=ids, chunk=bad).status_code == 400, bad
    assert post(images=ids, me_name="x" * 41).status_code == 400
    assert post(images=ids, them_name=5).status_code == 400
    assert post(images=ids, channel=5).status_code == 400
    assert post(images=ids, model=5).status_code == 400
    assert hub.c.post("/api/batch/jobs", content=b"nope").status_code == 400
    good = post(images=ids, preset="plain", chunk=10, me_name="Owen\nX", them_name="Sam", delete_images=False)
    assert good.status_code == 200 and set(good.json()) == {"id"}
    j = hub.wait(good.json()["id"])
    assert j["status"] == "done" and j["me_name"] == "Owen X" and j["chunk"] == 10 and j["total_chunks"] == 1


def test_at_most_300_screenshots(hub):
    ids = [sha(b"x%d" % i) for i in range(MAX_JOB_IMAGES + 1)]
    r = hub.c.post("/api/batch/jobs", json={"images": ids})
    assert r.status_code == 400 and "300" in r.json()["error"]["message"]
    real = [hub.upload(i) for i in range(MAX_JOB_IMAGES)]
    hub.fake.delay = 0.2
    jid = hub.job(real, chunk=10)
    assert hub.c.get(f"/api/batch/jobs/{jid}").json()["total_chunks"] == 30
    hub.c.post(f"/api/batch/jobs/{jid}/cancel")
    hub.wait(jid)


def test_job_unknown_routes(hub):
    assert hub.c.get("/api/batch/jobs/nope").status_code == 404
    assert hub.c.post("/api/batch/jobs/nope/cancel").status_code == 404
    assert hub.c.delete("/api/batch/jobs/nope").status_code == 404
    assert hub.c.get("/api/batch/docs/nope").status_code == 404


# ---- running: chunks, overlap, order
def test_chunks_in_order_and_each_screenshot_is_read_on_its_own(hub):
    ids = hub.images(14)
    jid = hub.job(ids, chunk=6, me_name="Owen", them_name="Sam")
    j = hub.wait(jid)
    assert j["status"] == "done" and j["total_chunks"] == 3 and j["done_chunks"] == 3 and j["errors"] == []
    assert j["model_used"] == "seer-vl" and j["transcript_id"] == jid and j["finished"] and j["started"]
    assert j["read"] == 14 and j["unread"] == [] and j["fmt"] == 2
    want = [l for n in range(1, 15) for l in (f"Sam: hello {n}", f"Owen: reply {n}")]
    assert hub.body(jid) == want                         # R is Owen, L is Sam: names are added by code
    assert j["words"] == len(hub.doc(jid, "context").split())
    sizes = [sum(1 for p in c["messages"][-1]["content"] if p["type"] == "image_url") for c in hub.fake.calls]
    assert sizes == [6, 6, 2]
    first = hub.fake.calls[0]
    assert first["temperature"] == 0 and first["stream"] is False and "channel" not in first
    text = first["messages"][-1]["content"][0]["text"]
    assert "<<<" not in text and "Already transcribed" not in text and "=== image N ===" in text
    for c in hub.fake.calls:                              # no transcript tail, no names, ever
        assert "Owen" not in json.dumps(c["messages"]) and "Sam" not in json.dumps(c["messages"])
    sysmsg = first["messages"][0]["content"]
    assert "R: " in sysmsg and "L: " in sysmsg and "RIGHT" in sysmsg and "never summarise" in sysmsg.lower() and "[cut]" in sysmsg
    assert all(p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in first["messages"][-1]["content"][1:])


def test_requests_never_carry_earlier_transcript_text(hub):
    jid = hub.job(hub.images(12), chunk=1)
    hub.wait(jid)
    assert len(hub.fake.calls) == 12
    for c in hub.fake.calls[1:]:
        t = c["messages"][-1]["content"][0]["text"]
        assert "hello" not in t and "reply" not in t and len(t) < 200


def test_a_model_that_repeats_earlier_messages_is_merged_not_duplicated(hub):
    # every screenshot also shows the last two messages of the one before it (as scrolling does)
    shots = {1: ["L: a very long first message that is easy to recognise", "R: second one is here too"]}
    for n in range(2, 7):
        shots[n] = [*shots[n - 1][-2:], f"L: new message {n} from claire", f"R: new reply {n} from me"]
    hub.fake.shots = shots
    jid = hub.job(hub.images(6), chunk=1)
    hub.wait(jid)
    lines = hub.body(jid)
    assert len(lines) == len(set(lines)) == 2 + 5 * 2
    assert "no-overlap" not in hub.doc(jid, "report")


def test_other_presets_use_their_own_prompts(hub):
    ids = hub.images(3)
    p = hub.job(ids, preset="plain", chunk=2, delete_images=False)
    hub.wait(p)
    s = hub.fake.calls[-1]["messages"][0]["content"]
    assert "--- image N ---" in s and "OCR" in s
    assert "--- image 3 ---" in hub.fake.calls[-1]["messages"][-1]["content"][0]["text"]
    d = hub.job(ids, preset="documents", chunk=3)
    hub.wait(d)
    assert "headings" in hub.fake.calls[-1]["messages"][0]["content"]
    assert "<<<" not in hub.fake.calls[-1]["messages"][-1]["content"][0]["text"]     # no overlap tail outside text messages


def test_prompt_helpers():
    job = {"preset": "messages", "me_name": "Owen", "them_name": "Sam", "images": ["a"] * 3, "chunk": 1}
    s = system_prompt(job)
    assert "R: " in s and "L: " in s and "Owen" not in s and "Sam" not in s and "=== image N ===" not in s
    assert "=== image N ===" in system_prompt({**job, "chunk": 4})
    assert "R:" in user_text(job, 2, 2) and "<<<" not in user_text(job, 2, 2, ["x"])
    assert "=== image N ===" in user_text(job, 1, 3)
    assert clean_output("```text\nR: hi  \nL: yo\n```") == "R: hi\nL: yo"


# ---- failures
def test_a_failed_screenshot_is_retried_three_ways_then_recorded_as_a_gap(hub):
    hub.fake.fail_first = {7}
    jid = hub.job(hub.images(14), chunk=6)
    j = hub.wait(jid)
    assert j["status"] == "done" and j["done_chunks"] == 3 and j["read"] == 13 and j["unread"] == [7]
    assert len(j["errors"]) == 1 and (j["errors"][0]["chunk"], j["errors"][0]["from"], j["errors"][0]["to"]) == (2, 7, 7)
    assert j["errors"][0]["reason"] == "other"
    lines = hub.body(jid)
    assert "[GAP: screenshot 7 not read]" in lines and "could not read" not in hub.doc(jid)
    assert lines.index("[GAP: screenshot 7 not read]") == 12 and lines[-1] == "Me: reply 14"
    assert hub.doc(jid).startswith("14 screenshots \u00b7 13 read \u00b7 1 unread (7) \u00b7 ")
    tries = [c for c in hub.fake.calls if "screenshot attached below" in c["messages"][-1]["content"][0]["text"]
             or c["messages"][-1]["content"][0]["text"].startswith("Transcribe this iMessage")]
    assert len(tries) >= 3          # the whole chunk first, then the lone screenshot three times


def test_a_slow_chunk_times_out(hub):
    hub.app.state.batch.timeout = 0.15
    hub.fake.delay = 1.0
    jid = hub.job(hub.images(2), chunk=2)
    j = hub.wait(jid)
    assert j["status"] == "done" and "no answer within" in j["errors"][0]["error"]
    assert hub.body(jid) == ["[GAP: screenshot 1 not read]", "[GAP: screenshot 2 not read]"]
    assert [e["reason"] for e in hub.c.get(f"/api/batch/jobs/{jid}").json()["errors"]] == ["timeout", "timeout"]


def test_five_chunks_failing_in_a_row_stop_the_job(hub):
    hub.fake.status = (500, "down")
    jid = hub.job(hub.images(10), chunk=1)
    j = hub.wait(jid)
    assert j["status"] == "failed" and "Stopped" in j["error"] and j["done_chunks"] == 5


def test_a_model_without_vision_fails_the_job_at_once(hub):
    hub.fake.status = (400, json.dumps({"error": {"message": "model does not support image input"}}))
    jid = hub.job(hub.images(4), chunk=2)
    j = hub.wait(jid)
    assert j["status"] == "failed" and "can't read images" in j["error"] and len(hub.fake.calls) == 1


def test_an_empty_answer_counts_as_a_failure(hub):
    hub.fake.empty = True
    j = hub.wait(hub.job(hub.images(2), chunk=2))
    assert j["status"] == "done" and "sent back nothing" in j["errors"][0]["error"]
    assert hub.body(j["id"]) == ["[GAP: screenshot 1 not read]", "[GAP: screenshot 2 not read]"]
    assert {e["reason"] for e in j["errors"]} == {"blank"}


# ---- cancel, queue, resume
def test_cancel_a_running_job(hub):
    hub.fake.delay = 0.15
    jid = hub.job(hub.images(12), chunk=2)
    hub.wait(jid, status=("running",))
    while hub.c.get(f"/api/batch/jobs/{jid}").json()["done_chunks"] < 1:
        time.sleep(0.02)
    assert hub.c.post(f"/api/batch/jobs/{jid}/cancel").status_code == 200
    j = hub.wait(jid)
    assert j["status"] == "cancelled" and 1 <= j["done_chunks"] < 6
    assert len(hub.body(jid)) == 2 * 2 * j["done_chunks"]
    n = hub.fake.hits
    time.sleep(0.4)
    assert hub.fake.hits == n          # nothing keeps running
    assert hub.c.delete(f"/api/batch/jobs/{jid}").status_code == 200
    assert hub.c.get(f"/api/batch/docs/{jid}").status_code == 404


def test_jobs_queue_one_at_a_time(hub):
    hub.fake.delay = 0.1
    a = hub.job(hub.images(4), chunk=2)
    b = hub.job(hub.images(4, start=10), chunk=2)
    jb = hub.c.get(f"/api/batch/jobs/{b}").json()
    assert jb["status"] == "queued" and jb["queue_position"] == 1
    assert hub.c.delete(f"/api/batch/jobs/{b}").status_code == 409           # cancel first
    ja = hub.c.get(f"/api/batch/jobs/{a}").json()
    assert ja["status"] in ("queued", "running")
    hub.wait(b)
    assert hub.c.get(f"/api/batch/jobs/{a}").json()["status"] == "done"      # a finished before b started
    assert [j["id"] for j in hub.c.get("/api/batch/jobs").json()["jobs"]] == [b, a]
    c = hub.job(hub.images(2, start=30), chunk=2)
    hub.c.post(f"/api/batch/jobs/{c}/cancel")
    assert hub.wait(c)["status"] == "cancelled"


def test_a_running_job_resumes_after_a_restart(tmp_path):
    fake = Fake()
    fake.delay = 0.3
    with Hub(tmp_path, fake) as h:
        h.device()
        ids = h.images(10)
        jid = h.job(ids, chunk=2)
        while h.c.get(f"/api/batch/jobs/{jid}").json()["done_chunks"] < 2:
            time.sleep(0.02)
    # the hub stopped mid-job; a half-written line from a crash is left behind
    meta = json.loads((tmp_path / "home" / "batch" / f"{jid}.json").read_text())
    assert meta["status"] == "running" and meta["done_chunks"] >= 2
    with open(tmp_path / "home" / "batch" / f"{jid}.raw.jsonl", "ab") as f:
        f.write(b'{"img": 9, "ok": true, "records": [{"img": 9, "side": "L", "text": "half a li')
    fake2 = Fake()
    fake2.index = fake.index
    with Hub(tmp_path, fake2) as h2:
        j = h2.wait(jid)
        assert j["status"] == "done" and j["done_chunks"] == 5
        want = [l for n in range(1, 11) for l in (f"Them: hello {n}", f"Me: reply {n}")]
        assert h2.body(jid) == want
        assert len(fake2.calls) == 5 - meta["done_chunks"]       # only the chunks that were left


def test_a_finished_job_stays_after_a_restart(tmp_path):
    with Hub(tmp_path) as h:
        h.device()
        jid = h.job(h.images(2), chunk=2)
        h.wait(jid)
    with Hub(tmp_path) as h2:
        assert h2.c.get(f"/api/batch/jobs/{jid}").json()["status"] == "done"
        assert "hello 2" in h2.doc(jid)
        assert h2.fake.hits == 0


# ---- routing: vision pick, local only, memory
def test_auto_picks_a_vision_model_and_favorites_come_first(tmp_path):
    fake = Fake(models=[{"id": "plain-7b", "type": "llm", "state": "loaded"}, {"id": "vl-a", "type": "vlm", "state": "loaded"},
                        {"id": "vl-b", "type": "vlm", "state": "loaded"}])
    with Hub(tmp_path, fake) as h:
        h.device()
        j = h.wait(h.job(h.images(1), model=""))
        assert j["model_used"] == "vl-a" and fake.calls[-1]["model"] == "vl-a"
        assert h.c.put("/api/prefs", json={"favs": json.dumps(["plain-7b", "vl-b"])}).status_code == 200
        j = h.wait(h.job(h.images(1, start=5), model="auto"))
        assert j["model_used"] == "vl-b"                   # the favorite that can read pictures; plain-7b is skipped
        j = h.wait(h.job(h.images(1, start=9), model="plain-7b"))
        assert j["model_used"] == "plain-7b"                # a named model is used as asked


def test_no_vision_model_is_a_clear_error(tmp_path):
    with Hub(tmp_path, Fake(models=[{"id": "plain-7b", "type": "llm", "state": "loaded"}])) as h:
        h.device()
        r = h.c.post("/api/batch/jobs", json={"images": h.images(1)})
        assert r.status_code == 404 and "read images" in r.json()["error"]["message"]
    with Hub(tmp_path / "b") as h:
        r = h.c.post("/api/batch/jobs", json={"images": h.images(1)})            # no computer at all
        assert r.status_code in (404, 503) and r.json()["error"]["message"]


def test_local_only_is_honoured_and_cloud_needs_an_explicit_choice(tmp_path):
    with Hub(tmp_path) as h:
        h.c.post("/api/devices", json={"name": "cloudy", "url": "http://api.openai.com/v1", "kind": "openai", "cloud": True})
        ids = h.images(2)
        r = h.c.post("/api/batch/jobs", json={"images": ids, "model": "seer-vl"})          # local_only defaults on
        assert r.status_code in (403, 404, 503), r.text
        h.device("pc")
        # a local computer now serves it; nothing may go to the cloud one
        j = h.wait(h.job(ids, model="seer-vl", chunk=2))
        assert j["status"] == "done" and j["local_only"] is True
        assert all(c["model"] == "seer-vl" for c in h.fake.calls)


def test_a_local_only_channel_keeps_batch_off_cloud_computers(tmp_path):
    seen_hosts = []

    class Spy(Fake):
        async def __call__(self, req):
            if req.url.path.endswith("/chat/completions"):
                seen_hosts.append(req.url.host)
            return await super().__call__(req)
    with Hub(tmp_path, Spy()) as h:
        h.c.post("/api/devices", json={"name": "cloudy", "url": "http://api.openai.com/v1", "kind": "openai", "cloud": True})
        h.c.put("/api/hub/channels/private", json={"local_only": True})
        r = h.c.post("/api/batch/jobs", json={"images": h.images(1), "channel": "private", "local_only": False})
        assert r.status_code == 403 and "local-only" in r.json()["error"]["message"]
        r = h.c.post("/api/batch/jobs", json={"images": h.images(1), "local_only": False, "model": "seer-vl"})
        assert r.status_code == 200                  # no local-only anywhere: the user chose cloud
        h.wait(r.json()["id"])
    assert set(seen_hosts) <= {"api.openai.com"}


def test_the_memory_hook_is_never_run_for_batch(tmp_path):
    marker = tmp_path / "memory-ran"
    with Hub(tmp_path) as h:
        h.device()
        cmd = [sys.executable, "-c", f"import sys;open({str(marker)!r},'w').write('x');print('secret note')"]
        assert h.c.put("/api/hub/memory", json={"command": cmd, "timeout": 5}).status_code == 200
        assert h.c.put("/api/hub/channels/mem", json={"memory": True}).status_code == 200
        jid = h.job(h.images(3), channel="mem", local_only=False, chunk=3)
        j = h.wait(jid)
        assert j["status"] == "done"
        assert not marker.exists()
        sent = h.fake.calls[-1]["messages"]
        assert [m["role"] for m in sent] == ["system", "user"] and "secret note" not in json.dumps(sent)


# ---- pictures: deleting what a job consumed
def test_images_are_deleted_after_the_job_unless_a_chat_uses_them(hub):
    ids = hub.images(4)
    kept = ids[1]
    assert hub.c.put(f"/api/chat/x/messages/{ID1}", json={"role": "user", "content": "look", "images": [kept]}).status_code == 201
    jid = hub.job(ids, chunk=2)
    j = hub.wait(jid)
    assert j["status"] == "done" and j["images_deleted"] == 3 and j["delete_images"] is True
    assert [hub.c.get(f"/api/chat/blob/{i}").status_code for i in ids] == [404, 200, 404, 404]


def test_delete_images_false_keeps_them_and_cancel_deletes(hub):
    ids = hub.images(2)
    j = hub.wait(hub.job(ids, delete_images=False))
    assert j["images_deleted"] is None and all(hub.c.get(f"/api/chat/blob/{i}").status_code == 200 for i in ids)
    more = hub.images(2, start=20)
    hub.fake.delay = 0.2
    busy = hub.job(hub.images(2, start=40), chunk=1)
    q = hub.job(more, chunk=1)                      # waits behind `busy`
    hub.c.post(f"/api/batch/jobs/{q}/cancel")
    assert hub.wait(q)["images_deleted"] is None            # a cancelled job keeps its pictures
    assert hub.c.delete(f"/api/batch/jobs/{q}").status_code == 200   # deleting the job removes them
    assert all(hub.c.get(f"/api/chat/blob/{i}").status_code == 404 for i in more)
    hub.c.post(f"/api/batch/jobs/{busy}/cancel")
    hub.wait(busy)


def test_a_waiting_job_keeps_pictures_another_job_still_needs(hub):
    ids = hub.images(2)
    hub.fake.delay = 0.2
    a = hub.job(ids, chunk=1)
    b = hub.job(ids, chunk=1)                        # the same screenshots again
    hub.wait(a)
    assert all(hub.c.get(f"/api/chat/blob/{i}").status_code == 200 for i in ids)
    j = hub.wait(b)
    assert j["status"] == "done" and all(hub.c.get(f"/api/chat/blob/{i}").status_code == 404 for i in ids)


def test_blob_delete_route(hub):
    ids = hub.images(2)
    assert hub.c.delete(f"/api/chat/blob/{'a' * 64}").status_code == 404
    assert hub.c.delete("/api/chat/blob/not-an-id").status_code == 404
    hub.c.put(f"/api/chat/x/messages/{ID1}", json={"role": "user", "content": "hi", "images": [ids[0]]})
    r = hub.c.delete(f"/api/chat/blob/{ids[0]}")
    assert r.status_code == 409 and r.json()["error"]["type"] == "busy"
    assert hub.c.get(f"/api/chat/blob/{ids[0]}").status_code == 200
    assert hub.c.delete(f"/api/chat/blob/{ids[1]}").json() == {"ok": True, "deleted": 1}
    assert hub.c.get(f"/api/chat/blob/{ids[1]}").status_code == 404
    assert hub.c.delete(f"/api/chat/blob/{ids[1]}").status_code == 404
    hub.c.post("/api/chat/x/clear")                          # the message is gone, so the picture is free
    assert hub.c.delete(f"/api/chat/blob/{ids[0]}").status_code == 200


# ---- transcript route and files
def test_doc_route_headers_and_download(hub):
    jid = hub.job(hub.images(2), chunk=2)
    hub.wait(jid)
    r = hub.c.get(f"/api/batch/docs/{jid}")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["content-security-policy"] == "default-src 'none'"
    assert r.headers["content-disposition"] == "inline" and "Them: hello 1" in r.text
    d = hub.c.get(f"/api/batch/docs/{jid}?download=1")
    assert d.headers["content-disposition"] == f'attachment; filename="transcript-{jid}.txt"'
    assert hub.c.get(f"/api/batch/docs/{jid}?download=0").headers["content-disposition"] == "inline"


def test_job_files_are_private(hub):
    jid = hub.job(hub.images(2), chunk=2)
    hub.wait(jid)
    folder = hub.root / "batch"
    if os.name != "nt":
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        for name in (f"{jid}.json", f"{jid}.txt"):
            assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600, name


def test_job_view_never_lists_picture_ids_or_text(hub):
    ids = hub.images(2)
    jid = hub.job(ids, chunk=2)
    j = hub.wait(jid)
    assert "images" in j and j["images"] == 2
    blob = json.dumps(hub.c.get("/api/batch/jobs").json())
    assert not any(i in blob for i in ids) and "hello" not in blob


def test_deleting_a_job_removes_its_files_and_unpins_it(hub):
    jid = hub.job(hub.images(2), chunk=2)
    hub.wait(jid)
    assert hub.c.put("/api/chat/school/context", json={"doc": jid, "title": "Sam"}).status_code == 200
    r = hub.c.delete(f"/api/batch/jobs/{jid}")
    assert r.status_code == 200 and r.json()["unpinned"] == 1
    assert not list((hub.root / "batch").iterdir())
    assert hub.c.get("/api/chat/school/context").json() == {"context": None}


# ---- pinned context
def test_pinning_a_transcript(hub):
    jid = hub.job(hub.images(2), chunk=2)
    hub.wait(jid)
    assert hub.c.get("/api/chat/school/context").json() == {"context": None}
    assert hub.c.put("/api/chat/school/context", json={"doc": "f" * 16, "title": "x"}).status_code == 400   # no such transcript
    assert hub.c.put("/api/chat/school/context", json={"title": "x"}).status_code == 400
    assert hub.c.put("/api/chat/school/context", json={"doc": jid, "title": 5}).status_code == 400
    r = hub.c.put("/api/chat/school/context", json={"doc": jid, "title": "Sam, Dec 9"})
    assert r.status_code == 200 and r.json()["context"]["doc"] == jid and r.json()["context"]["title"] == "Sam, Dec 9"
    got = hub.c.get("/api/chat/school/context").json()["context"]
    assert got["doc"] == jid and got["rev"] == r.json()["rev"]
    assert hub.c.get("/api/chat/other/context").json() == {"context": None}
    ch = hub.c.get("/api/chat/changes?since=0").json()
    assert ch["ctx"]["school"]["doc"] == jid
    assert hub.c.put("/api/chat/_all/context", json={"doc": jid}).json()["context"]["title"] == "Transcript"
    assert hub.c.get("/api/chat/changes?since=0").json()["ctx"].keys() == {"school", "_all"}
    assert hub.c.delete("/api/chat/school/context").status_code == 200
    assert hub.c.delete("/api/chat/school/context").status_code == 404
    assert hub.c.get("/api/chat/changes?since=0").json()["ctx"].keys() == {"_all"}
    gone = hub.c.get(f"/api/chat/changes?since={ch['rev']}").json()["ctx"]
    assert gone["school"]["doc"] is None            # a device that knew it learns it was removed


def test_context_syncs_through_the_event_stream_and_survives_a_restart(tmp_path):
    store = ChatStore(tmp_path / "chat")

    async def go():
        sub = store.subscribe()
        store.put_ctx("school", {"doc": "a" * 16, "title": "Sam"})
        rev, text = sub.queue.get_nowait()
        assert rev == store.rev and "event: ctx\n" in text and f"id: {rev}" in text
        data = json.loads([l for l in text.split("\n") if l.startswith("data:")][0][5:])
        assert data == {"channel": "school", "ctx": {"doc": "a" * 16, "title": "Sam", "rev": rev}}
        store.del_ctx("school")
        _, text = sub.queue.get_nowait()
        assert '"doc":null' in text.replace(" ", "")
        store.put_ctx("work", {"doc": "b" * 16, "title": "W"})
        from monas.chatstore import sse_stream
        frames = []
        gen = sse_stream(store, 0)
        async for chunk in gen:
            frames.append(chunk)
            if sum("event: ctx" in f for f in frames) >= 2:
                break
        await gen.aclose()
        return frames
    frames = asyncio.run(go())
    assert any('"channel":"work"' in f.replace(" ", "") for f in frames)
    again = ChatStore(tmp_path / "chat")
    assert again.get_ctx("work")["doc"] == "b" * 16 and again.get_ctx("school") is None and again.rev == store.rev


def test_context_title_is_cleaned_and_capped(tmp_path):
    store = ChatStore(tmp_path / "chat")
    c = store.put_ctx("x", {"doc": "a" * 16, "title": "t" * 500})
    assert len(c["title"]) == 120
    from monas.chatstore import ChatError
    for bad in ({"doc": "../x"}, {"doc": "a"}, {"doc": 5}, {"doc": "a" * 16, "title": ["x"]}):
        with pytest.raises(ChatError):
            store.put_ctx("x", bad)


def test_vision_name_rules():
    assert sees_images({"vision": {"m": True}}, "m") and not sees_images({"vision": {"qwen-vl": False}}, "qwen-vl")
    assert sees_images({}, "qwen2.5-vl-7b") and sees_images({}, "llama-3.2-vision") and not sees_images({}, "qwen3-14b")


def test_failed_job_keeps_pictures(hub):
    ids = hub.images(6)
    hub.fake.status = (400, '{"error":{"message":"bad"}}')
    j = hub.wait(hub.job(ids, chunk=6))
    assert j["errors"] and "bad" in j["errors"][0]["error"]
    assert j["images_deleted"] is None and all(hub.c.get(f"/api/chat/blob/{i}").status_code == 200 for i in ids)


def test_400_splits_the_chunk_until_it_fits(hub):
    ids = hub.images(6)
    hub.fake.max_imgs = 2
    j = hub.wait(hub.job(ids, chunk=6))
    assert j["status"] == "done" and not j["errors"], j
    text = hub.c.get(f"/api/batch/docs/{j['transcript_id']}").text
    for n in range(1, 7):
        assert f"hello {n}" in text


def test_broken_output_is_detected():
    from monas.batch import clean_output, looks_broken
    assert clean_output("Me: hi<|end|><|end|>") == "Me: hi"
    assert looks_broken("Sorry, I cannot answer this question. The image provided is a screenshot.")
    assert looks_broken("\n".join(["Them: same"] * 8))
    assert looks_broken("   ")
    assert looks_broken("Me: hi\nThem: hello\nMe: how are you\nThem: fine") is None
    assert looks_broken("Them: Sorry, I cannot make it tonight\nMe: ok") is None
