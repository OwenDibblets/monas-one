"""Chat search, recall from past chats, and the 'learn from past chats' job."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from monas.chatindex import ChatIndex, past_chat_hits
from monas.chatstore import ChatStore
from tests.test_memserver import GOOD, LOCAL, add, ask, link, make, wait


def put(c, ch, i, role, text, ts=None):
    r = c.put(f"/api/chat/{ch}/messages/{ch}-{i:05d}-xx", json={"role": role, "content": text, **({"ts": ts} if ts else {})})
    assert r.status_code in (200, 201), r.text
    return f"{ch}-{i:05d}-xx"


def chatstore(tmp_path, msgs):
    s = ChatStore(tmp_path / "chat")
    for i, (ch, role, text) in enumerate(msgs):
        s.put(ch, f"id{i:06d}", {"role": role, "content": text})
    return s


# ---- index
def test_ranking_snippets_and_roles(tmp_path):
    s = chatstore(tmp_path, [("a", "user", "I want to learn the cello this year"), ("a", "assistant", "A cello is a great choice."),
                             ("b", "user", "Best pasta recipe with garlic?"), ("b", "user", "Which cello strings are best for a beginner? " + "pad " * 80),
                             ("c", "user", "cello cello cello")])
    ix = ChatIndex(s)
    hits = ix.search("cello strings beginner")
    assert hits[0]["message_id"] == "id000003" and hits[0]["channel"] == "b" and hits[0]["role"] == "user"
    assert "cello strings" in hits[0]["snippet"] and len(hits[0]["snippet"]) < 200 and hits[0]["score"] > hits[1]["score"]
    assert {h["channel"] for h in ix.search("cello")} == {"a", "b", "c"}
    assert [h["channel"] for h in ix.search("cello", channel="a")] == ["a", "a"]
    assert ix.search("") == [] and ix.search("zzzzqqq") == [] and len(ix.search("cello", limit=2)) == 2
    assert ix.search("pasta garlic")[0]["message_id"] == "id000002"


def test_edits_deletes_and_new_messages_keep_the_index_current(tmp_path):
    s = chatstore(tmp_path, [("a", "user", "my favourite colour is teal")])
    ix = ChatIndex(s)
    s.on_emit = ix.touch
    assert len(ix.search("teal")) == 1
    s.put("a", "late0001", {"role": "assistant", "content": "teal is calming"})            # incremental add, no rebuild
    assert len(ix.search("teal")) == 2 and ix.build_ms >= 0
    s.patch("a", "id000000", {"deleted": True})
    assert [h["message_id"] for h in ix.search("teal")] == ["late0001"]
    s.clear("a")
    assert ix.search("teal") == [] and not ix.post and ix.total == 0 and not ix.dl
    s.put("b", "x0000001", {"role": "user", "content": "now it is orange"})
    assert ix.search("orange")[0]["channel"] == "b"
    s.put("b", "x0000002", {"role": "system", "content": "orange secret system"}) if False else None


def test_restart_rebuilds_from_the_chat_files(tmp_path):
    s = chatstore(tmp_path, [("a", "user", "remember the lighthouse trip"), ("a", "user", "deleted thing lighthouse")])
    s.patch("a", "id000001", {"deleted": True})
    s2 = ChatStore(tmp_path / "chat")
    ix = ChatIndex(s2)
    assert [h["message_id"] for h in ix.search("lighthouse")] == ["id000000"]


def test_fifty_thousand_messages_build_fast(tmp_path):
    s = ChatStore(tmp_path / "chat")
    import random
    rnd = random.Random(3)
    words = [f"word{i}" for i in range(3000)]
    for ch in range(25):
        cs = s._chan(f"c{ch}")
        for i in range(2000):
            mid = f"m{ch:03d}{i:05d}"
            cs.msgs[mid] = {"id": mid, "channel": f"c{ch}", "role": "user" if i % 2 else "assistant", "seq": i, "rev": 1, "ts": i, "status": "done",
                            "deleted": False, "content": " ".join(rnd.choice(words) for _ in range(30))}
    ix = ChatIndex(s)
    t0 = time.perf_counter()
    r = ix.search("word17 word2999 word5")
    first = time.perf_counter() - t0
    assert first < 4.0 and len(ix.dl) == 50000, first                       # includes the lazy build
    t0 = time.perf_counter()
    for _ in range(20):
        ix.search("word17 word2999")
    assert (time.perf_counter() - t0) / 20 < 0.25
    print(f"build {ix.build_ms} ms, first search {first:.2f}s")


# ---- route
def test_search_route(tmp_path):
    c, app, _ = make(tmp_path)
    put(c, "work", 1, "user", "The quarterly budget review is on Thursday")
    put(c, "work", 2, "assistant", "Noted: budget review Thursday")
    put(c, "_all", 1, "user", "budget for the road trip")
    r = c.get("/api/chat/search?q=budget review").json()
    assert r["q"] == "budget review" and len(r["results"]) == 3
    top = r["results"][0]
    assert set(top) == {"message_id", "channel", "role", "ts", "snippet", "score"} and top["channel"] == "work"
    assert {x["channel"] for x in c.get("/api/chat/search?q=budget").json()["results"]} == {"work", "_all"}
    assert [x["channel"] for x in c.get("/api/chat/search?q=budget&channel=work").json()["results"]] == ["work", "work"]
    assert len(c.get("/api/chat/search?q=budget&limit=1").json()["results"]) == 1
    assert c.get("/api/chat/search").status_code == 400 and c.get("/api/chat/search?q=budget&limit=x").status_code == 400
    c.patch("/api/chat/work/messages/work-00001-xx", json={"deleted": True})
    assert len(c.get("/api/chat/search?q=budget").json()["results"]) == 2


# ---- recall from past chats
def test_snippets_from_other_chats_are_injected_with_a_label(tmp_path):
    c, app, fake = make(tmp_path)
    link(c)
    put(c, "trips", 1, "user", "We are planning a trip to Kyoto in April with my sister")
    put(c, "trips", 2, "assistant", "Kyoto in April is lovely: cherry blossoms.")
    put(c, "other", 1, "user", "Totally unrelated gardening question about tomatoes")
    q = "Where should we stay in Kyoto for the April trip?"
    r = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "local", "messages": [{"role": "user", "content": q}]})
    assert r.headers["x-monas-memory"] == "used" and r.headers["x-monas-memory-count"] == "0" and r.headers["x-monas-memory-chats"] == "2"
    sys = fake.chats()[-1][1]["messages"][0]
    assert sys["role"] == "system" and sys["content"].startswith("Earlier conversations (may be out of date")
    assert "- User: We are planning a trip to Kyoto" in sys["content"] and "- Assistant: Kyoto in April" in sys["content"]
    assert "tomatoes" not in sys["content"] and fake.chats()[-1][1]["messages"][1:] == [{"role": "user", "content": q}]
    again = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "local", "messages": [{"role": "user", "content": q}]})
    assert fake.chats()[-1][1]["messages"][0] == sys                                  # stable text
    # never the chat you are in
    c.post("/v1/chat/completions", headers={"X-Monas-Thread": "trips"}, json={"model": "local", "messages": [{"role": "user", "content": q}]})
    assert fake.chats()[-1][1]["messages"][0]["role"] == "user"
    # facts and chats share ONE system message
    add(c, "Travels with a sister who likes Kyoto food", kind="person")
    q = "Where should we stay in Kyoto for the April trip, please?"      # a new chat: a new fact shows up there
    r = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "local", "messages": [{"role": "user", "content": q}]})
    msgs = fake.chats()[-1][1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and r.headers["x-monas-memory-count"] == "1" and r.headers["x-monas-memory-chats"] == "2"
    assert msgs[0]["content"].index("What you know about the user") < msgs[0]["content"].index("Earlier conversations")


def test_past_chat_snippets_follow_the_local_only_rule_the_switch_and_the_threshold(tmp_path):
    c, app, fake = make(tmp_path)
    link(c)
    put(c, "trips", 1, "user", "We are planning a trip to Kyoto in April with my sister")
    q = "Where should we stay in Kyoto for the April trip?"
    r = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "big", "messages": [{"role": "user", "content": q}]})
    assert r.headers["x-monas-memory"] == "skipped-cloud" and "Kyoto" not in json.dumps(fake.chats()[-1][1]["messages"][:-1])
    assert r.headers["x-monas-memory-chats"] == "0"
    # a failover to a cloud device strips them too
    fake.down.add("pc.ts")
    c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "chain", "messages": [{"role": "user", "content": q}]})
    assert fake.chats()[-1][0] == "cloud.ts" and fake.chats()[-1][1]["messages"] == [{"role": "user", "content": q}]
    fake.down.clear()
    # one shared word is not enough
    r = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "local", "messages": [{"role": "user", "content": "Tell me about Kyoto"}]})
    assert r.headers["x-monas-memory"] == "none"
    # switch off
    assert c.put("/api/memory/settings", json={"use_past_chats": False}).status_code == 200
    r = c.post("/v1/chat/completions", headers={"X-Monas-Thread": "other"}, json={"model": "local", "messages": [{"role": "user", "content": q}]})
    assert r.headers["x-monas-memory"] == "none" and fake.chats()[-1][1]["messages"][0]["role"] == "user"


def test_past_chat_hits_skip_deleted_and_short_queries(tmp_path):
    s = chatstore(tmp_path, [("a", "user", "planning a Kyoto trip in April"), ("b", "user", "planning a Kyoto trip in April")])
    s.patch("b", "id000001", {"deleted": True})
    ix = ChatIndex(s)
    assert [h["channel"] for h in past_chat_hits(ix, "Kyoto trip in April?", None)] == ["a"]
    assert past_chat_hits(ix, "Kyoto?", None) == [] and past_chat_hits(ix, "Kyoto trip in April?", "a") == []


# ---- mining
def fill(c, ch, n, start=0):
    for i in range(n):
        put(c, ch, start + i, "user" if i % 2 == 0 else "assistant", f"message {i} in {ch} about oolong")


def mine_wait(c, status=("done", "failed", "cancelled"), timeout=6):
    return wait(lambda: (lambda s: s if s["status"] in status else None)(c.get("/api/memory/mine").json()), timeout)


def test_mining_chunks_each_chat_and_proposes_with_dedup_and_summary(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        fill(c, "alpha", 45)
        fill(c, "beta", 10)
        put(c, "empty", 1, "user", "")  if False else None
        n = {"i": 0}

        def ex(msgs):
            n["i"] += 1
            return json.dumps({"add": [{"text": "Prefers oolong tea"}, {"text": f"Fact number {n['i']} about tea"}]})
        fake.extract = ex
        c.put("/api/memory/settings", json={"memory_model": "local"})
        add(c, "Likes green tea a lot")
        st = c.post("/api/memory/mine", json={}).json()
        assert st["status"] == "running" and st["chats_total"] == 2
        done = mine_wait(c)
        assert done["status"] == "done" and done["chats_done"] == 2 and done["chunks_done"] == 4        # 45 -> 3 chunks of <=20, 10 -> 1
        assert len(fake.extractions()) == 4 and done["found"] == 5                                        # 1 shared fact + 4 unique
        assert done["summary"] == "Found 5 new facts from 2 chats"
        texts = [p["text"] for p in c.get("/api/memory/pending").json()["pending"]]
        assert texts.count("Prefers oolong tea") == 1 and len(texts) == 5 and c.get("/api/memory").json()["total"] == 1
        body = fake.extractions()[0][1]["messages"][1]["content"]
        assert body.count("USER:") + body.count("ASSISTANT:") == 20 and "message 0 in alpha" in body
        p0 = c.get("/api/memory/pending").json()["pending"][0]
        assert p0["source"]["channel"] in ("alpha", "beta") and p0["source"]["message_id"].startswith(("alpha-", "beta-"))
        assert c.post("/api/memory/mine", json={}).json()["status"] == "running"                          # a new run is allowed once done
        mine_wait(c)
        assert len(c.get("/api/memory/pending").json()["pending"]) >= 5


def test_mining_in_on_mode_saves_and_a_single_chat_can_be_mined(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        fill(c, "alpha", 6)
        fill(c, "beta", 6)
        fake.extract = lambda msgs: GOOD
        c.put("/api/memory/settings", json={"auto_save": "on"})
        c.post("/api/memory/mine", json={"channels": ["beta"]})
        done = mine_wait(c)
        assert done["chats_total"] == 1 and done["summary"] == "Found 1 new fact from 1 chat"
        m = c.get("/api/memory").json()["memories"]
        assert m[0]["text"] == "Prefers oolong tea" and m[0]["source"]["channel"] == "beta"
        assert all("alpha" not in json.dumps(b["messages"]) for _, b in fake.extractions())


def test_mining_validation_and_empty_cases(tmp_path):
    c, app, fake = make(tmp_path)
    assert c.get("/api/memory/mine").json() == {"status": "idle", "running": False}
    assert c.post("/api/memory/mine", json={}).status_code == 404
    put(c, "a", 1, "user", "hello there")
    for bad in ({"channels": "a"}, {"channels": [1]}, {"since": "x"}, {"since": -1}):
        assert c.post("/api/memory/mine", json=bad).status_code == 400
    assert c.post("/api/memory/mine", json={"channels": ["nonexistent"]}).status_code == 404
    assert c.post("/api/memory/mine", json={"since": 9e15}).status_code == 404
    assert c.post("/api/memory/mine/cancel", json={}).json()["status"] == "idle"


def test_mining_cap_per_run(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        for k in range(5):
            fill(c, f"chat{k}", 4)
        app.state.mine.cap = 3
        i = {"n": 0}

        def ex(msgs):
            i["n"] += 1
            return json.dumps({"add": [{"text": f"Distinct fact {i['n']} one"}, {"text": f"Distinct fact {i['n']} two"}]})
        fake.extract = ex
        c.post("/api/memory/mine", json={})
        done = mine_wait(c)
        assert done["status"] == "done" and done["capped"] is True and 3 <= done["found"] <= 4 and "limit of 3" in done["summary"]
        assert done["chats_done"] < 5


def test_mining_cancel_and_pause_while_streaming(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        fill(c, "alpha", 60)
        fake.extract = lambda msgs: '{"add":[],"forget":[]}'
        flag = {"busy": True}
        app.state.mine.busy = lambda: flag["busy"]
        app.state.mine.poll = 0.02
        c.post("/api/memory/mine", json={})
        time.sleep(0.4)
        assert not fake.extractions() and c.get("/api/memory/mine").json()["status"] == "running"       # paused: a user request is streaming
        flag["busy"] = False
        assert wait(lambda: len(fake.extractions()) >= 1)
        assert c.post("/api/memory/mine/cancel", json={}).json()["status"] in ("cancelled", "done")
        n = len(fake.extractions())
        time.sleep(0.3)
        assert len(fake.extractions()) == n and c.get("/api/memory/mine").json()["status"] in ("cancelled", "done")
        assert c.post("/api/memory/mine", json={}).status_code == 200                                   # a new job may start after a cancel
        mine_wait(c)


def test_mining_resumes_after_a_restart_from_the_saved_chunk(tmp_path):
    home = tmp_path / "home"
    c, app, fake = make(tmp_path, data=home)
    with c:
        link(c)
        fill(c, "alpha", 45)
        fill(c, "beta", 10)
    # hub 'crashed' mid-job: alpha chunk 2 done, beta not started
    state = {"id": "J1", "status": "running", "channels": ["alpha", "beta"], "ci": 0, "offset": 40, "chats_total": 2, "chats_done": 0,
             "chunks_done": 2, "found": 0, "cap": 200, "since": None, "started": time.time(), "finished": None, "summary": "", "capped": False}
    (home / "memory" / "mine.json").write_text(json.dumps(state))
    c2, app2, fake2 = make(tmp_path, data=home)
    fake2.extract = lambda msgs: '{"add":[{"text":"Plays the oboe"}]}'
    with c2:                                   # startup resumes the job
        done = mine_wait(c2)
        assert done["status"] == "done" and done["id"] == "J1" and done["chats_done"] == 2
        assert len(fake2.extractions()) == 2                       # alpha's last chunk (messages 40-44) and beta's one chunk
        assert "message 40 in alpha" in fake2.extractions()[0][1]["messages"][1]["content"] and "message 39" not in fake2.extractions()[0][1]["messages"][1]["content"]


def test_mining_uses_only_local_models_and_fails_cleanly_otherwise(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        fill(c, "alpha", 4)
        fake.extract = lambda msgs: GOOD
        c.put("/api/memory/settings", json={"memory_model": "big"})            # cloud-only model: nothing local can answer
        c.post("/api/memory/mine", json={})
        done = mine_wait(c)
        assert done["status"] == "failed" and "local" in done["error"] and not fake.extractions()
        assert all(h != "cloud.ts" for h, _ in fake.calls)


def test_the_hub_stays_usable_while_a_job_runs_and_status_has_no_text(tmp_path):
    c, app, fake = make(tmp_path)
    with c:
        link(c)
        fill(c, "alpha", 30)
        fake.extract = lambda msgs: GOOD
        c.post("/api/memory/mine", json={})
        assert ask(c, "hello").status_code == 200
        done = mine_wait(c)
        assert "oolong" not in json.dumps(done) and "channels" not in done
