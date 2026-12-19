import asyncio
import json
import os
import stat

import pytest

from monas import chatstore
from monas.chatstore import ALL, ChatError, ChatStore, legacy_id, sse_stream, utf16_len

ID1, ID2, ID3 = "01JFX8Q4M2Z7K3N9V5T1B6C0D1", "01JFX8Q4M2Z7K3N9V5T1B6C0D2", "01JFX8Q4M2Z7K3N9V5T1B6C0D3"


def user(text="hi", **kw):
    return {"role": "user", "content": text, **kw}


def make(tmp_path, **kw):
    return ChatStore(tmp_path / "chat", **kw)


def lines(tmp_path, name="x.jsonl"):
    return (tmp_path / "chat" / name).read_text().splitlines()


def test_put_is_idempotent_and_assigns_seq_and_rev(tmp_path):
    s = make(tmp_path)
    m, created = s.put("x", ID1, user("one"))
    assert created and m["seq"] == 1 and m["rev"] == 1 and m["channel"] == "x" and m["status"] == "done"
    m2, created2 = s.put("x", ID1, user("one"))
    assert not created2 and m2["rev"] == 1 and s.rev == 1 and len(lines(tmp_path)) == 1
    m3, _ = s.put("x", ID2, user("two"))
    assert m3["seq"] == 2 and m3["rev"] == 2


def test_user_message_is_immutable_and_stale_put_cannot_overwrite_a_reply(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user("original"))
    m, _ = s.put("x", ID1, user("edited", status="failed", role="assistant"))
    assert m["content"] == "original" and m["role"] == "user" and m["status"] == "done"
    s.put("x", ID2, {"role": "assistant", "status": "streaming"})
    s.gen_start("x", ID3)
    s.gen_append("x", ID3, "content", "real text")
    s.put("x", ID3, {"role": "assistant", "content": "", "status": "streaming"})  # replayed outbox op
    assert s.get("x", ID3)["content"] == "real text"


def test_seen_goes_false_to_true_only_and_react_can_be_cleared(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user())
    assert s.patch("x", ID1, {"seen": True})["seen"] is True
    r = s.rev
    assert s.patch("x", ID1, {"seen": False})["seen"] is True and s.rev == r  # no change, no new rev
    assert s.patch("x", ID1, {"react": "up", "tps": 41.2}) ["react"] == "up"
    assert s.get("x", ID1)["tps"] == 41.2
    assert s.patch("x", ID1, {"react": None})["react"] is None
    with pytest.raises(ChatError) as e:
        s.patch("x", ID1, {"content": "no"})
    assert e.value.status == 400
    with pytest.raises(ChatError) as e:
        s.patch("x", ID2, {"seen": True})
    assert e.value.status == 404


def test_tombstone_beats_updates_and_blanks_text(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user("secret"))
    m = s.patch("x", ID1, {"deleted": True})
    assert m["deleted"] and m["content"] == "" and m["dts"] > 0
    rev = s.rev
    s.patch("x", ID1, {"seen": True, "react": "up", "deleted": False})
    s.put("x", ID1, user("secret", seen=True))
    got = s.get("x", ID1)
    assert got["deleted"] and got["seen"] is False and got["react"] is None and s.rev == rev
    assert s.messages("x")["msgs"] == []
    s2 = ChatStore(tmp_path / "chat")  # still deleted after a restart
    assert s2.get("x", ID1)["deleted"]


def test_changes_returns_exactly_the_newer_revs(tmp_path):
    s = make(tmp_path)
    s.put("a", ID1, user("1"))
    s.put("b", ID2, user("2"))
    s.put("a", ID3, user("3"))
    assert [m["id"] for m in s.changes(0)["msgs"]] == [ID1, ID2, ID3]
    out = s.changes(1)
    assert [m["id"] for m in out["msgs"]] == [ID2, ID3] and out["rev"] == 3 and out["more"] is False
    assert s.changes(3)["msgs"] == [] and s.changes(99)["rev"] == 3
    s.patch("a", ID1, {"seen": True})  # an update moves the message to a new rev
    assert [m["id"] for m in s.changes(3)["msgs"]] == [ID1]
    page = s.changes(0, limit=2)
    assert page["more"] is True and page["rev"] == 3 and len(page["msgs"]) == 2
    assert [m["id"] for m in s.changes(page["rev"])["msgs"]] == [ID1]
    assert s.changes(0)["prefs"] == {"rev": 0, "values": {}}


def test_changes_since_zero_is_the_last_200_per_channel_without_tombstones(tmp_path):
    s = make(tmp_path)
    for i in range(205):
        s.put("a", f"m{i:07d}", user(str(i)))
    s.put("b", ID1, user("b"))
    s.put("b", ID2, user("gone"))
    s.patch("b", ID2, {"deleted": True})
    out = s.changes(0, limit=1000)
    ids = [m["id"] for m in out["msgs"]]
    assert len([i for i in ids if i.startswith("m")]) == 200 and "m0000000" not in ids and ID1 in ids and ID2 not in ids
    older = s.messages("a", before_seq=6)
    assert [m["seq"] for m in older["msgs"]] == [1, 2, 3, 4, 5] and older["more"] is False
    page = s.messages("a", limit=10)
    assert [m["seq"] for m in page["msgs"]] == list(range(196, 206)) and page["more"] is True


def test_torn_last_line_is_skipped_and_the_next_write_starts_clean(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user("one"))
    s.put("x", ID2, user("two"))
    path = tmp_path / "chat" / "x.jsonl"
    raw = path.read_bytes()
    path.write_bytes(raw[:-15])  # cut the second line in the middle
    s2 = ChatStore(tmp_path / "chat")
    assert [m["id"] for m in s2.messages("x")["msgs"]] == [ID1]
    s2.put("x", ID3, user("three"))
    s3 = ChatStore(tmp_path / "chat")
    assert [m["content"] for m in s3.messages("x")["msgs"]] == ["one", "three"]
    path.write_bytes(path.read_bytes() + b"not json at all\n{broken")
    assert len(ChatStore(tmp_path / "chat").messages("x")["msgs"]) == 2


def test_rev_survives_restart_even_if_meta_is_lost(tmp_path):
    s = make(tmp_path)
    for i, mid in enumerate((ID1, ID2, ID3)):
        s.put("x", mid, user(str(i)))
    s.put_prefs({"model": "q"})
    assert s.rev == 4
    (tmp_path / "chat" / "meta.json").unlink()
    (tmp_path / "chat" / "prefs.json").unlink()
    assert ChatStore(tmp_path / "chat").rev == 3
    assert ChatStore(tmp_path / "chat").put("x", "m0000000", user())[0]["rev"] == 4


def test_compaction_is_lossless_and_drops_old_tombstones(tmp_path):
    s = make(tmp_path)
    s.compact_min = 10
    s.put("x", ID1, user("keep"))
    s.put("x", ID2, user("old gone"))
    s.patch("x", ID2, {"deleted": True})
    for n in range(30):  # many updates to one message
        s.patch("x", ID1, {"tps": float(n)})
    assert len(lines(tmp_path)) < 15  # compacted along the way
    before = {m["id"]: dict(m) for m in s.chans["x"].msgs.values()}
    s.compact("x")
    assert len(lines(tmp_path)) == 2
    s2 = ChatStore(tmp_path / "chat")
    assert {m["id"]: m for m in s2.chans["x"].msgs.values()} == before
    s2.now = lambda: s.now() + 31 * 86400
    s2.compact("x")
    assert [json.loads(l)["id"] for l in lines(tmp_path)] == [ID1]


def test_files_and_folder_are_private(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX permissions")
    s = make(tmp_path)
    s.put("MindCorpus", ID1, user())
    s.put_prefs({"think": "1"})
    s.compact("MindCorpus")
    root = tmp_path / "chat"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    for f in root.iterdir():
        assert stat.S_IMODE(f.stat().st_mode) == 0o600, f.name


def test_channel_names_map_to_safe_file_names(tmp_path):
    s = make(tmp_path)
    s.put("", ID1, user())
    s.put("_all", ID2, user())
    s.put("MindCorpus", ID1, user())
    s.put("mindcorpus", ID1, user())
    s.put("con", ID1, user())
    names = sorted(p.name for p in (tmp_path / "chat").glob("*.jsonl"))
    assert len(names) == 4 and "_all.jsonl" in names and all(n == n.lower() for n in names)
    s2 = ChatStore(tmp_path / "chat")
    assert len(s2.messages(ALL)["msgs"]) == 2 and len(s2.messages("MindCorpus")["msgs"]) == 1
    for bad in ("x" * 1025, "a\ud83db"):   # the one rule shared with hub channels (see test_fix_review)
        with pytest.raises(ChatError):
            s.put(bad, ID1, user())
    for bad_id in ("short", "has space!!", "x" * 65, "../../etc/passwd"):
        with pytest.raises(ChatError):
            s.put("x", bad_id, user())


def test_limits(tmp_path, monkeypatch):
    s = make(tmp_path)
    s.put("x", ID1, user("é" * (128 * 1024)))  # exactly 256 KB of bytes
    with pytest.raises(ChatError) as e:
        s.put("x", ID2, user("a" * (256 * 1024 + 1)))
    assert e.value.status == 413
    with pytest.raises(ChatError) as e:
        s.put("x", ID2, {"role": "assistant", "content": "", "reasoning": "a" * (256 * 1024 + 1)})
    assert e.value.status == 413
    monkeypatch.setattr(chatstore, "MAX_MESSAGES", 3)
    s.put("y", "m0000001", user())
    s.put("y", "m0000002", user())
    s.put("y", "m0000003", user())
    with pytest.raises(ChatError) as e:
        s.put("y", "m0000004", user())
    assert e.value.status == 413
    s.patch("y", "m0000001", {"deleted": True})  # a deleted message frees a slot
    s.put("y", "m0000004", user())
    for bad in ({"role": "system"}, {"role": "user", "content": 5}, {"role": "user", "status": "x"},
                {"role": "user", "seen": "yes"}, {"role": "user", "tps": "fast"}, {"role": "user", "timings": []}):
        with pytest.raises(ChatError) as e:
            s.put("z", "m0000009", bad)
        assert e.value.status == 400, bad


def test_prefs_only_synced_keys_lww_and_size_limit(tmp_path):
    s = make(tmp_path)
    out = s.put_prefs({"model": "qwen3"})
    assert out["values"] == {"model": {"v": "qwen3", "rev": 1}} and out["rev"] == 1
    assert s.put_prefs({"model": "qwen3"})["rev"] == 1  # unchanged value, no new rev
    out = s.put_prefs({"think": True, "local": "0"})
    assert out["values"]["think"]["v"] == "1" and out["values"]["model"]["rev"] == 1 and out["rev"] == 3
    for bad in ({"channel": "x"}, {"wi": "1"}, {"token": "t"}, {"model": "a", "token": "t"}):
        with pytest.raises(ChatError) as e:
            s.put_prefs(bad)
        assert e.value.status == 400
    assert s.prefs["values"]["model"]["v"] == "qwen3"  # nothing from the rejected call was applied
    with pytest.raises(ChatError) as e:
        s.put_prefs({"model": "x" * 9000})
    assert e.value.status == 413 and s.rev == 3
    assert ChatStore(tmp_path / "chat").prefs == s.prefs


def test_clear_tombstones_every_message(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user())
    s.put("x", ID2, user())
    s.put("y", ID3, user())
    assert s.clear("x") == 2 and s.clear("x") == 0
    assert s.messages("x")["msgs"] == [] and len(s.messages("y")["msgs"]) == 1
    assert {m["id"] for m in s.changes(3)["msgs"]} == {ID1, ID2}
    s.put("x", "m0000005", user("new"))
    assert s.get("x", "m0000005")["seq"] == 3  # seq keeps counting


def legacy(*pairs):
    return [{"role": r, "content": c} for r, c in pairs]


def test_import_uses_deterministic_ids_and_is_idempotent(tmp_path):
    s = make(tmp_path)
    thread = legacy(("user", "hi"), ("assistant", "hello"), ("user", "hi"))
    out = s.import_threads("iphone", {"x": thread})
    assert out["imported"] == 3 and out["skipped"] == 0 and out["rev"] == s.rev
    ids = [m["id"] for m in s.messages("x")["msgs"]]
    assert ids == [legacy_id("x", "user", "hi", 0), legacy_id("x", "assistant", "hello", 0), legacy_id("x", "user", "hi", 1)]
    assert all(i.startswith("L") and len(i) == 25 for i in ids)
    m = s.messages("x")["msgs"][0]
    assert m["legacy"] is True and m["device"] == "iphone" and m["status"] == "done" and m["seen"] is True
    rev = s.rev
    again = s.import_threads("mac", {"x": thread})
    assert again["imported"] == 0 and again["skipped"] == 3 and s.rev == rev
    # a message that is not valid is skipped, not fatal
    out = s.import_threads("mac", {"x": [{"role": "tool", "content": "z"}, "junk", {"role": "user", "content": 4}]})
    assert out == {"imported": 0, "skipped": 3, "rev": s.rev}
    assert s.import_threads("mac", {"": thread})["imported"] == 3  # "" is the _all channel


def test_import_unions_divergent_chats_and_keeps_order(tmp_path):
    s = make(tmp_path)
    s.import_threads("iphone", {"x": legacy(("user", "a"), ("assistant", "b"), ("user", "c"))})
    out = s.import_threads("mac", {"x": legacy(("user", "a"), ("assistant", "b"), ("user", "d"), ("assistant", "e"))})
    assert out["imported"] == 2 and out["skipped"] == 2
    assert [m["content"] for m in s.messages("x")["msgs"]] == ["a", "b", "d", "e", "c"]
    # new messages before the first known one go in front of it
    s.import_threads("pc", {"x": legacy(("user", "z"), ("user", "a"))})
    assert [m["content"] for m in s.messages("x")["msgs"]][:2] == ["z", "a"]
    # a thread with nothing in common is added at the end
    s.import_threads("pc", {"x": legacy(("user", "p"), ("user", "q"))})
    assert [m["content"] for m in s.messages("x")["msgs"]][-2:] == ["p", "q"]
    seqs = [m["seq"] for m in s.messages("x")["msgs"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert ChatStore(tmp_path / "chat").messages("x")["msgs"] == s.messages("x")["msgs"]


def test_import_two_devices_with_different_old_chats_end_with_the_union(tmp_path):
    s = make(tmp_path)
    s.import_threads("a", {"x": legacy(("user", "1"), ("user", "2")), "y": legacy(("user", "only a"))})
    s.import_threads("b", {"x": legacy(("user", "1"), ("user", "3")), "z": legacy(("user", "only b"))})
    assert sorted(m["content"] for m in s.messages("x")["msgs"]) == ["1", "2", "3"]
    assert len(s.messages("y")["msgs"]) == 1 and len(s.messages("z")["msgs"]) == 1


def test_import_respects_the_channel_limit_and_deleted_messages_stay_deleted(tmp_path, monkeypatch):
    s = make(tmp_path)
    s.import_threads("a", {"x": legacy(("user", "keep"), ("user", "del"))})
    s.patch("x", legacy_id("x", "user", "del", 0), {"deleted": True})
    out = s.import_threads("b", {"x": legacy(("user", "keep"), ("user", "del"))})
    assert out["imported"] == 0 and len(s.messages("x")["msgs"]) == 1
    monkeypatch.setattr(chatstore, "MAX_MESSAGES", 3)
    out = s.import_threads("b", {"w": legacy(*[("user", str(i)) for i in range(5)])})
    assert out["imported"] == 3 and out["skipped"] == 2


def test_restart_marks_streaming_replies_failed(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user("q"))
    s.gen_start("x", ID2, "pc")
    s.gen_append("x", ID2, "content", "partial")
    s.put("x", ID3, {"role": "assistant", "content": "client placeholder", "status": "streaming"})
    rev = s.rev
    s2 = ChatStore(tmp_path / "chat")
    for mid in (ID2, ID3):
        m = s2.get("x", mid)
        assert m["status"] == "failed" and "restarted" in m["error"] and m["rev"] > rev
    assert s2.get("x", ID2)["content"] in ("", "partial")
    assert ChatStore(tmp_path / "chat").get("x", ID2)["status"] == "failed"
    assert {m["id"] for m in s2.changes(rev)["msgs"]} == {ID2, ID3}


def test_generation_writes_content_flushes_and_finishes(tmp_path):
    s = make(tmp_path)
    s.flush_every = 0.0
    s.put("x", ID1, user("q"))
    m = s.gen_start("x", ID2, "pc")
    assert m["status"] == "streaming" and m["seq"] == 2 and m["device"] == "pc"
    with pytest.raises(ChatError) as e:
        s.gen_start("x", ID2)
    assert e.value.status == 409
    assert s.gen_append("x", ID2, "reasoning", "think ") is None
    assert s.gen_append("x", ID2, "content", "ab") is None
    assert s.gen_append("x", ID2, "content", "\U0001F600c") is None
    assert s.get("x", ID2)["content"] == "ab\U0001F600c"
    assert len(lines(tmp_path)) >= 4  # flushed to disk as it went
    s.gen_finish("x", ID2, "done", None, 41.2, {"gen_tps": 41.2})
    m = s.get("x", ID2)
    assert m["status"] == "done" and m["tps"] == 41.2 and m["timings"]["gen_tps"] == 41.2
    assert ChatStore(tmp_path / "chat").get("x", ID2)["content"] == "ab\U0001F600c"
    # a deleted reply stops the writer; a regenerate resets the same message
    s.gen_start("x", ID2, "pc")
    assert s.get("x", ID2)["content"] == ""
    s.patch("x", ID2, {"deleted": True})
    assert s.gen_append("x", ID2, "content", "late") == "deleted"
    assert utf16_len("\U0001F600") == 2


def test_generation_stops_at_the_size_limit(tmp_path):
    s = make(tmp_path)
    s.gen_start("x", ID1)
    assert s.gen_append("x", ID1, "content", "a" * (256 * 1024)) is None
    assert s.gen_append("x", ID1, "content", "b") == "full"
    with pytest.raises(ChatError):
        s.gen_start("x", "short")


def collect(s, since, n, **setup):
    async def run():
        got = []
        agen = sse_stream(s, since)
        async def eat():
            async for text in agen:
                got.append(text)
                if len(got) >= n:
                    return
        t = asyncio.create_task(eat())
        await asyncio.sleep(0.05)
        for fn in setup.get("actions", []):
            fn()
            await asyncio.sleep(0.02)
        await asyncio.wait_for(t, 2)
        await agen.aclose()
        return got
    return asyncio.run(run())


def test_sse_replays_backlog_then_live_events_with_ids(tmp_path):
    s = make(tmp_path)
    s.put("x", ID1, user("one"))
    s.put("x", ID2, user("two"))
    got = collect(s, 1, 3, actions=[lambda: s.put("x", ID3, user("three"))])
    assert got[0].startswith(": hello")
    assert got[1].startswith("id: 2\nevent: msg\ndata: ") and json.loads(got[1].split("data: ")[1])["id"] == ID2
    assert got[2].startswith("id: 3\nevent: msg")
    assert len(s.subs) == 0  # unsubscribed once the stream is closed


def test_sse_streams_deltas_without_ids_and_prefs_events(tmp_path):
    s = make(tmp_path)
    s.gen_start("x", ID1)
    got = collect(s, None, 4, actions=[lambda: s.gen_append("x", ID1, "content", "héllo"),
                                       lambda: s.gen_append("x", ID1, "content", "!"),
                                       lambda: s.put_prefs({"model": "m"})])
    assert got[1] == 'event: delta\ndata: {"id":"%s","k":"content","at":0,"s":"héllo"}\n\n' % ID1
    assert '"at":5' in got[2] and not got[2].startswith("id:")
    assert got[3].startswith("id: ") and "event: prefs" in got[3]


def test_sse_heartbeat_and_overflow_drop(tmp_path):
    s = make(tmp_path, queue_size=3)
    s.heartbeat = 0.05
    assert collect(s, None, 3)[1:] == [": hb\n\n", ": hb\n\n"]

    async def overflow():
        agen = sse_stream(s, None)
        assert (await agen.__anext__()).startswith(": hello")
        sub = next(iter(s.subs))
        for i in range(10):
            s.put("x", f"m{i:07d}", user())
        assert sub.dropped and sub not in s.subs
        seen = [t async for t in agen]  # the stream ends by itself
        return seen
    assert len(asyncio.run(overflow())) <= 3
