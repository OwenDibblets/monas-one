"""Transcript quality: parsing side-labelled screenshots, merging overlapping ones, flags, failures, views, routes."""
import json
import os
import time

import httpx
import pytest

from monas import transcript as T
from monas.batch import RETRY_OPTS, SHORT_PROMPT
from tests.test_batch import Fake, Hub, jpeg

NAMES = {"me": "Owen", "them": "Claire"}


# ---- helpers -------------------------------------------------------------------------------------------------
def convo(n=30):
    """A synthetic conversation: (side, text) with distinct, fairly long texts."""
    return [("R" if i % 3 else "L", f"message number {i} about plans for the weekend and more words {i * 7}") for i in range(1, n + 1)]


def lines_of(msgs):
    return [f"{s}: {t}" for s, t in msgs]


def shot(img, text):
    recs, st = T.parse_screenshot(text, img)
    return {"img": img, "ok": True, "records": recs, "unclear": st["unclear"], "unparsed": st["unparsed"], "junk": st["junk"]}


def failed(img, reason="timeout", detail="no answer"):
    return {"img": img, "ok": False, "reason": reason, "detail": detail}


def merged(*texts, names=NAMES, total=None):
    raw = [shot(i, t) if isinstance(t, str) else t for i, t in enumerate(texts, 1)]
    return T.merge(raw, names, total)


def spoken(res):
    return [(m["speaker"], m["text"]) for m in res["messages"] if m["kind"] == "message"]


# ---- parser --------------------------------------------------------------------------------------------------
def test_parser_sides_separators_reactions_cut_and_image():
    text = ("--- Tue, Dec 9, 11:47 PM ---\nL: hey are you up\nR: yes! [cut]\n[reaction: \u2764\ufe0f]\nR: [image]\n"
            "L: [reaction: haha]\nL: see this [unclear] word\n")
    recs, st = T.parse_screenshot(text, 4)
    assert [(r["kind"], r["side"], r["text"], r["cut"]) for r in recs] == [
        ("sep", None, "Tue, Dec 9, 11:47 PM", False), ("msg", "L", "hey are you up", False), ("msg", "R", "yes!", True),
        ("reaction", None, "\u2764\ufe0f", False), ("image", "R", "[image]", False), ("reaction", "L", "haha", False),
        ("msg", "L", "see this [unclear] word", False)]
    assert all(r["img"] == 4 for r in recs) and st == {"unparsed": 0, "junk": [], "unclear": 1}


def test_parser_junk_lines_never_crash():
    recs, st = T.parse_screenshot("Here is the transcript:\nR: first\nand a stray line\nL:\n**L:** bold label\n\x00weird\n", 1)
    assert [(r["side"], r["text"]) for r in recs] == [("R", "first and a stray line"), ("L", "bold label \x00weird")]
    assert recs[0]["joined"] and st["unparsed"] == 1 and st["junk"] == ["Here is the transcript:"]
    for bad in ("", None, "   \n\n", "R:", "---", "[reaction:", "=== image 3 ==="):
        assert T.parse_screenshot(bad, 1)[0] == []


def test_split_images_needs_every_separator_once():
    t = "=== image 3 ===\nL: a\n=== image 4 ===\nR: b\nR: c"
    assert T.split_images(t, [3, 4]) == {3: "L: a", 4: "R: b\nR: c"}
    assert T.split_images(t, [3, 4, 5]) is None and T.split_images("L: a", [3]) is None
    assert T.split_images("=== image 3 ===\nx\n=== image 3 ===\ny", [3]) is None


def test_normalisation_and_similarity():
    assert T.norm("Yeah, it's AMAZING \U0001f60a!!") == "yeahitsamazing"
    assert T.norm("\U0001f60a\U0001f60a") == "\U0001f60a\U0001f60a"
    assert T.similar("see you at the lake house tomorrow", "see you at the lake house tomorow")        # one OCR slip
    assert not T.similar("meet at 5 at the lake house now", "meet at 6 at the lake house now")         # another number
    assert not T.similar("okay", "okey") and not T.similar("see you at the lake house", "completely different sentence here")


# ---- merge: overlaps -----------------------------------------------------------------------------------------
def test_three_overlapping_screenshots_give_exactly_the_original_sequence_with_provenance():
    c = convo(30)
    a, b, d = c[0:12], c[8:22], c[16:30]            # overlaps of 4 and 6 messages
    res = merged("\n".join(lines_of(a)), "\n".join(lines_of(b)), "\n".join(lines_of(d)))
    assert [(m["side"], m["text"]) for m in res["messages"]] == [({"R": "right", "L": "left"}[s], t) for s, t in c]
    assert [m["sources"] for m in res["messages"]] == [[1]] * 8 + [[1, 2]] * 4 + [[2]] * 4 + [[2, 3]] * 6 + [[3]] * 8
    assert all(m["flags"] == [] and m["speaker_confidence"] == 1.0 for m in res["messages"])
    assert res["manifest"]["items"] == 0 and [m["seq"] for m in res["messages"]] == list(range(1, 31))
    assert {m["speaker"] for m in res["messages"] if m["side"] == "right"} == {"Owen"}
    assert {m["speaker"] for m in res["messages"] if m["side"] == "left"} == {"Claire"}


@pytest.mark.parametrize("overlap", [2, 3, 6])
def test_overlap_windows(overlap):
    c = convo(30)
    parts, start = [], 0
    while start < 30:
        parts.append(c[start:start + 10])
        start += 10 - overlap
    res = merged(*["\n".join(lines_of(p)) for p in parts])
    assert [t for _, t in spoken(res)] == [t for _, t in c]


def test_overlap_tolerates_emoji_and_one_character_differences():
    c = convo(12)
    a = lines_of(c[0:8])
    b = lines_of(c[5:12])
    b[0] += " \U0001f602"                                   # emoji only in the second reading
    b[1] = b[1].replace("weekend", "weekand")                 # a one-letter OCR slip
    res = merged("\n".join(a), "\n".join(b))
    assert len(res["messages"]) == 12 and [m["sources"] for m in res["messages"][5:8]] == [[1, 2]] * 3
    assert res["messages"][5]["text"] == c[5][1]            # the first reading is kept
    assert res["manifest"]["items"] == 0


def test_a_message_cut_at_the_bottom_is_completed_by_the_next_screenshot():
    full = "Hopefully I can snatch it from the library before somebody else takes the last copy tonight"
    a = ["L: first thing to say here", "R: Hopefully I can snatch it from the li [cut]"]
    b = [f"R: {full}", "L: and after that something else"]
    res = merged("\n".join(a), "\n".join(b))
    assert spoken(res) == [("Claire", "first thing to say here"), ("Owen", full), ("Claire", "and after that something else")]
    assert res["messages"][1]["sources"] == [1, 2] and res["messages"][1]["flags"] == [] and not res["messages"][1]["cut"]


def test_a_cut_message_continued_by_a_piece_that_overlaps_its_end():
    a = ["R: this is the start of a long message that keeps going and going until the [cut]"]
    b = ["R: going and going until the very end of it all [cut]", "L: reply"]
    res = merged("\n".join(a), "\n".join(b))
    assert spoken(res)[0] == ("Owen", "this is the start of a long message that keeps going and going until the very end of it all")
    assert res["messages"][0]["flags"] == ["truncated"] and res["messages"][0]["cut"]     # still cut: more was off screen


def test_a_cut_message_never_completed_is_flagged_truncated():
    res = merged("L: a normal one\nR: and then a message cut off at the botto [cut]")
    m = res["messages"][1]
    assert m["flags"] == ["truncated"] and m["speaker_confidence"] == 0.8
    assert [d["kind"] for d in res["discrepancies"]] == ["truncated"]
    assert "\u2691" in T.render_txt(res) and "[cut]" in T.render_txt(res) and "[cut]" not in T.render_context(res)


def test_a_genuine_repeat_is_kept_and_flagged():
    res = merged("L: want to get dinner later tonight\nR: sounds good to me\nL: great\nR: sounds good to me\nL: see you then")
    assert [t for _, t in spoken(res)].count("sounds good to me") == 2
    flagged = [m for m in res["messages"] if "possible-duplicate" in m["flags"]]
    assert len(flagged) == 2 and res["manifest"]["items"] == 2
    # the same repeat across a screenshot boundary with no overlap is also kept
    res = merged("L: hello there you\nR: sounds good to me", "R: sounds good to me\nL: see you then")
    assert [t for _, t in spoken(res)].count("sounds good to me") == 2
    assert any("possible-duplicate" in m["flags"] for m in res["messages"])


def test_an_overlap_is_never_mistaken_for_a_repeat():
    c = convo(14)
    res = merged("\n".join(lines_of(c[:8])), "\n".join(lines_of(c[6:])))
    assert len(res["messages"]) == 14 and not any(m["flags"] for m in res["messages"])


def test_one_long_unique_message_is_enough_for_an_overlap_but_a_short_one_is_not():
    long_ = "this is a really quite long message that nobody would send twice"
    res = merged(f"L: before\nR: {long_}", f"R: {long_}\nL: after it")
    assert [t for _, t in spoken(res)] == ["before", long_, "after it"]
    res = merged("L: before\nR: okay then", "R: okay then\nL: after it")
    assert len(res["messages"]) == 4 and "no-overlap" in res["messages"][2]["flags"]
    assert [t for _, t in spoken(res)].count("okay then") == 2


def test_date_separators_count_as_anchors():
    a = "--- Tue, Dec 9, 11:47 PM ---\nL: one\nR: two"
    b = "--- Tue, Dec 9, 11:47 PM ---\nL: one\nR: two\nL: three"
    res = merged(a, b)
    assert [m["text"] for m in res["messages"]] == ["Tue, Dec 9, 11:47 PM", "one", "two", "three"]
    assert [m["sources"] for m in res["messages"]][:3] == [[1, 2]] * 3


def test_screenshot_inside_the_earlier_ones_adds_nothing():
    c = convo(12)
    res = merged("\n".join(lines_of(c)), "\n".join(lines_of(c[3:8])))
    assert len(res["messages"]) == 12 and res["messages"][4]["sources"] == [1, 2]


def test_no_overlap_is_appended_flagged_and_logged():
    c = convo(12)
    res = merged("\n".join(lines_of(c[:5])), "\n".join(lines_of(c[8:])))
    assert len(res["messages"]) == 9 and res["messages"][5]["flags"] == ["no-overlap"]
    assert [(d["kind"], d["seq"]) for d in res["discrepancies"]] == [("no-overlap", 6)]
    assert res["manifest"]["items"] == 1 and "\u2691" in T.render_txt(res).split("\n")[2 + 5]


def test_nothing_is_reordered():
    # a reply that the model saw before its question in a later screenshot stays where the first reading put it
    a = "L: question one is here for you, can you see it\nR: answer to question one, yes I can see it fine"
    b = "R: answer to question one, yes I can see it fine\nL: question two is for you too"
    assert [t for _, t in spoken(merged(a, b))] == ["question one is here for you, can you see it",
                                                    "answer to question one, yes I can see it fine", "question two is for you too"]


# ---- merge: flags --------------------------------------------------------------------------------------------
def test_check_speaker_when_a_message_names_its_own_speaker():
    res = merged("R: hello\nL: Yeah it's amazing claire\nR: ok Claire, see you\nL: bye", names=NAMES)
    flags = {m["text"]: m["flags"] for m in res["messages"]}
    assert flags["Yeah it's amazing claire"] == ["check-speaker"] and flags["ok Claire, see you"] == []
    assert res["messages"][1]["speaker_confidence"] == 0.5
    assert merged("L: amazing claire", names={})["messages"][0]["flags"] == []     # default names are never checked


def test_side_conflict_is_flagged_on_both_and_never_fixed():
    a = "L: I really love how this turned out so much\nR: me too"
    b = "R: me too\nL: something in between\nR: I really love how this turned out so much!"
    res = merged(a, b)
    twins = [m for m in res["messages"] if "love how this turned out" in m["text"]]
    assert len(twins) == 2 and {m["side"] for m in twins} == {"left", "right"}
    assert all(m["flags"] == ["side-conflict"] and m["speaker_confidence"] == 0.5 for m in twins)
    assert sum(d["kind"] == "side-conflict" for d in res["discrepancies"]) == 2


def test_short_messages_do_not_cause_side_conflicts():
    res = merged("L: ok sounds good\nR: haha yes", "L: haha yes\nR: ok sounds good")
    assert not any("side-conflict" in m["flags"] for m in res["messages"])


def test_reactions_attach_to_their_message_and_orphans_are_logged():
    res = merged("[reaction: \u2764\ufe0f]\nL: a message\n[reaction: haha]\nR: another one")
    assert res["messages"][0]["reactions"] == ["haha"] and res["messages"][1]["reactions"] == []
    assert [d["kind"] for d in res["discrepancies"]] == ["orphan-reaction"] and res["manifest"]["items"] == 1
    txt = T.render_txt(res)
    assert "Claire: a message\n  [reaction: haha]\nOwen: another one" in txt


def test_unparsed_lines_are_logged_not_dropped_silently():
    res = merged("Sure! Here you go:\nL: hi")
    assert [d["kind"] for d in res["discrepancies"]] == ["unparsed"] and "Sure! Here you go:" in res["discrepancies"][0]["detail"]


# ---- merge: failures and manifest -----------------------------------------------------------------------------
def test_failed_screenshot_becomes_a_gap_line_and_a_manifest_entry():
    c = convo(20)
    res = merged("\n".join(lines_of(c[:6])), failed(2, "timeout", "no answer within 300 seconds"), "\n".join(lines_of(c[12:])), total=3)
    texts = [m["text"] for m in res["messages"]]
    assert texts[6] == "[GAP: screenshot 2 not read]" and res["messages"][6]["kind"] == "gap"
    assert res["messages"][7]["flags"] == []                            # the gap explains the missing overlap
    man = res["manifest"]
    assert (man["total"], man["read"], man["failed"], man["items"]) == (3, 2, [{"img": 2, "reason": "timeout", "detail": "no answer within 300 seconds"}], 0)
    head = T.render_txt(res).split("\n")[0]
    assert head == "3 screenshots \u00b7 2 read \u00b7 1 unread (2) \u00b7 0 items to check"
    assert "[GAP: screenshot 2 not read]" in T.render_context(res) and "timeout" in T.render_report(res)


def test_screenshots_never_processed_are_counted():
    res = merged("L: hi there", total=5)
    assert res["manifest"]["unprocessed"] == 4 and "4 not processed" in T.render_txt(res)


def test_views_header_context_and_jsonl_schema():
    res = merged("L: Yeah it's amazing claire\nR: hello\n[reaction: \u2764\ufe0f]\nR: [image]", "R: unrelated text there\nL: more")
    txt, ctx = T.render_txt(res), T.render_context(res)
    assert txt.split("\n")[0].endswith("2 items to check") and "Claire: Yeah it's amazing claire \u2691" in txt
    assert "\u2691" not in ctx and ctx.split("\n")[0] == "2 screenshots \u00b7 2 read" and ctx.split("\n")[1] == "(2 items flagged)"
    rows = [json.loads(l) for l in T.render_jsonl(res).splitlines()]
    assert len(rows) == len(res["messages"])
    for r in rows:
        assert {"seq", "sources", "speaker", "speaker_confidence", "speaker_method", "side", "text", "image_placeholder", "reactions", "flags"} <= set(r)
        assert r["speaker_method"] == "alignment" and isinstance(r["speaker_confidence"], float) and r["side"] in ("left", "right", None)
    assert rows[0]["speaker"] == "Claire" and rows[0]["flags"] == ["check-speaker"] and rows[0]["speaker_confidence"] == 0.5
    assert rows[1]["reactions"] == ["\u2764\ufe0f"] and rows[2]["image_placeholder"] is True and rows[1]["image_placeholder"] is False


def test_merge_is_pure_and_repeatable():
    c = convo(30)
    raw = [shot(1, "\n".join(lines_of(c[:14]))), failed(2), shot(3, "\n".join(lines_of(c[10:24]))), shot(4, "\n".join(lines_of(c[20:])))]
    snapshot = json.dumps(raw, sort_keys=True)
    a, b = T.merge(raw, NAMES, 4), T.merge(json.loads(snapshot), NAMES, 4)
    assert a == b and T.render_txt(a) == T.render_txt(b) and T.render_jsonl(a) == T.render_jsonl(b) and T.render_report(a) == T.render_report(b)
    assert json.dumps(raw, sort_keys=True) == snapshot              # the input is not modified


# ---- the job engine: ladder, raw file, routes ---------------------------------------------------------------
@pytest.fixture
def hub(tmp_path):
    with Hub(tmp_path) as h:
        h.device()
        yield h


def test_retry_ladder_succeeds_on_the_third_attempt(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import io
    buf = io.BytesIO()
    Image.new("RGB", (300, 600), "white").save(buf, "PNG")
    png = buf.getvalue()

    class Ladder(Fake):
        def img_no(self, part):
            return 1
    fake = Ladder()
    with Hub(tmp_path, fake) as h:
        h.device()
        r = h.c.put("/api/chat/blob", content=png)
        iid = r.json()["id"]
        fake.fail_times = {1: 2}
        j = h.wait(h.job([iid]))
        assert j["status"] == "done" and j["read"] == 1 and j["errors"] == []
        assert len(fake.calls) == 3
        c1, c2, c3 = fake.calls
        assert c1["temperature"] == 0 and "frequency_penalty" not in c1 and c1["messages"][0]["role"] == "system"
        assert c2["temperature"] == RETRY_OPTS["temperature"] and c2["frequency_penalty"] == 0.3 and c2["repeat_penalty"] == 1.1
        assert "enable_thinking" not in c2 and c2["max_tokens"] == 2048                      # the plain request
        assert c3["messages"][0]["role"] == "user" and c3["messages"][0]["content"][0]["text"] == SHORT_PROMPT
        import base64
        url = c3["messages"][0]["content"][1]["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        assert im.size == (450, 900)                                                         # smaller than 1568: enlarged 1.5x
        assert h.body(j["id"]) == ["Them: hello 1", "Me: reply 1"]


def test_ladder_big_pictures_are_shrunk_to_1568():
    import asyncio
    import io
    Image = pytest.importorskip("PIL.Image")
    from monas.batch import recode
    buf = io.BytesIO()
    Image.new("RGBA", (2000, 3000), (255, 0, 0, 128)).save(buf, "PNG")
    data, mime = asyncio.run(recode(buf.getvalue(), "image/png"))
    assert mime == "image/jpeg" and Image.open(io.BytesIO(data)).size == (1045, 1568)
    assert asyncio.run(recode(b"not a picture", "image/jpeg")) == (b"not a picture", "image/jpeg")


def test_all_attempts_failing_gives_a_gap_and_a_reason(hub):
    hub.fake.fail_times = {2: 99}
    j = hub.wait(hub.job(hub.images(3)))
    assert j["status"] == "done" and j["unread"] == [2] and j["read"] == 2
    assert len(hub.fake.calls) == 5                                                       # 1 + 3 attempts + 1
    assert sum(1 for c in hub.fake.calls if c["messages"][0]["role"] == "user") == 1       # one short-prompt attempt
    assert j["errors"][0]["reason"] == "other" and "500" in j["errors"][0]["error"]
    assert "[GAP: screenshot 2 not read]" in hub.body(j["id"])
    rep = hub.doc(j["id"], "report")
    assert "unread: 1" in rep and "    2: other" in rep


@pytest.mark.parametrize("answer,reason", [("   ", "blank"), ("Sorry, I cannot help with that request.", "refused"),
                                           ("\n".join(["R: same"] * 8), "loop"), ("no bubbles here at all", "blank")])
def test_failure_reasons(hub, answer, reason):
    hub.fake.answer = answer
    j = hub.wait(hub.job(hub.images(1)))
    assert j["unread"] == [1] and j["errors"][0]["reason"] == reason


def test_slow_answer_reason_is_timeout(hub):
    hub.app.state.batch.timeout = 0.1
    hub.fake.delay = 0.5
    j = hub.wait(hub.job(hub.images(1)))
    assert j["errors"][0]["reason"] == "timeout"


def test_undecodable_answer_reason(tmp_path):
    class Bad(Fake):
        async def __call__(self, req):
            if req.url.path.endswith("/chat/completions"):
                return httpx.Response(200, text="<html>not json</html>")
            return await super().__call__(req)
    with Hub(tmp_path, Bad()) as h:
        h.device()
        j = h.wait(h.job(h.images(1)))
        assert j["errors"][0]["reason"] == "decode error"


def test_chunk_greater_than_one_falls_back_to_single_reads_when_separators_are_missing(tmp_path):
    class Sloppy(Fake):
        multi = 0

        async def __call__(self, req):
            if req.url.path.endswith("/chat/completions"):
                body = json.loads(req.content)
                if sum(1 for p in body["messages"][-1]["content"] if isinstance(p, dict) and p.get("type") == "image_url") > 1:
                    self.multi += 1
                    return httpx.Response(200, json={"choices": [{"message": {"content": "L: all of it\nR: in one blob"}, "finish_reason": "stop"}]})
            return await super().__call__(req)
    fake = Sloppy()
    with Hub(tmp_path, fake) as h:
        h.device()
        jid = h.job(h.images(4), chunk=4, me_name="Me", them_name="Them")
        j = h.wait(jid)
        assert j["status"] == "done" and fake.multi == 1 and j["read"] == 4
        want = [l for n in range(1, 5) for l in (f"Them: hello {n}", f"Me: reply {n}")]
        assert h.body(jid) == want                                  # nothing from the blob answer, every picture read alone


def test_chunk_greater_than_one_attributes_records_to_the_marked_images(hub):
    c = convo(12)
    hub.fake.shots = {1: lines_of(c[0:7]), 2: lines_of(c[5:12])}
    jid = hub.job(hub.images(2), chunk=2)
    j = hub.wait(jid)
    assert j["status"] == "done" and len(hub.fake.calls) == 1
    rows = [json.loads(l) for l in hub.doc(jid, "jsonl").splitlines()]
    assert len(rows) == 12 and [r["sources"] for r in rows[5:7]] == [[1, 2], [1, 2]] and rows[0]["sources"] == [1] and rows[-1]["sources"] == [2]


def test_raw_file_is_private_and_holds_parsed_records(hub):
    jid = hub.job(hub.images(3))
    hub.wait(jid)
    p = hub.root / "batch" / f"{jid}.raw.jsonl"
    if os.name != "nt":
        assert oct(p.stat().st_mode & 0o777) == "0o600"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    assert [r["img"] for r in rows] == [1, 2, 3] and all(r["ok"] for r in rows)
    assert rows[0]["records"] == [{"img": 1, "side": "L", "text": "hello 1", "kind": "msg", "cut": False},
                                  {"img": 1, "side": "R", "text": "reply 1", "kind": "msg", "cut": False}]


def test_the_transcript_is_rendered_from_raw_and_rerendering_is_identical(tmp_path):
    fake = Fake()
    c = convo(30)
    fake.shots = {1: lines_of(c[0:12]), 2: lines_of(c[8:22]), 3: lines_of(c[16:30])}
    with Hub(tmp_path, fake) as h:
        h.device()
        jid = h.job(h.images(3), me_name="Owen", them_name="Claire")
        j = h.wait(jid)
        assert j["read"] == 3 and j["items"] == 0
        first = {f: h.doc(jid, f) for f in ("txt", "context", "jsonl", "report")}
        again = {f: h.doc(jid, f) for f in first}
        assert first == again
        assert (h.root / "batch" / f"{jid}.txt").read_text() == first["txt"]              # the file is the render
        assert first["txt"].split("\n")[0] == "3 screenshots \u00b7 3 read \u00b7 0 items to check"
        assert len([l for l in first["jsonl"].splitlines()]) == 30
        raw = (h.root / "batch" / f"{jid}.raw.jsonl").read_bytes()
        # a pure function of the raw file
        direct = T.merge([json.loads(l) for l in raw.decode().splitlines()], NAMES, 3)
        assert T.render_txt(direct) == first["txt"]
    with Hub(tmp_path, fake) as h2:                                                           # and after a restart
        assert {f: h2.doc(jid, f) for f in first} == first
        # a better merge later: edit the raw file's records and the output changes with no images involved
        assert fake.hits == 3                                                                 # nothing was read again


def test_resume_mid_job_keeps_the_raw_file_consistent(tmp_path):
    fake = Fake()
    c = convo(30)
    fake.shots = {n: lines_of(c[(n - 1) * 3:(n - 1) * 3 + 6]) for n in range(1, 10)}
    fake.delay = 0.25
    with Hub(tmp_path, fake) as h:
        h.device()
        ids = h.images(9)
        jid = h.job(ids, me_name="Owen", them_name="Claire")
        while h.c.get(f"/api/batch/jobs/{jid}").json()["done_chunks"] < 3:
            time.sleep(0.02)
    meta = json.loads((tmp_path / "home" / "batch" / f"{jid}.json").read_text())
    done = meta["done_chunks"]
    with open(tmp_path / "home" / "batch" / f"{jid}.raw.jsonl", "ab") as f:
        f.write(b'{"img": 99, "ok": tr')                       # a torn write from the crash
    fake2 = Fake()
    fake2.shots, fake2.index = fake.shots, fake.index
    with Hub(tmp_path, fake2) as h2:
        j = h2.wait(jid)
        assert j["status"] == "done" and j["read"] == 9 and len(fake2.calls) == 9 - done
        rows = [json.loads(l) for l in (tmp_path / "home" / "batch" / f"{jid}.raw.jsonl").read_text().splitlines()]
        assert [r["img"] for r in rows] == list(range(1, 10))
        assert [t for t in h2.body(jid)] == [f"{'Owen' if i % 3 else 'Claire'}: {t}" for i, (s, t) in enumerate(c, 1)]
        assert j["items"] == 0


def test_old_jobs_without_raw_data_still_show_their_text(tmp_path):
    from monas.hub import write_private
    d = tmp_path / "home" / "batch"
    d.mkdir(parents=True)
    jid = "ab" * 8
    job = {"id": jid, "status": "done", "preset": "messages", "model": "", "model_used": "x", "chunk": 1, "images": ["f" * 64],
           "total_chunks": 1, "done_chunks": 1, "errors": [], "words": 4, "tx_len": 22, "created": 1.0, "started": 1.0, "finished": 2.0,
           "transcript_id": jid, "title": "old", "delete_images": True, "images_deleted": 1, "error": None, "local_only": True,
           "channel": None, "me_name": "", "them_name": ""}
    write_private(d / f"{jid}.json", json.dumps(job))
    (d / f"{jid}.txt").write_text("Them: old text\nMe: old reply\n")
    stuck = dict(job, id="cd" * 8, status="running")
    write_private(d / f"{stuck['id']}.json", json.dumps(stuck))
    with Hub(tmp_path) as h:
        assert h.doc(jid) == "Them: old text\nMe: old reply\n" and h.doc(jid, "context") == h.doc(jid)
        assert h.c.get(f"/api/batch/docs/{jid}?format=jsonl").status_code == 404
        assert h.c.get(f"/api/batch/docs/{jid}?format=report").status_code == 404
        assert h.c.get(f"/api/batch/jobs/{jid}").json()["fmt"] is None
        s = h.c.get(f"/api/batch/jobs/{stuck['id']}").json()                 # an unfinished 0.7.3 job cannot be re-merged
        assert s["status"] == "failed" and "older version" in s["error"]


def test_doc_routes_formats_and_headers(hub):
    jid = hub.job(hub.images(2), me_name="Owen", them_name="Claire")
    hub.wait(jid)
    for fmt, ctype, name in (("jsonl", "application/x-ndjson", f"transcript-{jid}.jsonl"), ("report", "text/plain", f"report-{jid}.txt"),
                             ("txt", "text/plain", f"transcript-{jid}.txt"), ("context", "text/plain", f"transcript-{jid}.txt")):
        r = hub.c.get(f"/api/batch/docs/{jid}?format={fmt}")
        assert r.status_code == 200 and r.headers["content-type"].startswith(ctype), fmt
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["content-security-policy"] == "default-src 'none'"
        assert r.headers["content-disposition"] == "inline" and r.headers["cache-control"] == "no-store"
        d = hub.c.get(f"/api/batch/docs/{jid}?format={fmt}&download=1")
        assert d.headers["content-disposition"] == f'attachment; filename="{name}"'
    assert hub.c.get(f"/api/batch/docs/{jid}?format=docx").status_code == 400
    assert hub.c.get("/api/batch/docs/nope?format=jsonl").status_code == 404
    rep = hub.doc(jid, "report")
    assert rep.startswith("Import report\n2 screenshots \u00b7 2 read") and "right of the screen are Owen" in rep and "alignment" in rep
    rows = [json.loads(l) for l in hub.doc(jid, "jsonl").splitlines()]
    assert [(r["speaker"], r["side"], r["text"]) for r in rows] == [("Claire", "left", "hello 1"), ("Owen", "right", "reply 1"),
                                                                     ("Claire", "left", "hello 2"), ("Owen", "right", "reply 2")]


def test_documents_and_plain_presets_are_unchanged(hub):
    ids = hub.images(3)
    for preset in ("documents", "plain"):
        j = hub.wait(hub.job(ids, preset=preset, chunk=3, delete_images=False))
        assert j["fmt"] is None and j["status"] == "done" and j["read"] == 3
        assert hub.c.get(f"/api/batch/docs/{j['id']}?format=jsonl").status_code == 404
    hub.fake.fail_first = {1}
    j = hub.wait(hub.job(ids, preset="documents", chunk=3, delete_images=False))
    assert "[chunk 1: could not read screenshots 1-3]" in hub.doc(j["id"]) and j["unread"] == [1, 2, 3]


def test_pinned_context_is_the_clean_text(hub):
    hub.fake.shots = {1: ["L: Yeah it's amazing claire", "R: ok"]}
    jid = hub.job(hub.images(1), me_name="Owen", them_name="Claire")
    hub.wait(jid)
    ctx = hub.doc(jid, "context")
    assert "\u2691" not in ctx and "(1 item flagged)" in ctx and ctx.startswith("1 screenshot \u00b7 1 read\n")
    assert "Claire: Yeah it's amazing claire\nOwen: ok" in ctx
    assert "\u2691" in hub.doc(jid, "txt")


def test_cancelled_job_still_shows_what_was_read(hub):
    hub.fake.delay = 0.15
    jid = hub.job(hub.images(8))
    while hub.c.get(f"/api/batch/jobs/{jid}").json()["done_chunks"] < 2:
        time.sleep(0.02)
    hub.c.post(f"/api/batch/jobs/{jid}/cancel")
    j = hub.wait(jid)
    assert j["status"] == "cancelled"
    head = hub.doc(jid).split("\n")[0]
    assert head.startswith("8 screenshots \u00b7 ") and "not processed" in head


def test_five_unreadable_screenshots_in_a_row_stop_the_job_and_keep_what_there_is(hub):
    hub.fake.status = None
    hub.fake.fail_times = {n: 99 for n in range(3, 9)}
    j = hub.wait(hub.job(hub.images(10)))
    assert j["status"] == "failed" and "5 screenshots in a row" in j["error"]
    assert hub.doc(j["id"]).split("\n")[0].startswith("10 screenshots \u00b7 2 read \u00b7 5 unread (3, 4, 5, 6, 7)")
