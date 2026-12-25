import pytest

from monas import dedupe
from monas.memstore import MemoryStore


def test_same_thing_in_different_words_is_similar():
    assert dedupe.similarity("Drives a 2025 Kia K4 GT-Line", "Drives a Kia K4 GT-Line (2025)") >= 0.8
    assert dedupe.similarity("Prefers oolong tea in the evening", "Prefers drinking oolong tea in the evening") >= 0.8
    assert dedupe.similarity("Founder of Gateway Auto Detailing", "Is the founder of Gateway Auto Detailing") >= 0.8


def test_opposites_and_different_numbers_never_merge():
    assert dedupe.similarity("Is vegetarian", "Is not vegetarian") == 0.0
    assert dedupe.similarity("Likes spicy food", "Dislikes spicy food") == 0.0
    assert dedupe.similarity("Front tires are 245/40 R18", "Front tires are 255/40 R18") == 0.0
    assert dedupe.similarity("Has two cats", "Has three dogs") < dedupe.THRESHOLD
    assert dedupe.similarity("Studies Latin", "Works at Hedy & Hopp") < 0.3


def test_richer_wording_replaces_the_shorter_one():
    assert dedupe.richer("Owns a Kia K4 with a custom audio build and a dash HUD", "Owns a Kia K4")
    assert not dedupe.richer("Owns a Kia K4", "Owns a Kia K4 with a dash HUD")


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "mem")


def test_saving_a_near_duplicate_keeps_one_fact_and_keeps_the_richer_wording(store):
    a, st = store.add("Prefers oolong tea in the evening")
    assert st == "created"
    b, st = store.add("Prefers drinking oolong tea in the evening")
    assert st == "duplicate" and b["id"] == a["id"] and len(store.live()) == 1
    c, st = store.add("Prefers oolong tea in the evening, brewed at 90 degrees with a small pot")
    assert st == "duplicate" and len(store.live()) == 1 and "small pot" in store.live()[0]["text"]
    e, st = store.add("Does not prefer oolong tea in the evening")
    assert st == "created" and len(store.live()) == 2             # opposite meaning is a different fact


def test_pending_suggestions_skip_near_duplicates(store):
    store.add("Studies Latin and has competed in mock trial")
    assert store.add_pending("Studies Latin, has competed in mock trial") is None
    assert store.add_pending("Competes in Missouri mock trial for the school team") is not None
    assert store.add_pending("Competes in Missouri mock trial for the school team too") is None


def test_groups_and_merge_with_a_safety_copy_that_can_undo_it(store):
    keep, _ = store.add("Drives a 2025 Kia K4 GT-Line", force=True)
    store.facts.append({**store.get(keep["id"]), "id": "01TESTDUPLICATE000000000AA", "text": "Drives a Kia K4 GT-Line from 2025", "created": keep["created"] + 1, "updated": keep["created"] + 1})
    store.add("Studies Latin")
    gs = store.duplicate_groups()
    assert len(gs) == 1 and len(gs[0]) == 2
    best, other = gs[0][0], gs[0][1]
    res = store.merge(best["id"], [other["id"]])
    assert res["merged"] == 1 and len(store.live()) == 2
    assert any(b["reason"] == "safety" for b in store.backups.list())
    files = [f for f in store.backups.dir.iterdir() if "safety" in f.name]
    assert files and any(other["text"] in f.read_text() for f in files)    # the folded one is still in the safety copy


def test_duplicate_routes_list_and_merge(tmp_path):
    from tests.test_memserver import make, add
    c, *_ = make(tmp_path)
    a = add(c, "Drives a 2025 Kia K4 GT-Line")
    b = c.post("/api/memory", json={"text": "Drives a 2025 Kia K4 GT-Line in grey", "force": True}).json()
    c.post("/api/memory", json={"text": "Loves hiking in Missouri state parks every fall"})
    d = c.get("/api/memory/duplicates").json()
    assert len(d["groups"]) == 1 and len(d["groups"][0]) == 2
    keep, drop = d["groups"][0][0]["id"], d["groups"][0][1]["id"]
    r = c.post("/api/memory/merge", json={"keep": keep, "drop": [drop]})
    assert r.status_code == 200 and r.json()["merged"] == 1
    assert c.get("/api/memory/duplicates").json()["groups"] == []
    assert c.post("/api/memory/merge", json={"keep": keep, "drop": []}).status_code == 400


def test_import_skips_near_duplicates_of_saved_and_of_itself(tmp_path):
    from tests.test_memserver import make, add
    c, *_ = make(tmp_path)
    add(c, "Drives a 2025 Kia K4 GT-Line")
    rows = [{"text": "Drives a 2025 Kia K4 GT-Line in grey"}, {"text": "Studies Latin at school"}, {"text": "Studies Latin at school and likes it"},
            {"text": "Keeps a sourdough starter named Gus"}]
    r = c.post("/api/memory/import", json={"memories": rows}).json()
    assert r["added"] == 2 and r["duplicates"] == 2
