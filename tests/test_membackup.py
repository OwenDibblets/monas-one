"""Automatic memory backups: made when they should be, never empty, restorable, scrubbed on delete, safe on bad files."""
import json
import time

import pytest

from monas import membackup, memstore
from monas.memstore import MemoryStore


def store(tmp_path, version=None, monkeypatch=None):
    return MemoryStore(tmp_path / "mem")


def fill(s, n=3):
    return [s.add(f"Likes thing number {i} a lot", "fact", "t", "user")[0] for i in range(n)]


def names(s):
    return [b["id"] for b in s.backups.list()]


def test_empty_store_is_never_backed_up(tmp_path):
    s = store(tmp_path)
    assert s.backups.create("manual", force=True) is None and s.backups.list() == []


def test_daily_backup_is_one_per_day_and_catches_up_with_later_changes(tmp_path):
    s = store(tmp_path)
    fill(s, 3)
    daily = [b for b in s.backups.list() if b["reason"] == "daily"]
    assert len(daily) == 1 and daily[0]["live"] >= 1        # not one per change
    # half an hour later the same day: the day's backup is refreshed to include what was added since
    t = time.time() + membackup.REFRESH_SECONDS + 5
    s.add("A brand new fact after lunch", "fact", "t", "user")
    s.backups.create("daily", force=True, now=t)
    daily = [b for b in s.backups.list() if b["reason"] == "daily"]
    assert len(daily) == 1 and daily[0]["live"] == 4


def test_manual_backup_and_identical_one_is_not_repeated_unless_forced(tmp_path):
    s = store(tmp_path)
    fill(s)
    a = s.backups.create("manual")
    assert a and s.backups.create("manual") is None         # nothing changed since
    assert s.backups.create("manual", force=True)


def test_restore_brings_everything_back_and_takes_a_safety_copy_first(tmp_path):
    s = store(tmp_path)
    fill(s, 4)
    b = s.backups.create("manual", force=True)
    s.forget_all()
    assert s.live() == []
    safety = [x for x in s.backups.list() if x["reason"] == "safety"]
    assert safety and safety[0]["live"] == 4                # Forget everything left a way back
    assert s.backups.recoverable()["live"] == 4             # and the store says so
    r = s.backups.restore(b["id"])
    assert r["restored"] == 4 and len(s.live()) == 4
    s2 = MemoryStore(tmp_path / "mem")                      # and it is on disk
    assert len(s2.live()) == 4 and s2.backups.recoverable() is None


def test_forget_all_can_also_remove_every_backup(tmp_path):
    s = store(tmp_path)
    fill(s)
    s.backups.create("manual", force=True)
    s.forget_all(delete_backups=True)
    assert s.backups.list() == [] and s.backups.recoverable() is None


def test_deleting_one_memory_removes_it_from_every_backup(tmp_path):
    s = store(tmp_path)
    ids = fill(s, 3)
    s.backups.create("manual", force=True)
    victim = s.get(ids[0]["id"] if isinstance(ids[0], dict) else ids[0])
    s.delete(victim["id"])
    for p in (tmp_path / "mem" / "backups").glob("*.json"):
        assert "Likes thing number 0 a lot" not in p.read_text()
    b = s.backups.list()[0]
    s.backups.restore(b["id"])                              # still a valid, verifiable backup afterwards
    assert len(s.live()) == 2


def test_damaged_backup_is_refused_not_restored(tmp_path):
    s = store(tmp_path)
    fill(s)
    b = s.backups.create("manual", force=True)
    p = tmp_path / "mem" / "backups" / (b["id"] + ".json")
    doc = json.loads(p.read_text())
    doc["facts"][0]["text"] = "tampered"
    p.write_text(json.dumps(doc))
    with pytest.raises(membackup.BackupError) as e:
        s.backups.restore(b["id"])
    assert e.value.status == 422 and len(s.live()) == 3     # nothing changed
    for bad in ("../../etc/passwd", "x", "20260101T000000Z-daily-1/../x"):
        with pytest.raises(membackup.BackupError):
            s.backups.restore(bad)


def test_retention_keeps_the_newest_and_expires_old_safety_copies(tmp_path):
    s = store(tmp_path)
    fill(s)
    t0 = time.time()
    for i in range(20):
        s.backups.create("manual", force=True, now=t0 + i)
    assert len([b for b in s.backups.list() if b["reason"] == "manual"]) <= membackup.KEEP["manual"]
    old = s.backups.create("safety", force=True, now=t0 - 40 * 86400)
    s.backups.prune(t0)
    assert old["id"] not in names(s)                        # a safety copy older than 30 days is gone


def test_an_update_gets_a_copy_before_it_touches_anything(tmp_path, monkeypatch):
    s = store(tmp_path)
    fill(s)
    (tmp_path / "mem" / "last_version").write_text("0.0.1\n")
    s2 = MemoryStore(tmp_path / "mem")                      # a "new version" opens an existing store
    assert any(b["reason"] == "update" for b in s2.backups.list())
    n = len(s2.backups.list())
    s3 = MemoryStore(tmp_path / "mem")                      # same version again: no new update copy
    assert len([b for b in s3.backups.list() if b["reason"] == "update"]) == len([b for b in s2.backups.list() if b["reason"] == "update"]) and len(s3.backups.list()) >= n


def test_unreadable_lines_are_kept_in_a_raw_copy(tmp_path):
    s = store(tmp_path)
    fill(s)
    f = tmp_path / "mem" / "facts.jsonl"
    f.write_bytes(f.read_bytes() + b"{not json at all\n")
    MemoryStore(tmp_path / "mem")
    raw = list((tmp_path / "mem" / "backups").glob("corrupt-*.jsonl"))
    assert len(raw) == 1 and b"{not json at all" in raw[0].read_bytes()


def test_backup_files_are_private_and_never_include_settings_or_secrets(tmp_path):
    s = store(tmp_path)
    fill(s)
    b = s.backups.create("manual", force=True)
    p = tmp_path / "mem" / "backups" / (b["id"] + ".json")
    assert oct(p.stat().st_mode & 0o777) == "0o600"
    assert set(json.loads(p.read_text())) == {"format", "version", "id", "created", "reason", "app", "digest", "facts", "pending"}
