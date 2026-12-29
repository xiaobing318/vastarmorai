"""Sealed frame storage across claims, crash recovery, retained snapshots and compensation."""
from concurrent.futures import CancelledError
from contextlib import nullcontext
import json
import sqlite3
import struct
import subprocess
import sys
import zlib

import pytest

from tests.fixtures.manual_uploads import queue
from tests.fixtures.manual_inputs import _chunk
from tests.fixtures.manual_store import _Publisher, _publish, _request
from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_service_manager.materials_sync import (
    knowledge_frame_queue as frames, knowledge_frames, knowledge_intake as intake,
    knowledge_removal, knowledge_store as store, knowledge_undo as undo,
)
from vastarmorai_service_manager.materials_sync.schema import fingerprint


def _rgb(value):
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(bytes([0, value, value, value]))) + _chunk(b"IEND", b""))


PNG = _rgb(0)


def _manifest(data, png=PNG):
    # A repeated frame needs two positions, even though both point at one main-store blob.
    return dict(source=fingerprint(data), durationUs=200000, policy="display-time-v1", tools={"ffmpeg": "7.1"},
                frames=[dict(location=f"视频 第 {i + 1} 帧 总览", digest=fingerprint(png), frame=i + 1, atUs=i * 100000)
                        for i in range(2)])


def _start(queue, *, sibling=False, name="clip.webm"):
    batch = queue.create("owner", "one", queue.repository.head().revision)
    queue.upload(batch, "owner", name, b"new")
    if sibling:
        queue.upload(batch, "owner", "notes.txt", b"second")
    queue.commit(batch, "owner")
    return queue.next_job()


def _write(queue, job):
    manifest = _manifest(b"new")
    frames.begin(queue, job, 0)
    for frame in manifest["frames"]:
        frames.write(queue, job, 0, frame["location"], frame["digest"], PNG)
    frames.finish(queue, job, 0, manifest)
    return manifest


@pytest.mark.parametrize("name", ["clip.webm", "footage/CLIP.MP4"])
def test_resume_partial_conversion_and_retry_after_split(queue, name):
    job = _start(queue, name=name, sibling=True)
    first = _manifest(b"new")["frames"][0]
    frames.write(queue, job, 0, first["location"], first["digest"], PNG)
    with pytest.raises(ValueError):
        frames.finish(queue, job, 0, _manifest(b"new"))
    assert frames.read(queue, job, 0) is None
    queue = intake.Intake(queue.repository)
    job = queue.next_job()
    manifest = _write(queue, job)
    assert queue.bound(job, 0)["frameSet"] == manifest and queue.bound(job, 1) is job["items"][1]
    with pytest.raises(ValueError):
        frames.begin(queue, job, 0)
    stale = queue.load(job, 0)["_frames"]
    queue.failures(job, [(0, "failed", "")])
    with pytest.raises(CancelledError):
        stale.png(first["location"])
    child, = [j["id"] for j in queue.status() if j["status"] == "failed"]
    parent = queue.next_job()
    assert parent["items"][0]["name"] == "notes.txt"
    queue.finish(parent)
    queue.control(child, "owner", "retry")
    job = queue.next_job()
    assert job["id"] == child
    loaded = queue.load(job, 0)
    assert loaded["frameSet"] == manifest and loaded["_frames"].png(first["location"]) == PNG
    queue.finish(job)
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM piece_frames").fetchone()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("change", ["data=x'00'", "location='other'", "digest='other'"])
def test_corruption_is_not_a_conversion_retry(queue, change):
    job = _start(queue)
    manifest = _write(queue, job)
    location = manifest["frames"][0]["location"]
    with queue._db() as db:
        db.execute(f"UPDATE piece_frames SET {change} WHERE location=?", (location,))
    with pytest.raises(ValueError):
        queue.load(job, 0)["_frames"].png(location)
    with pytest.raises(ValueError):
        frames.begin(queue, job, 0)


@pytest.mark.parametrize("legacy", [False, True])
def test_only_current_queue_recovers_a_hot_rollback_journal(queue, legacy):
    job = _start(queue)
    if legacy:
        with queue._db() as db:
            db.execute("PRAGMA user_version=0")
    crash = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE jobs SET status='failed'")
db.execute("UPDATE pieces SET data=zeroblob(524288)")
os._exit(0)
"""
    subprocess.run([sys.executable, "-IB", "-c", crash, str(queue.path)], timeout=10, check=True)
    journal = queue.path.with_name(queue.path.name + "-journal")
    assert journal.stat().st_size > 512
    reopened = intake.Intake(queue.repository)
    if legacy:
        before = queue.path.read_bytes(), journal.read_bytes()
        with pytest.raises(intake.QueueMismatch):
            reopened.status()
        assert before == (queue.path.read_bytes(), journal.read_bytes())
    else:
        recovered = reopened.next_job()
        assert recovered["id"] == job["id"] and reopened.load(recovered, 0)["data"] == b"new"
        assert not journal.exists()


def _publish_clip(repo, data, png=PNG):
    manifest = _manifest(data, png)
    item = dict(_request(repo, dataset="one", data=data), name="clip.webm", related={}, frameSet=manifest,
                _frames=knowledge_frames.Reader(manifest, lambda *_: png))
    item["fragments"][0].update(location=manifest["frames"][0]["location"], visual=True)
    _publish(repo, item)
    return store.entry(repo, item["id"])


def _replacement(queue):
    old = _publish_clip(queue.repository, b"first")
    batch = queue.create("owner", "one", old["revision"], mode="append")
    queue.upload(batch, "owner", old["name"], b"second")
    queue.commit(batch, "owner")
    return old, queue.next_job()


def _snapshot(queue, old, job):
    undo._save_once(queue, job, job["items"][0], old["revision"])
    return undo.Originals(queue, job["batchId"], {old["id"]: None})


def test_reprocessing_uses_the_published_positions_without_copying_pixels(queue, monkeypatch):
    old = _publish_clip(queue.repository, b"first")
    queue.enqueue([old["id"]], old["revision"], action="reprocess")
    job = queue.next_job()
    assert queue.bound(job, 0)["frameSet"] == old["frameSet"]
    with queue._db() as db:
        assert json.loads(db.execute("SELECT frame_set FROM pieces").fetchone()[0]) == old["frameSet"]
        assert not db.execute("SELECT 1 FROM piece_frames").fetchone()
    with monkeypatch.context() as patch:
        patch.setattr(queue, "_published", lambda *_: pytest.fail("checkpoint reads must only fetch the manifest"))
        assert queue.bound(job, 0)["frameSet"] == old["frameSet"]
    assert queue.load(job, 0)["_frames"].png(old["fragments"][0]["location"]) == PNG
    with pytest.raises(ValueError):
        frames.begin(queue, job, 0)
    with queue._db() as db:
        db.execute("UPDATE pieces SET frame_set=json_set(frame_set,'$.durationUs',300000)")
    with pytest.raises(ValueError, match="已发布原件的封存画面已变化"):
        queue.load(job, 0)


def test_new_entry_cannot_acquire_injected_undo_pixels(queue):
    job = _start(queue)
    uid = job["items"][0]["id"]
    originals = undo.Originals(queue, job["batchId"], {uid: None})
    assert originals[uid] is None
    with queue._db() as db:
        db.execute("INSERT INTO batch_frames VALUES(?,?,?,?,?)",
                   (job["batchId"], uid, "视频 第 1 帧 总览", fingerprint(PNG), PNG))
    with pytest.raises(undo.Incomplete):
        originals[uid]


def test_cancellation_during_snapshot_is_retriable(queue):
    old, job = _replacement(queue)
    cancellations = iter([False, True])
    with pytest.raises(CancelledError):
        undo._save_once(queue, job, job["items"][0], old["revision"], lambda: next(cancellations))
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM batch_frames").fetchone()
        assert not db.execute("SELECT 1 FROM batch_assets").fetchone()
    assert _snapshot(queue, old, job)[old["id"]]["frameSet"] == old["frameSet"]


def test_snapshot_and_original_roll_back_together_on_second_frame_failure(queue):
    old, job = _replacement(queue)
    with queue._db() as db:
        db.execute("CREATE TRIGGER interrupt BEFORE INSERT ON batch_frames WHEN NEW.location LIKE '% 2 %' "
                   "BEGIN SELECT RAISE(ABORT,'interrupted'); END")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        _snapshot(queue, old, job)
    with queue._db() as db:
        assert db.execute("SELECT snapshot FROM batch_items").fetchone()[0] is None
        assert db.execute("SELECT snapshot_hash FROM batch_manifest").fetchone()[0] is None
        assert not db.execute("SELECT 1 FROM batch_assets").fetchone()
        assert not db.execute("SELECT 1 FROM batch_frames").fetchone()
        db.execute("DROP TRIGGER interrupt")
    restored = _snapshot(queue, old, job)[old["id"]]
    assert restored["data"] == b"first" and restored["frameSet"] == old["frameSet"]


@pytest.mark.parametrize("change", ["data=x'00'", "digest='other'", "location='other'"])
def test_tampered_snapshot_blocks_compensation(queue, change):
    old, job = _replacement(queue)
    originals = _snapshot(queue, old, job)
    before = originals[old["id"]]
    location = old["fragments"][0]["location"]
    with queue._db() as db:
        db.execute(f"UPDATE batch_frames SET {change} WHERE location=?", (location,))
    with pytest.raises(undo.Incomplete):
        originals[old["id"]]
    with pytest.raises(undo.Incomplete):
        before["_frames"].png(location)


def test_one_version_retention_can_restore_all_sealed_frame_references(queue, monkeypatch):
    repo = queue.repository
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    old, job = _replacement(queue)
    _snapshot(queue, old, job)
    replacement = _rgb(255)
    fresh = _publish_clip(repo, b"second", replacement)
    assert repo.head().previous is None
    with database.reader(repo.path) as db:
        assert not db.execute("SELECT 1 FROM blobs WHERE sha256=?", (fingerprint(PNG),)).fetchone()
    owner = old["id"]
    saved = undo.Originals(intake.Intake(repo), job["batchId"], {owner: (fresh["stamp"], repo.head().epoch)})
    knowledge_removal.restore(repo, _Publisher(repo), saved, {owner: fresh["stamp"]}, lambda: False,
                              activation=nullcontext, intake=queue)
    restored = store.entry(repo, owner)
    assert restored["stamp"] == old["stamp"]
    assert store.original(repo, owner) == (b"first", {})
    with database.reader(repo.path) as db:
        manual_frames.check(db, restored["version"], store._path(owner), restored)
        knowledge_frames.validate(db, full=True)
        assert db.execute("SELECT count(*) FROM manual_frames").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM blobs WHERE sha256=?", (fingerprint(PNG),)).fetchone()[0] == 1
        assert not db.execute("SELECT 1 FROM blobs WHERE sha256=?", (fingerprint(replacement),)).fetchone()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    with queue._db() as db:
        db.execute("DELETE FROM batch_items WHERE batch=?", (job["batchId"],))
        assert not db.execute("SELECT 1 FROM batch_frames").fetchone()
