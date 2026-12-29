"""Exercise rollback fences and corruption of a single member in an active batch."""

from concurrent.futures import CancelledError
import json

import pytest

from tests.fixtures.manual_store import cancel, restart, repo, _publish, _request
from tests.fixtures.manual_worker import service, submit
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_undo as undo


def _retain_one(repo, monkeypatch):
    activate = repo.activate

    def one(*args, **kwargs):
        activate(*args, **{**kwargs, "max_versions": 1})

    monkeypatch.setattr(repo, "activate", one)


@pytest.mark.parametrize("case", ["roundtrip", "same_stamp", "forward"])
@pytest.mark.parametrize("interrupt", [False, True])
async def test_undo_requires_original_activation_epoch(service, repo, monkeypatch, case, interrupt):
    worker, probe = service
    if case == "forward":
        _retain_one(repo, monkeypatch)
    uid = submit(worker.queue)
    assert await worker.step(probe)
    if interrupt:
        def stop(*args):
            raise CancelledError

        with monkeypatch.context() as patch:
            patch.setattr(undo, "_apply", stop)
            with pytest.raises(CancelledError):
                await worker.step(probe)
        assert repo.knowledge_receipts()
    else:
        assert await worker.step(probe)
    published = repo.head()
    first, = store.list_entries(repo)
    if case == "roundtrip":
        repo.rollback()
        repo.rollback()
    else:
        _publish(repo, _request(repo))
        if case == "same_stamp":
            repo.rollback()
        else:
            assert repo.head().previous is None
    revision = repo.head().revision
    assert first["stamp"] == store.entry(repo, first["id"])["stamp"]
    worker = restart(worker)
    queue = worker.queue
    if interrupt:
        assert await worker.step(probe)
        if case == "forward":
            assert queue.next_job()["baseRevision"] == published.revision
        else:
            assert not queue.next_job()
    if queue.batch_status(uid)[0]["status"] == "open":
        cancel(queue, uid)
        assert await worker.step(probe)
    if case == "forward":
        assert queue.batch_status(uid)[0]["status"] == "cancelled"
        assert [item["dataset"] for item in store.list_entries(repo)] == ["第一组"]
    else:
        assert queue.batch_status(uid)[0]["status"] == "conflict"
        assert repo.head().revision == revision
        assert not await worker.step(probe)
        assert not queue.next_job()
        with queue._db() as db:
            assert db.execute("SELECT count(*) FROM batch_items").fetchone()[0] == 1


@pytest.mark.parametrize("fault", ["null", "restriction", "field", "wrong_type", "blob", "asset_order", "missing"])
async def test_bad_replacement_freezes_the_entire_batch(service, repo, monkeypatch, fault):
    worker, probe = service
    queue = worker.queue
    original = _request(repo, dataset="one", data=b"<p>before</p>")
    _publish(repo, original)
    _retain_one(repo, monkeypatch)
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", "new.txt", b"new")
    queue.upload(uid, "owner", original["name"], b"<p>replacement</p>", web={})
    queue.commit(uid, "owner")
    for _ in range(4):
        assert await worker.step(probe)
    assert repo.head().previous is None
    before = store.list_entries(repo)
    assert len(before) == 2
    with queue._db() as db:
        target = (uid, original["id"])
        where = " WHERE batch=? AND entry=?"
        if fault == "missing":
            db.execute("DELETE FROM batch_items" + where, target)
        elif fault == "blob":
            db.execute("UPDATE batch_assets SET data=x'00'" + where, target)
        elif fault == "asset_order":
            db.execute("UPDATE batch_assets SET position=7" + where + " AND position=1", target)
        else:
            item = json.loads(db.execute("SELECT snapshot FROM batch_items" + where, target).fetchone()[0])
            if fault == "restriction":
                item["restriction"] = "changed"
            elif fault == "field":
                del item["relatedDigests"]
            else:
                item = None if fault == "null" else [item]
            db.execute("UPDATE batch_items SET snapshot=?" + where,
                       (json.dumps(item, ensure_ascii=False, separators=(",", ":")), *target))
        counts = [db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("batch_items", "batch_assets")]
    cancel(queue, uid)
    if queue.batch_status(uid)[0]["status"] == "cancelling":
        assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "conflict"
    assert store.list_entries(repo) == before
    with queue._db() as db:
        assert counts == [db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("batch_items", "batch_assets")]


async def test_only_published_row_missing_is_not_an_unpublished_batch(service, repo, monkeypatch):
    from tests.fixtures.manual_removal import _body
    from vastarmorai_service_manager.materials_sync import knowledge_removal as removal

    _retain_one(repo, monkeypatch)
    worker, probe = service
    uid = submit(worker.queue)
    for _ in range(2):
        assert await worker.step(probe)
    before = repo.head()
    with worker.queue._db() as db:
        db.execute("DELETE FROM batch_items")
    cancel(worker.queue, uid)
    assert worker.queue.batch_status(uid)[0]["status"] == "conflict"
    assert repo.head() == before and len(store.list_entries(repo)) == 1
    blocked, = store.list_entries(repo)
    assert before.previous is None
    for target in (None, blocked["id"]):
        body = _body(repo, dataset=blocked["dataset"], uid=target)
        for preview in (True, False):
            with pytest.raises(removal.Conflict):
                removal.remove(worker.scheduler, body, preview=preview)
    assert repo.head() == before
    assert not await worker.step(probe)
    assert not worker.queue.next_job()
    submit(worker.queue, b"unrelated", "other.txt")
    for _ in range(4):
        assert await worker.step(probe)
    current = {row["name"]: row for row in store.list_entries(repo)}
    assert current["other.txt"]["state"] == "ready"
    assert current[blocked["name"]]["stamp"] == blocked["stamp"]


async def test_invalid_snapshot_before_first_publication_stops_the_worker(service, repo):
    worker, probe = service
    original = _request(repo, dataset="one")
    _publish(repo, original)
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", original["name"], b"<p>replacement</p>", web={})
    queue.commit(uid, "owner")
    before = repo.head()
    with queue._db() as db:
        db.execute("UPDATE batch_items SET snapshot='null'")
    for _ in range(2):
        assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "conflict"
    assert repo.head() == before
