"""External changes to earlier members must not look like a damaged queue or lost receipt."""

from concurrent.futures import CancelledError
from contextlib import nullcontext

import pytest

from tests.test_knowledge_batch import cancel, restart
from tests.test_knowledge_store import repo, _publish, _request
from tests.test_knowledge_worker import service, submit
from vastarmorai_service_manager.materials_sync import knowledge_removal, knowledge_store as store, knowledge_undo


def _details(queue, batch):
    current, = queue.batch_status(batch)
    assert current["status"] == "conflict"
    return queue.batch_detail(batch, current["revision"], 1, 20)


def _missing(worker, row):
    # Controlled storage injection, ordinary deletion refuses an open batch.
    knowledge_removal.restore(worker.repository, worker.scheduler.publisher, {row["id"]: None},
                              {row["id"]: row["stamp"]}, lambda: False, activation=nullcontext, intake=worker.queue)


async def _verify_conflict(worker, probe, batch, first, second, reason):
    queue, repo = worker.queue, worker.repository
    revision = repo.head().revision
    snapshot = store.list_entries(repo)
    for trial in range(2):
        if trial:
            cancel(queue, batch)
            assert await worker.step(probe)
        detail = _details(queue, batch)
        assert detail["issue"] == "items" and detail["conflicts"] == 1
        assert detail["published"] == 2
        assert {item["id"]: item["reason"] for item in detail["items"]} == {
            first["id"]: reason, second["id"]: ""}
        assert repo.head().revision == revision and store.list_entries(repo) == snapshot
        assert not repo.knowledge_receipts()
        with queue._db() as db:
            assert not db.execute("SELECT 1 FROM batch_evidence WHERE batch=?", (batch,)).fetchone()
            assert dict(db.execute("SELECT entry,expected FROM batch_manifest WHERE batch=?", (batch,))) == {
                first["id"]: first["stamp"], second["id"]: second["stamp"]}
    cancel(queue, batch, "keep")
    assert queue.batch_status(batch)[0]["status"] == "kept"
    assert repo.head().revision == revision and store.list_entries(repo) == snapshot


@pytest.mark.parametrize("change", ["restricted", "changed", "missing"])
async def test_member_change_stops_sibling_before_publication(service, repo, change):
    worker, probe = service
    queue = worker.queue
    batch = queue.create("owner", "one", repo.head().revision)
    for name in ("a.txt", "b.txt"):
        queue.upload(batch, "owner", name, b"same")
    queue.commit(batch, "owner")
    for _ in range(3):
        assert await worker.step(probe)
    first, second = store.list_entries(repo)
    if change == "restricted":
        queue.enqueue([first["id"]], first["revision"], "withdraw")
        assert await worker.step(probe)
        withdrawn = store.entry(repo, first["id"])
        assert withdrawn["restriction"] and withdrawn["stamp"] == first["stamp"]
    elif change == "changed":
        other = submit(queue, b"external", first["name"])
        for _ in range(2):
            assert await worker.step(probe)
        assert queue.batch_status(other)[0]["status"] == "completed"
        assert store.entry(repo, first["id"])["stamp"] != first["stamp"]
    else:
        _missing(worker, first)
    before = repo.head()
    snapshot = store.list_entries(repo)
    assert await worker.step(probe)
    assert not queue.next_job()
    assert repo.head() == before and store.list_entries(repo) == snapshot
    assert store.entry(repo, second["id"])["stamp"] == second["stamp"]
    await _verify_conflict(restart(worker), probe, batch, first, second, change)


@pytest.mark.parametrize("change", ["restricted", "missing", "damaged", "lost_write"])
async def test_recovery_separates_actual_write_from_earlier_member(service, repo, monkeypatch, change):
    worker, probe = service
    queue = worker.queue
    old = _request(repo, dataset="one", data=b"<p>before</p>")
    _publish(repo, old)
    batch = queue.create("owner", "one", repo.head().revision)
    queue.upload(batch, "owner", "new.txt", b"new")
    queue.upload(batch, "owner", old["name"], b"<p>replacement</p>", web={})
    queue.commit(batch, "owner")
    for _ in range(3):
        assert await worker.step(probe)

    def interrupt(*args):
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(knowledge_undo, "_apply", interrupt)
        with pytest.raises(CancelledError):
            await worker.step(probe)
    assert len(repo.knowledge_receipts()) == 1
    earlier, = [row for row in store.list_entries(repo) if row["name"] == "new.txt"]
    written = store.entry(repo, old["id"])
    assert store.original(repo, written["id"])[0] == b"<p>replacement</p>"
    if change == "missing":
        _missing(worker, earlier)
    else:
        store.withdraw(repo, worker.scheduler.publisher, earlier["id"], earlier["revision"], lambda: False)
        assert store.entry(repo, earlier["id"])["restriction"]
    if change == "lost_write":
        _missing(worker, written)
    if change == "damaged":
        with queue._db() as db:
            db.execute("UPDATE batch_intents SET writes=json_set(writes,'$.digest','bad') WHERE batch=?", (batch,))
    before = repo.head()
    snapshot = store.list_entries(repo)
    worker = restart(worker)
    assert await worker.step(probe)
    assert repo.head() == before and store.list_entries(repo) == snapshot
    assert not repo.knowledge_receipts() and not worker.queue.next_job()
    if change in ("damaged", "lost_write"):
        assert _details(worker.queue, batch)["issue"] == "integrity"
        with queue._db() as db:
            assert db.execute("SELECT 1 FROM batch_evidence WHERE batch=?", (batch,)).fetchone()
            assert db.execute("SELECT expected FROM batch_manifest WHERE batch=? AND entry=?",
                              (batch, written["id"])).fetchone()[0] is None
        return
    await _verify_conflict(restart(worker), probe, batch, earlier, written, change)
