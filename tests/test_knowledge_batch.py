"""Import batches keep their own originals and settle only receipts from the actual cutover."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import sqlite3

import pytest

from tests.test_knowledge_store import repo, _publish, _request
from tests.test_knowledge_worker import service, submit, drain
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_undo as undo
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_worker import KnowledgeWorker
from vastarmorai_service_manager.materials_sync.publisher import Publisher


def cancel(queue, uid, action="cancel"):
    queue.cancel_batch(uid, queue.batch_status(uid)[0]["revision"], action)


def restart(worker):
    worker.scheduler.intake = Intake(worker.repository)
    return KnowledgeWorker(worker.vision)


def test_create_replay_cancel_before_create_and_commit_identity(repo):
    queue = Intake(repo)
    revision = repo.head().revision
    operation = "b" * 32
    name = " 中文显卡 e\u0301  "
    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(lambda _: queue.create("owner", name, revision, operationId=operation, mode="new"), range(2)))
    assert ids == [operation, operation]
    with pytest.raises(AdminError, match="dataset_exists"):
        queue.create("owner", "中文显卡 é", revision, mode="new")
    with pytest.raises(AdminError, match="invalid_upload"):
        queue.create("other", name, revision, operationId=operation)
    queue.control(operation, "owner", "cancel")
    late = "a" * 32
    queue.control(late, "owner", "cancel")
    for uid in (operation, late):
        with pytest.raises(AdminError, match="invalid_upload"):
            queue.create("owner", name, revision, operationId=uid)
    for invalid in ("", " .. ", "a/b", "a\\b", "名称\0", "图" * 129):
        with pytest.raises(ValueError):
            queue.create("owner", invalid, revision)
    uid = queue.create("owner", "图" * 128, revision)
    queue.upload(uid, "owner", "中英 01.txt", b"text")
    assert queue.commit(uid, "owner") == queue.commit(uid, "owner") == uid
    with pytest.raises(AdminError):
        queue.commit(uid, "other")
    assert len(queue.status()) == 1
    batch, = queue.batch_status()
    with pytest.raises(AdminError):
        queue.cancel_batch(uid, "stale")
    queue.cancel_batch(uid, batch["revision"])
    assert queue.batch_status(uid)[0]["status"] == "cancelled"
    assert not queue.next_job()


async def test_mixed_undo_restores_exact_pair_and_attachments_after_pruning(service, repo, monkeypatch):
    worker, probe = service
    original = _request(repo, dataset="one", data=b"<p>before</p>")
    _publish(repo, original)
    previous = store.entry(repo, original["id"])
    activate = repo.activate

    def one(*args, **kwargs):
        activate(*args, **{**kwargs, "max_versions": 1})

    monkeypatch.setattr(repo, "activate", one)
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision, mode="append")
    queue.upload(uid, "owner", "new.txt", b"new")
    queue.upload(uid, "owner", original["name"], b"<p>replacement</p>", web={})
    queue.commit(uid, "owner")
    for _ in range(4):
        assert await worker.step(probe)
    assert repo.head().previous is None
    assert len(store.list_entries(repo)) == 2
    assert store.original(repo, original["id"]) == (b"<p>replacement</p>", {})
    assert {job["batchId"] for job in queue.status()} == {uid}
    assert {job["action"] for job in queue.status()} == {"import", "enrich"}
    with queue._db() as db:
        db.executemany("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                       "VALUES(?,'import','one',?,'completed','',?,'{}')",
                       [(str(i), repo.head().revision, 1e10 + i) for i in range(110)])
    worker = restart(worker)
    queue = worker.queue
    job = queue.next_job()
    assert job["batchId"] == uid
    queue.control(job["id"], "owner", "pause")
    with pytest.raises(AdminError, match="invalid_batch"):
        queue.control(job["id"], "owner", "cancel")
    cancel(queue, uid)
    assert queue.batch_status(uid)[0]["status"] == "cancelling"
    assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "cancelled"
    restored, = store.list_entries(repo)
    assert restored["stamp"] == previous["stamp"]
    assert restored["publishedAt"] == previous["publishedAt"]
    assert store.original(repo, original["id"]) == (original["data"], original["related"])
    with queue._db() as db:
        for table in ("batch_assets", "batch_items", "batch_intents", "pieces"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert not repo.knowledge_receipts()


@pytest.mark.parametrize("stage", ["initial", "final", "cutover"])
async def test_cancel_wins_until_final_activation(service, repo, monkeypatch, stage):
    worker, probe = service
    queue = worker.queue
    uid = submit(queue)
    before = repo.head()
    assert await worker.step(probe)

    def command(payload):
        if "activation" in payload:
            assert stage == "cutover"
            cancel(queue, uid)
            with payload["activation"]():
                pytest.fail("A cancelled batch must not activate")
        return before

    def wait(targets, head, cancelled, *, final):
        if ("final" if final else "initial") == stage:
            cancel(queue, uid)
            assert cancelled()

    publisher = Publisher(repo, command)
    monkeypatch.setattr(publisher, "_wait", wait)
    monkeypatch.setattr(worker.scheduler, "publisher", publisher)
    with pytest.raises(CancelledError):
        await worker.step(probe)
    assert not await restart(worker).step(probe)
    assert queue.batch_status(uid)[0]["status"] == "cancelled"
    assert repo.head().pending is None and repo.head().revision == before.revision
    assert not repo.knowledge_receipts()


async def test_no_cancellation_after_final_commit_even_if_private_queue_still_open(service, repo, monkeypatch):
    worker, probe = service
    queue = worker.queue
    uid = submit(queue)
    for _ in range(3):
        assert await worker.step(probe)
    publisher = worker.scheduler.publisher
    publish = publisher.publish

    def activated(*args, **kwargs):
        publish(*args, **kwargs)
        with pytest.raises(AdminError, match="invalid_batch"):
            cancel(queue, uid)

    monkeypatch.setattr(publisher, "publish", activated)
    await drain(worker, probe)
    assert queue.batch_status(uid)[0]["status"] == "completed"
    assert not repo.knowledge_receipts()


async def test_cancellation_conflict_pauses_whole_batch_and_requires_explicit_choice(service, repo):
    worker, probe = service
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision)
    for label in ("a.txt", "b.txt"):
        queue.upload(uid, "owner", label, b"hello")
    queue.commit(uid, "owner")
    for _ in range(3):
        assert await worker.step(probe)
    first, other = store.list_entries(repo)
    queue.enqueue([first["id"]], first["revision"], "withdraw")
    assert await worker.step(probe)
    revision = repo.head().revision
    for _ in range(2):
        cancel(queue, uid)
        assert await worker.step(probe)
        assert queue.batch_status(uid)[0]["status"] == "conflict"
        assert repo.head().revision == revision
        assert store.entry(repo, first["id"])["restriction"]
        assert store.entry(repo, other["id"])["stamp"] == other["stamp"]
    cancel(queue, uid, "keep")
    assert queue.batch_status(uid)[0]["status"] == "kept"
    assert len(store.list_entries(repo)) == 2


@pytest.mark.parametrize("compensating", [False, True])
async def test_receipt_survives_queue_disk_full_during_either_commit(service, repo, monkeypatch, compensating):
    worker, probe = service
    uid = submit(worker.queue)
    assert await worker.step(probe)
    if compensating:
        assert await worker.step(probe)
        cancel(worker.queue, uid)

    def full(*args):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(undo, "_apply", full)
        if compensating:
            with pytest.raises(sqlite3.OperationalError):
                await worker.step(probe)
        else:
            assert await worker.step(probe)
        assert len(repo.knowledge_receipts()) == 1
    revision = repo.head().revision
    worker = restart(worker)
    assert await worker.step(probe)
    assert not repo.knowledge_receipts() and repo.head().revision == revision
    assert worker.queue.batch_status(uid)[0]["status"] == ("cancelled" if compensating else "open")
    if compensating:
        assert not store.list_entries(repo)
    else:
        assert worker.queue.next_job()["batchId"] == uid


def test_expired_draft_is_removable_by_originating_session_and_does_not_block_deletion(repo):
    queue = Intake(repo)
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", "one.txt", b"temporary")
    with queue._db() as db:
        db.execute("UPDATE jobs SET updated=0 WHERE id=?", (uid,))
    with queue.guard_removal("one", set(), entire=True):
        pass
    with pytest.raises(AdminError):
        queue.control(uid, "other", "cancel")
    queue.control(uid, "owner", "cancel")
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM pieces").fetchone()


async def test_pending_safety_preempts_compensation_and_holds_all_siblings(service, repo):
    worker, probe = service
    queue = worker.queue
    uid = submit(queue)
    for _ in range(2):
        assert await worker.step(probe)
    item, = store.list_entries(repo)
    cancel(queue, uid)
    queue.enqueue([item["id"]], item["revision"], "withdraw")
    assert await worker.step(probe)
    assert store.entry(repo, item["id"])["restriction"]
    assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "conflict"


async def test_restart_finishes_cleanup_after_receipt_settlement(service, repo, monkeypatch):
    worker, probe = service
    uid = submit(worker.queue)
    for _ in range(3):
        assert await worker.step(probe)

    def interrupt():
        assert not worker.queue._batch_gate.locked()
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(worker.queue, "cleanup_batches", interrupt)
        with pytest.raises(CancelledError):
            await worker.step(probe)
    assert worker.queue.batch_status(uid)[0]["status"] == "completed"
    revision = repo.head().revision
    worker = restart(worker)
    assert not await worker.step(probe)
    assert repo.head().revision == revision
    with worker.queue._db() as db:
        assert not db.execute("SELECT 1 FROM batch_items").fetchone()
        assert not db.execute("SELECT 1 FROM pieces").fetchone()


async def test_cancel_failed_split_and_retry_after_failed_preload(service, repo, monkeypatch):
    worker, probe = service
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision)
    for name, data in (("good.txt", b"text"), ("bad.txt", b"bad\0file")):
        queue.upload(uid, "owner", name, data)
    queue.commit(uid, "owner")
    await drain(worker, probe)
    failed, = [job for job in queue.status() if job["status"] == "failed"]
    assert failed["batchId"] == uid
    assert queue.batch_status(uid)[0]["done"] == 1
    cancel(queue, uid)
    with pytest.raises(AdminError):
        queue.control(failed["id"], "owner", "retry")
    revision = repo.head().revision

    def fail(*args, **kwargs):
        raise RuntimeError("preload")

    with monkeypatch.context() as patch:
        patch.setattr(worker.scheduler.publisher, "publish", fail)
        assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "conflict"
    assert repo.head().pending is None and repo.head().revision == revision
    cancel(queue, uid)
    assert await worker.step(probe)
    assert queue.batch_status(uid)[0]["status"] == "cancelled"
    assert not store.list_entries(repo)
