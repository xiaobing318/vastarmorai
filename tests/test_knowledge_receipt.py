"""New standalone jobs leave no receipt in a sealed manual pair or a portable export."""

from concurrent.futures import CancelledError
from hashlib import sha256
import secrets
import sqlite3

import pytest

from tests.evidence_fixtures import witnessed
from tests.test_knowledge_batch import restart
from tests.test_knowledge_store import repo, _ID, _PATH, _publish, _request
from tests.test_knowledge_worker import drain, service, submit
from vastarmorai_mcp_materials import database, evidence_projection as evidence
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import backup, knowledge_receipt, knowledge_store as store
from vastarmorai_service_manager.materials_sync import knowledge_undo, knowledge_worker
from vastarmorai_service_manager.materials_sync.repository import RECEIPTS, Repository


def _pending_fact(repo, owner, index, text):
    entry = store.entry(repo, owner)
    part, = entry["fragments"]
    proof = evidence.decisions(part, entry["skipLayout"])[index]
    assert part["candidates"][index] == text and text in part["pending"]
    assert proof["digest"] == evidence.digest(text) and not evidence.supported(proof)
    return {"fragment": 0, "kind": "fact", "fact": index}


async def _interrupt(worker, probe, monkeypatch):
    publisher = worker.scheduler.publisher
    publish = publisher.publish

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(publisher, "publish", interrupted)
        with pytest.raises(CancelledError):
            await worker.step(probe)


@pytest.mark.parametrize("action", ["approve", "reject", "revoke", "enrich", "reprocess"])
async def test_single_receipt_recovery_and_exports(service, repo, monkeypatch, action):
    worker, probe = service
    submit(worker.queue)
    await drain(worker, probe)
    entry, = store.list_entries(repo)
    position = _pending_fact(repo, entry["id"], 1, "待核对的附加说明")
    if action == "revoke":
        worker.queue.enqueue([entry["id"]], repo.head().revision, "approve", **position)
        await drain(worker, probe)
    if action == "enrich":
        # A matching ready copy needs no cutover. Change the reader to exercise a real publication.
        worker.vision.identities["text"] = "new-reader"
    args = position if action in ("approve", "reject", "revoke") else {}
    uid = worker.queue.enqueue([entry["id"]], repo.head().revision, action, **args)
    assert await worker.step(probe)
    await _interrupt(worker, probe, monkeypatch)
    head = repo.head()
    receipt, = repo.knowledge_receipts()
    current = store.entry(repo, entry["id"])
    assert "publicationReceipt" not in current
    if action == "enrich":
        assert current["model"] == "new-reader" and current["stamp"] != entry["stamp"]
    part, = current["fragments"]
    decisions = evidence.decisions(part, current["skipLayout"])
    assert decisions[0]["decision"] == "supported" and "manual" not in decisions[0]
    if args:
        assert decisions[1]["manual"] == ("approved" if action == "approve" else "rejected")
    visible = repo.snapshot().knowledge[entry["id"]]
    assert visible["fragments"][0]["facts"] == (["system", "待核对的附加说明"] if action == "approve" else ["system"])
    with pytest.raises(AdminError, match="materials_busy"):
        worker.queue.control(uid, "admin", "cancel")
    for version in (None, head.active):
        output = repo.path.with_name(f"export-{version}.sqlite3")
        backup.export_database(repo.path, output, version=version)
        exported = Repository(output)
        assert not exported.maintenance(RECEIPTS)
        assert exported.snapshot().knowledge[entry["id"]] == visible
        data = output.read_bytes()
        assert b"publicationReceipt" not in data and receipt.encode() not in data
    worker = restart(worker)
    assert await worker.step(probe)
    assert repo.head() == head and not repo.knowledge_receipts()
    assert next(row for row in worker.queue.status() if row["id"] == uid)["status"] == "completed"
    with worker.queue._db() as db:
        assert not db.execute("SELECT 1 FROM job_intents").fetchone()
        assert not db.execute("SELECT 1 FROM pieces WHERE job=?", (uid,)).fetchone()


async def test_upgrade_old_approved_pair_without_inheriting_receipt(service, repo):
    worker, probe = service
    item = _request(repo)
    item["fragments"][0]["pending"] = ["第一条", "第二条"]
    _publish(repo, witnessed(item))
    before = repo.head()
    first = _pending_fact(repo, _ID, 2, "第一条")
    uid = worker.queue.enqueue([_ID], before.revision, "approve", **first)
    assert await worker.step(probe)
    # Produce the exact pre-upgrade seal before the old queue could acknowledge the cutover.
    legacy = repo.sources()[_PATH]["knowledge"]
    with pytest.raises(ValueError, match="审核状态"):
        knowledge_worker.review(legacy, {"action": "approve", **first, "fact": 0})
    knowledge_worker.review(legacy, {"action": "approve", **first})
    legacy["publicationReceipt"] = sha256((uid + before.revision).encode()).hexdigest()
    version = repo.stage(before.active, {_PATH: database.pair_raw(legacy)}, sources={_PATH: store._source(legacy)})
    repo.activate(version, before.active)
    worker = restart(worker)
    assert await worker.step(probe)
    assert repo.head().active == version and worker.queue.status()[0]["status"] == "completed"
    second = _pending_fact(repo, _ID, 3, "第二条")
    worker.queue.enqueue([_ID], repo.head().revision, "approve", **second)
    for _ in range(2):
        assert await worker.step(probe)
    active = store.entry(repo, _ID)
    assert "publicationReceipt" not in active and active["fragments"][0]["approved"][-2:] == ["第一条", "第二条"]
    for selected in (None, version):
        output = repo.path.with_name(f"legacy-{selected}.sqlite3")
        backup.export_database(repo.path, output, version=selected)
        projected = Repository(output).sources(version)[_PATH]["knowledge"]
        assert "第二条" not in str(projected)
        assert "publicationReceipt" not in projected and legacy["publicationReceipt"].encode() not in output.read_bytes()
        assert projected["stamp"] == database.pair_stamp(projected) != legacy["stamp"]
        assert database.serving_pair(projected) == database.serving_pair(legacy)
        assert repo.sources(version)[_PATH]["knowledge"] == legacy


async def test_scoped_batch_settlement_keeps_unrelated_single_acknowledgement(service, repo, monkeypatch):
    worker, probe = service
    _publish(repo, _request(repo))
    batch = submit(worker.queue)
    assert await worker.step(probe)
    await _interrupt(worker, probe, monkeypatch)
    single = worker.queue.enqueue([_ID], repo.head().revision, "reprocess")
    receipt = secrets.token_hex(16)
    with worker.queue._db() as db:
        db.execute("INSERT INTO job_intents VALUES(?,?)", (receipt, single))
    parent = repo.head().active
    version = repo.stage(parent, {})
    repo.activate(version, parent, receipt=receipt)
    assert len(repo.knowledge_receipts()) == 2
    with worker.queue._batch_gate:
        assert knowledge_undo.settle(worker.queue, batch=batch)
    assert repo.knowledge_receipts() == {receipt: version}
    assert knowledge_undo.recover(worker.queue)
    assert not repo.knowledge_receipts()
    assert next(row for row in worker.queue.status() if row["id"] == single)["status"] == "completed"


async def test_failed_private_write_does_not_lose_or_replay_single_receipt(service, repo, monkeypatch):
    worker, probe = service
    _publish(repo, witnessed(_request(repo)))
    uid = worker.queue.enqueue([_ID], repo.head().revision, "approve", **_pending_fact(repo, _ID, 2, "建议"))
    assert await worker.step(probe)
    settle = knowledge_receipt.settle

    def interrupted(*args):
        settle(*args)
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(knowledge_receipt, "settle", interrupted)
        assert await worker.step(probe)
        assert len(repo.knowledge_receipts()) == 1
    head = repo.head()
    worker = restart(worker)
    assert await worker.step(probe)
    assert repo.head() == head and not repo.knowledge_receipts()
    assert next(row for row in worker.queue.status() if row["id"] == uid)["status"] == "completed"
    assert store.entry(repo, _ID)["fragments"][0]["approved"].count("建议") == 1


async def test_single_receipt_cleanup_resumes_after_private_completion(service, repo, monkeypatch):
    worker, probe = service
    _publish(repo, witnessed(_request(repo)))
    worker.queue.enqueue([_ID], repo.head().revision, "approve", **_pending_fact(repo, _ID, 2, "建议"))
    assert await worker.step(probe)

    def interrupted(_ids):
        raise OSError("interrupted after queue commit")

    with monkeypatch.context() as patch:
        patch.setattr(repo, "clear_receipts", interrupted)
        assert await worker.step(probe)
        assert worker.queue.status()[0]["status"] == "completed"
        assert len(repo.knowledge_receipts()) == 1
    head = repo.head()
    worker = restart(worker)
    assert not knowledge_undo.recover(worker.queue)
    assert repo.head() == head and not repo.knowledge_receipts()
    assert worker.queue.status()[0]["status"] == "completed"
    assert store.entry(repo, _ID)["fragments"][0]["approved"].count("建议") == 1
