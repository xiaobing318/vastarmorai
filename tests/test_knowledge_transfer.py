"""Portable outcomes, fresh authority on the destination and interruption controls."""

from concurrent.futures import CancelledError
import json

import pytest

from tests.portable_materials import localize
from tests.test_knowledge_batch import restart
from tests.test_knowledge_store import repo, Repository
from tests.test_knowledge_summary_queue import _answers, _waiting
from tests.test_knowledge_worker import service, submit, drain
from vastarmorai_mcp_materials import evidence_projection as evidence
from vastarmorai_service_manager.materials_sync import (
    backup, catalog, knowledge_admin, knowledge_store as store, knowledge_transfer as transfer, knowledge_undo,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake, QueueMismatch
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _migrate(repo, folder, *, version=None):
    folder.mkdir()
    target = Repository(folder / "materials.sqlite3")
    backup.export_database(repo.path, target.path, version=version)
    localize(target.path)
    target.initialize(folder / "unused")
    assert target.head().uuid != repo.head().uuid and not Intake(target).path.exists()
    assert not target.knowledge_receipts()
    return target


def _check_reviewed_text(repo, uid, text, *, portable=True):
    entry = store.entry(repo, uid)
    part, = entry["fragments"]
    pending = [] if portable else ["待核对的附加说明"]
    assert part["candidates"] == [text, *pending]
    assert part["pending"] == pending
    if portable:
        assert "待核对的附加说明".encode() not in repo.path.read_bytes()
        assert part["frameBlocked"]
    approvals = evidence.approved(part, entry["skipLayout"])
    assert set(approvals) == {0} and approvals[0]["stage"] == "verify"
    assert approvals[0]["decision"] == "supported" and "manual" not in approvals[0]
    public, = repo.snapshot().knowledge[uid]["fragments"]
    assert public["facts"] == [text] and public["factRefs"] == [evidence.reference(part, "fact", 0)]
    assert "待核对的附加说明" not in str(public)


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("outcome", ["waiting", "retained"])
async def test_migration_never_grants_new_round(service, repo, tmp_path, monkeypatch, single, outcome):
    from tests.test_knowledge_worker import service as create_worker

    runner, probe = service
    errors = {"waiting": MissingSummary}
    calls = _answers(monkeypatch, errors)
    batch = submit(runner.queue, outcome.encode())
    await drain(runner, probe)
    row, = store.list_entries(repo)
    uid = row["id"]
    if outcome == "retained":
        errors[outcome] = EmptyMaterial
        runner.queue.enqueue([uid], repo.head().revision, "reprocess")
        await drain(runner, probe)
        assert calls[outcome] == 2 and store.list_entries(repo) == [row]
    else:
        job, wait = _waiting(runner.queue)
        assert calls[outcome] == 3 and row["state"] == "pending"
    old = repo.head().active
    source = repo.sources(old)
    target = _migrate(repo, tmp_path / "迁入 库", version=old if single else None)
    assert repo.sources(old) == source
    projected = target.sources(old)
    renewed = store.entry(target, uid)["stamp"]
    assert target.snapshot().knowledge == repo.snapshot().knowledge
    assert target.maintenance(transfer.RECORD) == {renewed: outcome}
    assert store.original(target, uid)[0] == outcome.encode()
    assert batch.encode() not in target.path.read_bytes()
    if outcome == "waiting":
        assert uid not in target.snapshot().knowledge
    else:
        _check_reviewed_text(target, uid, outcome)
    runner, probe = create_worker.__wrapped__(target, monkeypatch)
    calls = _answers(monkeypatch, {})
    for model in ("text-v1", "different"):
        runner = restart(runner)
        runner.vision.identities["text"] = model
        assert not await runner.step(probe)
        assert not runner.queue.next_job() and not calls
    detail = knowledge_admin._read(runner.scheduler, "entry", {"id": uid})
    assert json.loads(detail.body)["entry"]["summaryDisposition"] == outcome
    revision = target.head().revision
    if outcome == "waiting":
        assert wait["id"].encode() not in target.path.read_bytes()
        with pytest.raises(catalog.StaleRevision):
            runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    with pytest.raises(catalog.StaleRevision):
        knowledge_admin._action(runner.queue, dict(id=uid, action="reprocess", revision=repo.head().revision))
    knowledge_admin._action(runner.queue, dict(id=uid, action="reprocess", revision=revision))
    await drain(runner, probe)
    current = store.entry(target, uid)
    assert current["state"] == "ready" and current["stamp"] != row["stamp"]
    _check_reviewed_text(target, uid, outcome, portable=False)
    assert calls == {outcome: 1}
    assert "summaryDisposition" not in json.loads(knowledge_admin._read(
        runner.scheduler, "entry", {"id": uid}).body)["entry"]
    # A new single-edition export must not include even opaque markers of another edition.
    latest = _migrate(target, tmp_path / "latest", version=target.head().active)
    _check_reviewed_text(latest, uid, outcome)
    assert not latest.maintenance(transfer.RECORD)
    assert row["stamp"].encode() not in latest.path.read_bytes()
    all_versions = _migrate(target, tmp_path / "all")
    assert all_versions.maintenance(transfer.RECORD) == {renewed: outcome}
    all_versions.rollback(old)
    runner, probe = create_worker.__wrapped__(all_versions, monkeypatch)
    runner.vision.identities["text"] = "third"
    assert not await runner.step(probe)
    assert not runner.queue.next_job() and all_versions.sources(old) == projected
    if outcome == "waiting":
        assert uid not in all_versions.snapshot().knowledge
    else:
        _check_reviewed_text(all_versions, uid, outcome)


@pytest.mark.parametrize("single", [True, False])
async def test_unpublished_replacement_has_no_portable_hold(service, repo, tmp_path, monkeypatch, single):
    runner, probe = service
    submit(runner.queue, b"visible")
    await drain(runner, probe)
    private = b"unpublished-private-replacement"
    _answers(monkeypatch, {private.decode(): MissingSummary})
    batch = submit(runner.queue, private)
    await drain(runner, probe)
    job, wait = _waiting(runner.queue)
    assert job["action"] == "import" and job["batchId"] == batch
    target = _migrate(repo, tmp_path / "copy", version=repo.head().active if single else None)
    assert not target.maintenance(transfer.RECORD)
    raw = target.path.read_bytes()
    assert all(value not in raw for value in (private, batch.encode(), wait["id"].encode(), wait["digest"].encode()))
    assert store.original(target, wait["entryId"])[0] == b"visible"
    _check_reviewed_text(target, wait["entryId"], "visible")


async def test_real_interruption_before_receipt_still_backfills(service, repo, tmp_path, monkeypatch):
    from tests.test_knowledge_worker import service as create_worker

    runner, probe = service
    batch = submit(runner.queue, b"interrupted")
    assert await runner.step(probe)

    def interrupted(*args):
        raise CancelledError

    with monkeypatch.context() as fault:
        fault.setattr(knowledge_undo, "_apply", interrupted)
        with pytest.raises(CancelledError):
            await runner.step(probe)
    assert repo.knowledge_receipts()
    target = _migrate(repo, tmp_path / "copy")
    assert not target.maintenance(transfer.RECORD)
    runner = restart(runner)
    await drain(runner, probe)
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"
    assert store.list_entries(repo)[0]["state"] == "ready"
    runner, probe = create_worker.__wrapped__(target, monkeypatch)
    # Discovery on a new profile queues ordinary pending work. A second pass executes it.
    await runner.step(probe)
    await drain(runner, probe)
    row, = store.list_entries(target)
    assert row["state"] == "ready"
    _check_reviewed_text(target, row["id"], "interrupted", portable=False)


async def test_waiting_disposition_transfers_without_reopening_old_edition(service, repo, tmp_path, monkeypatch):
    runner, probe = service
    errors = {"legacy": MissingSummary}
    calls = _answers(monkeypatch, errors)
    submit(runner.queue, b"legacy")
    await drain(runner, probe)
    job, wait = _waiting(runner.queue)
    old = repo.head().active
    row, = store.list_entries(repo)
    target = _migrate(repo, tmp_path / "legacy")
    renewed = store.entry(target, row["id"])["stamp"]
    assert target.maintenance(transfer.RECORD) == {renewed: "waiting"}
    runner = restart(runner)
    errors.clear()
    runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=repo.head().revision)
    await drain(runner, probe)
    assert calls["legacy"] == 4
    repo.rollback(old)
    runner = restart(runner)
    assert not await runner.step(probe)
    assert not runner.queue.next_job()
    assert _migrate(repo, tmp_path / "rollback").maintenance(transfer.RECORD) == {renewed: "waiting"}
    with runner.queue._db() as db:
        db.execute("DROP TABLE summary_outcomes")
        db.execute("CREATE TABLE retained_summaries(entry TEXT,stamp TEXT,PRIMARY KEY(entry,stamp)) STRICT")
    before = runner.queue.path.read_bytes()
    with pytest.raises(QueueMismatch):
        _migrate(repo, tmp_path / "incompatible")
    assert runner.queue.path.read_bytes() == before
