"""Human review preserves a hold without carrying any authority to run the model."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
import json
import sqlite3
from uuid import uuid4

import pytest

from tests.evidence_fixtures import witnessed
from tests.test_knowledge_batch import restart
from tests.test_knowledge_receipt import _interrupt
from tests.test_knowledge_store import repo
from tests.test_knowledge_summary_queue import _answers, _waiting
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import service, submit, drain
from tests.test_review_ledger import _checked, _commit, _context, _GUIDE
from tests.test_review_manual import _ID, _suggestion
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_admin, knowledge_receipt, knowledge_removal, knowledge_store as store,
    knowledge_transfer as transfer, knowledge_worker, review_guidance, review_ledger, review_manual, review_sheets,
)
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


async def _held(service, monkeypatch, outcome, *, approve=False):
    runner, probe = service
    repo = runner.repository
    submit(runner.queue)
    await drain(runner, probe)
    row, = store.list_entries(repo)
    uid = row["id"]
    if approve:
        runner.queue.enqueue([uid], repo.head().revision, "approve", fragment=0, kind="fact", fact=1)
        await drain(runner, probe)
    before = store.entry(repo, uid)
    answers = {"system": MissingSummary if outcome == "waiting" else EmptyMaterial}
    calls = _answers(monkeypatch, answers)
    runner.queue.enqueue([uid], repo.head().revision, "reprocess")
    await drain(runner, probe)
    assert calls["system"] == (3 if outcome == "waiting" else 1)
    assert store.entry(repo, uid) == before
    answers.clear()
    calls.clear()
    return before, calls


def _export(repo, tmp_path, uid, outcome):
    tmp_path.mkdir(exist_ok=True)
    head = repo.head()
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_migrate, repo, tmp_path / str(version), version=version)
                   for version in (head.active, None)]
        for future in futures:
            exported = future.result()
            stamp = store.entry(exported, uid)["stamp"]
            assert transfer.imported(exported)[stamp] == outcome
            assert transfer.REVIEWS.encode() not in exported.path.read_bytes()
            assert not exported.knowledge_receipts()


async def _held_sheet(service, monkeypatch, choice, outcome):
    runner, probe = service
    repo = runner.repository
    scheduler, body = _context(repo, graphic=True)
    scheduler.intake = runner.queue
    before = store.entry(repo, _ID)
    calls = []
    error = MissingSummary if outcome == "waiting" else EmptyMaterial

    async def missing(*args, **kwargs):
        calls.append("summary")
        raise error()

    async def guide(runtime, probe, read, text, position, cancelled):
        assert read()["image"] and text == _GUIDE and not cancelled()
        calls.append("guide")
        return _suggestion(position, "散热器采用三风扇")

    monkeypatch.setattr(knowledge_worker.understand, "understand", missing)
    monkeypatch.setattr(review_guidance, "generate", guide)
    runner.queue.enqueue([_ID], repo.head().revision, "reprocess")
    await drain(runner, probe)
    assert len(calls) == (3 if outcome == "waiting" else 1)
    assert store.entry(repo, _ID) == before
    calls.clear()
    point = dict(itemId=body["items"][0]["itemId"], choice=choice)
    if choice == "guide":
        point["guide"] = _GUIDE
    body["items"] = [point]
    return scheduler, body, before, calls


@pytest.mark.parametrize("choice", ["accept", "original", "guide"])
@pytest.mark.parametrize("outcome", ["waiting", "retained"])
async def test_sheet_preserves_summary_at_retention_one(service, repo, monkeypatch, tmp_path, choice, outcome):
    runner, probe = service
    scheduler, body, before, calls = await _held_sheet(service, monkeypatch, choice, outcome)
    worker = _commit(scheduler, body)
    if outcome == "waiting":
        job, stale = _waiting(runner.queue)
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **k: activate(*a, **{**k, "max_versions": 1}))
    assert await worker.step(probe)
    receipt = _checked(repo, body, "done")
    after = store.entry(repo, _ID)
    assert repo.confirmed_versions() == (receipt["version"],)
    assert before["stamp"] != after["stamp"] and before["digest"] == after["digest"]
    assert calls == (["guide"] if choice == "guide" else [])
    calls.clear()
    assert not repo.knowledge_receipts()
    assert transfer.imported(repo).get(after["stamp"]) == outcome
    _export(repo, tmp_path / "before", _ID, outcome)
    repo.initialize(tmp_path / "unused")
    runner = restart(runner)
    runner.vision.identities["visual"] = "another"
    await drain(runner, probe)
    assert not calls and not repo.maintenance(transfer.REVIEWS)
    assert _ID in runner.queue.active_ids([after], {_ID: "another"})
    assert _checked(repo, body, "done") == receipt
    if outcome == "waiting":
        renewed, current = _waiting(runner.queue)
        assert renewed["id"] == job["id"] and current["id"] != stale["id"]
        with pytest.raises(catalog.StaleRevision):
            runner.queue.waiting_original(job["id"], stale["id"], repo.head().revision)
    _export(repo, tmp_path / "after", _ID, outcome)


@pytest.mark.parametrize("field", ["entry", "before", "after", "receipt"])
async def test_sheet_stamp_and_receipt_fail_atomically(service, repo, monkeypatch, field):
    runner, probe = service
    scheduler, body, before, calls = await _held_sheet(service, monkeypatch, "accept", "retained")
    worker = _commit(scheduler, body)
    recorded = []
    if field == "receipt":
        terminal = review_ledger._terminal

        def fail(db, key, state, receipt):
            if state == "done":
                recorded.append(transfer._read(db, transfer.REVIEWS))
                raise RuntimeError("simulated receipt failure")
            return terminal(db, key, state, receipt)

        monkeypatch.setattr(review_ledger, "_terminal", fail)
    else:
        transition = review_manual.transition
        invalid = "f" * (32 if field == "entry" else 64)
        monkeypatch.setattr(review_manual, "transition", lambda *args: replace(transition(*args), **{field: invalid}))
    assert await worker.step(probe)
    _checked(repo, body, "failed")
    if field == "receipt":
        assert recorded[0][before["stamp"]][0] == _ID
    assert repo.head().pending is None and store.entry(repo, _ID) == before
    assert not repo.maintenance(transfer.REVIEWS) and not repo.knowledge_receipts()
    assert _ID in runner.queue.active_ids([before]) and not calls


@pytest.mark.parametrize("outcome", ["waiting", "retained"])
async def test_imported_sheet_carries_disposition_without_local_ticket(service, repo, monkeypatch, tmp_path, outcome):
    from tests.test_knowledge_worker import service as create_worker

    scheduler, original, _, _ = await _held_sheet(service, monkeypatch, "accept", outcome)
    assert await _commit(scheduler, original).step(service[1])
    _checked(repo, original, "done")
    imported = _migrate(repo, tmp_path / "import", version=repo.head().active)
    runner, probe = create_worker.__wrapped__(imported, monkeypatch)
    head = imported.head()
    sheet, = review_sheets.listing(imported, "manual", head.active, head.revision, state="all")["items"]
    detail = review_sheets.detail(runner.scheduler, sheet["sheetId"], head.active, head.revision)
    choices = [p for p in detail["items"] if "original" in p["choices"]]
    assert choices, detail["items"]
    target = {k: detail[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    body = dict(target, operationId=str(uuid4()), seq=0, last=True,
                items=[dict(itemId=choices[0]["itemId"], choice="original")])
    worker = _commit(runner.scheduler, body)
    assert await worker.step(probe)
    _checked(imported, body, "done")
    after = store.entry(imported, _ID)
    assert imported.maintenance(transfer.RECORD)[after["stamp"]] == outcome
    runner = restart(runner)
    runner.vision.identities["visual"] = "another"
    await drain(runner, probe)
    assert not runner.queue.status() and not imported.maintenance(transfer.REVIEWS)
    _export(imported, tmp_path / "reexported", _ID, outcome)


@pytest.mark.parametrize("where", ["local", "single", "all"])
@pytest.mark.parametrize("outcome", ["waiting", "retained"])
@pytest.mark.parametrize("action", ["approve", "reject", "revoke"])
async def test_only_review_preserves_hold(service, repo, monkeypatch, tmp_path, action, outcome, where):
    from tests.test_knowledge_worker import service as create_worker

    runner, probe = service
    before, calls = await _held(service, monkeypatch, outcome, approve=action == "revoke")
    uid = before["id"]
    if outcome == "waiting":
        job, wait = _waiting(runner.queue)
    if where != "local":
        repo = _migrate(repo, tmp_path / "迁入", version=repo.head().active if where == "single" else None)
        runner, probe = create_worker.__wrapped__(repo, monkeypatch)
        calls = _answers(monkeypatch, {})
    command = dict(id=uid, revision=repo.head().revision, action=action, fragment=0, kind="fact", fact=1)
    part = before["fragments"][0]
    fact = part["candidates"][1]
    assert fact in part["approved" if action == "revoke" else "pending"]
    active = store.entry(repo, uid)
    if where != "local" and action != "revoke":
        # A portable suspension has no associated pending proposal to settle.
        assert fact.encode() not in repo.path.read_bytes()
        with pytest.raises(AdminError, match="invalid_fields"):
            knowledge_admin._action(runner.queue, command)
        after = store.entry(repo, uid)
        assert after == active
    else:
        knowledge_admin._action(runner.queue, command)
        await drain(runner, probe)
        after = store.entry(repo, uid)
        assert active["stamp"] != after["stamp"] and before["digest"] == after["digest"]
        assert fact in after["fragments"][0]["approved" if action == "approve" else "rejected"]
    assert not repo.maintenance(transfer.REVIEWS)
    for model in ("text-v1", "other"):
        runner = restart(runner)
        runner.vision.identities["text"] = model
        assert not await runner.step(probe) and not calls
        assert uid in runner.queue.active_ids([after], {uid: model})
    _export(repo, tmp_path, uid, outcome)
    revision = repo.head().revision
    if outcome == "waiting":
        with pytest.raises(catalog.StaleRevision):
            runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    if where == "local" and outcome == "waiting":
        current, ticket = _waiting(runner.queue)
        assert current["id"] == job["id"] and ticket["id"] != wait["id"]
        assert runner.queue.waiting_original(current["id"], ticket["id"], revision)[1] == b"system"
        runner.queue.control(current["id"], "", "retry", wait_id=ticket["id"], revision=revision)
    else:
        if where != "local":
            detail = knowledge_admin._read(runner.scheduler, "entry", {"id": uid})
            assert json.loads(detail.body)["entry"]["summaryDisposition"] == outcome
            assert not any(job.get("summaryWait") for job in runner.queue.status())
        knowledge_admin._action(runner.queue, dict(id=uid, revision=revision, action="reprocess"))
    await drain(runner, probe)
    assert calls["system"] == 1 and store.entry(repo, uid)["stamp"] != after["stamp"]


@pytest.mark.parametrize("point", ["veto", "activation", "queue", "cleanup"])
async def test_review_crash_and_exports_at_retention_one(service, repo, monkeypatch, tmp_path, point):
    runner, probe = service
    before, calls = await _held(service, monkeypatch, "waiting")
    uid = before["id"]
    job, stale = _waiting(runner.queue)
    runner.queue.enqueue([uid], repo.head().revision, "reject", fragment=0, kind="fact", fact=1)
    assert await runner.step(probe)
    activate = repo.activate

    def one(*args, **kwargs):
        return activate(*args, **{**kwargs, "max_versions": 1})

    def interrupt(*args):
        raise CancelledError

    def busy(*args):
        settle(*args)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(repo, "activate", one)
        if point == "activation":
            await _interrupt(runner, probe, monkeypatch)
        elif point == "queue":
            settle = knowledge_receipt.settle_reviews
            patch.setattr(knowledge_receipt, "settle_reviews", busy)
            assert await runner.step(probe)
        else:
            if point == "cleanup":
                patch.setattr(repo, "clear_reviews", interrupt)
            else:
                patch.setattr(knowledge_receipt, "prepare", interrupt)
            with pytest.raises(CancelledError):
                await runner.step(probe)
    head = repo.head()
    assert (before["version"] == head.active) == (point == "veto")
    assert repo.maintenance(transfer.REVIEWS)
    _export(repo, tmp_path, uid, "waiting")
    runner = restart(runner)
    runner.vision.identities["text"] = "changed"
    await drain(runner, probe)
    assert not calls and not repo.maintenance(transfer.REVIEWS) and not repo.knowledge_receipts()
    renewed, ticket = _waiting(runner.queue)
    assert job["id"] == renewed["id"] and ticket["id"] != stale["id"]
    assert runner.queue.waiting_original(job["id"], ticket["id"], repo.head().revision)[1] == b"system"
    with pytest.raises(catalog.StaleRevision):
        runner.queue.waiting_original(job["id"], stale["id"], repo.head().revision)


@pytest.mark.parametrize("operation", ["withdraw", "rollback", "replace", "reimport"])
async def test_no_review_authority_on_other_original_or_epoch(service, repo, monkeypatch, operation):
    runner, probe = service
    before, calls = await _held(service, monkeypatch, "waiting")
    uid = before["id"]
    job, prior = _waiting(runner.queue)
    runner.queue.enqueue([uid], repo.head().revision, "approve", fragment=0, kind="fact", fact=1)
    await drain(runner, probe)
    _, latest = _waiting(runner.queue)
    reviewed = store.entry(repo, uid)
    if operation == "withdraw":
        runner.queue.enqueue([uid], repo.head().revision, "withdraw")
        await drain(runner, probe)
        assert store.entry(repo, uid)["restriction"]
    elif operation == "rollback":
        for version in (before["version"], reviewed["version"]):
            repo.rollback(version)
            runner = restart(runner)
            runner.vision.identities["text"] = "changed"
            await drain(runner, probe)
            assert not calls
            for ticket in (prior, latest):
                with pytest.raises(catalog.StaleRevision):
                    runner.queue.waiting_original(job["id"], ticket["id"], repo.head().revision)
    else:
        runner.queue.control(job["id"], "", "cancel")
        if operation == "reimport":
            knowledge_removal.remove(runner.scheduler, dict(dataset="one", scope="entry", id=uid,
                                                           revision=repo.head().revision), preview=False)
        submit(runner.queue, b"system" if operation == "reimport" else b"new")
        await drain(runner, probe)
        current = store.entry(repo, uid)
        assert current["stamp"] not in {before["stamp"], reviewed["stamp"]}
        assert (current["digest"] == before["digest"]) == (operation == "reimport")
        assert uid not in runner.queue.active_ids([current], {uid: "changed"})
    for ticket in (prior, latest):
        with pytest.raises(catalog.StaleRevision):
            runner.queue.waiting_original(job["id"], ticket["id"], repo.head().revision)


async def test_exports_cross_private_commit(service, repo, monkeypatch, tmp_path):
    from threading import Barrier

    runner, probe = service
    before, _ = await _held(service, monkeypatch, "retained")
    runner.queue.enqueue([before["id"]], repo.head().revision, "reject", fragment=0, kind="fact", fact=1)
    assert await runner.step(probe)
    await _interrupt(runner, probe, monkeypatch)
    head = repo.head()
    copy = transfer.transfer
    barrier = Barrier(3, timeout=10)

    def pause(*args, **kwargs):
        barrier.wait()
        barrier.wait()
        copy(*args, **kwargs)

    monkeypatch.setattr(transfer, "transfer", pause)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_migrate, repo, tmp_path / str(version), version=version)
                   for version in (head.active, None)]
        barrier.wait()
        try:
            assert await restart(runner).step(probe)
            assert not repo.maintenance(transfer.REVIEWS)
        finally:
            barrier.wait()
        for future in futures:
            exported = future.result()
            stamp = store.entry(exported, before["id"])["stamp"]
            assert transfer.imported(exported)[stamp] == "retained"


async def test_renewal_checks_ordered_attachments_and_reissues_their_tokens(service, repo, monkeypatch):
    from tests.test_knowledge_files import _picture
    from tests.test_knowledge_store import _publish, _request
    from vastarmorai_service_manager.materials_sync import knowledge_worker

    images = {"z.png": _picture(width=64), "a.png": _picture(width=72)}
    html = b'<img src="a.png"><img src="z.png">'
    item = dict(_request(repo, data=html), related=images)
    _publish(repo, witnessed(item))
    runner, probe = service

    async def missing(*args, **kwargs):
        raise MissingSummary()

    monkeypatch.setattr(knowledge_worker.understand, "understand", missing)
    runner.queue.enqueue([item["id"]], repo.head().revision, "reprocess")
    await drain(runner, probe)
    job, ticket = _waiting(runner.queue)
    first = runner.queue.waiting_attachments(job["id"], ticket["id"], repo.head().revision)
    part = store.entry(repo, item["id"])["fragments"][0]
    runner.queue.enqueue([item["id"]], repo.head().revision, "approve",
                         fragment=0, kind="fact", fact=part["candidates"].index(part["pending"][0]))
    await drain(runner, probe)
    _, renewed = _waiting(runner.queue)
    request = job["id"], renewed["id"], repo.head().revision
    current = runner.queue.waiting_attachments(*request)
    for old, new, name in zip(first["items"], current["items"], ("a.png", "z.png"), strict=True):
        with pytest.raises(catalog.StaleRevision):
            runner.queue.waiting_original(*request, attachment=old["attachment"])
        assert runner.queue.waiting_original(*request, attachment=new["attachment"])[1] == images[name]


def test_review_proof_rejects_reordered_links(repo):
    from contextlib import contextmanager
    from tests.test_knowledge_store import _publish, _request, _Publisher

    original = dict(_request(repo), related={"a": b"same", "b": b"same"})
    _publish(repo, original)
    previous = repo.head()
    replaced = dict(_request(repo), related={"b": b"same", "a": b"same"})

    def intent(sources, revision, cancelled):
        @contextmanager
        def activation():
            yield transfer.Review("d" * 32, revision, {
                path: source["knowledge"]["stamp"] for path, source in sources.items()})
        return activation

    with pytest.raises(ValueError, match="附件"):
        store.publish(repo, _Publisher(repo), [replaced], lambda: False, intent=intent)
    assert repo.head().revision == previous.revision
    assert not repo.maintenance(transfer.REVIEWS) and not repo.knowledge_receipts()


async def test_busy_private_writer_cannot_lose_published_review_proof(service, repo, monkeypatch):
    from contextlib import closing
    from vastarmorai_service_manager.materials_sync import knowledge_undo

    runner, probe = service
    before, calls = await _held(service, monkeypatch, "waiting", approve=True)
    runner.queue.enqueue([before["id"]], repo.head().revision, "revoke", fragment=0, kind="fact", fact=1)
    assert await runner.step(probe)
    await _interrupt(runner, probe, monkeypatch)
    state = repo.maintenance(transfer.REVIEWS)
    assert state and repo.knowledge_receipts()
    with closing(sqlite3.connect(runner.queue.path)) as busy, monkeypatch.context() as patch:
        busy.execute("BEGIN IMMEDIATE")
        connect = runner.queue._db
        patch.setattr(runner.queue, "_db", lambda: connect(timeout=0))
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            knowledge_undo.recover(runner.queue)
        assert repo.maintenance(transfer.REVIEWS) == state and repo.knowledge_receipts()
    runner = restart(runner)
    runner.vision.identities["text"] = "changed"
    await drain(runner, probe)
    job, ticket = _waiting(runner.queue)
    assert runner.queue.waiting_original(job["id"], ticket["id"], repo.head().revision)[1] == b"system"
    assert not calls and not repo.maintenance(transfer.REVIEWS) and not repo.knowledge_receipts()
