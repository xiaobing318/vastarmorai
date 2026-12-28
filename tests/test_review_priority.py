"""Urgent knowledge vetoes must be admitted before or after a cutover, never lost within it."""

import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

from tests.test_knowledge_worker import service
from tests.test_review_ledger import _commit, _checked, _GUIDE
from tests.test_review_manual import _graphic, _publish, _ID, _AUTO, _CLAIM, _Publisher, repo
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_store as store, publisher, review_guidance, review_sheets, review_worker, vision,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _sheet(repo, service, *, guided):
    runner, _ = service
    scheduler = runner.scheduler
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo))
    head = repo.head()
    sheet, = review_sheets.listing(repo, "manual", head.active, head.revision)["items"]
    detail = review_sheets.detail(scheduler, sheet["sheetId"], head.active, head.revision)
    item = dict(itemId=detail["items"][0]["itemId"], choice="accept")
    if guided:
        item.update(choice="guide", guide=_GUIDE)
    target = {k: detail[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    body = dict(target, operationId=str(uuid4()), seq=0, last=True, items=[item])
    return _commit(scheduler, body), body


def _urgent(runner, revision, action):
    options = {} if action == "withdraw" else dict(kind="fact", fragment=0, fact=int(action == "revoke"))
    return runner.queue.enqueue([_ID], revision, action, **options)


def _assert_urgent(repo, runner, uid, action):
    row, = [job for job in runner.queue.status() if job["id"] == uid]
    assert row["status"] == "completed", row
    item = store.entry(repo, _ID)
    part, = item["fragments"]
    if action == "withdraw":
        assert item["restriction"]
    else:
        assert (_AUTO if action == "revoke" else _CLAIM) in part["rejected"]
    assert _CLAIM not in part["facts"]


@pytest.mark.parametrize("condition,action", [
    ("busy", "withdraw"), ("offline", "revoke"), ("unreleased", "reject"),
])
async def test_runtime_services_urgent_queue_despite_a_paused_sheet(repo, service, monkeypatch, condition, action):
    runner, probe = service
    runtime = runner.vision
    _, body = _sheet(repo, service, guided=True)
    waiting = asyncio.Event()
    permitted = runtime._allowed

    def allowed():
        result = permitted()
        if not result:
            waiting.set()
        return result

    async def unavailable(_probe):
        waiting.set()
        raise vision._Pause

    runtime.unreleased = condition == "unreleased"
    monkeypatch.setattr(runner.scheduler.embedding, "vision_allowed", lambda **kw: condition != "busy")
    monkeypatch.setattr(runtime, "_allowed", allowed)
    monkeypatch.setattr(runtime, "current", lambda *_: False)
    monkeypatch.setattr(runtime, "prepare", unavailable)
    task = asyncio.create_task(runtime._loop(probe))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        _checked(repo, body, "processing")
        uid = _urgent(runner, repo.head().revision, action)
        async with asyncio.timeout(2):
            while not any(j["id"] == uid and j["status"] == "completed" for j in runner.queue.status()):
                await asyncio.sleep(0.02)
        _assert_urgent(repo, runner, uid, action)
        _checked(repo, body, "failed")
    finally:
        runtime._stop.set()
        await asyncio.wait_for(task, 2)


async def test_inflight_recheck_yields_without_charging_a_retry(repo, service, monkeypatch):
    runner, probe = service
    worker, body = _sheet(repo, service, guided=True)
    submitted = []

    async def infer(vision_runtime, activity, read, guide, position, cancelled):
        assert not cancelled()
        submitted.append(_urgent(runner, repo.head().revision, "reject"))
        assert cancelled()
        raise review_guidance.Retry

    monkeypatch.setattr(review_guidance, "generate", infer)
    with pytest.raises((CancelledError, vision._Pause)):
        await worker.step(probe)
    assert not worker.attempts and not worker.verified and not worker.next_attempt
    assert await runner.step(probe)
    assert await runner.step(probe)
    assert await worker.step(probe)
    _assert_urgent(repo, runner, submitted[0], "reject")
    _checked(repo, body, "failed")


async def test_urgent_claim_from_previous_runtime_precedes_a_new_approval(repo, service):
    runner, probe = service
    _, body = _sheet(repo, service, guided=False)
    uid = _urgent(runner, repo.head().revision, "withdraw")
    assert runner.queue.next_job()["id"] == uid
    runner.scheduler.intake = runner.queue = Intake(repo)
    worker = review_worker.Worker(runner.vision)
    assert not await worker.step(probe)
    _checked(repo, body, "queued")
    assert await runner.step(probe)
    _assert_urgent(repo, runner, uid, "withdraw")
    assert await worker.step(probe)
    _checked(repo, body, "failed")


async def test_late_sheet_denial_cannot_change_the_stamp_of_an_admitted_withdrawal(repo, service, monkeypatch):
    runner, probe = service
    worker, body = _sheet(repo, service, guided=True)
    submitted = []

    async def deny(runtime, activity, read, guide, position, cancelled):
        submitted.append(_urgent(runner, repo.head().revision, "withdraw"))
        raise review_guidance.Unsafe(position["location"], "blocked")

    monkeypatch.setattr(review_guidance, "generate", deny)
    with pytest.raises(CancelledError):
        await worker.step(probe)
    assert await runner.step(probe)
    _assert_urgent(repo, runner, submitted[0], "withdraw")
    assert await worker.step(probe)
    _checked(repo, body, "failed")


async def test_nonurgent_admission_does_not_interrupt_review(repo, service, monkeypatch):
    runner, probe = service
    worker, body = _sheet(repo, service, guided=False)
    before = runner.scheduler.publisher.publish

    def admitted(targets, parent, version, cancelled, **kwargs):
        runner.queue.enqueue([_ID], repo.head().revision, "enrich")
        assert not cancelled()
        return before(targets, parent, version, cancelled, **kwargs)

    monkeypatch.setattr(runner.scheduler.publisher, "publish", admitted)
    assert await worker.step(probe)
    _checked(repo, body, "done")


@pytest.mark.parametrize("arrives", ["first", "second", "cutover"])
async def test_admitted_withdrawal_vetoes_pending_approval_across_both_preloads(
        repo, service, monkeypatch, arrives):
    runner, probe = service
    worker, body = _sheet(repo, service, guided=False)
    baseline = repo.head()
    rounds, requests = [], []

    with ThreadPoolExecutor(max_workers=2) as executor:
        def withdraw():
            requests.append(executor.submit(_urgent, runner, baseline.revision, "withdraw").result(2))

        def activate(payload):
            # The supervisor has accepted the final command after the publisher's last cancellation poll.
            if arrives == "cutover":
                withdraw()
            with payload["activation"]() as receipt:
                repo.activate(payload["head"].pending, baseline.active, receipt=receipt)

        def command(payload):
            if not payload:
                return object()
            if "task" in payload:
                executor.submit(activate, payload).result(4)

        def wait(targets, head, cancelled, *, final):
            rounds.append("second" if final else "first")
            if rounds[-1] == arrives:
                withdraw()

        coordinator = publisher.Publisher(repo, command)
        monkeypatch.setattr(coordinator, "_wait", wait)
        runner.scheduler.publisher = coordinator
        with pytest.raises((CancelledError, vision._Pause)):
            await worker.step(probe)
    assert rounds == (["first"] if arrives == "first" else ["first", "second"])
    assert repo.head().active == baseline.active and repo.head().pending is None
    _checked(repo, body, "processing")
    runner.scheduler.publisher = _Publisher(repo)
    assert await runner.step(probe)
    _assert_urgent(repo, runner, requests[0], "withdraw")
    assert await worker.step(probe)
    _checked(repo, body, "failed")


async def test_admission_during_activation_must_recheck_the_supplied_revision(repo, service, monkeypatch):
    runner, probe = service
    worker, body = _sheet(repo, service, guided=False)
    baseline = repo.head()
    fetched, pending = Event(), []
    entries = runner.queue._entries

    def snapshot(revision):
        rows = entries(revision)
        fetched.set()
        return rows

    monkeypatch.setattr(runner.queue, "_entries", snapshot)
    with ThreadPoolExecutor(max_workers=2) as executor:
        def activate(payload):
            with payload["activation"]() as receipt:
                pending.append(executor.submit(_urgent, runner, baseline.revision, "withdraw"))
                assert fetched.wait(2)
                assert runner.queue._batch_gate.locked() and not pending[0].done()
                repo.activate(payload["head"].pending, baseline.active, receipt=receipt)

        def command(payload):
            if not payload:
                return object()
            if "task" in payload:
                executor.submit(activate, payload).result(4)

        coordinator = publisher.Publisher(repo, command)
        monkeypatch.setattr(coordinator, "_wait", lambda *a, **kw: None)
        runner.scheduler.publisher = coordinator
        assert await worker.step(probe)
        _checked(repo, body, "done")
        with pytest.raises(catalog.StaleRevision):
            pending[0].result(2)
    assert not runner.queue.status()
    assert _CLAIM in store.entry(repo, _ID)["fragments"][0]["facts"]
