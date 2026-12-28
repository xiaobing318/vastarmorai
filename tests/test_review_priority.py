"""Urgent knowledge vetoes must be admitted before or after a cutover, never lost within it."""

import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tests.test_knowledge_worker import service, submit
from tests.test_review_ledger import _commit, _checked, _GUIDE, _OWNER
from tests.test_review_manual import _graphic, _publish, _ID, _OTHER, _AUTO, _CLAIM, _Publisher, repo
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_store as store, publisher, review_guidance, review_ledger, review_sheets,
    review_worker, schema, vision,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _body(scheduler, entry, *, guided=False, refuse=False):
    repo = scheduler.repository
    head = repo.head()
    sheets = review_sheets.listing(repo, "manual", head.active, head.revision)["items"]
    sheet, = [row for row in sheets if row["entryId"] == entry]
    detail = review_sheets.detail(scheduler, sheet["sheetId"], head.active, head.revision)
    items = []
    if guided:
        items.append(dict(itemId=detail["items"][0]["itemId"], choice="guide", guide=_GUIDE))
    if refuse:
        items.append(dict(itemId=detail["items"][1]["itemId"], choice="original"))
    if not items:
        items.append(dict(itemId=detail["items"][0]["itemId"], choice="accept"))
    target = {k: detail[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    return dict(target, operationId=str(uuid4()), seq=0, last=True, items=items)


def _submit(scheduler, entry, **choices):
    body = _body(scheduler, entry, **choices)
    return _commit(scheduler, body), body


def _sheet(repo, service, *, guided):
    runner, _ = service
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo))
    return _submit(runner.scheduler, _ID, guided=guided)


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


@pytest.mark.parametrize("action", ["original", "mixed", "cancel_batch"])
async def test_paused_sheet_yields_to_other_refusals_and_published_batch_undo(
        repo, service, monkeypatch, action):
    runner, probe = service
    runtime, queue = runner.vision, runner.queue
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    if action == "cancel_batch":
        batch = submit(queue)
        assert await runner.step(probe) and await runner.step(probe)
        assert len(store.list_entries(repo)) == 3
    _, first = _submit(runner.scheduler, _ID, guided=True)
    waiting = asyncio.Event()

    def unavailable():
        waiting.set()
        return False

    monkeypatch.setattr(runtime, "_allowed", unavailable)
    task = asyncio.create_task(runtime._loop(probe))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        _checked(repo, first, "processing")
        if action == "cancel_batch":
            result = queue.cancel_batch(batch, queue.batch_status(batch)[0]["revision"])
            assert result["batch"]["status"] == "cancelling"
        else:
            _, second = _submit(runner.scheduler, _OTHER, guided=action == "mixed", refuse=True)
        async with asyncio.timeout(2):
            while repo.head().revision == first["revision"]:
                await asyncio.sleep(0.02)
        if action == "cancel_batch":
            assert queue.batch_status(batch)[0]["status"] == "cancelled"
            assert {row["id"] for row in store.list_entries(repo)} == {_ID, _OTHER}
        else:
            _checked(repo, second, "processing" if action == "mixed" else "done")
            assert not store.entry(repo, _OTHER)["fragments"][0]["facts"]
        _checked(repo, first, "failed")
    finally:
        runtime._stop.set()
        await asyncio.wait_for(task, 2)


async def test_queued_refusal_precedes_earlier_approval_after_restart(repo, service):
    runner, probe = service
    _, first = _sheet(repo, service, guided=False)
    _, second = _submit(runner.scheduler, _ID, refuse=True)
    runner.scheduler.intake = runner.queue = Intake(repo)
    worker = review_worker.Worker(runner.vision)
    assert await worker.step(probe)
    _checked(repo, second, "done")
    assert not store.entry(repo, _ID)["fragments"][0]["facts"]
    _checked(repo, first, "failed")
    assert not await worker.step(probe)


async def test_inflight_guidance_is_interrupted_by_a_validated_sheet_refusal(repo, service, monkeypatch):
    runner, probe = service
    worker, first = _sheet(repo, service, guided=True)
    submitted = []

    async def retry(runtime, activity, read, guide, position, cancelled):
        assert not cancelled()
        submitted.append(_submit(runner.scheduler, _ID, refuse=True)[1])
        assert cancelled()
        raise review_guidance.Retry

    monkeypatch.setattr(review_guidance, "generate", retry)
    with pytest.raises(CancelledError):
        await worker.step(probe)
    assert not worker.attempts
    for _ in range(2):
        await worker.step(probe)
    _checked(repo, first, "failed")
    _checked(repo, submitted[0], "done")
    assert not store.entry(repo, _ID)["fragments"][0]["facts"]


async def test_unrelated_withdrawal_does_not_erase_verified_unsafe_frame(repo, service, monkeypatch):
    runner, probe = service
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    worker, first = _submit(runner.scheduler, _ID, guided=True)
    submitted = []

    async def deny(runtime, activity, read, guide, position, cancelled):
        submitted.append(runner.queue.enqueue([_OTHER], repo.head().revision, "withdraw"))
        raise review_guidance.Unsafe(position["location"], "blocked")

    monkeypatch.setattr(review_guidance, "generate", deny)
    assert await worker.step(probe)
    _checked(repo, first, "failed")
    part, = store.entry(repo, _ID)["fragments"]
    assert part["safety"] == "blocked" and not part["facts"]
    assert await runner.step(probe)
    row, = [j for j in runner.queue.status() if j["id"] == submitted[0]]
    assert row["status"] == "completed" and store.entry(repo, _OTHER)["restriction"]
    assert store.entry(repo, _ID)["fragments"][0]["safety"] == "blocked"


@pytest.mark.parametrize("restart", [False, True])
async def test_another_refusal_retains_prior_holds_and_does_not_repeat_on_replay(
        repo, service, monkeypatch, restart):
    runner, probe = service
    scheduler = runner.scheduler
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    worker, first = _submit(scheduler, _ID, guided=True, refuse=True)
    monkeypatch.setattr(runner.vision, "_allowed", lambda: False)
    with pytest.raises(vision._Pause):
        await worker.step(probe)
    _checked(repo, first, "processing")
    held = store.entry(repo, _ID)
    assert not held["fragments"][0]["facts"]
    _, second = _submit(scheduler, _OTHER, refuse=True)
    queued = _checked(repo, second, "queued")
    assert review_ledger.commit(scheduler, _OWNER, second["operationId"], queued["digest"]) == queued
    if restart:
        with schema.writer(repo.path) as db:
            review_ledger.recover(db)
        scheduler.interrupted_review = None
        scheduler.intake = Intake(repo)
        worker = review_worker.Worker(runner.vision)
    else:
        worker.next_attempt = float("inf")
    assert await worker.step(probe)
    _checked(repo, first, "aborted" if restart else "failed")
    receipt = _checked(repo, second, "done")
    assert store.entry(repo, _ID)["stamp"] == held["stamp"]
    assert not store.entry(repo, _OTHER)["fragments"][0]["facts"]
    before = repo.head()
    assert review_ledger.commit(scheduler, _OWNER, second["operationId"], queued["digest"]) == receipt
    assert not await worker.step(probe)
    assert repo.head() == before


async def test_same_revision_refusals_follow_commit_order_and_retire_stale_waiters(
        repo, service, monkeypatch):
    runner, probe = service
    scheduler = runner.scheduler
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    monkeypatch.setattr(runner.vision, "_allowed", lambda: False)
    monkeypatch.setattr(review_ledger, "time", SimpleNamespace(time=lambda: 100))
    # A draft can precede a different sheet's submission by minutes. Only submission counts.
    later = _body(scheduler, _OTHER, refuse=True)
    stamp = review_ledger.stage(scheduler, _OWNER, later)["digest"]
    worker, first = _submit(scheduler, _ID, guided=True, refuse=True)
    assert review_ledger.commit(scheduler, _OWNER, later["operationId"], stamp)["state"] == "queued"
    with pytest.raises(vision._Pause):
        await worker.step(probe)
    _checked(repo, first, "processing")
    failed = _checked(repo, later, "failed")
    assert review_ledger.commit(scheduler, _OWNER, later["operationId"], stamp) == failed
    assert not store.entry(repo, _ID)["fragments"][0]["facts"]
    assert store.entry(repo, _OTHER)["fragments"][0]["facts"] == [_AUTO]
