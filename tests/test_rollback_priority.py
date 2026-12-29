"""An active-version rollback cannot discard an admitted single-item veto."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import pytest

from tests.fixtures.manual_store import cancel, restart, _ID, repo
from tests.fixtures.manual_worker import service, submit
from tests.fixtures.website_review import _body, _publish, _request as _official_request
from tests.fixtures.website_previews import _site
from tests.fixtures.pending import _seed
from tests.fixtures.manual_review import _AUTO
from tests.fixtures.review_history import _assert_urgent
from vastarmorai_service_manager.materials_sync import catalog, knowledge_admin, publisher, review_official, reviews


def _run(runner, notify, review=None):
    repo = runner.repository
    head = repo.head()
    scheduler = runner.scheduler
    previous = scheduler.publisher

    def command(payload):
        if not payload:
            return SimpleNamespace(readers=("test",))
        if "task" not in payload:
            return
        notify("cutover")
        with payload.get("activation", nullcontext)() as receipt:
            notify("activating")
            repo.activate(payload["head"].pending, head.active, task=payload["task"],
                          report=payload["report"], receipt=receipt)

    def preload(targets, staged, cancelled, *, final):
        assert not cancelled() and staged.active == head.active and staged.pending
        if review is None:
            assert staged.pending == head.previous
        notify("second" if final else "first")

    scheduler.publisher = publisher.Publisher(repo, command)
    scheduler.publisher._wait = preload
    try:
        if review is None:
            task = scheduler.submit("rollback", expected=(head.active, head.previous), revision=head.revision)
        else:
            task = scheduler.submit("review", review=review)
        scheduler._worker.join(5)
        assert not scheduler._worker.is_alive()
        assert not scheduler._writes.materials_busy and not scheduler._writes.active
        assert not repo.head().pending
        return repo.report(task)["status"]
    finally:
        scheduler.publisher = previous


def _request(head, action):
    body = dict(id=_ID, action=action, revision=head.revision)
    if action != "withdraw":
        body.update(fragment=0, fact=2 if action == "revoke" else 1, kind="fact")
    return body


@pytest.mark.parametrize("action", ["withdraw", "revoke", "reject"])
@pytest.mark.parametrize("when", ["queued", "first", "second", "cutover", "activated"])
async def test_admitted_restrictions_and_rollback_are_ordered(repo, service, action, when):
    runner, probe = service
    head = _seed(repo)
    body = _request(head, action)
    events = []
    with ThreadPoolExecutor(1) as executor:
        def notify(phase):
            events.append(phase)
            if when == phase:
                executor.submit(knowledge_admin._action, runner.queue, body).result(3)

        notify("queued")
        status = _run(runner, notify)
        if when == "activated":
            assert status == "success" and repo.head().active == head.previous
            with pytest.raises(catalog.StaleRevision):
                notify("activated")
            assert not runner.queue.status()
            return

    assert when in events
    job, = runner.queue.status()
    assert job["status"] == "queued"
    assert await runner.step(probe, defer_inference=True)
    if action != "withdraw":
        assert await runner.step(probe, defer_inference=True)
    _assert_urgent(repo, runner, job["id"], action)
    assert status == "cancelled"
    if when == "queued":
        assert events == ["queued"]
    assert _run(runner, lambda phase: None) == "success"
    _assert_urgent(repo, runner, job["id"], action)
    if action != "reject":
        assert _AUTO not in str(repo.snapshot().knowledge)


def test_admission_that_read_old_entries_rechecks_after_rollback_releases_the_gate(repo, service, monkeypatch):
    runner, _ = service
    head = _seed(repo)
    queue = runner.queue
    entries = queue._entries
    read = Event()
    waiting = []

    def snapshot(revision):
        captured = entries(revision)
        read.set()
        return captured

    monkeypatch.setattr(queue, "_entries", snapshot)
    with ThreadPoolExecutor(1) as executor:
        def late_admission(phase):
            if phase == "activating":
                assert queue._batch_gate.locked() and not queue._lock.locked()
                waiting.append(executor.submit(queue.enqueue, [_ID], head.revision, "withdraw"))
                assert read.wait(3)

        assert _run(runner, late_admission) == "success"
        late, = waiting
        with pytest.raises(catalog.StaleRevision):
            late.result(3)
    assert not queue.status() and repo.head().active == head.previous


@pytest.mark.parametrize("claimed", [False, True])
async def test_reopened_queue_protects_a_veto_before_any_new_admission(repo, service, claimed):
    runner, probe = service
    head = _seed(repo)
    job = runner.queue.enqueue([_ID], head.revision, "withdraw")
    if claimed:
        assert runner.queue.next_job()["id"] == job
    repo.initialize(repo.path.parent / "unused")
    runner = restart(runner)
    status = _run(runner, lambda phase: None)
    assert await runner.step(probe, defer_inference=True)
    _assert_urgent(repo, runner, job, "withdraw")
    assert status == "cancelled" and repo.head().active == head.active


@pytest.mark.parametrize("undo", [False, True])
async def test_regular_batch_and_compensation_keep_their_rollback_fence(repo, service, undo):
    runner, probe = service
    _seed(repo)
    batch = submit(runner.queue)
    if undo:
        assert await runner.step(probe) and await runner.step(probe)
        cancel(runner.queue, batch)
        assert runner.queue.batch_status(batch)[0]["status"] == "cancelling"
    previous = repo.head().previous
    assert _run(runner, lambda phase: None) == "success"
    assert repo.head().active == previous
    if undo:
        assert await runner.step(probe, defer_inference=True)
        assert runner.queue.batch_status(batch)[0]["status"] == "conflict"


@pytest.mark.parametrize("action", ["approve", "reject", "revoke"])
async def test_official_approval_yields_but_negative_decisions_can_still_commit(repo, service, action):
    runner, probe = service
    _seed(repo)
    value = "官方审核说明"
    _site(repo, value)
    row, = review_official.rows(repo)
    key = row["itemId"]
    if action == "revoke":
        assert _publish(repo, _official_request(repo, "approve", key))
        assert value in _body(repo)
    before = repo.head()
    jobs = []

    def admit(phase):
        if phase == ("cutover" if action == "approve" else "queued"):
            jobs.append(runner.queue.enqueue([_ID], before.revision, "withdraw"))

    admit("queued")
    status = _run(runner, admit, _official_request(repo, action, key))
    job, = jobs
    assert await runner.step(probe, defer_inference=True)
    _assert_urgent(repo, runner, job, "withdraw")
    assert value not in _body(repo)
    if action == "approve":
        assert status == "cancelled" and repo.head().active == before.active
    else:
        assert status == "success"
        rows = {item["id"]: item["status"] for item in reviews.listing(repo)["items"]}
        assert rows[key] == ("rejected" if action == "reject" else "revoked")
