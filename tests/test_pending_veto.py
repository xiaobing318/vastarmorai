"""Submitted refusals have priority over ordinary revision changes in either source."""

import pytest

from tests.test_knowledge_batch import cancel
from tests.test_knowledge_store import _KEY
from tests.test_knowledge_worker import service, submit
from tests.test_official_store import _copy as _official, _install
from tests.test_preview_store import _add as _add_picture
from tests.test_review_ledger import _OWNER, _checked, _commit
from tests.test_review_manual import _AUTO, _ID, _OTHER, _copy, _publish, repo
from tests.test_review_priority import _assert_urgent, _body
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_store as store, preview_store, review_ledger as ledger,
)


def _seed(repo):
    _publish(repo, _copy(repo))
    _publish(repo, _copy(repo, claims=[], uid=_OTHER, source="同一库的另一条原文"))
    assert _AUTO in repo.snapshot().knowledge[_ID]["fragments"][0]["facts"]
    return repo.head()


def _write(repo, kind):
    head = repo.head()
    if kind == "official":
        _install(repo, _official(repo))
    elif kind == "reread":
        item = _copy(repo)
        del item["data"], item["related"]
        _publish(repo, item)
    elif kind == "add":
        _publish(repo, _copy(repo, claims=[], uid="3" * 32, source="新录入的资料"))
    elif kind == "remove":
        path = store._path(_OTHER)
        candidate = repo.stage_removal(head.active, {path: None}, expected_revision=head.revision,
                                       datasets={path: "第一组"}, sources={}, restrictions={}, assets={}, links={})
        repo.activate(candidate, head.active)
    elif kind == "rollback":
        repo.rollback()
    else:
        assert kind == "refresh"
        repo.refresh(head.active, sources={_KEY: {"warning": "来源待补查"}}, assets={})


@pytest.mark.parametrize("kind", ["official", "reread", "add", "remove", "rollback", "refresh"])
async def test_submitted_refusal_survives_another_writer(repo, service, kind):
    runner, probe = service
    before = _seed(repo)
    sources = repo.sources()
    body = _body(runner.scheduler, _ID, refuse=True)
    worker = _commit(runner.scheduler, body)
    with pytest.raises(catalog.StaleRevision):
        _write(repo, kind)
    assert repo.head() == before
    assert repo.sources() == sources
    assert await worker.step(probe)
    _checked(repo, body, "done")
    assert _AUTO not in str(repo.snapshot().knowledge)
    _write(repo, kind)
    assert _AUTO not in str(repo.snapshot().knowledge)


@pytest.mark.parametrize("action", ["withdraw", "revoke"])
async def test_urgent_negative_precedes_the_sheet_and_releases_other_writers(repo, service, action):
    runner, probe = service
    before = _seed(repo)
    body = _body(runner.scheduler, _ID, refuse=True)
    worker = _commit(runner.scheduler, body)
    args = {} if action == "withdraw" else dict(kind="fact", fragment=0, fact=2)
    job = runner.queue.enqueue([_ID], before.revision, action, **args)
    assert not await worker.step(probe)
    assert await runner.step(probe, defer_inference=True)
    if action == "revoke":
        assert await runner.step(probe, defer_inference=True)
    _assert_urgent(repo, runner, job, action)
    assert repo.head().epoch > before.epoch and _AUTO not in str(repo.snapshot().knowledge)
    _checked(repo, body, "queued")
    _write(repo, "official")
    assert await worker.step(probe)
    _checked(repo, body, "failed")
    assert _AUTO not in str(repo.snapshot().knowledge)


@pytest.mark.parametrize("verdict", ["allowed", "denied"])
async def test_preview_and_refresh_without_revision_change_can_proceed(repo, service, verdict):
    runner, probe = service
    _add_picture(repo)
    _publish(repo, _copy(repo, uid=_OTHER))
    head = repo.head()
    target, = preview_store.targets(runner.queue, head.revision, "model")
    body = _body(runner.scheduler, _OTHER, refuse=True)
    worker = _commit(runner.scheduler, body)
    preview_store.save_review(runner.queue, head.revision, "model", target, 1, verdict)
    repo.refresh(head.active, sources={}, assets={})
    assert repo.head() == head
    assert await worker.step(probe)
    _checked(repo, body, "done")
    assert preview_store.stats(runner.queue, "model")[verdict] == 1
    assert _AUTO not in str(repo.snapshot().knowledge)


@pytest.mark.parametrize("rollback", [False, True])
def test_existing_candidate_prevents_admission_but_a_draft_never_blocks_it(repo, service, rollback):
    runner, _ = service
    head = _seed(repo)
    body = _body(runner.scheduler, _ID, refuse=True)
    staged = ledger.stage(runner.scheduler, _OWNER, body)
    candidate = repo.prepare_rollback() if rollback else repo.stage(head.active, {})
    with pytest.raises(catalog.StaleRevision):
        ledger.commit(runner.scheduler, _OWNER, body["operationId"], staged["digest"])
    _checked(repo, body, "staged")
    repo.activate(candidate, head.active)
    assert repo.head().active == candidate and repo.head().pending is None


async def test_batch_undo_conflicts_once_and_can_be_retried_after_the_refusal(repo, service):
    runner, probe = service
    _publish(repo, _copy(repo))
    queue = runner.queue
    batch = submit(queue)
    assert await runner.step(probe) and await runner.step(probe)
    before = repo.head()
    body = _body(runner.scheduler, _ID, refuse=True)
    worker = _commit(runner.scheduler, body)
    cancel(queue, batch)
    assert worker.urgent()
    assert await runner.step(probe, defer_inference=True)
    assert queue.batch_status(batch)[0]["status"] == "conflict"
    assert repo.head() == before and not worker.urgent()
    assert await worker.step(probe)
    _checked(repo, body, "done")
    cancel(queue, batch)
    assert await runner.step(probe, defer_inference=True)
    assert queue.batch_status(batch)[0]["status"] == "cancelled"
    assert [item["id"] for item in store.list_entries(repo)] == [_ID]
    assert _AUTO not in str(repo.snapshot().knowledge)
