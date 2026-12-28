"""Single-item review must respect the sheet's evidence and cutover rules."""

from concurrent.futures import CancelledError, ThreadPoolExecutor

import pytest

from tests.test_knowledge_files import _picture, _record
from tests.test_knowledge_worker import service
from tests.test_review_ledger import _checked, _OWNER
from tests.test_review_manual import _copy, _publish, _request, _view, _AUTO, _CLAIM, _ID, _OTHER, _Publisher, repo
from tests.test_review_priority import _body
from vastarmorai_mcp_materials import evidence_projection as proof
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_admin, knowledge_files, knowledge_projection, knowledge_store as store, knowledge_worker,
    publisher, review_ledger as ledger, review_worker, schema,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_APPROVE = dict(action="approve", fragment=0, fact=1, kind="fact")


def _submit(runner, head):
    knowledge_admin._action(runner.queue, dict(_APPROVE, id=_ID, revision=head.revision))


def _restart(runner):
    runner.scheduler.intake = Intake(runner.repository)
    return knowledge_worker.KnowledgeWorker(runner.vision)


@pytest.mark.parametrize("failure", ["witness", "conflict", "withheld", "other-entry", "digest", "blocked"])
async def test_blocked_single_decision_is_invalid_at_admission_and_after_restart(repo, service, failure):
    runner, probe = service
    item = _copy(repo, [_CLAIM])
    part, = item["fragments"]
    decision = part["proofs"][1]
    if failure == "witness":
        part.pop("witnesses")
    elif failure == "conflict":
        decision["decision"] = "conflict"
    elif failure == "withheld":
        decision["withheld"] = True
    elif failure == "digest":
        decision["evidenceDigest"] = "a" * 64
    elif failure == "blocked":
        part["safety"] = "blocked"
    if failure == "other-entry":
        _publish(repo, _copy(repo, ["澄海额定功耗为 120 W"]), _copy(repo, ["澄海额定功耗为 180 W"], uid=_OTHER))
    else:
        _publish(repo, item)
    assert all("accept" not in row["choices"] for row in _view(repo))
    head = repo.head()
    if failure != "other-entry":
        with pytest.raises(ValueError):
            knowledge_worker.review(store.entry(repo, _ID), _APPROVE)
    with pytest.raises(AdminError) as denied:
        _submit(runner, head)
    assert denied.value.status == 400 and not runner.queue.status()
    # A previously admitted command can survive an upgrade before its first check.
    runner.queue.enqueue([_ID], head.revision, **_APPROVE)
    assert await _restart(runner).step(probe)
    failed, = runner.queue.status()
    assert failed["status"] == "failed" and repo.head() == head


@pytest.mark.parametrize("kind", ["fact", "record"])
@pytest.mark.parametrize("failure", ["", "conflict", "position", "changed"])
async def test_literal_and_native_approval_require_the_reopened_occurrence(repo, service, kind, failure):
    runner, probe = service
    name, data = ("record.png", _record(_picture())) if kind == "record" else ("test.txt", b"Confirmed original")
    item = dict(_request(repo, data=data), name=name, related={})
    layout = list(knowledge_files.iter_fragments(name, data, outline=True, outline_text=True, manual=True))
    seal = item["skipLayout"] = knowledge_projection.layout_id(item["digest"], [], layout)
    view, = knowledge_files.iter_fragments(name, data, manual=True)
    part = knowledge_worker.understand.extract(view)
    item.update(fragments=[part], hasVisual=part["visual"])
    if failure == "changed":
        if kind == "record":
            part["records"][0]["gpu"] = "Another GPU"
        else:
            part["candidates"][0] = "Changed passage"
    value = proof.values(part, kind)[0]
    decision = dict(proof.reference(part, kind, 0), kind=kind, origin=proof.origin(part, seal),
                    stage="verify", location=part["location"], input=proof.digest("verify"),
                    effort="high", evidence=-1 if failure == "position" else 0, evidenceDigest=proof.digest(value),
                    decision="conflict" if failure == "conflict" else "uncertain")
    part.update(proofs=[decision], safety="allowed", witnesses={"fact": part["candidates"].copy()})
    _publish(repo, item)
    head = repo.head()
    body = dict(_APPROVE, id=_ID, kind=kind, revision=head.revision, fact=0)
    if failure:
        with pytest.raises(AdminError):
            knowledge_admin._action(runner.queue, body)
        assert not runner.queue.status() and repo.head() == head
    else:
        knowledge_admin._action(runner.queue, body)
        assert await runner.step(probe)
        assert await runner.step(probe)
        current = store.entry(repo, _ID)
        assert proof.approved(current["fragments"][0], seal, kind)[0]["manual"] == "approved"
        assert runner.queue.status()[0]["status"] == "completed"


async def test_old_prepared_approval_is_revalidated_instead_of_publishing_its_checkpoint(repo, service):
    runner, probe = service
    item = _copy(repo, [_CLAIM])
    item["fragments"][0].pop("witnesses")
    _publish(repo, item)
    head = repo.head()
    runner.queue.enqueue([_ID], head.revision, **_APPROVE)
    job = runner.queue.next_job()
    checkpoint = store.entry(repo, _ID)
    part = checkpoint["fragments"][0]
    part["proofs"][1]["manual"] = "approved"
    part.update(pending=[], deferred={})
    part["facts"].append(_CLAIM)
    part["approved"].append(_CLAIM)
    runner.queue.save(job, 0, checkpoint, complete="已处理，等待合并发布")
    runner = _restart(runner)
    assert await runner.step(probe)
    assert repo.head() == head and not repo.knowledge_receipts()
    assert _CLAIM not in store.entry(repo, _ID)["fragments"][0]["facts"]
    failed, = runner.queue.status()
    assert failed["status"] == "failed"


@pytest.mark.parametrize(("when", "action"), [
    ("first", "withdraw"), ("second", "withdraw"), ("cutover", "withdraw"),
    ("first", "reject"), ("cutover", "revoke"),
])
async def test_urgent_action_interrupts_single_approval(repo, service, monkeypatch, when, action):
    runner, probe = service
    _publish(repo, _copy(repo))
    head = repo.head()
    _submit(runner, head)
    assert await runner.step(probe)
    rounds, requests = [], []

    with ThreadPoolExecutor(max_workers=2) as executor:
        def urgent():
            args = {} if action == "withdraw" else dict(fragment=0, kind="fact", fact=2 if action == "revoke" else 1)
            requests.append(executor.submit(runner.queue.enqueue, [_ID], head.revision, action, **args).result(3))

        def activate(payload):
            if when == "cutover":
                urgent()  # After the publisher's last cancellation poll.
            with payload["activation"]() as receipt:
                repo.activate(payload["head"].pending, head.active, receipt=receipt)

        def command(payload):
            if not payload:
                return object()
            if "task" in payload:
                executor.submit(activate, payload).result(5)

        def wait(targets, staged, cancelled, *, final):
            rounds.append("second" if final else "first")
            if rounds[-1] == when:
                urgent()

        runner.scheduler.publisher = publisher.Publisher(repo, command)
        monkeypatch.setattr(runner.scheduler.publisher, "_wait", wait)
        with pytest.raises(CancelledError):
            await runner.step(probe)
    assert rounds == (["first"] if when == "first" else ["first", "second"])
    assert repo.head().active == head.active and repo.head().pending is None
    assert not repo.knowledge_receipts()
    runner.scheduler.publisher = _Publisher(repo)
    runner = _restart(runner)
    for _ in range(4):
        if not await runner.step(probe):
            break
    jobs = {job["action"]: job for job in runner.queue.status()}
    assert jobs[action]["id"] == requests[0] and jobs[action]["status"] == "completed"
    assert jobs["approve"]["status"] == "failed"
    current = store.entry(repo, _ID)
    assert _CLAIM not in current["fragments"][0]["facts"]
    if action == "withdraw":
        assert current["restriction"]
    else:
        assert (_AUTO if action == "revoke" else _CLAIM) in current["fragments"][0]["rejected"]


async def test_verified_single_approval_recovers_its_receipt_after_cutover(repo, service, monkeypatch):
    runner, probe = service
    _publish(repo, _copy(repo))
    _submit(runner, repo.head())
    assert await runner.step(probe)
    publish = runner.scheduler.publisher.publish

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise CancelledError

    monkeypatch.setattr(runner.scheduler.publisher, "publish", interrupted)
    with pytest.raises(CancelledError):
        await runner.step(probe)
    head = repo.head()
    assert _CLAIM in store.entry(repo, _ID)["fragments"][0]["facts"]
    assert await _restart(runner).step(probe)
    completed, = runner.queue.status()
    assert completed["status"] == "completed" and repo.head() == head


def _stage(runner, choice="original"):
    body = _body(runner.scheduler, _ID)
    body["items"][0]["choice"] = choice
    staged = ledger.stage(runner.scheduler, _OWNER, body)
    assert staged["state"] == "staged"
    return body, (runner.scheduler, _OWNER, body["operationId"], staged["digest"])


@pytest.mark.parametrize("when", ["before-admission", "queued", "ready", "capture", "before-stage", "taken"])
async def test_committed_sheet_refusal_precedes_single_approval(repo, service, monkeypatch, when):
    runner, probe = service
    _publish(repo, _copy(repo))
    head = repo.head()
    body, command = _stage(runner)

    def refuse():
        assert ledger.commit(*command)["state"] == "queued"
        runner.scheduler.reviews_ready.set()

    if when == "before-admission":
        refuse()
        with pytest.raises(catalog.StaleRevision):
            _submit(runner, head)
        assert not runner.queue.status()
    else:
        _submit(runner, head)
        if when == "queued":
            refuse()
        assert await runner.step(probe)
        if when in ("ready", "taken"):
            refuse()
        if when == "taken":
            # The queued refusal was claimed but its first veto transaction never ran.
            assert ledger.take(repo).id == body["operationId"]
            repo.initialize(repo.path.parent / "unused")
            _checked(repo, body, "queued")
            runner = _restart(runner)
        with monkeypatch.context() as patch, ThreadPoolExecutor(1) as thread:
            if when in ("capture", "before-stage"):
                target, name = ((runner.scheduler.publisher, "capture") if when == "capture" else (repo, "stage"))
                original = getattr(target, name)

                def interrupt(*args, **kwargs):
                    thread.submit(refuse).result(4)
                    return original(*args, **kwargs)

                patch.setattr(target, name, interrupt)
            if runner.queue.status()[0]["status"] != "failed":
                assert await runner.step(probe)
        assert runner.queue.status()[0]["status"] == "failed"
    assert repo.head().active == head.active and not repo.head().pending and not repo.knowledge_receipts()
    _checked(repo, body, "queued")
    repo.initialize(repo.path.parent / "unused")
    runner = _restart(runner)
    assert await review_worker.Worker(runner.vision).step(probe)
    _checked(repo, body, "done")
    repo.initialize(repo.path.parent / "unused")
    current = store.entry(repo, _ID)
    part, = current["fragments"]
    assert proof.opinion_only(proof.decisions(part, current["skipLayout"])[1])
    assert _CLAIM not in part["facts"] and _CLAIM not in str(repo.snapshot().knowledge)
    with pytest.raises(AdminError):
        _submit(_restart(runner), repo.head())


@pytest.mark.parametrize("state", ["staged", "expired", "failed", "aborted", "stale", "positive"])
async def test_other_sheet_states_do_not_block_single_approval(repo, service, state):
    runner, probe = service
    _publish(repo, _copy(repo))
    body, command = _stage(runner, "accept" if state == "positive" else "original")
    if state in ("stale", "positive", "failed"):
        assert ledger.commit(*command)["state"] == "queued"
        if state == "failed":
            ledger.fail(repo, ledger.take(repo), "invalidated")
        elif state == "stale":
            before = repo.head().active
            repo.activate(repo.stage(before, {}), before)
    elif state == "expired":
        with schema.writer(repo.path) as db:
            db.execute("UPDATE review_operations SET changed=0")
        ledger.sweep(repo)
    elif state == "aborted":
        ledger.abort(repo, _OWNER, body["operationId"])
    _checked(repo, body, "queued" if state in ("stale", "positive") else state)
    _submit(runner, repo.head())
    assert await runner.step(probe) and await runner.step(probe)
    assert runner.queue.status()[0]["status"] == "completed"
    assert _CLAIM in store.entry(repo, _ID)["fragments"][0]["facts"]


def test_taken_refusal_blocks_admission_and_recovers_ahead_of_later_commits(repo, service):
    runner, _ = service
    _publish(repo, _copy(repo))
    head = repo.head()
    # Stage the second refusal first. Row order cannot establish commit order.
    later, second = _stage(runner)
    earlier, first = _stage(runner)
    ledger.commit(*first)
    ledger.commit(*second)
    assert ledger.take(repo).id == earlier["operationId"]
    with pytest.raises(catalog.StaleRevision):
        _submit(runner, head)
    repo.initialize(repo.path.parent / "unused")
    assert ledger.take(repo).id == earlier["operationId"]
    _checked(repo, later, "queued")


@pytest.mark.parametrize("change", ["owner", "chunk", "receipt", "epoch", "library"])
def test_recovery_never_guesses_the_identity_or_contents_of_a_refusal(repo, service, change):
    runner, _ = service
    _publish(repo, _copy(repo))
    head = repo.head()
    body, command = _stage(runner)
    ledger.commit(*command)
    assert ledger.take(repo).id == body["operationId"]
    with schema.writer(repo.path) as db:
        db.execute({
            "owner": "UPDATE review_operations SET owner='unknown'",
            "chunk": "UPDATE review_chunks SET body=json_set(body,'$[0].choice','accept')",
            "receipt": "UPDATE review_operations SET receipt='{}'",
            "epoch": "UPDATE review_operations SET epoch=epoch+1",
            "library": "UPDATE review_operations SET library='unrecognized'",
        }[change])
    with pytest.raises(ValueError):
        repo.initialize(repo.path.parent / "unused")
    assert repo.head() == head and _CLAIM not in store.entry(repo, _ID)["fragments"][0]["facts"]
    with pytest.raises(catalog.StaleRevision):
        _submit(runner, head)


@pytest.mark.parametrize("phase", ["positive", "changed", "preload"])
async def test_recovery_does_not_resume_a_positive_or_obsolete_sheet(repo, service, monkeypatch, phase):
    runner, probe = service
    _publish(repo, _copy(repo))
    head = repo.head()
    body, command = _stage(runner, "accept" if phase == "positive" else "original")
    if phase == "preload":
        _submit(runner, head)
        assert await runner.step(probe)
        publish = runner.scheduler.publisher.publish

        def pending(*args, **kwargs):
            assert repo.head().pending is not None
            with pytest.raises(catalog.StaleRevision):
                ledger.commit(*command)
            _checked(repo, body, "staged")
            publish(*args, **kwargs)

        monkeypatch.setattr(runner.scheduler.publisher, "publish", pending)
        assert await runner.step(probe)
        assert runner.queue.status()[0]["status"] == "completed"
    else:
        ledger.commit(*command)
        assert ledger.take(repo).id == body["operationId"]
        if phase == "changed":
            repo.activate(repo.stage(head.active, {}), head.active)
    current = repo.head()
    repo.initialize(repo.path.parent / "unused")
    _checked(repo, body, "expired" if phase == "preload" else "aborted")
    assert not ledger.take(repo) and repo.head() == current
    assert (_CLAIM in store.entry(repo, _ID)["fragments"][0]["facts"]) == (phase == "preload")
