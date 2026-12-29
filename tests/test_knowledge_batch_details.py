"""A batch decision must stay inspectable without retransmitting its manifest on every poll."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext

import httpx
import pytest

from tests.test_knowledge_admin import app
from tests.test_knowledge_batch import restart
from tests.test_knowledge_files import _picture
from tests.test_knowledge_intake import _client, _ORIGIN, _ROOT
from tests.test_knowledge_removal import service
from tests.test_knowledge_store import repo, _ID, _OTHER, _publish, _request, _withdraw
from tests.test_knowledge_summary_queue import _answers, _waiting
from tests.test_knowledge_worker import service as worker_service, submit, drain
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import knowledge_removal, knowledge_store, knowledge_undo
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake, QueueMismatch
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


def _summary(queue, uid):
    return queue.batch_status(uid)[0]


def _outcomes(queue, uid, expected, *, done, published):
    summary = _summary(queue, uid)
    detail = queue.batch_detail(uid, summary["revision"], 1, 20)
    assert summary == detail["batch"] and detail["published"] == published and summary["done"] == done
    assert {i["name"]: i["outcome"] for i in detail["items"]} == expected
    for outcome in ("ready", "partial", "skipped", "retained"):
        assert summary["understood" if outcome == "ready" else outcome] == list(expected.values()).count(outcome)
    return detail


async def test_authenticated_detail_has_paged_scope_and_no_raw_content(repo, app, service):
    queue = service.intake
    original = _request(repo)
    _publish(repo, original)
    name = "长" * 240 + ".txt"
    uid = queue.create("owner", original["dataset"], repo.head().revision)
    queue.upload(uid, "owner", original["name"], b"REPLACED_SECRET", web={})
    queue.upload(uid, "owner", name, b"NEW_SECRET")
    queue.upload(uid, "owner", "https://example.org/doc?token=SECRET", b"WEB_SECRET", web={})
    queue.commit(uid, "owner")
    batch = _summary(queue, uid)
    args = {"batchId": uid, "revision": batch["revision"], "pageSize": 2}
    endpoint = _ROOT + "batch"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN) as client:
        assert (await client.get(endpoint, params=args)).status_code == 401
    async with _client(app) as client:
        for invalid in ({"page": "0"}, {"page": "-1"}, {"pageSize": "101"}, {"id": uid}, {"batchId": "bad"}):
            assert (await client.get(endpoint, params=args | invalid)).status_code == 400
        assert (await client.get(endpoint + f"?batchId={uid}&batchId={uid}")).status_code == 400
        assert (await client.get(endpoint, params=args | {"revision": "0" * 32})).status_code == 409
        assert (await client.get(endpoint, params=args | {"batchId": "0" * 32})).status_code == 404
        first = (await client.get(endpoint, params=args)).raise_for_status().json()
        second = (await client.get(endpoint, params=args | {"page": 2})).raise_for_status().json()
        assert first["batch"] == batch and first["total"] == 3 and first["published"] == first["conflicts"] == 0
        assert first["replaced"] == 1 and first["added"] == 2
        assert len(first["items"]) == 2 and len(second["items"]) == 1
        assert all(i["outcome"] == "" for i in first["items"] + second["items"])
        assert {i["name"]: i["change"] for i in first["items"] + second["items"]} == {
            name: "new", original["name"]: "replace", "https://example.org/doc": "new"}
        assert "SECRET" not in str([first, second])
        poll = (await client.get(_ROOT + "status")).raise_for_status().json()
        assert name not in str(poll) and "items" not in poll["batches"][0]
        decision = {key: args[key] for key in ("batchId", "revision")}
        result = (await client.post(_ROOT + "cancel-batch", json=decision)).raise_for_status().json()
        poll = (await client.get(_ROOT + "status", params={"batchId": uid})).raise_for_status().json()
        assert result["batch"] == poll["batches"][0]
        assert result["batch"]["lastAction"] == "cancel" and result["batch"]["lastRevision"] == args["revision"]
        assert "lastAction" not in (await client.get(_ROOT + "status")).json()["batches"][0]


def test_each_conflict_has_a_distinct_cause_and_matching_siblings_are_excluded(repo):
    ids = (_ID, _OTHER, "3" * 32, "4" * 32)
    _publish(repo, *(_request(repo, identifier=uid, dataset=uid) for uid in ids[:3]))
    _withdraw(repo)
    expected = {e["id"]: e["stamp"] for e in knowledge_store.list_entries(repo)}
    expected[_OTHER] = expected[ids[3]] = "old"
    revision = repo.head().revision
    with pytest.raises(knowledge_removal.Conflict) as error:
        knowledge_removal.restore(repo, None, dict.fromkeys(ids), expected, lambda: False,
                                  activation=nullcontext, intake=Intake(repo))
    assert error.value.issue == "items"
    assert error.value.conflicts == {_ID: "restricted", _OTHER: "changed", ids[3]: "missing"}
    assert repo.head().revision == revision and repo.head().pending is None


def test_replay_survives_cleanup_failure_restart_and_expiry(repo, monkeypatch):
    queue = Intake(repo)
    uid = submit(queue)
    revision = _summary(queue, uid)["revision"]

    def fail():
        raise OSError("cleanup interrupted")

    monkeypatch.setattr(queue, "cleanup_batches", fail)
    with pytest.raises(OSError, match="cleanup interrupted"):
        queue.cancel_batch(uid, revision)
    queue = Intake(repo)
    monkeypatch.setattr(queue, "cleanup_batches", fail)
    result = queue.cancel_batch(uid, revision)
    assert result["replayed"] and result["batch"]["status"] == "cancelled"
    with queue._db() as db:
        db.execute("DELETE FROM batches WHERE id=?", (uid,))
        assert db.execute("SELECT count(*) FROM batch_decisions").fetchone()[0] == 0
    with pytest.raises(AdminError, match="invalid_batch"):
        queue.cancel_batch(uid, revision)


def test_double_click_freezes_true_progress_and_only_latest_action_replays(repo):
    queue = Intake(repo)
    uid = queue.create("owner", "one", repo.head().revision)
    for name in ("a.txt", "b.txt"):
        queue.upload(uid, "owner", name, b"body")
    queue.commit(uid, "owner")
    queue.progress(queue.next_job(), 1)
    revision = _summary(queue, uid)["revision"]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: queue.cancel_batch(uid, revision), range(2)))
    assert {result["replayed"] for result in results} == {True, False}
    assert results[0]["batch"] == results[1]["batch"]
    assert queue.status()[0]["done"] == 1
    assert results[0]["batch"]["done"] == 0
    with pytest.raises(AdminError, match="invalid_batch"):
        queue.cancel_batch(uid, revision, "keep")


async def test_batch_progress_waits_for_final_receipt_across_failed_publish(worker_service, monkeypatch):
    worker, probe = worker_service
    queue = worker.queue
    uid = submit(queue)
    revision = _summary(queue, uid)["revision"]

    def check(published):
        snapshot = queue.batch_detail(uid, revision, 1, 20)
        assert snapshot["batch"]["done"] == 0
        assert snapshot["batch"]["understood"] == 0 and snapshot["items"][0]["outcome"] == ""
        assert snapshot["published"] == published

    assert await worker.step(probe)
    assert queue.status()[0]["done"] == 1
    check(0)

    def fail(*args, **kwargs):
        raise RuntimeError("preload")

    with monkeypatch.context() as patch:
        patch.setattr(worker.scheduler.publisher, "publish", fail)
        assert await worker.step(probe)
    assert queue.status()[0]["status"] == "failed"
    check(0)
    queue.control(uid, "owner", "retry")
    assert await worker.step(probe)
    check(1)
    assert await worker.step(probe)
    assert queue.status()[0]["action"] == "enrich" and queue.status()[0]["done"] == 1
    check(1)
    assert await worker.step(probe)
    batch = _summary(queue, uid)
    assert batch["status"] == "completed" and batch["done"] == batch["total"] == 1
    assert batch["understood"] == 1


async def test_batch_progress_freezes_after_split_retry_before_second_publish(repo, worker_service):
    worker, probe = worker_service
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision)
    for name in ("a.txt", "b.txt"):
        queue.upload(uid, "owner", name, b"body")
    queue.commit(uid, "owner")
    revision = _summary(queue, uid)["revision"]
    for _ in range(3):
        assert await worker.step(probe)
    job = queue.next_job()
    assert job["action"] == "enrich"
    first, second = job["items"]
    queue.failures(job, [(1, "temporary", "")])
    failed, = [j for j in queue.status() if j["status"] == "failed"]
    assert await worker.step(probe)
    assert _summary(queue, uid)["done"] == 0
    assert await worker.step(probe)
    assert _summary(queue, uid)["done"] == 1
    queue.control(failed["id"], "owner", "retry")
    assert await worker.step(probe)
    snapshot = queue.batch_detail(uid, revision, 2, 1)
    assert snapshot["published"] == 2 and snapshot["batch"]["done"] == 1
    assert snapshot["batch"]["understood"] == 1
    assert queue.cancel_batch(uid, revision)["batch"]["done"] == 1
    assert await worker.step(probe)
    frozen = Intake(repo).cancel_batch(uid, revision)["batch"]
    assert frozen["status"] == "cancelled" and frozen["done"] == 1
    _outcomes(Intake(repo), uid, {first["name"]: "ready", second["name"]: ""}, done=1, published=2)


@pytest.mark.parametrize("mixed", [False, True])
async def test_retained_replacements_settle_without_an_extra_write(repo, worker_service, monkeypatch, mixed):
    worker, probe = worker_service
    queue = worker.queue
    submit(queue, b"old", "a.txt")
    if mixed:
        submit(queue, b"other", "b.txt")
    await drain(worker, probe)
    old = {row["name"]: row for row in knowledge_store.list_entries(repo)}
    calls = _answers(monkeypatch, {"blank": EmptyMaterial})
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", "a.txt", b"blank")
    if mixed:
        queue.upload(uid, "owner", "b.txt", b"new")
    queue.commit(uid, "owner")
    for _ in old:
        assert await worker.step(probe)
    _outcomes(queue, uid, dict.fromkeys(old, ""), done=0, published=0)
    queue.control(uid, "owner", "pause")
    worker = restart(worker)
    worker.queue.control(uid, "owner", "resume")
    expected = {"a.txt": "retained"}
    if mixed:
        expected["b.txt"] = "ready"
        apply = knowledge_undo._apply

        def interrupt(*args):
            apply(*args)
            raise CancelledError

        with monkeypatch.context() as patch:
            patch.setattr(knowledge_undo, "_apply", interrupt)
            with pytest.raises(CancelledError):
                await worker.step(probe)
        assert repo.knowledge_receipts()
        _outcomes(worker.queue, uid, dict.fromkeys(old, ""), done=0, published=0)
        worker = restart(worker)
    await drain(worker, probe)
    assert not repo.knowledge_receipts() and calls == ({"blank": 1, "new": 1} if mixed else {"blank": 1})
    retained = old["a.txt"]
    assert knowledge_store.entry(repo, retained["id"])["stamp"] == retained["stamp"]
    assert knowledge_store.original(repo, retained["id"]) == (b"old", {})
    detail = _outcomes(Intake(repo), uid, expected, done=len(old), published=int(mixed))
    assert detail["batch"]["status"] == "completed"
    assert {i["name"] for i in detail["items"] if i["published"]} == ({"b.txt"} if mixed else set())
    assert not any(i["reason"] for i in detail["items"])


async def test_first_release_then_skip_retry_and_job_rotation(repo, worker_service, monkeypatch):
    worker, probe = worker_service
    queue = worker.queue
    answers = {"empty": EmptyMaterial, "retry": MissingSummary}
    calls = _answers(monkeypatch, answers)
    uid = queue.create("owner", "one", repo.head().revision)
    for key in answers:
        queue.upload(uid, "owner", key + ".txt", key.encode())
    queue.commit(uid, "owner")
    await drain(worker, probe)
    job, wait = _waiting(queue)
    expected = {"empty.txt": "skipped", "retry.txt": ""}
    _outcomes(queue, uid, expected, done=1, published=2)
    answers.clear()
    queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=repo.head().revision)
    await drain(worker, probe)
    assert calls == {"empty": 1, "retry": 4}
    expected["retry.txt"] = "ready"
    detail = _outcomes(queue, uid, expected, done=2, published=2)
    revision = repo.head().revision
    with queue._db() as db:
        db.executemany("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                       "VALUES(?,'import','one',?,'completed','',?,'{}')",
                       [(str(i), revision, 1e10 + i) for i in range(110)])
    queue = Intake(repo)
    assert queue.next_job() is None
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM batch_jobs WHERE batch=?", (uid,)).fetchone()
    assert _outcomes(queue, uid, expected, done=2, published=2) == detail
    # Do not silently invent missing publication outcomes.
    with queue._db() as db:
        db.execute("DROP TABLE batch_outcomes")
    with pytest.raises(QueueMismatch):
        Intake(repo).batch_status(uid)


async def test_undo_freezes_settled_replacements_and_only_restores_the_written_member(repo, worker_service, monkeypatch):
    worker, probe = worker_service
    queue = worker.queue
    monkeypatch.setattr(type(worker.vision), "parallelism", 3)
    expected = {"a.txt": "retained", "b.txt": "ready", "c.txt": ""}
    original = queue.create("owner", "one", repo.head().revision)
    for name in expected:
        queue.upload(original, "owner", name, b"original")
    queue.commit(original, "owner")
    await drain(worker, probe)
    before = {row["name"]: row["stamp"] for row in knowledge_store.list_entries(repo)}
    _answers(monkeypatch, {"blank": EmptyMaterial, "missing": MissingSummary})
    uid = queue.create("owner", "one", repo.head().revision)
    for name, data in zip(expected, (b"blank", b"replacement", b"missing")):
        queue.upload(uid, "owner", name, data)
    queue.commit(uid, "owner")
    await drain(worker, probe)
    _waiting(queue)
    detail = _outcomes(queue, uid, expected, done=2, published=1)
    assert [i["name"] for i in detail["items"] if i["published"]] == ["b.txt"]
    assert queue.cancel_batch(uid, detail["batch"]["revision"])["batch"]["status"] == "cancelling"
    await drain(restart(worker), probe)
    frozen = _outcomes(Intake(repo), uid, expected, done=2, published=1)
    assert frozen["batch"]["status"] == "cancelled" and frozen["items"] == detail["items"]
    assert {row["name"]: row["stamp"] for row in knowledge_store.list_entries(repo)} == before


async def test_published_partial_does_not_count_as_fully_understood(repo, worker_service):
    worker, probe = worker_service
    worker.vision.identities["visual"] = ""
    queue = worker.queue
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", "entry.html", b'<p>info</p><img src="one.png">', web={"one.png": _picture()})
    queue.commit(uid, "owner")
    await drain(worker, probe)
    _outcomes(Intake(repo), uid, {"entry.html": "partial"}, done=1, published=1)


@pytest.mark.parametrize("issue", ["items", "publish", "rollback", ""])
async def test_replay_observes_compensation_without_repeating_it(repo, worker_service, issue, monkeypatch):
    worker, probe = worker_service
    queue = worker.queue
    uid = queue.create("owner", "中文", repo.head().revision)
    for name in ("a.txt", "b.txt"):
        queue.upload(uid, "owner", name, b"pending")
    queue.commit(uid, "owner")
    for _ in range(3):
        assert await worker.step(probe)
    first, other = knowledge_store.list_entries(repo)
    if issue == "items":
        queue.enqueue([first["id"]], first["revision"], "withdraw")
        assert await worker.step(probe)
    elif issue == "publish":
        def fail(*args, **kwargs):
            raise OSError("temporary")

        monkeypatch.setattr(worker.scheduler.publisher, "publish", fail)
    elif issue == "rollback":
        repo.rollback()
    before = repo.head().revision
    revision = _summary(queue, uid)["revision"]
    accepted = queue.cancel_batch(uid, revision)
    assert accepted["batch"]["status"] == "cancelling"
    assert queue.cancel_batch(uid, revision) == {**accepted, "replayed": True}
    assert await worker.step(probe)
    queue = Intake(repo)
    replay = queue.cancel_batch(uid, revision)
    assert replay["replayed"]
    current = replay["batch"]
    assert current["status"] == ("conflict" if issue else "cancelled")
    details = queue.batch_detail(uid, current["revision"], 1, 20)
    assert details["issue"] == issue and details["published"] == 2
    assert details["conflicts"] == {"rollback": 2, "items": 1}.get(issue, 0)
    if issue == "rollback":
        assert {item["reason"] for item in details["items"]} == {"missing"}
    if issue == "items":
        reasons = {i["id"]: i["reason"] for i in details["items"]}
        assert reasons == {first["id"]: "restricted", other["id"]: ""}
    if not issue:
        assert not knowledge_store.list_entries(repo)
        return
    assert repo.head().revision == before
    kept = queue.cancel_batch(uid, current["revision"], "keep")
    assert kept["batch"]["status"] == "kept"
    assert Intake(repo).cancel_batch(uid, current["revision"], "keep") == {**kept, "replayed": True}
    for stale in (revision, current["revision"]):
        with pytest.raises(AdminError, match="invalid_batch"):
            queue.cancel_batch(uid, stale)
    assert repo.head().revision == before
