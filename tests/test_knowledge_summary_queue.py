"""A summary round belongs to one original and its durable task, including after a split."""

from collections import Counter
import sqlite3

import pytest

from tests.test_knowledge_batch import restart, cancel
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import service, submit, drain
from vastarmorai_service_manager.admin_auth import AdminError
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store as store, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary, EmptyMaterial


def _answers(monkeypatch, results):
    calls = Counter()
    answer = worker.understand.understand

    async def infer(client, slot, fragment, context):
        key = fragment["text"].strip()
        calls[key] += 1
        if error := results.get(key):
            raise error()
        return await answer(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", infer)
    return calls


def _waiting(queue):
    job, = [job for job in queue.status() if job.get("summaryWait")]
    assert job["status"] == "failed"
    wait = job["summaryWait"]
    assert wait["attempts"] == 3 and wait["location"]
    return job, wait


async def test_original_only_retry_is_bound_to_one_durable_task(service, repo, monkeypatch):
    runner, probe = service
    answers = {"queue": MissingSummary}
    calls = _answers(monkeypatch, answers)
    batch = submit(runner.queue, b"queue")
    for _ in range(2):
        assert await runner.step(probe)
    item, = store.list_entries(repo)
    uid = item["id"]
    assert store.entry(repo, uid)["fragments"] == [] and item["state"] == "pending"
    for i in range(3):
        runner = restart(runner)
        runner.vision.identities["text"] = f"reader-{i}"
        assert await runner.step(probe)
        assert calls["queue"] == i + 1
    runner = restart(runner)
    runner.vision.identities["text"] = "another"
    await drain(runner, probe)
    assert calls["queue"] == 3
    queue = runner.queue
    job, wait = _waiting(queue)
    assert job["batchId"] == batch
    assert wait["entryId"] == uid and wait["digest"] == item["digest"]
    revision = repo.head().revision
    assert queue.waiting_original(job["id"], wait["id"], revision) == ("readme.txt", b"queue")
    assert queue.waiting_original(job["id"], wait["id"], revision, check_only=True) is None
    with pytest.raises(AdminError, match="summary_wait"):
        queue.enqueue([uid], revision, "reprocess")
    for params in ({}, {"wait_id": wait["id"], "revision": "stale"}, {"wait_id": "stale", "revision": revision}):
        with pytest.raises(catalog.StaleRevision):
            queue.control(job["id"], "", "retry", **params)
    queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    await drain(runner, probe)
    assert calls["queue"] == 6
    _, second = _waiting(queue)
    assert second["id"] != wait["id"]
    with pytest.raises(catalog.StaleRevision):
        queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    answers.clear()
    queue.control(job["id"], "", "retry", wait_id=second["id"], revision=revision)
    await drain(runner, probe)
    assert calls["queue"] == 7 and store.entry(repo, uid)["state"] == "ready"
    assert queue.batch_status(batch)[0]["status"] == "completed"


async def test_failed_replacement_stays_private_and_can_be_undone(service, repo, monkeypatch):
    runner, probe = service
    submit(runner.queue, b"old")
    await drain(runner, probe)
    old, = store.list_entries(repo)
    calls = _answers(monkeypatch, {"new": MissingSummary})
    batch = submit(runner.queue, b"new")
    await drain(runner, probe)
    queue = restart(runner).queue
    job, wait = _waiting(queue)
    assert calls["new"] == 3 and store.list_entries(repo) == [old]
    assert queue.waiting_original(job["id"], wait["id"], repo.head().revision) == ("readme.txt", b"new")
    with pytest.raises(AdminError, match="summary_wait"):
        submit(queue, b"new")
    cancel(queue, batch)
    await drain(restart(runner), probe)
    assert store.list_entries(repo) == [old]
    with pytest.raises(catalog.StaleRevision):
        queue.waiting_original(job["id"], wait["id"], repo.head().revision)


async def test_sibling_failure_does_not_suppress_publication_or_batch_undo(service, repo, monkeypatch):
    runner, probe = service
    queue = runner.queue
    monkeypatch.setattr(type(runner.vision), "parallelism", 3)
    calls = _answers(monkeypatch, {"one": MissingSummary, "two": MissingSummary})
    batch = queue.create("owner", "one", repo.head().revision)
    for key in ("one", "two", "valid"):
        queue.upload(batch, "owner", key + ".txt", key.encode())
    queue.commit(batch, "owner")
    await drain(runner, probe)
    assert calls == {"one": 3, "two": 3, "valid": 1}
    waits = [j for j in queue.status() if j.get("summaryWait")]
    assert len(waits) == len({j["summaryWait"]["id"] for j in waits}) == 2
    assert all(j["batchId"] == batch and j["total"] == 1 for j in waits)
    assert queue.batch_status(batch)[0]["done"] == 1
    assert sorted(item["state"] for item in store.list_entries(repo)) == ["pending", "pending", "ready"]
    cancel(queue, batch)
    await drain(restart(runner), probe)
    assert not store.list_entries(repo) and not any(j.get("summaryWait") for j in queue.status())


async def test_explicit_no_information_settles_once_and_retains_existing_original(service, repo, monkeypatch):
    runner, probe = service
    answers = {"blank": EmptyMaterial}
    calls = _answers(monkeypatch, answers)
    batch = submit(runner.queue, b"blank")
    await drain(runner, probe)
    row, = store.list_entries(repo)
    pair = store.entry(repo, row["id"])
    assert pair["state"] == "skipped" and pair["skipped"]
    assert not pair["model"] and not pair["overview"] and pair["fragments"] == []
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"
    runner = restart(runner)
    runner.vision.identities["text"] = "reader-2"
    await drain(runner, probe)
    assert calls == {"blank": 1}
    answers.clear()
    runner.queue.enqueue([row["id"]], repo.head().revision, "reprocess")
    await drain(runner, probe)
    old, = store.list_entries(repo)
    assert old["state"] == "ready"
    answers.update(blank=EmptyMaterial, new=EmptyMaterial)
    batch = submit(runner.queue, b"new")
    await drain(runner, probe)
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"
    assert store.list_entries(repo) == [old]
    runner.queue.enqueue([row["id"]], repo.head().revision, "reprocess")
    await drain(runner, probe)
    runner = restart(runner)
    runner.vision.identities["text"] = "reader-3"
    for _ in range(2):
        await drain(runner, probe)
    assert calls == {"blank": 3, "new": 1}
    assert store.list_entries(repo) == [old]


async def test_round_write_retries_without_repeating_model_work(service, repo, monkeypatch):
    runner, probe = service
    queue = runner.queue
    calls = _answers(monkeypatch, {"unreadable": MissingSummary})
    submit(queue, b"unreadable")
    for _ in range(2):
        assert await runner.step(probe)
    with monkeypatch.context() as fault:
        def unavailable(*args):
            raise sqlite3.OperationalError("queue unavailable")
        fault.setattr(queue, "failures", unavailable)
        for _ in range(2):
            with pytest.raises(sqlite3.OperationalError):
                await runner.step(probe)
            assert calls["unreadable"] == 1
    await drain(runner, probe)
    _waiting(queue)
    assert calls["unreadable"] == 3


async def test_completed_empty_decision_survives_policy_change_before_publication(service, repo, monkeypatch):
    runner, probe = service
    calls = _answers(monkeypatch, {"blank": EmptyMaterial})
    batch = submit(runner.queue, b"blank")
    for _ in range(3):
        assert await runner.step(probe)
    assert calls == {"blank": 1}
    runner = restart(runner)
    runner.vision.identities["text"] = "reader-2"
    await drain(runner, probe)
    assert calls == {"blank": 1}
    row, = store.list_entries(repo)
    assert row["state"] == "skipped" and row["executionProcessor"] == "text-v1"
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"


async def test_duplicate_reprocessing_cannot_queue_a_fresh_budget(service, repo, monkeypatch):
    runner, probe = service
    calls = _answers(monkeypatch, {"source": MissingSummary})
    submit(runner.queue, b"source")
    for _ in range(3):
        assert await runner.step(probe)
    row, = store.list_entries(repo)
    with pytest.raises(AdminError, match="materials_busy"):
        runner.queue.enqueue([row["id"]], row["revision"], "reprocess")
    await drain(runner, probe)
    _waiting(runner.queue)
    assert calls == {"source": 3}


async def test_partial_summary_keeps_whole_original_and_retries_only_holes(service, repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    runner, probe = service
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    calls = _answers(monkeypatch, {"blank": EmptyMaterial, "missing": MissingSummary})
    source = b"blank\nmissing\nvalid"
    batch = submit(runner.queue, source)
    await drain(runner, probe)
    assert calls == {"blank": 1, "missing": 3, "valid": 1}
    row, = store.list_entries(repo)
    pair = store.entry(repo, row["id"])
    assert pair["state"] == "ready" and pair["skipped"] == ["正文 第 1 段", "正文 第 2 段"]
    assert [part["location"] for part in pair["fragments"]] == ["正文 第 3 段"]
    assert store.original(repo, row["id"])[0] == source
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"


async def test_reprocess_cannot_preempt_pending_receipt_settlement(service, repo, monkeypatch):
    from concurrent.futures import CancelledError

    runner, probe = service
    calls = _answers(monkeypatch, {"late": MissingSummary})
    batch = submit(runner.queue, b"late")
    assert await runner.step(probe)

    def interrupted(*args):
        raise CancelledError

    with monkeypatch.context() as fault:
        fault.setattr(worker.knowledge_undo, "_apply", interrupted)
        with pytest.raises(CancelledError):
            await runner.step(probe)
    assert repo.knowledge_receipts()
    row, = store.list_entries(repo)
    with pytest.raises(AdminError, match="materials_busy"):
        runner.queue.enqueue([row["id"]], row["revision"], "reprocess")
    runner = restart(runner)
    await drain(runner, probe)
    job, _ = _waiting(runner.queue)
    assert job["batchId"] == batch and calls == {"late": 3}
    assert not repo.knowledge_receipts()
