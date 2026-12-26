"""Only the withdrawal presented in a replacement preview can cross a batch cutover."""

import pytest

from tests.test_knowledge_batch import cancel, restart
from tests.test_knowledge_store import _publish, _request, repo
from tests.test_knowledge_worker import service
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store as store


async def _mixed(worker, probe, *, restricted, same=False):
    repo, queue = worker.repository, worker.queue
    old = _request(repo, dataset="one", data=b"<p>before</p>")
    _publish(repo, old)
    if restricted:
        queue.enqueue([old["id"]], repo.head().revision, "withdraw")
        assert await worker.step(probe)
    before = store.entry(repo, old["id"])
    assert bool(before["restriction"]) == restricted
    uid = queue.create("owner", "one", before["revision"], mode="append")
    data = old["data"] if same else b"<p>after</p>"
    preview = queue.upload(uid, "owner", old["name"], data, web=old["related"] if same else {})
    assert preview["change"] == "replace" and preview.get("restricted", False) == restricted
    queue.upload(uid, "owner", "new.txt", b"new")
    queue.commit(uid, "owner")
    assert await worker.step(probe) and await worker.step(probe)
    assert len(store.list_entries(repo)) == 2
    assert queue.next_job()["replacement"]
    return uid, before, old, data


@pytest.mark.parametrize("same", [True, False])
async def test_restricted_replacement_survives_split_retry_restart_and_single_version_undo(
        service, repo, monkeypatch, same):
    worker, probe = service
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *args, **kwargs: activate(*args, **{**kwargs, "max_versions": 1}))
    uid, before, old, replacement = await _mixed(worker, probe, restricted=True, same=same)
    queue = worker.queue
    job = queue.next_job()
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, {**job["items"][0], "digest": before["digest"]})
    queue.failure(job, "模拟处理失败")
    worker = restart(worker)
    worker.queue.control(job["id"], "owner", "retry")
    assert await worker.step(probe) and await worker.step(probe)
    current = store.entry(repo, old["id"])
    assert current["stamp"] != before["stamp"] and not current["restriction"]
    assert "restrictionGuard" not in current
    assert store.original(repo, old["id"])[0] == replacement
    assert repo.head().previous is None and worker.queue.next_job()["action"] == "enrich"
    cancel(worker.queue, uid)
    assert await worker.step(probe)
    assert worker.queue.batch_status(uid)[0]["status"] == "cancelled"
    assert len(store.list_entries(repo)) == 1
    restored = store.entry(repo, old["id"])
    for key in ("stamp", "publishedAt", "restriction", "relatedDigests", "fragments", "digest"):
        assert restored[key] == before[key]
    assert store.original(repo, old["id"], allow_restricted=True) == (old["data"], old["related"])


@pytest.mark.parametrize("after_processing", [False, True])
@pytest.mark.parametrize("restricted", [False, True])
async def test_new_withdrawal_beats_the_preview_before_read_or_before_publish(
        service, repo, restricted, after_processing):
    worker, probe = service
    _, before, old, _ = await _mixed(worker, probe, restricted=restricted)
    queue = worker.queue
    job = queue.next_job()
    if after_processing:
        assert await worker.step(probe)
        assert queue.next_job()["done"] == 1
    revision = repo.head().revision
    if restricted:
        # The public queue rejects a second withdrawal. Exercise a restored, newer local veto.
        store._record(repo, revision, {store._hash(old["id"])})
        assert repo.head().revision == revision
    else:
        queue.enqueue([old["id"]], revision, "withdraw")
        assert await worker.step(probe)
    assert await worker.step(probe)
    assert next(row["status"] for row in queue.status() if row["id"] == job["id"]) == "failed"
    current = store.entry(repo, old["id"])
    assert current["restriction"] and current["stamp"] == before["stamp"]
    assert store.original(repo, old["id"], allow_restricted=True) == (old["data"], old["related"])


async def test_restricted_confirmation_does_not_cross_a_rollback(service, repo):
    worker, probe = service
    _, before, _, _ = await _mixed(worker, probe, restricted=True)
    job = worker.queue.next_job()
    repo.rollback()
    repo.rollback()
    with pytest.raises(catalog.StaleRevision):
        store.rebase(repo, job["items"][0], replacement=True)
    assert store.entry(repo, before["id"])["restriction"]


async def test_renewed_restriction_blocks_before_waiting_for_the_model_even_without_a_cutover(
        service, repo, monkeypatch):
    worker, probe = service
    queue = worker.queue
    original = _request(repo)
    _publish(repo, original)
    monkeypatch.setattr(store, "time_ns", lambda: 0)
    queue.enqueue([original["id"]], repo.head().revision, "withdraw")
    assert await worker.step(probe)
    revision = repo.head().revision
    uid = queue.create("owner", original["dataset"], revision, mode="append")
    preview = queue.upload(uid, "owner", original["name"], b"<p>edited</p>", web={})
    assert preview["restricted"]
    queue.commit(uid, "owner")
    store._record(repo, revision, {store._hash(original["id"])})
    worker.vision.ready_for_model = False
    assert await worker.step(probe)
    assert repo.head().revision == revision
    assert next(row["status"] for row in queue.status() if row["id"] == uid) == "failed"
