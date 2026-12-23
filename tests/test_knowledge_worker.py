"""Integration of the durable queue, review policy and two-step activation."""

from concurrent.futures import CancelledError
import logging
from types import SimpleNamespace

import pytest

from tests.test_knowledge_store import repo, _Publisher
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.materials_sync.vision import VisionRuntime, _Pause
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def service(repo, monkeypatch):
    scheduler = Scheduler(repo, _Publisher(repo), lambda: {"idleSeconds": 5}, logging.getLogger("knowledge"))
    scheduler._writes = Writes()
    scheduler.intake = Intake(repo)
    scheduler.set_available(True)
    vision = VisionRuntime(None, scheduler)
    vision.writes = scheduler._writes
    vision.identities = {"text": "text-v1", "visual": "visual-v1"}
    vision.ready_for_model = True

    async def ready(_duration):
        return vision.ready_for_model

    async def generate(_probe, operation, cancelled):
        assert not cancelled()
        assert not scheduler._writes.materials_busy
        return await operation(None, 0)

    async def answer(client, slot, fragment, context):
        return {**worker.understand.extract(fragment), "summary": "测试设备运行环境",
                "pending": ["待核对的附加说明"]}

    monkeypatch.setattr(worker.understand, "understand", answer)
    monkeypatch.setattr(vision, "generate", generate)
    scheduler.vision = vision
    return worker.KnowledgeWorker(vision), SimpleNamespace(ready=ready)


def submit(queue, data=b"system", name="readme.txt"):
    job = queue.create("owner", "one", queue.repository.head().revision)
    queue.upload(job, "owner", name, data)
    queue.commit(job, "owner")
    return job


async def drain(runner, probe):
    for i in range(10):
        if not await runner.step(probe):
            assert not runner.vision.writes.materials_busy and runner.vision.writes.active == 0
            return
    pytest.fail("任务未完成")


async def test_initial_release_without_model_then_resume_review_and_withdraw(service, repo):
    runner, probe = service
    submit(runner.queue)
    runner.vision.ready_for_model = False
    assert await runner.step(probe)
    assert await runner.step(probe)
    with pytest.raises(_Pause):
        await runner.step(probe)
    row, = store.list_entries(repo)
    assert row["state"] == "pending"
    assert store.entry(repo, row["id"])["fragments"][0]["facts"] == ["system"]
    runner.vision.ready_for_model = True
    runner.queue = Intake(repo)
    await drain(runner, probe)
    identifier = row["id"]
    assert store.entry(repo, identifier)["overview"] == "测试设备运行环境"
    for action in ("approve", "reprocess", "revoke", "reprocess"):
        runner.queue.enqueue([identifier], repo.head().revision, action, fragment=0, fact=0)
        await drain(runner, probe)
        part = store.entry(repo, identifier)["fragments"][0]
        assert not part["pending"]
        if action == "approve":
            assert part["facts"] == ["system", "待核对的附加说明"]
    assert part["facts"] == ["system"]
    runner.queue.enqueue([identifier], repo.head().revision, "withdraw")
    await drain(runner, probe)
    assert store.entry(repo, identifier)["restriction"]
    assert not repo.snapshot().knowledge


async def test_import_cannot_publish_during_update_and_invalid_replacement_retains_original(service, repo):
    runner, probe = service
    submit(runner.queue)
    assert await runner.step(probe)
    runner.vision.writes.materials_busy = True
    with pytest.raises(CancelledError):
        await runner.step(probe)
    assert not store.list_entries(repo)
    runner.vision.writes.materials_busy = False
    await drain(runner, probe)
    revision = repo.head().revision
    submit(runner.queue, b"bad\0text")
    await drain(runner, probe)
    assert any(t["status"] == "failed" for t in runner.queue.status())
    assert repo.head().revision == revision


async def test_rebuild_only_when_processor_changes(service, repo):
    runner, probe = service
    submit(runner.queue)
    await drain(runner, probe)
    revision = repo.head().revision
    assert not await worker.KnowledgeWorker(runner.vision).step(probe)
    assert repo.head().revision == revision
    runner.vision.identities["text"] = "text-v2"
    cold = worker.KnowledgeWorker(runner.vision)
    assert not await cold.step(probe)
    await drain(cold, probe)
    assert store.list_entries(repo)[0]["model"] == "text-v2"


def test_forbidden_review_position():
    with pytest.raises(ValueError):
        worker.review({}, {"fragment": -1, "fact": 0, "action": "approve"})


async def test_failed_enrichment_isolated_and_retried_after_restart(service, repo, monkeypatch):
    runner, probe = service
    uid = runner.queue.create("owner", "one", repo.head().revision)
    for name in ("first", "bad", "third"):
        runner.queue.upload(uid, "owner", name + ".txt", name.encode())
    runner.queue.commit(uid, "owner")
    original = worker.understand.understand
    attempts = []

    async def fail_one(client, slot, fragment, context):
        attempts.append(fragment["text"])
        if fragment["text"] == "bad":
            raise ValueError("无法理解")
        return await original(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", fail_one)
    for _ in range(14):
        runner.retry_at = 0
        if not await runner.step(probe):
            break
    assert attempts == ["first", "bad", "bad", "bad", "third"]
    entries = {row["name"]: row for row in store.list_entries(repo)}
    assert entries["first.txt"]["state"] == entries["third.txt"]["state"] == "ready"
    pending = entries["bad.txt"]
    assert pending["state"] == "pending"
    assert store.entry(repo, pending["id"])["fragments"][0]["facts"] == ["bad"]
    runner.scheduler.intake = Intake(repo)
    runner = worker.KnowledgeWorker(runner.vision)
    assert not await runner.step(probe)
    assert runner.queue.next_job() is None
    failed, = [row for row in runner.queue.status() if row["status"] == "failed"]
    assert failed["total"] == 1 and failed["done"] == 0
    assert "bad.txt" in failed["message"]
    assert runner.queue.active_ids() == {pending["id"]}
    monkeypatch.setattr(worker.understand, "understand", original)
    runner.queue.control(failed["id"], "owner", "retry")
    await drain(runner, probe)
    assert not runner.queue.active_ids()
    assert store.entry(repo, pending["id"])["state"] == "ready"
    assert store.entry(repo, entries["first.txt"]["id"])["stamp"] == entries["first.txt"]["stamp"]


@pytest.mark.parametrize("action", ["import", "approve"])
async def test_activation_precedes_checkpoint_recovery(service, repo, monkeypatch, action):
    runner, probe = service
    uid = submit(runner.queue)
    if action == "approve":
        await drain(runner, probe)
        entry, = store.list_entries(repo)
        uid = runner.queue.enqueue([entry["id"]], repo.head().revision, action, fragment=0, fact=0)
    assert await runner.step(probe)
    publisher = runner.scheduler.publisher
    publish = publisher.publish

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(publisher, "publish", interrupted)
        with pytest.raises(CancelledError):
            await runner.step(probe)
    activated = repo.head().revision
    runner.scheduler.intake = Intake(repo)
    runner = worker.KnowledgeWorker(runner.vision)
    assert await runner.step(probe)
    assert repo.head().revision == activated
    assert next(row["status"] for row in runner.queue.status() if row["id"] == uid) == "completed"
    if action == "import":
        # The interrupted caller never reached the enqueue instruction.
        assert not await runner.step(probe)
        assert runner.queue.active_ids()
        await drain(runner, probe)
        assert store.list_entries(repo)[0]["state"] == "ready"
    else:
        assert store.entry(repo, entry["id"])["fragments"][0]["approved"] == ["待核对的附加说明"]


async def test_same_digest_is_not_an_activation_receipt(service, repo):
    runner, probe = service
    first = submit(runner.queue)
    second = submit(runner.queue)
    await drain(runner, probe)
    jobs = {row["id"]: row["status"] for row in runner.queue.status()}
    assert jobs[first] == "completed" and jobs[second] == "failed"


async def test_checkpoint_survives_isolation_but_withdrawal_wins_over_retry(service, repo):
    runner, probe = service
    queue = runner.queue
    uid = queue.create("owner", "one", repo.head().revision)
    for name in ("a.txt", "b.txt"):
        queue.upload(uid, "owner", name, name.encode())
    queue.commit(uid, "owner")
    for _ in range(3):
        await runner.step(probe)
    batch = queue.next_job()
    assert batch["action"] == "enrich"
    first, second = (item["id"] for item in batch["items"])
    queue.save(batch, 0, {"fragments": [{"summary": "已处理片段"}]})
    queue.isolate_failure(batch, "测试中断")
    isolated, = [row for row in queue.status() if row["status"] == "failed"]
    await drain(runner, probe)
    assert store.entry(repo, second)["state"] == "ready"
    queue.enqueue([first], repo.head().revision, "withdraw")
    queue.control(isolated["id"], "owner", "retry")
    await runner.step(probe)
    retried = queue.next_job()
    assert queue.read(retried, 0)["fragments"][0]["summary"] == "已处理片段"
    revision = repo.head().revision
    await drain(runner, probe)
    assert repo.head().revision == revision
    assert set(repo.snapshot().knowledge) == {second}


async def test_stopped_queue_does_not_reapply_after_rollback(service, repo):
    runner, probe = service
    submit(runner.queue)
    await drain(runner, probe)
    uid = submit(runner.queue, b"replacement")
    assert await runner.step(probe)
    runner.scheduler.set_available(False)
    with pytest.raises(CancelledError):
        await runner.step(probe)
    assert not runner.vision.writes.materials_busy and runner.vision.writes.active == 0
    repo.rollback()
    repo.rollback()
    revision = repo.head().revision
    runner.scheduler.intake = Intake(repo)
    runner.scheduler.set_available(True)
    runner = worker.KnowledgeWorker(runner.vision)
    await drain(runner, probe)
    assert repo.head().revision == revision
    assert next(row["status"] for row in runner.queue.status() if row["id"] == uid) == "failed"
    entry, = store.list_entries(repo)
    assert store.original(repo, entry["id"])[0] == b"system"


async def test_replacement_requires_completed_copy_and_keeps_checkpoint(service, repo, monkeypatch):
    runner, probe = service
    submit(runner.queue)
    await drain(runner, probe)
    old, = store.list_entries(repo)
    uid = submit(runner.queue, b"replacement")
    runner.vision.ready_for_model = False
    with pytest.raises(_Pause):
        await runner.step(probe)
    runner.queue.control(uid, "owner", "cancel")
    assert store.entry(repo, old["id"])["stamp"] == old["stamp"]
    runner.vision.ready_for_model = True

    async def failed(*args, **kwargs):
        raise ValueError("模型失败")

    content = b"x" * 4100
    uid = submit(runner.queue, content)
    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "synthesize", failed)
        await drain(runner, probe)
    assert next(row["status"] for row in runner.queue.status() if row["id"] == uid) == "failed"
    assert store.original(repo, old["id"])[0] == b"system"
    assert repo.head().revision == old["revision"]
    runner.queue = Intake(repo)
    runner.queue.control(uid, "owner", "retry")

    async def synthesis(client, slot, fragments):
        assert len(fragments) == 2
        return "新的理解副本"

    def no_reparse(*args, **kwargs):
        pytest.fail("只需重试全文综合，不应重复读取或渲染已完成的原件")
        yield

    monkeypatch.setattr(worker, "iter_fragments", no_reparse)
    monkeypatch.setattr(worker.understand, "synthesize", synthesis)
    monkeypatch.setattr(worker.understand, "understand", failed)
    assert await runner.step(probe)
    assert repo.head().revision == old["revision"]
    await drain(runner, probe)
    current = store.entry(repo, old["id"])
    assert current["state"] == "ready" and current["overview"] == "新的理解副本"
    assert "layout" not in current
    assert store.original(repo, old["id"])[0] == content


async def test_replacement_pdf_resumes_after_restart_at_the_unfinished_page(service, repo, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    from tests.test_knowledge_files import _pdf
    from vastarmorai_service_manager.materials_sync import knowledge_files

    runner, probe = service

    async def synthesize(client, slot, fragments):
        return "测试说明"

    monkeypatch.setattr(worker.understand, "synthesize", synthesize)
    data = _pdf()
    submit(runner.queue, data, "sample.pdf")
    await drain(runner, probe)
    current, = store.list_entries(repo)
    submit(runner.queue, data.replace(b"Hello", b"World"), "sample.pdf")
    rendered = []
    monkeypatch.setattr(knowledge_files, "_render", lambda doc, page: rendered.append(page) or b"scan")
    original = worker.understand.understand

    async def pause_on_second(client, slot, fragment, context):
        if fragment["location"] == "PDF 第 2 页":
            raise _Pause
        return await original(client, slot, fragment, context)

    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "understand", pause_on_second)
        with pytest.raises(_Pause):
            await runner.step(probe)
    assert rendered == [0, 1]
    assert store.original(repo, current["id"])[0] == data
    runner.scheduler.intake = Intake(repo)
    await drain(worker.KnowledgeWorker(runner.vision), probe)
    assert rendered == [0, 1, 1]
    updated = store.entry(repo, current["id"])
    assert [p["text"] for p in updated["fragments"]] == ["World", ""]
    assert "layout" not in updated


async def test_mixed_batch_initial_and_valid_replacement_survive_failed_sibling(service, repo, monkeypatch):
    runner, probe = service
    submit(runner.queue)
    submit(runner.queue, b"keep", "other.txt")
    await drain(runner, probe)
    original = worker.understand.understand

    async def fail_one(client, slot, fragment, context):
        if fragment["text"] == "bad":
            raise ValueError("失败")
        return await original(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", fail_one)
    uid = runner.queue.create("owner", "one", repo.head().revision)
    for name, data in (("readme.txt", b"better"), ("other.txt", b"bad"), ("new.txt", b"fresh")):
        runner.queue.upload(uid, "owner", name, data)
    runner.queue.commit(uid, "owner")
    runner.vision.ready_for_model = False
    await runner.step(probe)
    await runner.step(probe)
    assert len(store.list_entries(repo)) == 3
    runner.vision.ready_for_model = True
    await drain(runner, probe)
    assert {row["name"]: store.original(repo, row["id"])[0] for row in store.list_entries(repo)} == {
        "readme.txt": b"better", "other.txt": b"keep", "new.txt": b"fresh",
    }
    failed, = [job for job in runner.queue.status() if job["status"] == "failed"]
    assert failed["action"] == "import" and failed["total"] == 1


@pytest.mark.parametrize("action", ["withdraw", "revoke"])
async def test_safety_preempts_model_and_rebases_only_unchanged_target(service, repo, action):
    runner, probe = service
    submit(runner.queue)
    submit(runner.queue, b"second", "second.txt")
    await drain(runner, probe)
    target, other = store.list_entries(repo)
    if action == "revoke":
        runner.queue.enqueue([target["id"]], repo.head().revision, "approve", fragment=0, fact=0)
        await drain(runner, probe)
    current = repo.head().revision
    runner.queue.enqueue([target["id"]], current, "reprocess")
    runner.vision.ready_for_model = False
    with pytest.raises(_Pause):
        await runner.step(probe)
    blocked = runner.queue.next_job()
    # Remove an unrelated entry first, which advances the epoch of the whole library.
    runner.queue.enqueue([other["id"]], current, "withdraw")
    uid = runner.queue.enqueue([target["id"]], current, action, fragment=0, fact=0)
    assert runner.queue.cancelled(blocked)
    await runner.step(probe)
    assert runner.queue.next_job()["id"] == uid
    await drain(runner, probe)
    assert next(row["status"] for row in runner.queue.status() if row["id"] == uid) == "completed"
    row = store.entry(repo, target["id"])
    if action == "withdraw":
        assert row["restriction"]
    else:
        assert not row["fragments"][0]["approved"] and row["fragments"][0]["facts"] == ["system"]


async def test_withdrawal_interrupts_running_replacement_before_publication(service, repo, monkeypatch):
    runner, probe = service
    submit(runner.queue)
    await drain(runner, probe)
    current, = store.list_entries(repo)
    replacement = submit(runner.queue, b"never publish")

    async def interrupt(_probe, operation, cancelled):
        assert not cancelled()
        runner.queue.enqueue([current["id"]], current["revision"], "withdraw")
        assert cancelled()
        raise _Pause

    monkeypatch.setattr(runner.vision, "generate", interrupt)
    with pytest.raises(_Pause):
        await runner.step(probe)
    await drain(runner, probe)
    assert next(row["status"] for row in runner.queue.status() if row["id"] == replacement) == "failed"
    assert store.original(repo, current["id"], allow_restricted=True)[0] == b"system"
    assert not repo.snapshot().knowledge
