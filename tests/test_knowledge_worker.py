"""Integration of the durable queue, review policy and two-step activation."""

import asyncio
from collections import Counter
from concurrent.futures import CancelledError
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

import pytest

from tests.pipeline_responses import staged

from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import service, submit, drain
from vastarmorai_service_manager.materials_sync import (
    knowledge_intake, knowledge_store as store, knowledge_worker as worker,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.vision import _Pause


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
    assert store.entry(repo, row["id"])["fragments"] == []
    assert store.original(repo, row["id"])[0] == b"system"
    runner.vision.ready_for_model = True
    runner.queue = Intake(repo)
    await drain(runner, probe)
    identifier = row["id"]
    assert store.entry(repo, identifier)["overview"] == "测试设备运行环境"
    first, = store.entry(repo, identifier)["fragments"]
    assert first["pending"] == ["待核对的附加说明"]
    assert first["facts"] == ["system"]
    for action in ("approve", "reprocess", "revoke", "reprocess"):
        runner.queue.enqueue([identifier], repo.head().revision, action, fragment=0, fact=1, kind="fact")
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
    assert store.entry(repo, pending["id"])["fragments"] == []
    assert store.original(repo, pending["id"])[0] == b"bad"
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
        uid = runner.queue.enqueue([entry["id"]], repo.head().revision, action, fragment=0, fact=1, kind="fact")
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
        # Receipt recovery has already attached the new reading to the original batch.
        assert runner.queue.active_ids()
        assert runner.queue.next_job()["batchId"] == uid
        await drain(runner, probe)
        assert store.list_entries(repo)[0]["state"] == "ready"
    else:
        assert store.entry(repo, entry["id"])["fragments"][0]["approved"] == ["system", "待核对的附加说明"]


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
    queue.failure(batch, "测试中断")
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
    runner.queue.cancel_batch(uid, runner.queue.batch_status(uid)[0]["revision"])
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
    from tests.fixtures.manual_inputs import _pdf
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
    render = knowledge_files._render
    monkeypatch.setattr(knowledge_files, "_render", lambda doc, page: rendered.append(page) or render(doc, page))
    original = worker.understand.understand

    async def pause_on_second(client, slot, fragment, context):
        if fragment["location"] == "PDF 第 2 页":
            raise _Pause
        return await original(client, slot, fragment, context)

    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "understand", pause_on_second)
        with pytest.raises(_Pause):
            await runner.step(probe)
    # Independent verification reopens the sealed bytes, without a second renderer.
    assert rendered == [0, 1]
    assert store.original(repo, current["id"])[0] == data
    runner.scheduler.intake = Intake(repo)
    await drain(worker.KnowledgeWorker(runner.vision), probe)
    assert rendered == [0, 1]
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
        runner.queue.enqueue([target["id"]], repo.head().revision, "approve", fragment=0, fact=1, kind="fact")
        await drain(runner, probe)
    current = repo.head().revision
    runner.queue.enqueue([target["id"]], current, "reprocess")
    runner.vision.ready_for_model = False
    with pytest.raises(_Pause):
        await runner.step(probe)
    blocked = runner.queue.next_job()
    # Remove an unrelated entry first, which advances the epoch of the whole library.
    runner.queue.enqueue([other["id"]], current, "withdraw")
    uid = runner.queue.enqueue([target["id"]], current, action, fragment=0, fact=1, kind="fact")
    assert runner.queue.cancelled(blocked)
    await runner.step(probe)
    assert runner.queue.next_job()["id"] == uid
    await drain(runner, probe)
    assert next(row["status"] for row in runner.queue.status() if row["id"] == uid) == "completed"
    row = store.entry(repo, target["id"])
    if action == "withdraw":
        assert row["restriction"]
    else:
        assert row["fragments"][0]["approved"] == row["fragments"][0]["facts"] == ["system"]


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


async def test_visual_verification_resumes_without_repeating_understanding_and_reopens_source(service, repo, monkeypatch):
    from tests.pipeline_responses import matching
    from tests.fixtures.manual_inputs import _picture
    from vastarmorai_service_manager.materials_sync import knowledge_images

    runner, probe = service
    submit(runner.queue, _picture(), "sample.png")
    calls = []
    generate = runner.vision.generate

    async def verify_match(probe, operation, cancelled):
        if getattr(operation, "purpose", "") == "align":
            # This case verifies automatic acceptance after a matching second reading.
            assert not cancelled() and len(calls) == 2
            return matching(operation)
        return await generate(probe, operation, cancelled)

    monkeypatch.setattr(runner.vision, "generate", verify_match)

    async def blind(client, slot, *, prompt, image, json_object):
        assert image and json_object and not knowledge_images._RASTER.locked()
        assert "待核对的附加说明" not in prompt and "测试设备运行环境" not in prompt
        calls.append(image)
        if len(calls) == 1:
            raise _Pause
        return '{"blocked": false, "facts": ["待核对的附加说明"]}'

    monkeypatch.setattr(worker.evidence_review.vision_model, "deep_complete", blind)
    assert await runner.step(probe)
    assert await runner.step(probe)
    current, = store.list_entries(repo)
    with pytest.raises(_Pause):
        await runner.step(probe)
    assert store.list_entries(repo) == [current]

    async def forbidden(*args, **kwargs):
        pytest.fail("已生成的候选应从复核阶段恢复")

    monkeypatch.setattr(worker.understand, "understand", forbidden)
    runner.scheduler.intake = Intake(repo)
    runner = worker.KnowledgeWorker(runner.vision)
    await drain(runner, probe)
    assert len(calls) == 2 and calls[0] == calls[1]
    item = store.entry(repo, current["id"])
    part, = item["fragments"]
    assert part["automatic"] == part["approved"] == part["facts"] == ["待核对的附加说明"]
    assert not part["pending"] and not part["deferred"]
    assert "binding" not in item and "verifying" not in item
    assert repo.head().active == current["version"] + 1


async def test_automatic_decisions_rechecked_even_when_omitted_and_revocation_wins(service, repo, monkeypatch):
    from tests.fixtures.manual_inputs import _picture

    runner, probe = service
    submit(runner.queue, _picture(), "read.png")
    candidates = ["型号：A", "额定功耗：20 W"]
    reads = iter(['["型号：A"]', '["额定功耗：20 W"]'])

    async def answer(client, slot, fragment, context):
        return {**worker.understand.extract(fragment), "summary": "图中有两项参数", "pending": list(candidates)}

    async def blind(client, slot, **kwargs):
        return '{"blocked": false, "facts": ' + next(reads) + '}'

    monkeypatch.setattr(worker.understand, "understand", answer)
    monkeypatch.setattr(worker.evidence_review.vision_model, "deep_complete", blind)
    await drain(runner, probe)
    entry, = store.list_entries(repo)
    identifier = entry["id"]
    part, = store.entry(repo, identifier)["fragments"]
    assert part["automatic"] == part["facts"] == ["型号：A"]
    assert part["deferred"]["额定功耗：20 W"] and part["pending"] == ["额定功耗：20 W"]
    candidates.clear()
    runner.vision.identities["visual"] = "visual-v2"
    assert not await runner.step(probe)
    await drain(runner, probe)
    part, = store.entry(repo, identifier)["fragments"]
    assert part["automatic"] == part["facts"] == ["额定功耗：20 W"]
    assert part["pending"] == ["型号：A"] and part["deferred"]["型号：A"]
    for number, action in enumerate(("revoke", "reject")):
        runner.queue.enqueue([identifier], repo.head().revision, action, fragment=0, fact=number, kind="fact")
        await drain(runner, probe)
    candidates.extend(["型号: A", "额定功耗 : 20 W"])
    runner.queue.enqueue([identifier], repo.head().revision, "reprocess")
    await drain(runner, probe)
    part, = store.entry(repo, identifier)["fragments"]
    assert not part["approved"] and not part["pending"] and not part["facts"]
    assert set(part["rejected"]) == {"额定功耗：20 W", "型号：A"}


@pytest.mark.parametrize("count", [1, 2])
async def test_rotation_settles_a_complete_batch_before_public_image_review(service, repo, monkeypatch, count):
    from vastarmorai_service_manager.materials_sync.public_review import PublicReviewWorker

    runner, probe = service
    vision = runner.vision
    job = runner.queue.create("owner", "one", repo.head().revision)
    for i in range(count):
        runner.queue.upload(job, "owner", f"host-{i}.txt", f"host {i}".encode())
    runner.queue.commit(job, "owner")
    previous = vision.generate

    async def generate(*args, **kwargs):
        vision._dispatches += 1
        return await previous(*args, **kwargs)

    observed = []

    async def public(_self, _probe, revision):
        assert repo.head().revision == revision
        observed.extend(row["state"] for row in store.list_entries(repo))
        vision._stop.set()
        return True

    monkeypatch.setattr(vision, "generate", generate)
    monkeypatch.setattr(PublicReviewWorker, "step", public)
    async with asyncio.timeout(5):
        await vision._loop(probe)
    assert vision._dispatches > 0
    assert observed == (["ready"] if count == 1 else ["pending", "pending"])
    updates, = [row for row in runner.queue.status() if row["action"] == "enrich"]
    assert updates["done"] == 1
    assert updates["status"] == ("completed" if count == 1 else "running")


async def test_staged_result_rewound_on_new_processor_and_no_publish_after_worker_exit(service, repo, monkeypatch):
    runner, probe = service
    submit(runner.queue)
    for _ in range(2):
        assert await runner.step(probe)
    assert not await runner.step(probe, defer_inference=True)
    assert await runner.step(probe)
    row, = store.list_entries(repo)
    assert row["state"] == "pending" and runner.queue.next_job()["done"] == 1
    with monkeypatch.context() as patch:
        patch.setattr(runner.vision, "current", lambda: False)
        with pytest.raises(_Pause):
            await runner.step(probe, defer_inference=True)
    assert repo.head().revision == row["revision"]
    runner.vision.identities["text"] = "text-v2"
    assert await runner.step(probe, defer_inference=True)
    assert runner.queue.next_job()["done"] == 0 and repo.head().revision == row["revision"]
    await drain(runner, probe)
    assert store.entry(repo, row["id"])["model"] == "text-v2"


async def test_model_exit_after_preloading_discards_the_candidate_before_cutover(service, repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync.publisher import Publisher

    runner, probe = service
    submit(runner.queue)
    for _ in range(3):
        assert await runner.step(probe)
    before = repo.head()
    waits = []

    def command(payload):
        assert "report" not in payload, "不得激活已退出模型的处理结果"
        return before

    def wait(targets, head, cancelled, *, final):
        assert head.pending and not cancelled()
        waits.append(final)

    with monkeypatch.context() as patch:
        publisher = Publisher(repo, command)
        patch.setattr(runner.scheduler, "publisher", publisher)
        patch.setattr(publisher, "_wait", wait)
        patch.setattr(runner.vision, "current", lambda: True not in waits)
        with pytest.raises(CancelledError):
            await runner.step(probe)
    assert waits == [False, True]
    assert repo.head().pending is None and repo.head().revision == before.revision
    await drain(runner, probe)
    assert store.list_entries(repo)[0]["state"] == "ready"


async def test_three_verification_failures_survive_restarts_until_policy_change(service, repo, monkeypatch):
    from tests.fixtures.manual_inputs import _picture

    runner, probe = service
    submit(runner.queue, _picture(), "image.png")
    for _ in range(2):
        assert await runner.step(probe)
    row, = store.list_entries(repo)

    async def fail(client, slot, **kwargs):
        raise ValueError("测试复核中断")

    with monkeypatch.context() as patch:
        patch.setattr(worker.evidence_review.vision_model, "deep_complete", fail)
        for _ in range(3):
            runner.scheduler.intake = Intake(repo)
            runner = worker.KnowledgeWorker(runner.vision)
            assert await runner.step(probe)
    assert any(t["status"] == "failed" for t in runner.queue.status())
    assert not await runner.step(probe) and not runner.queue.next_job()
    assert store.list_entries(repo) == [row]
    runner.vision.identities["visual"] = "visual-v2"
    assert not await runner.step(probe)
    assert runner.queue.next_job()["action"] == "enrich"
    await drain(runner, probe)
    assert store.entry(repo, row["id"])["model"] == "visual-v2"


@pytest.mark.parametrize("kind", ["html", "docx"])
async def test_multiple_embedded_charts_resume_in_pairs_and_synthesize(kind):
    from tests.document_inputs import illustrated_word
    from tests.fixtures.manual_inputs import _picture, _record

    png = _record(_picture(width=2600, height=300))
    if kind == "html":
        data = b'<p>chart context</p><img src="a.png"><img src="b.png">'
        related = {"a.png": png, "b.png": png}
    else:
        data = illustrated_word("chart context", png, png)
        related = {}
    item = {"name": "report." + kind, "data": data, "related": related}
    previous = worker.initial(item, lambda: False)
    previous["fragments"] = [worker.understand.extract(page) for page in worker.iter_fragments(**item)]
    previous["fragments"][2].update(automatic=["误读：80 W"], approved=["误读：80 W"], pending=["误读：60 W"])
    checkpoint, seen = {}, []

    def save(value):
        checkpoint.clear()
        checkpoint.update(deepcopy(value))

    @staged
    async def generate(request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        if request.func is worker.understand.understand_chart:
            overview, crop = request.keywords["overview"], request.keywords["detail"]
            assert worker.chart_pair(overview, crop)
            seen.append(overview["location"])
            if len(seen) == 2:
                raise _Pause
            return [{**worker.understand.extract(part), "summary": part["location"]} for part in (overview, crop)]
        if request.func is worker.understand.synthesize:
            assert len(request.keywords["fragments"]) == 5
            return "报告正文与两张图的综合说明"
        assert request.func is worker.understand.understand
        fragment = request.keywords["fragment"]
        assert fragment["image"] is None
        return {**worker.understand.extract(fragment), "summary": "正文说明"}

    async def read():
        return await worker.interpret(item, previous, deepcopy(checkpoint), {"visual": "v1"}, generate, save,
                                      lambda: False)

    with pytest.raises(_Pause):
        await read()
    assert len(checkpoint["fragments"]) == 3
    result = await read()
    assert seen[0] != seen[1] == seen[2]
    assert result["overview"] == "报告正文与两张图的综合说明"
    assert [len(part["records"]) for part in result["fragments"]] == [0, 1, 0, 1, 0]
    assert result["fragments"][0]["automatic"] == ["chart context"]
    assert all(not part.get("automatic") and not part["pending"] for part in result["fragments"][1:])


async def test_conflicting_visual_power_is_withheld_even_if_blind_read_agrees(service, monkeypatch, repo):
    from tests.fixtures.manual_inputs import _picture

    runner, probe = service
    uid = runner.queue.create("owner", "one", repo.head().revision)
    runner.queue.upload(uid, "owner", "report.html", '<p>额定功耗：20 W</p><img src="a.png">'.encode(),
                        web={"a.png": _picture()})
    runner.queue.commit(uid, "owner")

    async def propose(client, slot, fragment, context):
        candidates = ["额定功耗：30 W"] if fragment["image"] else []
        return {**worker.understand.extract(fragment), "summary": "功耗参数", "pending": candidates}

    async def blind(client, slot, **kwargs):
        return '{"blocked":false,"facts":["额定功耗：30 W"]}'

    async def synthesize(client, slot, fragments):
        return "功耗参数存在歧义"

    monkeypatch.setattr(worker.understand, "understand", propose)
    monkeypatch.setattr(worker.understand, "synthesize", synthesize)
    monkeypatch.setattr(worker.evidence_review.vision_model, "deep_complete", blind)
    await drain(runner, probe)
    identifier, = repo.snapshot().knowledge
    item = store.entry(repo, identifier)
    image = item["fragments"][1]
    assert image["deferred"]["额定功耗：30 W"] and not image["automatic"]
    assert all("额定功耗：30 W" not in part["facts"] for part in item["fragments"])


async def test_recheck_reads_many_images_in_one_independent_pass(monkeypatch):
    from tests.fixtures.manual_inputs import _picture

    related = {f"{i}.png": _picture(width=i + 10) for i in range(6)}
    item = {"name": "report.html", "related": related,
            "data": "".join(f'<img src="{name}">' for name in related).encode()}
    previous = worker.initial(item, lambda: False)
    opens, iterator = [], worker.iter_fragments

    def observe(*args, **kwargs):
        opens.append(kwargs)
        return iterator(*args, **kwargs)

    @staged
    async def generate(request):
        if request.func is worker.understand.synthesize:
            return "综合说明"
        if request.func is worker.understand.understand:
            return {**worker.understand.extract(request.keywords["fragment"]), "summary": "型号信息", "pending": ["型号：A"]}
        assert request.purpose == "verify"
        return '{"blocked":false,"facts":["型号：A"]}'

    monkeypatch.setattr(worker, "iter_fragments", observe)
    result = await worker.interpret(item, previous, {}, {"visual": "v1"}, generate, lambda _: None, lambda: False)
    assert opens[0]["outline"] and len(opens) == 3
    assert len(result["fragments"]) == len(related)
    assert all(part["automatic"] == ["型号：A"] for part in result["fragments"])


async def test_cross_page_disputes_withhold_automatic_readings_after_synthesis_restart():
    from tests.fixtures.manual_inputs import _picture

    disputed = ("BIRCH ECO flow: 26 L/min", "BIRCH ECO flow: 76 L/min")
    other = "BIRCH BOOST flow: 76 L/min"
    manual = "CEDAR ECO flow: 21 L/min"
    contradicts_manual = "CEDAR ECO flow: 76 L/min"
    reports = [*disputed, other, contradicts_manual]
    related = {f"{i}.png": _picture(width=i + 10) for i in range(len(reports))}
    item = {"name": "report.html", "related": related,
            "data": "".join(f'<img src="{name}">' for name in related).encode()}
    previous = worker.initial(item, lambda: False)
    previous["fragments"] = [worker.understand.extract(page) for page in worker.iter_fragments(**item)]
    previous["fragments"][0].update(facts=[manual], approved=[manual])
    checkpoint, proposed, confirmed, syntheses = {}, [], [], []

    def save(value):
        checkpoint.clear()
        checkpoint.update(deepcopy(value))

    @staged
    async def generate(request):
        if request.func is worker.understand.understand:
            fact = reports[len(proposed)]
            proposed.append(fact)
            return {**worker.understand.extract(request.keywords["fragment"]), "summary": "型号信息", "pending": [fact]}
        if request.func is worker.understand.synthesize:
            syntheses.append(deepcopy(request.keywords["fragments"]))
            if len(syntheses) == 1:
                raise _Pause
            return "测试记录的适用条件不同"
        assert request.purpose == "verify"
        fact = reports[len(confirmed)]
        confirmed.append(fact)
        return json.dumps({"blocked": False, "facts": [fact]})

    async def read():
        return await worker.interpret(item, previous, deepcopy(checkpoint), {"visual": "v1"}, generate, save,
                                      lambda: False)

    with pytest.raises(_Pause):
        await read()
    parts = (await read())["fragments"]
    assert syntheses == [parts, parts]
    assert proposed == confirmed == reports
    assert parts[0]["approved"] == parts[0]["facts"] == [manual]
    assert parts[2]["approved"] == parts[2]["facts"] == parts[2]["automatic"] == [other]
    for i in (0, 1, 3):
        assert parts[i]["pending"] == [reports[i]]
        assert "冲突" in parts[i]["deferred"][reports[i]]
        assert not parts[i]["automatic"] and reports[i] not in parts[i]["facts"] + parts[i]["approved"]


async def _parallel_batch(runner, probe, names, width):
    runner.vision.parallelism = width
    queue = runner.queue
    uid = queue.create("owner", "one", queue.repository.head().revision)
    for name in names:
        queue.upload(uid, "owner", name + ".txt", name.encode())
    queue.commit(uid, "owner")
    for _ in range((len(names) + width - 1) // width + 1):
        assert await runner.step(probe)
    job = queue.next_job()
    assert job["action"] == "enrich" and job["done"] == 0
    return job


async def test_parallel_read_gap_survives_pause_and_publishes_once(service, repo, monkeypatch):
    runner, probe = service
    job = await _parallel_batch(runner, probe, ["a", "b", "c"], 2)
    original = repo.head()
    visits = Counter()
    released = asyncio.Event()
    prepared = []
    completed = asyncio.Event()
    loop = asyncio.get_running_loop()
    save = runner.queue.save

    def observe(job, index, value, **kwargs):
        save(job, index, value, **kwargs)
        if index == 1 and kwargs.get("complete"):
            loop.call_soon_threadsafe(completed.set)

    async def prepare(_probe):
        assert not visits
        prepared.append(True)
        return runner.vision.identities

    async def read(client, slot, fragment, context):
        text = fragment["text"]
        visits[text] += 1
        if text == "a" and visits[text] == 1:
            try:
                await completed.wait()
                raise _Pause
            finally:
                released.set()
        if text == "b":
            assert visits["a"] == 1 and not released.is_set()
        return {**worker.understand.extract(fragment), "summary": text}

    monkeypatch.setattr(worker.understand, "understand", read)
    with monkeypatch.context() as patch:
        patch.setattr(runner.vision, "prepare", prepare)
        patch.setattr(runner.queue, "save", observe)
        async with asyncio.timeout(5):
            with pytest.raises(_Pause):
                await runner.step(probe)
    assert prepared == [True] and released.is_set()
    assert runner.queue.read(job, 1)["state"] == "ready"
    assert runner.queue.next_job()["done"] == 0 and repo.head() == original
    runner.scheduler.intake = Intake(repo)
    restarted = worker.KnowledgeWorker(runner.vision)
    assert await restarted.step(probe)
    assert visits == {"a": 2, "b": 1, "c": 1}
    assert restarted.queue.next_job()["done"] == 3 and repo.head() == original
    await drain(restarted, probe)
    assert repo.head().active == original.active + 1
    assert {item["state"] for item in store.list_entries(repo)} == {"ready"}


async def test_parallel_distinct_failures_quarantine_only_actual_items_across_restart(service, repo, monkeypatch):
    runner, probe = service
    await _parallel_batch(runner, probe, ["a", "b", "c", "d"], 4)
    visits = Counter()

    async def read(client, slot, fragment, context):
        text = fragment["text"]
        visits[text] += 1
        if text in ("a", "c"):
            raise ValueError(text)
        return {**worker.understand.extract(fragment), "summary": text}

    monkeypatch.setattr(worker.understand, "understand", read)
    for _ in range(3):
        runner.scheduler.intake = Intake(repo)
        runner = worker.KnowledgeWorker(runner.vision)
        await runner.step(probe)
    assert visits == {"a": 3, "b": 1, "c": 3, "d": 1}
    failed = [row for row in runner.queue.status() if row["status"] == "failed"]
    assert len(failed) == 2 and all(row["total"] == 1 and row["done"] == 0 for row in failed)
    assert {row["message"].split()[0] for row in failed} == {"a.txt", "c.txt"}
    job = runner.queue.next_job()
    assert job["done"] == len(job["items"]) == 2
    await drain(runner, probe)
    assert {row["name"] for row in store.list_entries(repo) if row["state"] == "ready"} == {"b.txt", "d.txt"}


async def test_error_lane_and_pause_lane_are_drained_and_accounted_separately(service, repo, monkeypatch):
    runner, probe = service
    job = await _parallel_batch(runner, probe, ["a", "b", "c"], 3)
    active = set()
    entered = asyncio.Event()
    failed = asyncio.Event()
    paused = asyncio.Event()
    calls = Counter()

    async def read(client, slot, fragment, context):
        text = fragment["text"]
        calls[text] += 1
        active.add(text)
        if len(active) == (3 if calls[text] == 1 else 2):
            entered.set()
        try:
            await entered.wait()
            if text == "b":
                failed.set()
                raise ValueError("仅第二份失败")
            if text == "a":
                await failed.wait()
                paused.set()
                raise _Pause
            # This request was already submitted when the unsent item paused.
            await paused.wait()
            await asyncio.sleep(0)
            return {**worker.understand.extract(fragment), "summary": text}
        finally:
            active.remove(text)

    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "understand", read)
        for attempt in range(3):
            entered.clear()
            failed.clear()
            runner.retry_at = 0
            async with asyncio.timeout(5):
                with pytest.raises(_Pause):
                    await runner.step(probe)
            assert not active
            if not attempt:
                assert runner.queue.read(job, 2)["state"] == "ready"
    assert calls == {"a": 3, "b": 3, "c": 1}
    failed_job, = [row for row in runner.queue.status() if row["status"] == "failed"]
    assert "b.txt" in failed_job["message"]
    await drain(runner, probe)
    assert {row["name"] for row in store.list_entries(repo) if row["state"] == "ready"} == {"a.txt", "c.txt"}


async def test_pause_during_sibling_save_keeps_receipt_without_repeating_inference(service, repo, monkeypatch):
    runner, probe = service
    job = await _parallel_batch(runner, probe, ["a", "b"], 2)
    save = runner.queue.save
    loop = asyncio.get_running_loop()
    saving = asyncio.Event()
    resume = threading.Event()
    calls = Counter()

    def writing(owner, index, value, **kwargs):
        if index == 1 and value.get("fragments") and not kwargs.get("complete"):
            loop.call_soon_threadsafe(saving.set)
            assert resume.wait(3)
        save(owner, index, value, **kwargs)

    async def read(client, slot, fragment, context):
        text = fragment["text"]
        calls[text] += 1
        if text == "a" and calls[text] == 1:
            await saving.wait()
            loop.call_later(.02, resume.set)
            raise _Pause
        return {**worker.understand.extract(fragment), "summary": text}

    monkeypatch.setattr(runner.queue, "save", writing)
    monkeypatch.setattr(worker.understand, "understand", read)
    async with asyncio.timeout(5):
        with pytest.raises(_Pause):
            await runner.step(probe)
    assert runner.queue.read(job, 1)["state"] == "ready"
    await drain(runner, probe)
    assert calls == {"a": 2, "b": 1}
    assert {row["name"] for row in store.list_entries(repo) if row["state"] == "ready"} == {"a.txt", "b.txt"}


async def test_cancelled_wave_closes_iterators_on_decoder_thread(service, repo, monkeypatch):
    runner, probe = service
    job = await _parallel_batch(runner, probe, ["a", "b"], 2)
    entered = asyncio.Event()
    tasks = set()
    opened, closed = [], []
    original = worker.iter_fragments
    event_thread = threading.get_ident()

    def observe(*args, **kwargs):
        opened.append(threading.get_ident())
        try:
            yield from original(*args, **kwargs)
        finally:
            closed.append(threading.get_ident())

    async def read(client, slot, fragment, context):
        tasks.add(asyncio.current_task())
        if len(tasks) == 2:
            entered.set()
        await asyncio.Future()

    monkeypatch.setattr(worker, "iter_fragments", observe)
    monkeypatch.setattr(worker.understand, "understand", read)
    async with asyncio.timeout(5):
        wave = asyncio.create_task(runner.step(probe))
        await entered.wait()
        batch = runner.queue.batch_status(job["batchId"])[0]
        runner.queue.cancel_batch(batch["id"], batch["revision"])
        wave.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wave
    # Each item opens its original outline and then its rendering iterator.
    assert len(opened) == 4 and opened == closed and len(set(closed)) == 1 and event_thread not in closed
    assert all(task.done() for task in tasks)
    assert not runner.queue.next_job() and not runner.queue.read(job, 0)
    assert {item["state"] for item in store.list_entries(repo)} == {"pending"}
    assert await runner.step(probe)
    assert not store.list_entries(repo)


async def test_parallel_model_change_reopens_stale_items_together(service, repo, monkeypatch):
    runner, probe = service
    job = await _parallel_batch(runner, probe, ["a", "b", "c"], 3)
    assert await runner.step(probe)
    assert runner.queue.next_job()["done"] == 3
    original = repo.head()
    runner.vision.identities["text"] = "new-model"
    assert await runner.step(probe)
    assert runner.queue.cancelled(job) and runner.queue.next_job()["ready"] == []
    assert repo.head() == original
    assert await runner.step(probe)
    assert runner.queue.next_job()["done"] == 3
    await drain(runner, probe)
    assert {row["model"] for row in store.list_entries(repo)} == {"new-model"}
    assert repo.head().active == original.active + 1


async def _separate_uploads(runner, probe, names):
    for name in names:
        submit(runner.queue, name.encode(), name + ".txt")
        assert await runner.step(probe) and await runner.step(probe)
    runner.vision.parallelism = len(names)


async def test_independent_batches_share_inference_across_revisions_and_publish_separately(service, repo, monkeypatch):
    runner, probe = service
    names = "abcdef"
    await _separate_uploads(runner, probe, names)
    before = repo.head()
    started = set()
    barrier = asyncio.Barrier(len(names))
    understand = worker.understand.understand

    async def read(client, slot, fragment, context):
        started.add(fragment["text"])
        await barrier.wait()
        return await understand(client, slot, fragment, context)

    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "understand", read)
        async with asyncio.timeout(10):
            assert await runner.step(probe)
    assert started == set(names) and repo.head() == before
    readings = [row for row in runner.queue.status() if row["action"] == "enrich"]
    assert len({row["batchId"] for row in readings}) == len(names)
    assert all(row["done"] == 1 and row["status"] == "running" for row in readings)

    # Restart after all six checkpoints. Each publication still has its own
    # receipt and must validate its batch against the new head.
    runner.scheduler.intake = Intake(repo)
    restarted = worker.KnowledgeWorker(runner.vision)
    for index in range(1, len(names) + 1):
        assert await restarted.step(probe)
        assert repo.head().active == before.active + index
        ready = {item["name"] for item in store.list_entries(repo) if item["state"] == "ready"}
        assert ready == {name + ".txt" for name in names[:index]}
    assert not restarted.queue.next_job()


async def test_zero_model_width_and_joint_original_byte_limit(service, repo, monkeypatch):
    runner, probe = service
    await _separate_uploads(runner, probe, ["aaa", "bbb", "ccc"])
    runner.vision.parallelism = 0
    first = runner.queue.next_job()
    assert runner.queue.window(first, 0) == []
    assert runner.queue.readings(first, 0, ()) == []
    with pytest.raises(_Pause):
        await runner.step(probe)
    assert not runner.queue.read(first, 0)
    assert all(row["done"] == 0 for row in runner.queue.status() if row["action"] == "enrich")
    runner.vision.parallelism = 3
    monkeypatch.setattr(knowledge_intake, "MAX_BYTES", 3)
    assert await runner.step(probe)
    rows = [row for row in runner.queue.status() if row["action"] == "enrich"]
    assert sorted((r["done"], r["status"]) for r in rows) == [(0, "queued"), (1, "running"), (1, "running")]
    await drain(runner, probe)
    assert {row["state"] for row in store.list_entries(repo)} == {"ready"}


async def test_single_upload_rechecks_width_between_ramp_steps_then_prepares_two_waves(service, repo):
    runner, probe = service
    await _parallel_batch(runner, probe, "abcdefghijklmn", 2)
    runner.vision.capacity.limit = 4
    before = repo.head()
    # Use a fresh width after each completed stage group. At the limit the
    # remaining full waves can share preparation and the same byte budget.
    for width, done in ((2, 2), (3, 5), (4, 13), (4, 14)):
        runner.vision.parallelism = width
        assert await runner.step(probe)
        assert runner.queue.next_job()["done"] == done
        assert repo.head() == before
    await drain(runner, probe)
    assert repo.head().active == before.active + 1
    assert len(store.list_entries(repo)) == 14


async def test_independent_uploads_prepare_at_most_two_waves_and_keep_separate_commits(service, repo):
    runner, probe = service
    await _separate_uploads(runner, probe, "abcde")
    runner.vision.parallelism = 2
    runner.vision.capacity.limit = 6
    before = repo.head()
    assert await runner.step(probe)
    assert repo.head() == before
    rows = [row for row in runner.queue.status() if row["action"] == "enrich"]
    assert sorted((r["done"], r["status"]) for r in rows) == [(0, "queued")] + [(1, "running")] * 4
    await drain(runner, probe)
    assert repo.head().active == before.active + 5
    assert {row["state"] for row in store.list_entries(repo)} == {"ready"}


async def test_peer_cancelled_during_byte_check_cannot_be_reclaimed(service, repo, monkeypatch):
    runner, probe = service
    await _separate_uploads(runner, probe, "ab")
    queue = runner.queue
    first = queue.next_job()
    peer, = [row for row in queue.status() if row["action"] == "enrich" and row["id"] != first["id"]]
    budget = queue._budget

    def cancel(ids):
        count = budget(ids)
        batch = queue.batch_status(peer["batchId"])[0]
        queue.cancel_batch(batch["id"], batch["revision"])
        return count

    monkeypatch.setattr(queue, "_budget", cancel)
    with pytest.raises(CancelledError):
        queue.readings(first, 2, ())
    assert peer["id"] not in queue._running


async def test_cross_batch_cooldowns_and_interrupted_failure_accounting(service, repo, monkeypatch):
    runner, probe = service
    await _separate_uploads(runner, probe, "abcd")
    calls, attempts = Counter(), Counter()
    understand = worker.understand.understand
    failures = runner.queue.failures

    async def read(client, slot, fragment, context):
        name = fragment["text"]
        calls[name] += 1
        if name != "d":
            raise ValueError("本次理解失败")
        return await understand(client, slot, fragment, context)

    def record(job, errors):
        name = job["items"][0]["name"]
        if sum(attempts.values()) == 1 and not attempts["interrupted"]:
            attempts["interrupted"] += 1
            raise OSError("写入中断")
        attempts[name] += 1
        return failures(job, errors)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: 10))
        patch.setattr(worker.understand, "understand", read)
        patch.setattr(runner.queue, "failures", record)
        with pytest.raises(OSError, match="写入中断"):
            await runner.step(probe)
        assert await runner.step(probe)
        assert attempts == {"a.txt": 1, "b.txt": 1, "c.txt": 1, "interrupted": 1}
        assert await runner.step(probe)
        assert [row["name"] for row in store.list_entries(repo) if row["state"] == "ready"] == ["d.txt"]
        assert not await runner.step(probe)
        assert calls == Counter("abcd")
    await drain(runner, probe)
    assert {row["state"] for row in store.list_entries(repo)} == {"ready"}


async def test_pause_one_upload_keeps_independent_checkpoints(service, repo, monkeypatch):
    runner, probe = service
    await _separate_uploads(runner, probe, "ab")
    understand = worker.understand.understand
    calls = Counter()
    paused = asyncio.Event()

    async def read(client, slot, fragment, context):
        text = fragment["text"]
        calls[text] += 1
        if text == "a" and calls[text] == 1:
            paused.set()
            raise _Pause
        await paused.wait()
        return await understand(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", read)
    with pytest.raises(_Pause):
        await runner.step(probe)
    assert sorted(row["done"] for row in runner.queue.status() if row["action"] == "enrich") == [0, 1]
    await drain(runner, probe)
    assert calls == {"a": 2, "b": 1}


async def test_cancel_one_upload_during_inference_preserves_other_receipt(service, repo, monkeypatch):
    runner, probe = service
    await _separate_uploads(runner, probe, "ab")
    first = runner.queue.next_job()
    understand = worker.understand.understand
    calls = Counter()
    barrier = asyncio.Barrier(3)
    release = asyncio.Event()

    async def read(client, slot, fragment, context):
        calls[fragment["text"]] += 1
        await barrier.wait()
        await release.wait()
        return await understand(client, slot, fragment, context)

    with monkeypatch.context() as patch:
        patch.setattr(worker.understand, "understand", read)
        async with asyncio.timeout(10):
            wave = asyncio.create_task(runner.step(probe))
            try:
                await barrier.wait()
                batch, = runner.queue.batch_status(first["batchId"])
                runner.queue.cancel_batch(batch["id"], batch["revision"])
                release.set()
                with pytest.raises(CancelledError):
                    await wave
            finally:
                wave.cancel()
                await asyncio.gather(wave, return_exceptions=True)
    assert calls == Counter("ab") and runner.queue.cancelled(first)
    assert runner.queue.next_job()["done"] == 1
    await drain(runner, probe)
    item, = store.list_entries(repo)
    assert item["name"] == "b.txt" and item["state"] == "ready"
    assert not repo.knowledge_receipts()
