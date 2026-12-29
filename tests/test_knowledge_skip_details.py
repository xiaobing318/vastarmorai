"""Completed position decisions survive cutovers without becoming approval or replay authority."""

from collections import Counter

import pytest

from tests.portable_materials import localize
from tests.test_knowledge_batch import restart
from tests.test_knowledge_store import repo
from tests.test_knowledge_summary_queue import _answers
from tests.test_knowledge_worker import service, submit, drain
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import (
    backup, knowledge_files, knowledge_store as store, knowledge_worker as worker,
)
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


_DETAILS = [{"location": "正文 第 1 段", "reason": "empty", "attempts": 1},
            {"location": "正文 第 2 段", "reason": "missing", "attempts": 3}]
_INPUT = b"blank\nmissing\nvalid"


async def _prepare(runner, probe, monkeypatch, steps):
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    _select(runner.vision, "low")
    replies = {"blank": EmptyMaterial, "missing": MissingSummary}
    calls = _answers(monkeypatch, replies)
    submit(runner.queue, _INPUT)
    for _ in range(steps):
        runner.retry_at = 0
        assert await runner.step(probe)
    assert calls == {"blank": 1, "missing": min(steps - 2, 3), "valid": 1}
    return replies, calls


async def _rescan(runner, probe, model="new"):
    runner.vision.identities["text"] = model
    _select(runner.vision, "high")
    runner = restart(runner)
    for _ in range(2):
        await drain(runner, probe)
    return runner


@pytest.mark.parametrize("steps", [3, 4, 5, 6])
async def test_completed_gaps_survive_change_before_and_after_publication(repo, service, monkeypatch, steps):
    runner, probe = service
    replies, calls = await _prepare(runner, probe, monkeypatch, steps)
    if steps >= 5:
        # Even a positive answer on the next invocation must not reintroduce an omitted passage.
        replies.clear()
    runner = await _rescan(runner, probe, "text-v1" if steps == 5 else "new")
    assert calls == {"blank": 1, "missing": 3, "valid": 2}
    entry, = store.list_entries(repo)
    assert "skipDetails" not in entry and "skipLayout" not in entry
    pair = store.entry(repo, entry["id"])
    assert pair["skipDetails"] == _DETAILS and pair["skipped"] == [d["location"] for d in _DETAILS]
    assert store.original(repo, pair["id"])[0] == _INPUT
    if steps == 6:
        async def combine(client, slot, fragments):
            assert len(fragments) == 3
            return "恢复后的理解"

        monkeypatch.setattr(worker.understand, "synthesize", combine)
        runner.queue.enqueue([entry["id"]], entry["revision"], "reprocess")
        await drain(runner, probe)
        assert calls == {"blank": 2, "missing": 4, "valid": 3}
        assert not store.entry(repo, entry["id"])["skipped"]


@pytest.mark.parametrize("single", [False, True])
async def test_import_and_rollback_keep_the_same_automatic_exclusions(tmp_path, repo, monkeypatch, single):
    replies, _ = await _prepare(*service.__wrapped__(repo, monkeypatch), monkeypatch, 6)
    replies.clear()
    restored = Repository(tmp_path / "异机 恢复.sqlite3")
    backup.export_database(repo.path, restored.path, version=repo.head().active if single else None)
    localize(restored.path)
    restored.initialize(tmp_path / "unused")
    initial = restored.head().active
    runner, probe = service.__wrapped__(restored, monkeypatch)
    calls = _answers(monkeypatch, {})
    runner = await _rescan(runner, probe)
    assert calls == {"valid": 1}
    restored.rollback(initial)
    await _rescan(runner, probe, "third")
    assert calls == {"valid": 2}
    pair, = restored.snapshot().knowledge.values()
    assert pair["skipDetails"] == _DETAILS and pair["model"] == "third"


async def test_many_actual_counts_survive_sparse_rounds_without_a_polling_payload(repo, service, monkeypatch):
    runner, probe = service
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    seen = Counter()
    answer = worker.understand.understand

    async def read(client, slot, fragment, context):
        key = fragment["text"].strip()
        seen[key] += 1
        if key == "valid":
            return await answer(client, slot, fragment, context)
        if key == "second" and seen[key] == 1:
            raise MissingSummary
        raise EmptyMaterial

    monkeypatch.setattr(worker.understand, "understand", read)
    submit(runner.queue, b"blank\n" * 55 + b"second\nvalid")
    await drain(runner, probe)
    row, = store.list_entries(repo)
    assert "skipDetails" not in row
    details = store.entry(repo, row["id"])["skipDetails"]
    assert len(details) == 56
    assert all(d["reason"] == "empty" for d in details)
    assert [d["attempts"] for d in details] == [1] * 55 + [2]


async def test_fresh_empty_material_exposes_only_verified_position_counts_in_detail(repo, service, monkeypatch):
    runner, probe = service
    _answers(monkeypatch, {"blank": EmptyMaterial})
    submit(runner.queue, b"blank")
    await drain(runner, probe)
    row, = store.list_entries(repo)
    assert row["state"] == "skipped" and "skipDetails" not in row
    assert store.entry(repo, row["id"])["skipDetails"] == [{"location": "正文", "reason": "empty", "attempts": 1}]


async def test_same_html_with_new_attachment_reopens_the_corresponding_position(repo, service, monkeypatch):
    from tests.test_knowledge_files import _picture

    runner, probe = service
    html = b'<p>intro</p><img src="p.png">'
    seen = Counter()

    async def answer(client, slot, fragment, context):
        key = fragment["location"]
        seen[key] += 1
        if fragment["image"] and seen[key] == 1:
            raise EmptyMaterial
        return {**worker.understand.extract(fragment), "summary": "说明"}

    async def combine(client, slot, fragments):
        return "合并说明"

    async def publish(width):
        queue = runner.queue
        job = queue.create("owner", "one", repo.head().revision)
        queue.upload(job, "owner", "page.html", html, web={"p.png": _picture(width=width)})
        queue.commit(job, "owner")
        await drain(runner, probe)
        row, = store.list_entries(repo)
        return store.entry(repo, row["id"])

    monkeypatch.setattr(worker.understand, "understand", answer)
    monkeypatch.setattr(worker.understand, "synthesize", combine)
    first = await publish(180)
    label, = first["skipped"]
    runner.vision.identities["visual"] = "visual-v2"
    runner = await _rescan(runner, probe)
    assert seen[label] == 1 and store.entry(repo, first["id"])["model"] == "visual-v2"
    second = await publish(182)
    assert first["digest"] == second["digest"] and first["relatedDigests"] != second["relatedDigests"]
    assert seen[label] == 2 and not second["skipped"]
