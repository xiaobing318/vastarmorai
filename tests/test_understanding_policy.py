"""Completed copies, in-flight checkpoints and legacy effort-bound hashes have different lifetimes."""

from hashlib import sha256

import pytest

from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import _KEY, _publish, _request, repo
from tests.test_knowledge_worker import drain, service, submit
from tests.test_official_store import _copy, _install
from tests.test_official_understanding import worker
from vastarmorai_service_manager.materials_sync import (
    knowledge_store as store, knowledge_worker as manual, official_understanding as official, reasoning_policy,
)


def _select(vision, level):
    # These tests isolate identity changes and cursor reuse with one advertised level per worker.
    vision.levels = (level,)
    vision.level = level
    vision.execution = reasoning_policy.execution(vision.identities, level)


@pytest.mark.parametrize("old_level", ["", "medium", "xhigh"])
async def test_completed_legacy_copies_survive_a_different_set_of_choices(repo, service, worker, old_level):
    runner, probe = service
    engine, _ = worker
    vision = runner.vision
    _select(vision, "low")
    # Recreate the 0.20 hashes without relying on the compatibility lookup.
    old = {mode: sha256(f"{base}:reasoning:{old_level}".encode()).hexdigest()
           for mode, base in vision.identities.items()}
    entries = []
    for index, (name, visual) in enumerate((("中文.txt", False), ("sheet.csv", False),
                                            ("photo.png", True), ("图表.xlsx", True)), 1):
        model = old["visual" if visual else "text"]
        copy = _request(repo, identifier=f"{index:032x}")
        copy.update(name=name, hasVisual=visual, model=model, processor=manual._processor(name, model))
        entries.append(copy)
    _publish(repo, *entries)
    _install(repo, _copy(repo, processor=official._processor(old)))
    before = repo.head()
    official.request(engine.scheduler, before.revision)
    assert not await engine.step(probe)
    assert not await runner.step(probe)
    assert not runner.queue.next_job()
    assert repo.head() == before

    # A genuine projector change only invalidates the two entries with visual material.
    vision.identities["visual"] += "-new"
    _select(vision, "low")
    assert not await runner.step(probe)
    assert {item["name"] for item in runner.queue.next_job()["items"]} == {"photo.png", "图表.xlsx"}
    assert await engine.step(probe)


async def test_manual_staged_pages_require_same_execution_but_ready_pages_survive(repo, service, monkeypatch):
    runner, probe = service
    vision = runner.vision
    levels = []
    answer = manual.understand.understand

    async def record(*args, **kwargs):
        levels.append(vision.level)
        return await answer(*args, **kwargs)

    monkeypatch.setattr(manual.understand, "understand", record)
    _select(vision, "low")
    submit(runner.queue)
    for _ in range(3):
        assert await runner.step(probe)
    assert levels == ["low"] and runner.queue.next_job()["done"] == 1
    _select(vision, "high")
    assert await runner.step(probe)
    assert runner.queue.next_job()["done"] == 0
    await drain(runner, probe)
    entry, = store.list_entries(repo)
    assert levels == ["low", "high"]
    assert entry["processor"] == entry["model"] == vision.identities["text"]
    assert entry["reasoningEffort"] == "high" and entry["executionProcessor"] == vision.execution["text"]

    _select(vision, "low")
    restarted = manual.KnowledgeWorker(vision)
    assert not await restarted.step(probe)
    assert not runner.queue.next_job()
    assert store.list_entries(repo) == [entry]
    runner.queue.enqueue([entry["id"]], repo.head().revision, "reprocess")
    await drain(restarted, probe)
    fresh = store.entry(repo, entry["id"])
    assert fresh["reasoningEffort"] == "low" and fresh["executionProcessor"] == vision.execution["text"]
    assert fresh["processor"] == entry["processor"]
    assert levels == ["low", "high", "low"]


async def test_partial_visual_copy_tracks_text_effort_until_a_projector_is_loaded(repo, service, monkeypatch):
    runner, probe = service
    vision = runner.vision
    vision.identities["visual"] = ""
    _select(vision, "low")
    async def combine(client, slot, fragments):
        return "图文说明"

    monkeypatch.setattr(manual.understand, "synthesize", combine)
    uid = runner.queue.create("owner", "one", repo.head().revision)
    runner.queue.upload(uid, "owner", "场景.html", b'<p>info</p><img src="image.png">', web={"image.png": _picture()})
    runner.queue.commit(uid, "owner")
    await drain(runner, probe)
    partial, = store.list_entries(repo)
    assert partial["state"] == "partial" and partial["executionProcessor"] == vision.execution["text"]
    assert not runner.queue.next_job()
    _select(vision, "high")
    assert not await runner.step(probe)
    await drain(runner, probe)
    newer, = store.list_entries(repo)
    assert newer["state"] == "partial" and newer["reasoningEffort"] == "high"
    assert newer["processor"] == partial["processor"]
    assert not runner.queue.next_job()
    vision.identities["visual"] = "projector"
    _select(vision, "high")
    assert not await runner.step(probe)
    await drain(runner, probe)
    ready, = store.list_entries(repo)
    assert ready["state"] == "ready" and ready["processor"] == "projector"
    assert ready["executionProcessor"] == vision.execution["visual"]


@pytest.mark.parametrize("restart", [False, True])
async def test_official_unpublished_copy_cannot_mix_levels(repo, worker, monkeypatch, restart):
    engine, probe = worker
    vision = engine.vision
    answer = manual.understand.understand
    levels = []

    async def record(*args, **kwargs):
        levels.append(vision.level)
        return await answer(*args, **kwargs)

    monkeypatch.setattr(manual.understand, "understand", record)
    _select(vision, "high")
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe)
    assert engine.batch[_KEY]["reasoningEffort"] == "high"
    if restart:
        engine = official.OfficialWorker(vision)
    _select(vision, "low")
    assert await engine.step(probe)
    assert not repo.snapshot().official
    assert await engine.step(probe)
    copy = repo.sources()[_KEY]["understanding"]
    assert copy["processor"] == official._processor(vision.identities)
    assert copy["executionProcessor"] == official._processor(vision.execution)
    assert copy["reasoningEffort"] == "low" and levels == ["high", "low"]
    _select(vision, "high")
    official.request(engine.scheduler, repo.head().revision)
    assert not await engine.step(probe)
    assert repo.sources()[_KEY]["understanding"] == copy


@pytest.mark.parametrize("state", ["partial", "missing"])
async def test_official_incomplete_copies_retry_once_per_new_effective_level(repo, worker, state):
    engine, probe = worker
    vision = engine.vision
    _select(vision, "low")
    copy = _copy(repo, processor=official._processor(vision.identities), state=state)
    copy.update(executionProcessor=official._processor(vision.execution), reasoningEffort="low")
    _install(repo, copy)
    official.enable(engine.scheduler, repo.head().epoch)
    assert not await engine.step(probe)
    _select(vision, "high")
    assert await engine.step(probe) and await engine.step(probe)
    assert repo.sources()[_KEY]["understanding"]["reasoningEffort"] == "high"
    assert not await engine.step(probe)
