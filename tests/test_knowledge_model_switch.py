"""An automatic reading may return to the model that issued the current copy."""

import asyncio
from collections import deque

import pytest

from tests.test_knowledge_batch import restart
from tests.test_knowledge_files import _picture
from tests.test_knowledge_retained import _controlled
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import drain, service, submit
from vastarmorai_service_manager.materials_sync import knowledge_store as store, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.vision import _Pause


async def _publish_pair(runner, probe, monkeypatch):
    queue = runner.queue
    uid = queue.create("owner", "one", runner.repository.head().revision)
    for name in ("first.txt", "second.txt"):
        queue.upload(uid, "owner", name, name.encode())
    queue.commit(uid, "owner")
    await drain(runner, probe)
    calls = []
    original = worker.understand.understand

    async def counted(client, slot, fragment, context):
        calls.append((runner.vision.identities["text"], fragment["text"]))
        return await original(client, slot, fragment, context)

    monkeypatch.setattr(worker.understand, "understand", counted)
    return calls


def _issued(repo):
    return {row["name"]: store.entry(repo, row["id"]) for row in store.list_entries(repo)}


@pytest.mark.parametrize("completed", [0, 1, 2])
@pytest.mark.parametrize("reboot", [False, True])
async def test_backfill_returns_to_published_model(service, repo, monkeypatch, completed, reboot):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    original = _issued(repo)
    before = repo.head()
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    for _ in range(completed):
        assert await runner.step(probe)
    assert len(calls) == completed and repo.head() == before
    runner.vision.identities["text"] = "text-v1"
    if reboot:
        runner = restart(runner)
    await drain(runner, probe)
    assert len(calls) == completed
    assert repo.head() == before and _issued(repo) == original
    assert not repo.knowledge_receipts()
    with runner.queue._db() as db:
        assert not db.execute("SELECT 1 FROM job_intents").fetchone()
    assert not runner.queue.next_job()
    assert all(task["status"] == "completed" for task in runner.queue.status())

    # A future switch still needs the other processor, even without a restart.
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    await drain(runner, probe)
    assert len(calls) == completed + 2
    assert {r["model"] for r in _issued(repo).values()} == {"other"}
    assert repo.head().active == before.active + 1


@pytest.mark.parametrize("next_model", ["other", "third"])
async def test_backfill_rechecks_every_member_at_commit(service, repo, monkeypatch, next_model):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    original = repo.head()
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    assert await runner.step(probe)
    runner.vision.identities["text"] = "text-v1"
    assert await runner.step(probe)
    assert len(calls) == 1 and repo.head() == original
    assert runner.queue.next_job()["done"] == 2
    runner.vision.identities["text"] = next_model
    await drain(restart(runner), probe)
    assert {r["model"] for r in _issued(repo).values()} == {next_model}
    assert repo.head().active == original.active + 1
    assert sorted(text for model, text in calls if model == next_model) == ["first.txt", "second.txt"]


async def test_only_missing_items_are_rebuilt_and_manual_requests_still_run(service, repo, monkeypatch):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    old = _issued(repo)
    first, second = (old[name]["id"] for name in ("first.txt", "second.txt"))
    runner.vision.identities["text"] = "other"
    runner.queue.enqueue([first], repo.head().revision, "reprocess")
    assert await runner.step(probe) and await runner.step(probe)
    middle = _issued(repo)
    assert middle["first.txt"]["model"] == "other"
    assert middle["second.txt"]["stamp"] == old["second.txt"]["stamp"]
    runner.vision.identities["text"] = "text-v1"
    runner.queue.enqueue([first, second], repo.head().revision)
    await drain(runner, probe)
    assert calls == [("other", "first.txt"), ("text-v1", "first.txt")]
    assert _issued(repo)["second.txt"]["stamp"] == old["second.txt"]["stamp"]
    for action, extra in (("reprocess", {}), ("enrich", {"retryReading": 1})):
        runner.queue.enqueue([second], repo.head().revision, action, **extra)
        await drain(runner, probe)
    assert calls[2:] == [("text-v1", "second.txt")] * 2


@pytest.mark.parametrize("limit", ["blocked", "unknown"])
async def test_new_frame_hold_survives_return_to_original_model(service, repo, monkeypatch, limit):
    runner, probe = service
    replies = deque(["allowed", limit, "allowed"])
    _controlled(monkeypatch, replies)
    submit(runner.queue, _picture(), "original.png")
    await drain(runner, probe)
    old = _issued(repo)["original.png"]
    assert old["fragments"][0]["safety"] == "allowed"
    runner.vision.identities["visual"] = "other"
    assert not await runner.step(probe)
    assert await runner.step(probe)
    assert _issued(repo)["original.png"]["stamp"] == old["stamp"]
    runner.vision.identities["visual"] = "visual-v1"
    await drain(restart(runner), probe)
    current = _issued(repo)["original.png"]
    assert current["model"] == old["model"]
    assert current["fragments"][0]["safety"] == limit
    assert not current["fragments"][0]["facts"]


async def test_ready_sibling_across_a_gap_survives_another_model_switch(service, repo, monkeypatch):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    before = repo.head()
    runner.vision.parallelism = 2
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    job = runner.queue.next_job()
    later_done = asyncio.Event()
    loop = asyncio.get_running_loop()
    save = runner.queue.save
    understand = worker.understand.understand

    def observe(job, index, value, **kwargs):
        save(job, index, value, **kwargs)
        if index == 1 and kwargs.get("complete"):
            loop.call_soon_threadsafe(later_done.set)

    async def interrupted(client, slot, fragment, context):
        if fragment["text"] == job["items"][0]["name"]:
            await later_done.wait()
            raise _Pause
        return await understand(client, slot, fragment, context)

    with monkeypatch.context() as patch:
        patch.setattr(runner.queue, "save", observe)
        patch.setattr(worker.understand, "understand", interrupted)
        async with asyncio.timeout(5):
            with pytest.raises(_Pause):
                await runner.step(probe)
    assert runner.queue.next_job()["done"] == 0 and len(calls) == 1
    runner.vision.identities["text"] = "text-v1"
    resumed = restart(runner)
    assert await resumed.step(probe)
    assert resumed.queue.next_job()["done"] == 2 and len(calls) == 1
    assert repo.head() == before
    resumed.vision.identities["text"] = "other"
    assert await resumed.step(probe)
    assert resumed.queue.next_job()["done"] == 0
    saved = resumed.queue.read(job, 0)
    # A response from the old lease cannot close a reopened gap.
    save(job, 0, {"state": "skipped"}, complete="late")
    assert resumed.queue.read(job, 0) == saved
    await drain(resumed, probe)
    assert sorted(calls) == [("other", "first.txt"), ("other", "second.txt")]
    assert repo.head().active == before.active + 1


async def test_withdrawal_preempts_reuse_and_invalidates_the_claim(service, repo, monkeypatch):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    before = repo.head()
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    assert await runner.step(probe)
    job = runner.queue.next_job()
    runner.vision.identities["text"] = "text-v1"
    assert await runner.step(probe)
    owner = job["items"][1]["id"]
    runner.queue.enqueue([owner], before.revision, "withdraw")
    assert runner.queue.cancelled(job)
    await drain(runner, probe)
    assert len(calls) == 1 and repo.head().active == before.active
    assert repo.head().epoch == before.epoch + 1
    assert store.entry(repo, owner)["restriction"]
    assert not runner.queue.next_job()


@pytest.mark.parametrize("pause_before_commit", [False, True])
async def test_generation_change_pauses_reuse_without_losing_a_claim(
        service, repo, monkeypatch, pause_before_commit):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    before = repo.head()
    runner.vision.identities["text"] = "other"
    assert not await runner.step(probe)
    runner.vision.identities["text"] = "text-v1"
    if pause_before_commit:
        assert await runner.step(probe) and await runner.step(probe)
    with monkeypatch.context() as patch:
        patch.setattr(runner.vision, "current", lambda *_: False)
        with pytest.raises(_Pause):
            await runner.step(probe)
    assert runner.queue.next_job()["done"] == (2 if pause_before_commit else 0)
    await drain(restart(runner), probe)
    assert repo.head() == before and not calls


async def test_an_already_published_switch_never_recovers_a_historical_copy(service, repo, monkeypatch):
    runner, probe = service
    calls = await _publish_pair(runner, probe, monkeypatch)
    before = repo.head()
    for model in ("other", "text-v1"):
        runner.vision.identities["text"] = model
        assert not await runner.step(probe)
        await drain(runner, probe)
        assert {r["model"] for r in _issued(repo).values()} == {model}
        assert sorted(text for name, text in calls if name == model) == ["first.txt", "second.txt"]
    assert repo.head().active == before.active + 2


@pytest.mark.parametrize("limit", ["blocked", "unknown"])
async def test_published_hold_is_sufficient_for_an_unchanged_original(service, repo, monkeypatch, limit):
    runner, probe = service
    replies = deque([limit, "allowed"])
    _controlled(monkeypatch, replies)
    submit(runner.queue, _picture(), "original.png")
    await drain(runner, probe)
    old, before = _issued(repo), repo.head()
    assert old["original.png"]["fragments"][0]["safety"] == limit
    runner.vision.identities["visual"] = "other"
    assert not await runner.step(probe)
    assert await runner.step(probe)
    runner.vision.identities["visual"] = "visual-v1"
    await drain(restart(runner), probe)
    assert not replies and repo.head() == before and _issued(repo) == old
    assert not runner.queue.next_job()
