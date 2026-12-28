"""A newly unresolved position owns three attempts even when an earlier one has exhausted its own."""

from collections import Counter

import pytest

from tests.test_knowledge_batch import restart
from tests.test_knowledge_store import repo
from tests.test_knowledge_summary_queue import _waiting
from tests.test_knowledge_worker import service, submit, drain
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_files, knowledge_store as store, knowledge_worker as worker,
)
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


@pytest.fixture
def reads(service, monkeypatch):
    runner, _ = service
    _select(runner.vision, "low")
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    outcomes = {"blank": EmptyMaterial, "early": MissingSummary}
    counts = Counter()
    answer = worker.understand.understand

    async def read(client, slot, fragment, context):
        key = fragment["text"].strip()
        counts[key] += 1
        if issue := outcomes.get(key):
            raise issue()
        return await answer(client, slot, fragment, context)

    async def combine(client, slot, fragments):
        assert len(fragments) >= 2
        return "合并后的说明"

    monkeypatch.setattr(worker.understand, "understand", read)
    monkeypatch.setattr(worker.understand, "synthesize", combine)
    return counts, outcomes


async def _advance(service, count):
    runner, probe = service
    for _ in range(count):
        runner.retry_at = 0
        assert await runner.step(probe)


@pytest.mark.parametrize("rounds", [1, 2, 3])
@pytest.mark.parametrize("model", ["text-v1", "other"])
async def test_late_gap_counts_on_a_new_execution_or_reopened_draft(repo, service, reads, rounds, model):
    runner, probe = service
    counts, outcomes = reads
    submit(runner.queue, b"blank\nearly\nlater\nvalid")
    await _advance(service, 2 + rounds)
    assert counts == {"blank": 1, "early": rounds, "later": 1, "valid": 1}
    outcomes["later"] = MissingSummary
    runner.vision.identities["text"] = model
    _select(runner.vision, "high" if model == "text-v1" else "low")
    runner = restart(runner)
    await drain(runner, probe)
    assert counts == {"blank": 1, "early": 3, "later": 4, "valid": 2}
    pair, = repo.snapshot().knowledge.values()
    assert pair["model"] == model
    assert pair["skipDetails"] == [
        {"location": "正文 第 1 段", "reason": "empty", "attempts": 1},
        {"location": "正文 第 2 段", "reason": "missing", "attempts": 3},
        {"location": "正文 第 3 段", "reason": "missing", "attempts": 3},
    ]
    assert [p["location"] for p in pair["fragments"]] == ["正文 第 4 段"]


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("success", [2, 3])
async def test_late_gap_can_recover_without_another_valid_part(repo, service, reads, keep, success):
    runner, probe = service
    counts, outcomes = reads
    submit(runner.queue, b"early\nlater" + (b"\nvalid" if keep else b""))
    await _advance(service, 4)
    _select(runner.vision, "high")
    outcomes["later"] = MissingSummary
    await _advance(service, success - 1)
    assert not any(j.get("summaryWait") for j in runner.queue.status())
    outcomes.pop("later")
    runner = restart(runner)
    await drain(runner, probe)
    assert counts["early"] == 3 and counts["later"] == 1 + success
    assert counts["valid"] == (2 if keep else 0)
    pair, = repo.snapshot().knowledge.values()
    assert pair["fragments"][0]["location"] == "正文 第 2 段"
    assert pair["skipped"] == ["正文 第 1 段"]


async def test_resume_after_pause_then_switch_back_does_not_lose_or_duplicate_a_late_attempt(repo, service, reads):
    runner, probe = service
    counts, outcomes = reads
    submit(runner.queue, b"blank\nearly\nlater\nvalid")
    await _advance(service, 4)
    outcomes.update(later=MissingSummary, valid=worker._Pause)
    _select(runner.vision, "high")
    runner.retry_at = 0
    with pytest.raises(worker._Pause):
        await runner.step(probe)
    assert counts == {"blank": 1, "early": 3, "later": 2, "valid": 2}
    outcomes.pop("valid")
    _select(runner.vision, "low")
    runner = restart(runner)
    await _advance((runner, probe), 1)
    assert counts == {"blank": 1, "early": 3, "later": 2, "valid": 3}
    await drain(restart(runner), probe)
    assert counts == {"blank": 1, "early": 3, "later": 4, "valid": 3}
    pair, = repo.snapshot().knowledge.values()
    assert [item["attempts"] for item in pair["skipDetails"]] == [1, 3, 3]


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("late", [MissingSummary, EmptyMaterial])
async def test_reopened_mixed_draft_without_valid_content_waits_for_authorization(repo, service, reads,
                                                                                 replacement, late):
    runner, probe = service
    counts, outcomes = reads
    if replacement:
        submit(runner.queue, b"old")
        await drain(runner, probe)
    batch = submit(runner.queue, b"early\nlater")
    await _advance(service, 3 if replacement else 5)
    assert counts["early"] == 3 and counts["later"] == 1
    outcomes["later"] = late
    _select(runner.vision, "high")
    runner = restart(runner)
    await drain(runner, probe)
    assert counts["early"] == 3 and counts["later"] == (2 if late is EmptyMaterial else 4)
    job, wait = _waiting(runner.queue)
    assert wait["location"] == "正文 第 1 段" and job["batchId"] == batch
    assert runner.queue.batch_status(batch)[0]["status"] == "open"
    row, = store.list_entries(repo)
    assert row["state"] == ("ready" if replacement else "pending")
    assert store.original(repo, row["id"])[0] == (b"old" if replacement else b"early\nlater")
    revision = repo.head().revision
    current = counts.copy()
    outcomes.clear()
    _select(runner.vision, "low")
    runner = restart(runner)
    await drain(runner, probe)
    assert counts == current
    with pytest.raises(catalog.StaleRevision):
        runner.queue.control(job["id"], "", "retry", wait_id="expired", revision=revision)
    runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    await drain(restart(runner), probe)
    assert counts == current + Counter(early=1, later=1)
    assert runner.queue.batch_status(batch)[0]["status"] == "completed"
    pair, = repo.snapshot().knowledge.values()
    assert pair["state"] == "ready" and not pair.get("skipped")


async def test_split_retry_keeps_the_late_budget_and_does_not_replay_the_completed_sibling(repo, service, reads):
    runner, probe = service
    counts, outcomes = reads
    queue = runner.queue
    batch = queue.create("owner", "set", repo.head().revision)
    for name, data in (("a.txt", b"early\nlater"), ("b.txt", b"sibling")):
        queue.upload(batch, "owner", name, data)
    queue.commit(batch, "owner")
    await _advance(service, 5)
    assert counts["early"] == 2
    outcomes["later"] = MissingSummary
    _select(runner.vision, "high")
    runner = restart(runner)
    await drain(runner, probe)
    job, wait = _waiting(runner.queue)
    assert job["total"] == 1 and job["batchId"] == batch and wait["name"] == "a.txt"
    assert counts == {"early": 3, "later": 4, "sibling": 1}
    outcomes.clear()
    runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=repo.head().revision)
    await drain(restart(runner), probe)
    assert counts == {"early": 4, "later": 5, "sibling": 1}
    assert all(item["state"] == "ready" for item in store.list_entries(repo))


@pytest.mark.parametrize("attempts", [1, 2, 3])
async def test_isolated_frame_wait_has_its_real_count_and_requires_authorization(repo, service, reads,
                                                                                monkeypatch, attempts):
    runner, probe = service
    counts, _ = reads
    submit(runner.queue, b"source")
    with monkeypatch.context() as patch:
        async def isolated(*args, **kwargs):
            raise MissingSummary("图片 总览", terminal=True, attempts=attempts)

        patch.setattr(worker, "interpret", isolated)
        await drain(runner, probe)
    runner = restart(runner)
    job, = [j for j in runner.queue.status() if j.get("summaryWait")]
    wait = job["summaryWait"]
    assert wait["reason"] == "isolated" and wait["attempts"] == attempts
    revision = repo.head().revision
    assert runner.queue.waiting_original(job["id"], wait["id"], revision) == ("readme.txt", b"source")
    await drain(runner, probe)
    assert not counts
    runner.queue.control(job["id"], "", "retry", wait_id=wait["id"], revision=revision)
    await drain(restart(runner), probe)
    assert counts == {"source": 1}


async def test_old_interrupted_draft_with_short_count_gets_only_the_remaining_attempts(repo, service, reads):
    runner, probe = service
    counts, outcomes = reads
    submit(runner.queue, b"early\nlater\nvalid")
    await _advance(service, 4)
    outcomes["later"] = MissingSummary
    _select(runner.vision, "high")
    await _advance(service, 1)
    job = runner.queue.next_job()
    progress = runner.queue.read(job, 0)
    # Recreate the old completed draft that omitted the late position after one call.
    assert list(progress["attempts"].values()) == [3, 1]
    gaps = [{"location": k, "reason": "missing", "attempts": v} for k, v in progress["attempts"].items()]
    draft = {k: progress[k] for k in ("binding", "skipLayout", "fragments", "processor")}
    draft.update(state="ready", overview="有效说明", model=runner.vision.identities["text"], hasVisual=False,
                 skipped=list(progress["attempts"]), skipDetails=gaps)
    runner.queue.save(job, 0, draft, complete="等待发布")
    await drain(restart(runner), probe)
    assert counts == {"early": 3, "later": 4, "valid": 3}
    pair, = repo.snapshot().knowledge.values()
    assert [d["attempts"] for d in pair["skipDetails"]] == [3, 3]


def _old_schema(queue):
    # 0.22.0 has the same private checkpoints, without the separate position ledger.
    with queue._db() as db:
        db.execute("DROP TABLE deferred_positions")


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "upgrade"])
@pytest.mark.parametrize("rounds", [1, 2, 3])
@pytest.mark.parametrize("next_model", ["other", "third"])
async def test_retired_refresh_carries_only_unresolved_positions_and_counts(
        repo, service, reads, rounds, next_model, legacy):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    before = repo.head()
    original, = repo.snapshot().knowledge.values()
    counts.clear()
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    runner.vision.identities["text"] = "other"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await _advance(service, rounds)
    assert counts == {"blank": 1, "early": rounds, "valid": 1}
    if legacy:
        _old_schema(runner.queue)

    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "high")
    runner = restart(runner)
    await drain(runner, probe)
    assert repo.head() == before and not runner.queue.next_job()
    assert counts == {"blank": 1, "early": rounds, "valid": 1}
    assert list(repo.snapshot().knowledge.values()) == [original]

    runner.vision.identities["text"] = next_model
    _select(runner.vision, "low")
    runner = restart(runner)
    assert not await runner.step(probe)
    await drain(runner, probe)
    assert counts == {"blank": 1, "early": 3, "valid": 2}
    pair, = repo.snapshot().knowledge.values()
    assert pair["model"] == next_model
    assert pair["skipDetails"] == [
        {"location": "正文 第 1 段", "reason": "empty", "attempts": 1},
        {"location": "正文 第 2 段", "reason": "missing", "attempts": 3},
    ]
    assert [p["location"] for p in pair["fragments"]] == ["正文 第 3 段"]
    outcomes.clear()
    runner.queue.enqueue([pair["id"]], repo.head().revision, "reprocess")
    await drain(runner, probe)
    assert counts == {"blank": 2, "early": 4, "valid": 3}
    assert not next(iter(repo.snapshot().knowledge.values()))["skipped"]


@pytest.mark.parametrize("transition", ["approve", "reject", "reprocess", "replacement"])
async def test_retired_gaps_follow_review_but_not_a_new_authorization(repo, service, reads, transition):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    published, = repo.snapshot().knowledge.values()
    counts.clear()
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await _advance(service, 2)
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "low")
    await drain(restart(runner), probe)
    with runner.queue._db() as db:
        row, = db.execute("SELECT gaps FROM deferred_positions")
        assert all(term not in row[0] for term in ("blank", "early", "valid", "fragments", "summary", "approved"))
    runner = restart(runner)
    if transition == "replacement":
        outcomes.clear()
        submit(runner.queue, b"blank\nearly\nupdated")
    elif transition == "reprocess":
        outcomes.clear()
        runner.queue.enqueue([published["id"]], repo.head().revision, transition)
    else:
        runner.queue.enqueue([published["id"]], repo.head().revision, transition, fragment=2, kind="fact", fact=1)
    await drain(runner, probe)
    latest, = repo.snapshot().knowledge.values()
    assert latest["stamp"] != published["stamp"]
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    runner = restart(runner)
    assert not await runner.step(probe)
    await drain(runner, probe)
    if transition in ("replacement", "reprocess"):
        assert counts["blank"] == 3 and counts["early"] == 4
    else:
        assert counts == {"blank": 1, "early": 3, "valid": 2}


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "upgrade"])
async def test_retired_gaps_survive_mixed_activation(repo, service, reads, legacy):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid", "gaps.txt")
    await drain(runner, probe)
    original, = repo.snapshot().knowledge.values()
    issued = store.entry(repo, original["id"])
    runner.vision.identities["text"] = "other"
    _select(runner.vision, "low")
    submit(runner.queue, b"single", "sibling.txt")
    await _advance(service, 4)
    assert {x["model"] for x in repo.snapshot().knowledge.values()} == {"text-v1", "other"}
    counts.clear()
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    ids = [original["id"], next(p["id"] for p in repo.snapshot().knowledge.values() if p["name"] == "sibling.txt")]
    runner.queue.enqueue(ids, repo.head().revision)
    await _advance(service, 2)
    if legacy:
        _old_schema(runner.queue)
    before = repo.head()
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "low")
    await drain(restart(runner), probe)
    assert repo.head().active == before.active + 1
    assert store.entry(repo, original["id"])["stamp"] == issued["stamp"]
    assert original in repo.snapshot().knowledge.values()
    assert {x["model"] for x in repo.snapshot().knowledge.values()} == {"text-v1"}
    runner.vision.identities["text"] = "other"
    _select(runner.vision, "low")
    runner = restart(runner)
    assert not await runner.step(probe)
    await drain(runner, probe)
    assert counts == {"blank": 1, "early": 3, "valid": 2, "single": 2}


@pytest.mark.parametrize("rounds", [1, 2, 3])
@pytest.mark.parametrize("review", ["approve", "reject", "revoke"])
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "upgrade"])
async def test_review_wins_before_retiring_the_backfill(repo, service, reads, rounds, review, legacy):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    original, = repo.snapshot().knowledge.values()
    owner = original["id"]
    if review == "revoke":
        runner.queue.enqueue([owner], repo.head().revision, "approve", fragment=2, kind="fact", fact=1)
        await drain(runner, probe)
    before = store.entry(repo, owner)
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    counts.clear()
    runner.vision.identities["text"] = "other"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await _advance(service, rounds)
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "high")
    runner.queue.enqueue([owner], repo.head().revision, review, fragment=2, kind="fact", fact=1)
    if legacy:
        _old_schema(runner.queue)
    runner = restart(runner)
    assert runner.queue.next_job()["action"] == review
    await drain(runner, probe)
    assert before["stamp"] != store.entry(repo, owner)["stamp"]
    assert counts == {"blank": 1, "early": rounds, "valid": 1}
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    runner = restart(runner)
    assert not await runner.step(probe)
    await drain(runner, probe)
    assert counts == {"blank": 1, "early": 3, "valid": 2}
    assert [g["attempts"] for g in store.entry(repo, owner)["skipDetails"]] == [1, 3]


@pytest.mark.parametrize("review", [False, True])
async def test_success_clears_a_saved_gap_before_a_new_model_observes_a_different_failure(
        repo, service, reads, review):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"early\nvalid")
    await drain(runner, probe)
    old, = repo.snapshot().knowledge.values()
    counts.clear()
    for model, rounds in (("other", 2), ("other", 1)):
        if rounds == 2:
            outcomes["early"] = MissingSummary
        else:
            outcomes.clear()
        runner.vision.identities["text"] = model
        _select(runner.vision, "low")
        assert not await runner.step(probe)
        await _advance((runner, probe), rounds)
        runner.vision.identities["text"] = "text-v1"
        _select(runner.vision, "low")
        if review and rounds == 1:
            runner.queue.enqueue([old["id"]], repo.head().revision, "approve", fragment=1, kind="fact", fact=1)
        runner = restart(runner)
        await drain(runner, probe)
    assert counts == {"early": 3, "valid": 2}
    outcomes["early"] = MissingSummary
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    assert await runner.step(probe)
    outcomes.clear()
    await drain(runner, probe)
    assert counts == {"early": 5, "valid": 3}
    assert not store.entry(repo, old["id"])["skipped"]


@pytest.mark.parametrize("interrupt", [False, True])
async def test_position_updates_follow_claim_and_checkpoint_transaction(repo, service, reads, interrupt):
    import sqlite3

    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    counts.clear()
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await _advance(service, 2)
    old = runner.queue
    job = old.next_job()
    item = job["items"][0]
    previous = old.read(job, 0)
    gaps = old.positions(item)
    assert [r["attempts"] for r in gaps["skipDetails"]] == [1, 2]
    if interrupt:
        with old._db() as db:
            db.execute("""CREATE TRIGGER fail_after_clear AFTER DELETE ON deferred_positions
                          BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            old.save(job, 0, {"state": "ready"}, complete="done", positions={})
        with old._db() as db:
            db.execute("DROP TRIGGER fail_after_clear")
    runner = restart(runner)
    assert runner.queue.next_job()["done"] == 0
    old.save(job, 0, {"state": "skipped"}, complete="late", positions={})
    assert runner.queue.read(job, 0) == previous and runner.queue.positions(item) == gaps
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "low")
    await drain(runner, probe)
    # Reverting before the first read must not erase an earlier position decision.
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "low")
    await drain(runner, probe)
    assert runner.queue.positions(item) == gaps
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await drain(runner, probe)
    assert counts == {"blank": 1, "early": 3, "valid": 2}
