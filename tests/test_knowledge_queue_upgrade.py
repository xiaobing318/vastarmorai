"""Resume the existing 0.22.0 intake schema, including overlapping failed and unfinished automatic jobs."""

from collections import Counter

import pytest

from tests.test_knowledge_batch import restart
from tests.test_knowledge_late_gaps import _advance, _old_schema, reads
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import service, submit, drain
from tests.test_understanding_policy import _select
from vastarmorai_service_manager.materials_sync import knowledge_projection, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


@pytest.mark.parametrize("condition", [
    "interrupted", "binding", "digest", "attachments", "layout", "inactive", "unchanged",
    "reprocess", "retryReading", "replacement", "batch",
])
async def test_old_positions_are_imported_once_only_for_matching_automatic_work(
        repo, service, reads, monkeypatch, condition):
    import sqlite3

    runner, probe = service
    _, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    await _advance(service, 3)
    queue = runner.queue
    job = queue.next_job()
    item = job["items"][0]
    expected = queue.positions(item)
    assert job["done"] == 1 and [d["attempts"] for d in expected["skipDetails"]] == [1, 3]
    _old_schema(queue)
    uid = job["id"]
    updates = {
        "binding": "UPDATE pieces SET checkpoint=json_remove(checkpoint,'$.binding') WHERE job=?",
        "digest": "UPDATE pieces SET item=json_set(item,'$.expected','changed') WHERE job=?",
        "attachments": "UPDATE pieces SET item=json_set(item,'$.relatedDigests',json_array('new')) WHERE job=?",
        "layout": "UPDATE pieces SET checkpoint=json_remove(checkpoint,'$.skipLayout') WHERE job=?",
        "inactive": "UPDATE jobs SET status='cancelled' WHERE id=?",
        "unchanged": "UPDATE pieces SET changed=0 WHERE job=?",
        "reprocess": "UPDATE jobs SET action='reprocess' WHERE id=?",
        "retryReading": "UPDATE jobs SET args=json_set(args,'$.retryReading',1) WHERE id=?",
        "replacement": "UPDATE jobs SET args=json_set(args,'$.replacement',1) WHERE id=?",
    }
    with queue._db() as db:
        if condition == "batch":
            db.execute("INSERT INTO batches VALUES('b','owner','one','open','revision',1,0,'')")
            db.execute("INSERT INTO batch_jobs VALUES(?,'b')", (uid,))
        elif condition in updates:
            db.execute(updates[condition], (uid,))
        else:
            db.execute("UPDATE jobs SET status='paused' WHERE id=?", (uid,))
    new = restart(runner).queue
    if condition != "interrupted":
        with new._db() as db:
            assert not db.execute("SELECT 1 FROM deferred_positions").fetchone()
        return

    def interrupt(_):
        raise sqlite3.OperationalError("interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(worker.knowledge_projection, "deferred_positions", interrupt)
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            new.status()
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='deferred_positions'").fetchone()
    assert new.positions(item) == expected
    with new._db() as db:
        db.execute("DELETE FROM deferred_positions")
    assert restart(runner).queue.positions(item) is None


@pytest.mark.parametrize("rounds", [0, 2, 3])
@pytest.mark.parametrize("review", [False, True])
async def test_upgrade_uses_latest_checkpoint_even_when_it_resolved_older_gaps(repo, service, reads, rounds, review):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"blank\nearly\nvalid")
    await drain(runner, probe)
    original, = repo.snapshot().knowledge.values()
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    outcomes["early"] = MissingSummary
    await _advance(service, 1 if rounds else 2)
    outcomes["early"] = RuntimeError
    await _advance(service, 3)
    assert not runner.queue.next_job()
    # The old worker could start a new automatic task after an unrelated model error.
    with runner.queue._db() as db:
        db.execute("DELETE FROM deferred_positions")
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    outcomes.clear()
    if rounds:
        outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    await _advance(service, rounds or 1)
    if review:
        runner.queue.enqueue([original["id"]], repo.head().revision, "reject", fragment=2, kind="fact", fact=1)
    _old_schema(runner.queue)
    with runner.queue._db() as db:
        # A timestamp tie must not let the earlier job win.
        if review:
            assert db.execute("UPDATE jobs SET updated=1 WHERE action='enrich' "
                              "AND status IN ('running','failed')").rowcount == 2
    runner.vision.identities["text"] = "text-v1"
    _select(runner.vision, "low")
    runner = restart(runner)
    counts.clear()
    await drain(runner, probe)
    assert not counts
    runner.vision.identities["text"] = "fourth"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    if not rounds:
        outcomes["early"] = MissingSummary
        await _advance((runner, probe), 1)
        outcomes.clear()
    await drain(runner, probe)
    if rounds:
        # Both old jobs made real requests. The three-attempt cap applies across them.
        assert counts == Counter(valid=1)
    else:
        assert counts == {"blank": 1, "early": 2, "valid": 1}


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("when", ["before", "after", "retired", "direct", "resume", "approve"])
async def test_unread_gaps_and_retried_older_jobs_never_erase_progress(repo, service, reads, partial, when):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"valid\nblank\nearly")
    await drain(runner, probe)
    original, = repo.snapshot().knowledge.values()
    runner.vision.identities["text"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    outcomes["early"] = MissingSummary
    if partial:
        outcomes["blank"] = EmptyMaterial
    await _advance(service, 2 if partial else 1)
    outcomes["early"] = RuntimeError
    await _advance(service, 3)
    old, = [j["id"] for j in runner.queue.status() if j["status"] == "failed"]
    with runner.queue._db() as db:
        db.execute("DELETE FROM deferred_positions")
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    assert not await runner.step(probe)
    outcomes.update(blank=EmptyMaterial, early=MissingSummary)
    if partial:
        outcomes["blank"] = worker._Pause
        runner.retry_at = 0
        with pytest.raises(worker._Pause):
            await runner.step(probe)
        outcomes["blank"] = EmptyMaterial
    else:
        await _advance(service, 3)
    if when == "before":
        runner.queue.control(old, "", "retry")
    if when == "approve":
        runner.queue.enqueue([original["id"]], repo.head().revision, "approve", fragment=0, kind="fact", fact=1)
    _old_schema(runner.queue)
    runner = restart(runner)
    if when == "after":
        runner.queue.control(old, "", "retry")
    if when != "resume":
        runner.vision.identities["text"] = "text-v1"
        _select(runner.vision, "low")
    counts.clear()
    await drain(runner, probe)
    if when == "retired":
        runner.queue.control(old, "", "retry")
        await drain(runner, probe)
    if when != "resume":
        assert not counts
        runner.vision.identities["text"] = "fourth"
        _select(runner.vision, "low")
        assert not await runner.step(probe)
        await drain(runner, probe)
    assert counts == Counter(valid=int(when != "resume"), early=int(partial))


@pytest.mark.parametrize("first", [1, 2])
@pytest.mark.parametrize("resume", [False, True])
async def test_upgrade_counts_independent_sent_requests_only_once(repo, service, reads, first, resume):
    runner, probe = service
    counts, outcomes = reads
    outcomes.clear()
    submit(runner.queue, b"valid\nblank\nearly")
    await drain(runner, probe)
    counts.clear()
    for model, rounds in (("second", first), ("third", 1)):
        runner.vision.identities["text"] = model
        _select(runner.vision, "low")
        assert not await runner.step(probe)
        outcomes.update(blank=EmptyMaterial if model == "second" else MissingSummary, early=MissingSummary)
        await _advance(service, rounds)
        if model == "second":
            job = runner.queue.next_job()
            for _ in range(3):
                runner.queue.failure(job, "ordinary failure", "failed-policy")
            with runner.queue._db() as db:
                db.execute("DELETE FROM deferred_positions")
    assert counts == {"valid": 2, "blank": 2, "early": first + 1}
    _old_schema(runner.queue)
    if not resume:
        runner.vision.identities["text"] = "text-v1"
        _select(runner.vision, "low")
        runner = restart(runner)
        await drain(runner, probe)
        runner.vision.identities["text"] = "fourth"
        _select(runner.vision, "low")
        assert not await runner.step(probe)
    runner = restart(runner)
    await drain(runner, probe)
    assert counts == {"valid": 2 if resume else 3, "blank": 2, "early": 3}
    assert [d["attempts"] for d in next(iter(repo.snapshot().knowledge.values()))["skipDetails"]] == [1, 3]


@pytest.mark.parametrize("old,new,expected", [(0, 1, 1), (2, 0, 1), (1, 1, 2), (2, 1, 3)])
def test_old_picture_attempts_only_count_the_same_input(old, new, expected):
    def draft(attempts):
        return {"layout": [{"location": "page"}], "skipLayout": "a" * 64,
                "attempts": {"page": attempts or 1}, "imageAttempts": {"page": attempts}, "fragments": []}

    prior = knowledge_projection.deferred_positions(draft(old))
    current = knowledge_projection.merge_positions(prior, draft(new))
    assert current["skipDetails"] == [{"location": "page", "reason": "missing", "attempts": expected}]
    assert current["imageAttempts"] == ({} if expected == 3 else {"page": expected if new else 0})


@pytest.mark.parametrize("kind,prior", [
    *[(kind, n) for kind in ("png", "pdf", "footer", "caption") for n in ("empty", 1, 2)
      if n != "empty" or kind != "png"],
    *[(kind, n) for kind in ("confirm", "succeed", "missing") for n in (1, 2)],
])
@pytest.mark.parametrize("path", ["direct", "return", "pause", "publish"])
async def test_upgrade_accounts_for_only_actual_image_requests(repo, service, monkeypatch, path, kind, prior):
    from tests.test_knowledge_files import _pdf, _picture
    from tests.test_knowledge_projection import _EXTRA, _PAGE

    pytest.importorskip("PySide6.QtPdf")
    runner, ready = service
    rounds = 1 if prior == "empty" else prior
    page = _PAGE.split(b" BT ")[0] if kind == "pdf" else _PAGE
    data = _picture() if kind == "png" else _pdf([_EXTRA, page])
    name = "样本.png" if kind == "png" else "位置.pdf"
    sent, confirmations, first = [], [], []

    async def reply(client, slot, fragment, context):
        model = runner.vision.identities["visual"]
        if fragment["location"] == "PDF 第 1 页":
            first.append(model)
        if kind == "png" or fragment["location"] == "PDF 第 2 页":
            if model == "confirm":
                confirmations.append(model)
                raise EmptyMaterial
            if not fragment["image"] and kind in ("succeed", "missing"):
                raise MissingSummary(fragment["location"])
            if not fragment["image"] and kind != "caption":
                raise EmptyMaterial
            if model and model != "visual-v1":
                sent.append(model)
                if prior == "empty" and model == "second":
                    raise EmptyMaterial
                if model != "last" or kind != "succeed":
                    raise MissingSummary(fragment["location"])
        return {**worker.understand.extract(fragment), "summary": "柱状图"}

    async def combine(client, slot, fragments):
        return "设备资料"

    monkeypatch.setattr(worker.understand, "understand", reply)
    monkeypatch.setattr(worker.understand, "synthesize", combine)
    _select(runner.vision, "low")
    submit(runner.queue, data, name)
    await drain(runner, ready)
    runner.vision.identities["visual"] = "second"
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    await _advance((runner, ready), rounds)
    assert sent == ["second"] * rounds
    job = runner.queue.next_job()
    for _ in range(3):
        runner.queue.failure(job, "ordinary failure", "failed-policy")
    with runner.queue._db() as db:
        db.execute("DELETE FROM deferred_positions")
    runner.vision.identities["visual"] = "confirm" if kind == "confirm" else ""
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    await _advance((runner, ready), 3 if kind in ("succeed", "missing") else 1)
    if path == "pause":
        runner.queue.control(runner.queue.next_job()["id"], "", "pause")
    assert sent == ["second"] * rounds
    first.clear()
    _old_schema(runner.queue)
    runner = restart(runner)
    if path == "pause":
        paused, = [j for j in runner.queue.status() if j["status"] == "paused"]
        runner.queue.control(paused["id"], "", "resume")
    if path != "direct":
        if path != "publish":
            runner.vision.identities["visual"] = "visual-v1"
        _select(runner.vision, "low")
        await drain(runner, ready)
        assert sent == ["second"] * rounds
    runner.vision.identities["visual"] = "last"
    _select(runner.vision, "low")
    runner = restart(runner)
    for _ in range(2):
        await drain(runner, ready)
    if path == "publish" and kind != "png" and (kind != "caption" or prior != "empty"):
        assert first == ["last"]
    if kind == "confirm":
        result, = repo.snapshot().knowledge.values()
        assert result["skipDetails"] == [{"location": "PDF 第 2 页", "reason": "empty", "attempts": rounds + 1}]
        assert confirmations == ["confirm"] and sent == ["second"] * rounds
        return
    if kind == "succeed":
        result, = repo.snapshot().knowledge.values()
        assert len(result["fragments"]) == 2 and not result["skipped"]
        assert sent == ["second"] * rounds + ["last"]
        return
    remaining = 0 if prior == "empty" else 3 - rounds
    assert sent == ["second"] * rounds + ["last"] * remaining


@pytest.mark.parametrize("rounds", [1, 2])
@pytest.mark.parametrize("path", ["direct", "return", "pause", "publish"])
async def test_upgrade_accounts_for_text_confirmed_empty_without_charging_the_image(
        repo, service, monkeypatch, rounds, path):
    from tests.test_knowledge_files import _pdf
    from tests.test_knowledge_projection import _EXTRA, _PAGE
    from vastarmorai_service_manager.materials_sync import knowledge_store

    pytest.importorskip("PySide6.QtPdf")
    runner, ready = service
    first, inputs = [], []

    async def reply(client, slot, fragment, context):
        if fragment["location"] == "PDF 第 1 页":
            first.append(runner.vision.identities["visual"])
        else:
            inputs.append((fragment["text"], bool(fragment["image"])))
            if not fragment["image"]:
                if runner.vision.identities["text"] == "third":
                    raise EmptyMaterial
                raise MissingSummary(fragment["location"])
        return {**worker.understand.extract(fragment), "summary": "柱状图"}

    async def combine(client, slot, fragments):
        return "资料"

    monkeypatch.setattr(worker.understand, "understand", reply)
    monkeypatch.setattr(worker.understand, "synthesize", combine)
    _select(runner.vision, "low")
    submit(runner.queue, _pdf([_EXTRA, _PAGE]), "文字和图.pdf")
    await drain(runner, ready)
    runner.vision.identities.update(text="second", visual="")
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    await _advance(service, rounds)
    job = runner.queue.next_job()
    for _ in range(3):
        runner.queue.failure(job, "ordinary failure", "failed-policy")
    with runner.queue._db() as db:
        db.execute("DELETE FROM deferred_positions")
    runner.vision.identities["text"] = "third"
    _select(runner.vision, "low")
    assert not await runner.step(ready)
    await _advance(service, 1)
    if path == "pause":
        runner.queue.control(runner.queue.next_job()["id"], "", "pause")
    _old_schema(runner.queue)
    runner = restart(runner)
    first.clear()
    if path == "pause":
        paused, = [j for j in runner.queue.status() if j["status"] == "paused"]
        runner.queue.control(paused["id"], "", "resume")
    if path == "return":
        runner.vision.identities.update(text="text-v1", visual="visual-v1")
        _select(runner.vision, "low")
    if path != "direct":
        await drain(runner, ready)
    runner.vision.identities["visual"] = "last"
    _select(runner.vision, "low")
    runner = restart(runner)
    for _ in range(2):
        await drain(runner, ready)
    pair, = repo.snapshot().knowledge.values()
    assert knowledge_store.entry(repo, pair["id"])["textOnly"] == {"PDF 第 2 页": rounds + 1}
    assert inputs == [("1", True)] + [("1", False)] * (rounds + 1) + [("", True)]
    assert first == ["last"]
