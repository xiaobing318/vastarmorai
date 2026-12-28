"""An interrupted reading can only restrict its verified original and physical frame."""

import sqlite3
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from tests.test_knowledge_batch import restart
from tests.test_knowledge_files import _picture
from tests.test_knowledge_retained import _CLAIM, _NAME, _controlled, _read_again
from tests.test_knowledge_store import _Publisher, repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_worker import drain, service, submit
from tests.test_review_overlap import _visible
from vastarmorai_service_manager.materials_sync import (
    knowledge_removal, knowledge_retained as retained, knowledge_store as store, knowledge_transfer,
)
from vastarmorai_service_manager.materials_sync.publisher import Publisher


def _reopen(worker, target):
    worker.repository = worker.vision.repository = worker.scheduler.repository = target
    worker.scheduler.publisher = _Publisher(target)
    target.initialize(target.path.parent / "unused")
    return restart(worker)


async def _initial(worker, probe, repo, monkeypatch, replies):
    _controlled(monkeypatch, replies)
    submit(worker.queue, _picture(), _NAME)
    await drain(worker, probe)
    row, = store.list_entries(repo)
    return row


@pytest.mark.parametrize("safety", ["blocked", "unknown"])
async def test_published_restriction_survives_return_to_same_original(service, repo, monkeypatch, safety):
    worker, probe = service
    old = await _initial(worker, probe, repo, monkeypatch, deque(["allowed", safety]))
    owner = old["id"]
    before = repo.head()
    assert await _visible(repo, "manual", _CLAIM)
    await _read_again(worker, probe, owner)
    after = repo.head()
    assert after.active != before.active and after.epoch == before.epoch + 1
    assert store.entry(repo, owner)["fragments"][0]["safety"] == safety
    repo.rollback(before.active)
    part = store.entry(repo, owner)["fragments"][0]
    assert part["safety"] == safety
    assert not await _visible(repo, "manual", _CLAIM)
    repo.rollback(after.active)
    assert not await _visible(repo, "manual", _CLAIM)


@pytest.mark.parametrize("route", ["retry", "cancel", "single", "all", "review"])
@pytest.mark.parametrize("legacy", [False, True])
async def test_pending_reading_keeps_denial_without_moving_the_job(
        service, repo, monkeypatch, tmp_path, route, legacy):
    worker, probe = service
    replies = deque(["other" if route == "review" else "allowed", "veto", "missing", "missing", "allowed"])
    old = await _initial(worker, probe, repo, monkeypatch, replies)
    owner = old["id"]
    await _read_again(worker, probe, owner)
    task, = [j for j in worker.queue.status() if j.get("summaryWait")]
    assert task["status"] == "failed" and task["summaryWait"]["attempts"] == 3
    assert store.entry(repo, owner)["stamp"] == old["stamp"]
    with worker.queue._db() as db:
        assert db.execute("SELECT verdict FROM retained_safety").fetchone()[0] == "blocked"
        if legacy:
            # Old queues had only a private checkpoint, including the retry cursor.
            db.execute("DELETE FROM retained_safety")
    if route == "review":
        await _read_again(worker, probe, owner, "reject")
        assert store.entry(repo, owner)["stamp"] != old["stamp"]
    if route in ("single", "all"):
        first = _migrate(repo, tmp_path / "first", version=repo.head().active if route == "single" else None)
        repo = _migrate(first, tmp_path / "second", version=first.head().active if route == "all" else None)
        assert task["id"].encode() not in repo.path.read_bytes()
        assert task["summaryWait"]["id"].encode() not in repo.path.read_bytes()
        assert knowledge_transfer.imported(repo)[store.entry(repo, owner)["stamp"]] == "waiting"
        worker = _reopen(worker, repo)
        assert not worker.queue.status()
    elif route == "retry":
        worker.queue.control(task["id"], "", "retry", wait_id=task["summaryWait"]["id"],
                             revision=repo.head().revision)
    else:
        worker.queue.control(task["id"], "", "cancel")
        worker = restart(worker)
    if route == "retry":
        await drain(worker, probe)
    else:
        assert not await worker.step(probe)
        assert retained.read(worker.queue, store.entry(repo, owner))
        await _read_again(worker, probe, owner)
    part, = store.entry(repo, owner)["fragments"]
    assert part["safety"] == "blocked" and not part["facts"] and part["summary"]
    assert not await _visible(repo, "manual", _CLAIM) and not replies


@pytest.mark.parametrize("first", ["veto", "none", "missing"])
async def test_cancel_after_first_checkpoint_never_creates_a_verdict_from_missing_text(
        service, repo, monkeypatch, first):
    worker, probe = service
    row = await _initial(worker, probe, repo, monkeypatch, deque(["allowed", first, "allowed"]))
    owner = row["id"]
    job = worker.queue.enqueue([owner], row["revision"], "reprocess")
    assert await worker.step(probe)
    current = store.entry(repo, owner)
    assert current["stamp"] == row["stamp"] and await _visible(repo, "manual", _CLAIM)
    assert bool(retained.read(worker.queue, current)) == (first == "veto")
    worker = restart(worker)
    worker.queue.control(job, "", "cancel")
    await _read_again(worker, probe, owner)
    assert await _visible(repo, "manual", _CLAIM) == (first != "veto")


@pytest.mark.parametrize("old", ["retained", "blocked", "unknown"])
@pytest.mark.parametrize("route", ["prune", "history", "restart", "all", "only-middle", "private-result"])
async def test_first_cutover_back_to_the_original_rechecks_both_rounds(
        service, repo, monkeypatch, tmp_path, old, route):
    worker, probe = service
    replies = deque(["allowed", "veto", "empty"] if old == "retained" else [old])
    replies.extend(["allowed", "allowed"])
    a, b = _picture(), _picture(width=57)
    row = await _initial(worker, probe, repo, monkeypatch, replies)
    owner = row["id"]
    if old == "retained":
        await _read_again(worker, probe, owner)
    elif route == "history":
        # A published pair with a restricted frame may predate first-checkpoint recording.
        with worker.queue._db() as db:
            db.execute("DELETE FROM retained_safety")
    if route == "prune":
        original = repo.activate
        monkeypatch.setattr(repo, "activate", lambda *args, **kw: original(*args, **{**kw, "max_versions": 1}))
    submit(worker.queue, b, _NAME)
    await drain(worker, probe)
    assert store.original(repo, owner)[0] == b and await _visible(repo, "manual", _CLAIM)
    if route in ("all", "only-middle"):
        repo = _migrate(repo, tmp_path / "copy", version=repo.head().active if route == "only-middle" else None)
        worker = _reopen(worker, repo)
    if route == "prune":
        assert repo.head().previous is None
    submit(worker.queue, a, _NAME)
    with monkeypatch.context() as patch:
        if route == "private-result":
            patch.setattr(retained, "read", lambda *_: {})
        assert await worker.step(probe)
    if route in ("restart", "private-result"):
        worker = restart(worker)
    expected = "allowed" if route == "only-middle" else "unknown" if old == "unknown" else "blocked"
    rounds = []

    def activate(payload):
        if "activation" in payload:
            with payload["activation"]() as receipt:
                repo.activate(payload["head"].pending, payload["head"].active, receipt=receipt)
        return repo.head()

    def check(targets, head, cancelled, *, final):
        assert not cancelled() and repo.head() == head and store.original(repo, owner)[0] == b
        item = repo.sources(head.pending)[store._path(owner)]["knowledge"]
        part, = item["fragments"]
        assert part["safety"] == expected
        assert bool(part["facts"]) == (expected == "allowed")
        rounds.append(final)

    publisher = Publisher(repo, activate)
    monkeypatch.setattr(publisher, "_wait", check)
    monkeypatch.setattr(worker.scheduler, "publisher", publisher)
    await drain(worker, probe)
    assert rounds == [False, True] and not replies and store.original(repo, owner)[0] == a
    assert await _visible(repo, "manual", _CLAIM) == (expected == "allowed")


async def test_hold_and_checkpoint_rollback_together_and_reject_the_old_lease(
        service, repo, monkeypatch):
    worker, probe = service
    row = await _initial(worker, probe, repo, monkeypatch, deque(["allowed", "veto"]))
    queue = worker.queue
    identity = queue.enqueue([row["id"]], row["revision"], "reprocess")
    owned = queue.next_job()
    with queue._db() as db:
        db.execute("CREATE TABLE overflow(data BLOB)")
        db.execute("""CREATE TRIGGER full BEFORE INSERT ON retained_safety
                      BEGIN INSERT INTO overflow VALUES(zeroblob(2097152)); END""")
    errors, connect = [], queue._db
    before, save = [], queue.save

    def capture(job, index, value, **kwargs):
        if kwargs.get("holds"):
            before.append(queue.read(job, index))
        save(job, index, value, **kwargs)

    @contextmanager
    def limited(**kwargs):
        with connect(**kwargs) as db:
            pages, = db.execute("PRAGMA page_count").fetchone()
            db.execute(f"PRAGMA max_page_count={pages + 8}")
            try:
                yield db
            except sqlite3.Error as exc:
                errors.append(exc.sqlite_errorcode)
                raise

    with monkeypatch.context() as patch:
        patch.setattr(queue, "_db", limited)
        patch.setattr(queue, "save", capture)
        assert await worker.step(probe)
    assert errors == [sqlite3.SQLITE_FULL]
    # Preliminary screening committed before the failed hold and reading transaction.
    checkpoint, = before
    screening, = checkpoint["_readings"].values()
    assert screening["validity"] == "valid" and not checkpoint["fragments"] and not checkpoint.get("_holds")
    assert owned["id"] == identity and queue.read(owned, 0) == checkpoint
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM retained_safety").fetchone()
        db.execute("DROP TRIGGER full")
    other = restart(worker).queue
    other.next_job()
    queue.save(owned, 0, {"changed": True}, holds=[("a" * 64, "b" * 64, "blocked")])
    with other._db() as db:
        assert not db.execute("SELECT 1 FROM retained_safety").fetchone()
    assert other.read(owned, 0) == checkpoint


async def test_export_before_private_snapshot_includes_an_interleaved_first_denial(
        service, repo, monkeypatch, tmp_path):
    worker, probe = service
    row = await _initial(worker, probe, repo, monkeypatch, deque(["allowed", "veto"]))
    worker.queue.enqueue([row["id"]], row["revision"], "reprocess")
    entered, resume = Event(), Event()
    transfer = knowledge_transfer.transfer

    def paused(*args, **kwargs):
        entered.set()
        assert resume.wait(7)
        return transfer(*args, **kwargs)

    monkeypatch.setattr(knowledge_transfer, "transfer", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        target = pool.submit(_migrate, repo, tmp_path / "copy")
        try:
            assert entered.wait(7)
            assert await worker.step(probe)
        finally:
            resume.set()
        portable = target.result(timeout=7)
    assert portable.maintenance(retained.RECORD)
    assert not portable.maintenance(knowledge_transfer.RECORD)
    assert portable.snapshot().knowledge == repo.snapshot().knowledge
    assert store.original(portable, row["id"]) == store.original(repo, row["id"])


@pytest.mark.parametrize("route", ["delete", "rollback", "reorder", "different", "return", "confirm"])
async def test_denied_attachment_is_not_reassigned_or_dropped_on_same_origin_return(
        service, repo, monkeypatch, route):
    worker, probe = service
    original = {"front.png": _picture(width=50), "back.png": _picture(width=55)}
    page = b'<img src="front.png"><img src="back.png">'
    queue = worker.queue
    replies = deque(["allowed", "allowed", "veto", "empty", "empty"])
    _controlled(monkeypatch, replies)

    async def send(links):
        batch = queue.create("owner", "samples", repo.head().revision)
        queue.upload(batch, "owner", "two.html", page, web=links)
        queue.commit(batch, "owner")
        await drain(worker, probe)

    await send(original)
    row, = store.list_entries(repo)
    owner = row["id"]
    await _read_again(worker, probe, owner)
    assert not replies
    replies.extend(["allowed", "allowed"])
    old = repo.head().active
    if route in ("delete", "rollback"):
        body = dict(scope="entry", dataset="samples", id=owner, revision=repo.head().revision)
        assert knowledge_removal.remove(worker.scheduler, body, preview=False)["ok"]
        assert not store.list_entries(repo)
        if route == "rollback":
            repo.rollback(old)
            await _read_again(worker, probe, owner)
        else:
            await send(original)
    else:
        if route == "confirm":
            await _read_again(worker, probe, owner, "withdraw")
        else:
            await send(dict(original, **{"front.png": _picture(width=42)}))
            assert all(p["safety"] == "allowed" for p in store.entry(repo, owner)["fragments"])
            replies.extend(["allowed", "allowed"])
        links = original
        if route == "reorder":
            links = dict(reversed(original.items()))
        elif route == "different":
            links = dict(original, **{"back.png": _picture(width=61)})
        await send(links)
    a, b = store.entry(repo, owner)["fragments"]
    assert not replies and b["safety"] == "allowed" and b["facts"]
    assert a["safety"] == ("allowed" if route in ("reorder", "different") else "blocked")


@pytest.mark.parametrize("damage", ["stamp", "layout", "location"])
async def test_legacy_mismatches_cannot_issue_a_hold(service, repo, monkeypatch, tmp_path, damage):
    worker, probe = service
    row = await _initial(worker, probe, repo, monkeypatch,
                         deque(["allowed", "veto", "missing", "missing", "allowed"]))
    owner = row["id"]
    await _read_again(worker, probe, owner)
    failed, = [j for j in worker.queue.status() if j.get("summaryWait")]
    field = {"stamp": "$.binding[3]", "layout": "$.skipLayout", "location": "$._holds[0].location"}[damage]
    with worker.queue._db() as db:
        db.execute("DELETE FROM retained_safety")
        db.execute("UPDATE pieces SET checkpoint=json_set(checkpoint,?,?) WHERE job=?",
                   (field, "f" * 64, failed["id"]))
    assert not _migrate(repo, tmp_path / "copy").maintenance(retained.RECORD)
    worker.queue.control(failed["id"], "", "cancel")
    assert not retained.read(worker.queue, store.entry(repo, owner))
    await _read_again(worker, probe, owner)
    assert await _visible(repo, "manual", _CLAIM)


async def test_unpublished_replacement_never_creates_a_portable_denial(service, repo, monkeypatch, tmp_path):
    worker, probe = service
    row = await _initial(worker, probe, repo, monkeypatch,
                         deque(["allowed", "veto", "missing", "missing"]))
    batch = submit(worker.queue, _picture(width=79), _NAME)
    await drain(worker, probe)
    assert not _migrate(repo, tmp_path / "copy").maintenance(retained.RECORD)
    worker.queue.cancel_batch(batch, worker.queue.batch_status(batch)[0]["revision"])
    await drain(worker, probe)
    with worker.queue._db() as db:
        assert not db.execute("SELECT 1 FROM retained_safety").fetchone()
    assert store.entry(repo, row["id"])["stamp"] == row["stamp"]
