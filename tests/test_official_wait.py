"""Official summary waits follow the exact source across executions and publications."""

import sqlite3
from types import SimpleNamespace

import pytest

from tests.portable_materials import localize
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import _DOC, _KEY, repo
from tests.test_knowledge_worker import service
from tests.test_official_store import _IMAGE, _asset, _copy, _edit, _install
from tests.test_official_understanding import worker
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    backup, catalog, import_idle, official_store, official_understanding as official, official_wait as waits,
    preview_store, review_safety, website_drafts,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import WEBSITE_RECEIPTS, Repository
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


@pytest.fixture
def missing(worker, monkeypatch):
    calls = []

    async def answer(client, slot, fragment, context):
        calls.append(fragment["location"])
        raise MissingSummary(fragment["location"])

    monkeypatch.setattr(official.understand, "understand", answer)
    return calls


async def drain(engine, probe):
    for _ in range(15):
        engine.retry = 0
        if not await engine.step(probe):
            return
    pytest.fail("官网理解未按期停止")


def restart(engine):
    engine.scheduler.intake = Intake(engine.repository)
    return official.OfficialWorker(engine.vision)


async def test_missing_budget_survives_backfill_restart_model_switch_and_retry_replay(repo, worker, missing):
    engine, probe = worker
    scheduler = engine.scheduler
    initial = repo.head().revision
    for i in range(3):
        official.request(scheduler, initial)
        engine = restart(engine)
        engine.vision.identities["text"] = f"model{i}"
        assert await engine.step(probe)
        assert len(missing) == i + 1
    await drain(restart(engine), probe)
    active = repo.head().revision
    assert active != initial and repo.snapshot().documents[_KEY] == _DOC and not repo.snapshot().official
    status = waits.status(scheduler, active)
    item, = status["items"]
    assert status["count"] == status["total"] == 1
    assert item["path"] == _KEY and item["attempts"] == 3 and not item["skipped"]
    assert missing[-1] in item["location"]
    official.request(scheduler, active)
    await drain(restart(engine), probe)
    assert len(missing) == 3 and repo.head().revision == active
    for bad in ((initial, _KEY, item["id"]), (active, _KEY, "wrong"), (active, "other", item["id"])):
        with pytest.raises(catalog.StaleRevision):
            waits.retry(scheduler, *bad)
    assert waits.retry(scheduler, active, _KEY, item["id"]) == {"ok": True}
    assert not waits.status(scheduler, active)["items"]
    with pytest.raises(catalog.StaleRevision):
        waits.retry(scheduler, active, _KEY, item["id"])
    await drain(restart(engine), probe)
    assert len(missing) == 6
    new, = waits.status(scheduler, repo.head().revision)["items"]
    assert item["id"] != new["id"]
    with pytest.raises(catalog.StaleRevision):
        waits.retry(scheduler, repo.head().revision, _KEY, item["id"])


@pytest.mark.parametrize("old", [True, False])
async def test_explicit_empty_keeps_old_copy_and_survives_single_export(repo, worker, monkeypatch, tmp_path, old):
    engine, probe = worker
    if old:
        _install(repo, _copy(repo, processor=official._processor(engine.vision.identities)))
    before = repo.snapshot()
    seen = []
    original = official.understand.understand

    async def empty(client, slot, fragment, context):
        seen.append(fragment["location"])
        raise EmptyMaterial

    monkeypatch.setattr(official.understand, "understand", empty)
    prior = engine.vision.identities["text"]
    engine.vision.identities["text"] = "new-model"
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    snapshot = repo.snapshot()
    assert len(seen) == 1 and before.documents == snapshot.documents and before.official == snapshot.official
    assert not official_store.pending(repo, "other", retry=True)[1]
    stats = waits.status(engine.scheduler, repo.head().revision)
    entry, = stats["items"]
    assert stats["count"] == 0 and stats["total"] == 1 and entry["skipped"] and entry["attempts"] == 1
    assert seen[0] in entry["location"]
    restored = Repository(tmp_path / "导出 测试.sqlite3")
    backup.export_database(repo.path, restored.path, version=repo.head().active)
    localize(restored.path)
    restored.initialize(tmp_path / "unused")
    assert not official_store.pending(restored, "different", retry=True)[1]
    assert restored.snapshot().official == snapshot.official
    exported = SimpleNamespace(repository=restored, intake=Intake(restored))
    assert waits.status(exported, restored.head().revision)["items"][0]["skipped"]
    engine.vision.identities["text"] = prior
    monkeypatch.setattr(official.understand, "understand", original)
    waits.retry(engine.scheduler, repo.head().revision, _KEY, entry["id"])
    await drain(restart(engine), probe)
    assert repo.sources()[_KEY]["understanding"]["overview"] == "测试设备运行环境"
    assert "测试设备运行环境" not in str(repo.snapshot().official[_KEY])
    assert not waits.status(engine.scheduler, repo.head().revision)["items"]
    assert not waits.trials(engine.scheduler.intake)


async def test_empty_picture_is_not_retried_or_sent_to_public_preview_after_model_switch(repo, worker, monkeypatch):
    engine, probe = worker
    data = _picture(width=117)
    _edit(repo, {}, links={_KEY: [_IMAGE]}, assets={_IMAGE: _asset(repo, data)})
    sent = []
    original = official.understand.understand

    async def answer(client, slot, fragment, context):
        sent.append(bool(fragment["image"]))
        if fragment["image"]:
            raise EmptyMaterial
        if sent.count(False) < 3:
            raise MissingSummary
        return await original(client, slot, fragment, context)

    monkeypatch.setattr(official.understand, "understand", answer)
    official.request(engine.scheduler, repo.head().revision)
    assert await engine.step(probe)
    engine = restart(engine)
    engine.vision.identities["visual"] = "new-model"
    await drain(engine, probe)
    assert sent == [False, True, False, False]
    copy = repo.snapshot().official[_KEY]
    assert copy["state"] == "ready" and len(copy["fragments"]) == 1
    assert copy["skipped"][0]["url"] == _IMAGE
    assert not preview_store.targets(engine.queue, repo.head().revision, "new-model")
    assert not waits.status(engine.scheduler, repo.head().revision)["total"]
    assert not waits.trials(engine.queue)


async def test_failed_publication_resumes_without_a_fourth_call_or_rollback_authorization(repo, worker, missing, monkeypatch):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    publish = official_store.publish

    def blocked(*args, **kwargs):
        raise sqlite3.OperationalError("busy")

    monkeypatch.setattr(official_store, "publish", blocked)
    await drain(engine, probe)
    assert not waits.status(engine.scheduler, repo.head().revision)["total"]
    monkeypatch.setattr(official_store, "publish", publish)
    official.request(engine.scheduler, repo.head().revision)
    await drain(restart(engine), probe)
    assert len(missing) == 3
    before = repo.head()
    entry, = waits.status(engine.scheduler, before.revision)["items"]
    waits.retry(engine.scheduler, before.revision, _KEY, entry["id"])
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "AH-NEW")})
    assert not waits.status(engine.scheduler, repo.head().revision)["items"]
    assert official_store.pending(repo, "new")[1] == [_KEY]
    repo.rollback(before.active)
    assert not official_store.pending(repo, "new", retry=True)[1]
    await drain(restart(engine), probe)
    assert len(missing) == 3
    restored, = waits.status(engine.scheduler, repo.head().revision)["items"]
    assert restored["id"] != entry["id"]
    with pytest.raises(catalog.StaleRevision):
        waits.retry(engine.scheduler, repo.head().revision, _KEY, entry["id"])
    waits.retry(engine.scheduler, repo.head().revision, _KEY, restored["id"])
    await drain(restart(engine), probe)
    assert len(missing) == 6


async def test_failed_counter_write_pauses_without_a_retry_loop(repo, worker, missing, monkeypatch):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)

    def fail(*args):
        raise sqlite3.OperationalError("full")

    monkeypatch.setattr(waits, "charge", fail)
    await drain(engine, probe)
    await drain(restart(engine), probe)
    assert len(missing) == 1 and not repo.snapshot().official
    assert not waits.status(engine.scheduler, repo.head().revision)["items"]


async def test_rollback_between_opt_in_and_selection_cannot_replay_retry(repo, worker, missing, monkeypatch):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    previous = repo.head()
    item, = waits.status(engine.scheduler, previous.revision)["items"]
    waits.retry(engine.scheduler, previous.revision, _KEY, item["id"])
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "AH-NEW")})
    pending = official_store.pending

    def rollback(*args, **kwargs):
        repo.rollback(previous.active)
        return pending(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(official_store, "pending", rollback)
        with pytest.raises(catalog.StaleRevision):
            await engine.step(probe)
    await drain(engine, probe)
    assert len(missing) == 3
    assert waits.status(engine.scheduler, repo.head().revision)["count"] == 1


@pytest.mark.parametrize("outcome", ["waiting", "skipped"])
@pytest.mark.parametrize("interrupt", [False, True])
async def test_targeted_retry_publication_releases_the_stopped_import_even_after_interruption(
        repo, worker, monkeypatch, outcome, interrupt):
    from tests.test_official_stale_holds import _capture, _editions, _finish, _retry
    from tests.test_supplement_holds import KEY

    engine, probe, _, _ = await _editions(repo, worker, monkeypatch, "blocked")
    _retry(engine)
    assert not official._enabled(repo, engine.queue)
    delivered = []

    async def incomplete(probe, operation, cancelled):
        if operation.purpose == "validity":
            return "valid"
        location = operation.keywords["fragment"]["location"]
        delivered.append(location)
        if outcome == "skipped":
            raise EmptyMaterial
        raise MissingSummary(location)

    def crash(*args, **kwargs):
        raise sqlite3.OperationalError("interrupted after activation")

    with monkeypatch.context() as patch:
        patch.setattr(engine.vision, "generate", incomplete)
        current = restart(engine)
        if interrupt:
            patch.setattr(waits, "settle", crash)
            with pytest.raises(sqlite3.OperationalError, match="interrupted after activation"):
                await drain(current, probe)
        else:
            await drain(current, probe)
    published = repo.head()
    marker = repo.sources()[KEY]["summaryDisposition"]
    assert marker["state"] == outcome and marker["attempts"] == (1 if outcome == "skipped" else 3)
    assert list(review_safety.restrictions(marker).values()) == ["blocked"]
    assert delivered and not official._enabled(repo, engine.queue)
    if interrupt:
        await drain(restart(current), probe)
    assert repo.head() == published and not import_idle.busy(repo.path, published.uuid)
    _capture(repo, engine, "blocked")
    status, = waits.status(engine.scheduler, published.revision)["items"]
    waits.retry(engine.scheduler, published.revision, KEY, status["id"])
    await _finish(repo, engine, probe, "blocked")


async def test_delayed_disposition_settlement_cannot_compact_the_next_round(repo, worker, monkeypatch, missing):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    waiting = repo.head().active
    _edit(repo, {_KEY: _DOC.replace("AH-TEST", "AH-NEW")})
    repo.rollback(waiting)
    delivered = []

    _authorize(engine)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", lambda *args, **kwargs: delivered.append((args, kwargs)))
        await drain(restart(engine), probe)
    assert len(missing) == 6
    _authorize(engine)
    current = restart(engine)
    assert await current.step(probe) and len(missing) == 7
    with current.queue._db() as db:
        before = website_drafts.read(db)
    assert _KEY in before.active
    (args, kwargs), = delivered
    waits.settle(*args, **kwargs)
    with current.queue._db() as db:
        assert website_drafts.read(db) == before
    assert import_idle.busy(repo.path, repo.head().uuid)
    await drain(current, probe)
    assert len(missing) == 9 and not import_idle.busy(repo.path, repo.head().uuid)


async def test_late_copy_receipt_does_not_remove_the_same_reader_in_a_new_round(repo, worker, monkeypatch):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)

    async def absent(client, slot, fragment, context):
        raise MissingSummary(fragment["location"])

    with monkeypatch.context() as patch:
        patch.setattr(official.understand, "understand", absent)
        await drain(engine, probe)
    waiting = repo.head().active
    delayed = []

    _authorize(engine)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", lambda *args, **kwargs: delayed.append((args, kwargs)))
        await drain(restart(engine), probe)
    assert repo.head().active != waiting
    repo.rollback(waiting)
    _authorize(engine)
    newer = restart(engine)
    assert await newer.step(probe)
    (args, kwargs), = delayed
    with newer.queue._db() as db:
        draft = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (_KEY,)).fetchone()[0])
        before = website_drafts.read(db)
    assert kwargs["published"] == [(_KEY, draft["_origin"], draft["executionProcessor"], draft["_stamp"])]
    assert before.trials[draft["_origin"]]["id"] != args[1][0][1]
    waits.settle(*args, **kwargs)
    with newer.queue._db() as db:
        assert website_drafts.read(db) == before


def _authorize(engine):
    revision = engine.repository.head().revision
    item, = waits.status(engine.scheduler, revision)["items"]
    waits.retry(engine.scheduler, revision, _KEY, item["id"])


async def _retry_same_copy(repo, worker, monkeypatch, *, backfill=False):
    engine, probe = worker
    official.request(engine.scheduler, repo.head().revision)
    await drain(engine, probe)
    older = repo.head().active
    original = repo.sources()[_KEY]["understanding"]

    async def missing(client, slot, fragment, context):
        raise MissingSummary(fragment["location"])

    with monkeypatch.context() as patch:
        patch.setitem(engine.vision.identities, "text", "other-model")
        patch.setattr(official.understand, "understand", missing)
        await drain(restart(engine), probe)
    waiting = repo.head().active
    assert waiting != older and repo.sources()[_KEY]["understanding"] == original
    if not backfill:
        repo.rollback(older)
        repo.rollback(waiting)
    _authorize(engine)
    fresh = restart(engine)
    assert official._enabled(repo, fresh.queue) == backfill
    assert await fresh.step(probe)
    assert fresh.batch[_KEY]["processor"] == original["processor"]
    assert fresh.batch[_KEY]["binding"] == original["binding"]
    return fresh, probe, older, waiting


def _interrupt(*args, **kwargs):
    raise sqlite3.OperationalError("interrupted after activation")


@pytest.mark.parametrize("loss", ["draft", "field", "pruned", "queue_rows"])
async def test_activation_cannot_be_collected_when_its_private_receipt_is_lost(
        repo, worker, monkeypatch, loss, waiting_import):
    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch, backfill=True)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    version = repo.head().active
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    assert list(proofs.values()) == [version] and "summaryDisposition" not in repo.sources()[_KEY]
    if loss == "pruned":
        repo.activate(repo.stage(version, {}), version, max_versions=1)
        assert version not in repo.confirmed_versions()
    with engine.queue._db() as db:
        data, = db.execute("SELECT data FROM official_drafts WHERE path=?", (_KEY,)).fetchone()
        trial, = waits.registered(db).values()
        assert trial["base"] and trial["state"] == "open"
        if loss == "field":
            draft = official._restore(data)
            del draft["_cutover"]
            db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(draft), _KEY))
        else:
            db.execute("DELETE FROM official_drafts WHERE path=?", (_KEY,))
        if loss == "queue_rows":
            db.execute("DELETE FROM official_attempts")
        broken = website_drafts.read(db)
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, repo.head().uuid)
    with database.reader(repo.path) as library, pytest.raises(ValueError, match="回执"):
        website_drafts.capture(library, broken, {})
    run, events = waiting_import
    with pytest.raises(RuntimeError, match="处理"):
        run()
    assert not events
    with pytest.raises(catalog.StaleRevision, match="回执"):
        await restart(engine).step(probe)
    assert repo.maintenance(WEBSITE_RECEIPTS) == proofs
    with engine.queue._db() as db:
        assert website_drafts.read(db) == broken
    if loss == "draft":
        repo.rollback(waiting)
        with pytest.raises(catalog.StaleRevision, match="回执"):
            _authorize(engine)
        repo.rollback(version)
    # Only restoration of this very round can complete the interrupted settlement.
    with engine.queue._db() as db:
        waits._write(db, trial)
        db.execute("INSERT OR REPLACE INTO official_drafts VALUES(?,?)", (_KEY, data))
    published = repo.head()
    assert not await restart(engine).step(probe)
    assert repo.head() == published and not repo.maintenance(WEBSITE_RECEIPTS)
    assert not waits.trials(engine.queue) and not import_idle.busy(repo.path, published.uuid)


async def test_unrelated_settlement_does_not_consume_a_missing_retry(repo, worker, monkeypatch):
    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    other = waits._trial("b" * 64)
    with engine.queue._db() as db:
        waits._write(db, other)
    before = waits.trials(engine.queue)
    waits.recover(engine.queue, {other["binding"]: other})
    assert waits.trials(engine.queue) == before and repo.maintenance(WEBSITE_RECEIPTS) == proofs
    with engine.queue._db() as db:
        db.execute("DELETE FROM official_drafts")
    with pytest.raises(catalog.StaleRevision, match="回执"):
        waits.settle(engine.queue, [(other["binding"], other["id"])])
    assert repo.maintenance(WEBSITE_RECEIPTS) == proofs and proofs
    assert waits.trials(engine.queue) == before


async def test_lost_queue_does_not_authorize_a_new_round(repo, worker, monkeypatch):
    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    repo.rollback(waiting)
    revision = repo.head().revision
    item, = waits.status(engine.scheduler, revision)["items"]
    queue = engine.queue.path
    saved = queue.rename(queue.with_suffix(".lost"))
    try:
        with pytest.raises(RuntimeError, match="处理"):
            import_idle.busy(repo.path, repo.head().uuid)
        with pytest.raises(catalog.StaleRevision, match="回执"):
            waits.retry(engine.scheduler, revision, _KEY, item["id"])
        with pytest.raises(catalog.StaleRevision, match="回执"):
            await restart(engine).step(probe)
        assert not queue.exists() and repo.maintenance(WEBSITE_RECEIPTS) == proofs
    finally:
        saved.replace(queue)
    assert not await restart(engine).step(probe)
    assert not repo.maintenance(WEBSITE_RECEIPTS)


async def test_interrupted_queue_commit_preserves_the_receipt_and_attempt(repo, worker, monkeypatch):
    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    with engine.queue._db() as db:
        before = website_drafts.read(db)
        db.execute("CREATE TRIGGER fail_cleanup AFTER DELETE ON official_drafts "
                   "BEGIN SELECT RAISE(ABORT,'queue full'); END")
    selected = waits.trials(engine.queue)
    with pytest.raises(sqlite3.IntegrityError, match="queue full"):
        waits.recover(engine.queue, selected)
    with engine.queue._db() as db:
        assert website_drafts.read(db) == before and selected == before.trials
        db.execute("DROP TRIGGER fail_cleanup")
    assert repo.maintenance(WEBSITE_RECEIPTS) == proofs and proofs
    assert not await restart(engine).step(probe)
    assert not repo.maintenance(WEBSITE_RECEIPTS) and not waits.trials(engine.queue)


@pytest.mark.parametrize("damage", ["stamp", "reappeared", "version", "cleared"])
async def test_corrupt_settlement_must_not_be_collected(
        repo, worker, monkeypatch, damage, waiting_import):
    from vastarmorai_service_manager.materials_sync import repository, schema

    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch)
    trial, = waits.trials(engine.queue).values()
    with monkeypatch.context() as patch:
        patch.setattr(repo, "clear_website", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    key, = proofs
    with engine.queue._db() as db:
        if damage == "stamp":
            db.execute("UPDATE official_settled SET stamp='broken'")
        elif damage == "reappeared":
            waits._write(db, trial)
        saved = tuple(db.execute("SELECT * FROM official_settled").fetchone())
    if damage == "version":
        with schema.writer(repo.path) as db:
            repository._update_observations(db, WEBSITE_RECEIPTS, {key: proofs[key] + 1})
    elif damage == "cleared":
        repo.clear_website(repo.head().uuid, proofs)
        with schema.writer(repo.path) as db:
            db.execute("UPDATE publication SET seed_digest='invalid'")
    before = repo.maintenance(WEBSITE_RECEIPTS)
    with pytest.raises(ValueError, match="回执|摘要"):
        await restart(engine).step(probe)
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, repo.head().uuid)
    run, events = waiting_import
    with pytest.raises(RuntimeError, match="处理"):
        run()
    assert not events
    assert repo.maintenance(WEBSITE_RECEIPTS) == before
    with engine.queue._db() as db:
        assert tuple(db.execute("SELECT * FROM official_settled").fetchone()) == saved


@pytest.fixture
def waiting_import(repo, monkeypatch):
    plan = SimpleNamespace(config=None, run_id="a" * 32, target=repo.path, target_uuid=repo.head().uuid)
    events = []
    monkeypatch.setattr(import_idle, "running", lambda _: {"runId": plan.run_id})
    monkeypatch.setattr(import_idle.lifecycle_gate, "maintenance_pending", lambda: False)
    monkeypatch.setattr(import_idle, "time", SimpleNamespace(sleep=lambda _: events.append("wait")))
    monkeypatch.setattr(import_idle, "_request_stop", lambda *_: events.append("stop"))
    return lambda: import_idle.wait(plan, lambda _: None, lambda: None), events


@pytest.mark.parametrize("stage", ["before", "after", "between", "settle", "queue", "prepared", "draft"])
async def test_import_waits_across_website_settlement(repo, worker, monkeypatch, stage, waiting_import):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch)
    run, events = waiting_import
    started, observed, committed = Event(), Event(), Event()
    hook = (waits, "settle") if stage in ("settle", "queue") else (repo, "clear_website")
    clear = getattr(*hook)

    def paused(uid, proofs, **kw):
        if stage == "after":
            clear(uid, proofs)
        started.set()
        assert observed.wait(10)
        if stage != "after":
            clear(uid, proofs, **kw)

    def sleep(_):
        events.append("wait")
        observed.set()
        assert committed.wait(10)

    def importing():
        assert started.wait(10)
        try:
            run()
        finally:
            observed.set()

    if stage in ("between", "prepared"):
        check_queue = import_idle._queue_busy

        def crossed(path, prior):
            observed.set()
            assert committed.wait(10)
            return check_queue(path, prior)

        monkeypatch.setattr(import_idle, "_queue_busy", crossed)
    if stage in ("queue", "draft"):
        from contextlib import contextmanager
        read = import_idle.queue_reader

        @contextmanager
        def stale(*args):
            with read(*args) as db:
                yield db
            observed.set()
            assert committed.wait(10)

        monkeypatch.setattr(import_idle, "queue_reader", stale)
    if stage in ("prepared", "draft"):
        remember = waits.remember

        def reserved(queue, retries, version, confirmed):
            remember(queue, retries, version, confirmed)
            if not confirmed:
                assert repo.head().pending == version
                assert list(repo.maintenance(WEBSITE_RECEIPTS).values()) == [-version]
                started.set()
                assert observed.wait(10)

        monkeypatch.setattr(waits, "remember", reserved)
    else:
        monkeypatch.setattr(*hook, paused)
    monkeypatch.setattr(import_idle.time, "sleep", sleep)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(importing)
        try:
            assert await engine.step(probe)
        finally:
            committed.set()
        waiting.result(timeout=10)
    assert events == ["wait", "stop"]
    assert not import_idle.busy(repo.path, engine.queue.uid)


@pytest.mark.parametrize("after", [False, True])
async def test_recovery_can_collect_only_an_already_settled_receipt(
        repo, worker, monkeypatch, after, waiting_import):
    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch)
    clear = repo.clear_website

    def interrupted(uid, proofs):
        assert proofs and not waits.trials(engine.queue)
        if after:
            clear(uid, proofs)
        _interrupt()

    with monkeypatch.context() as patch:
        patch.setattr(repo, "clear_website", interrupted)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    published = repo.head()
    assert bool(repo.maintenance(WEBSITE_RECEIPTS)) != after
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, published.uuid)
    run, events = waiting_import
    with pytest.raises(RuntimeError, match="处理"):
        run()
    assert events == ["wait"] * 3
    assert not waits.trials(engine.queue)
    other = waits._trial("b" * 64, "c" * 64)
    with engine.queue._db() as db:
        assert not waits.cutovers(db)
        waits._write(db, other)
    waits.recover(engine.queue, {})
    assert repo.head() == published and not repo.maintenance(WEBSITE_RECEIPTS)
    assert waits.trials(engine.queue) == {other["binding"]: other}
    with engine.queue._db() as db:
        assert db.execute("SELECT COUNT(*) FROM official_settled").fetchone()[0] == 0
    assert not import_idle.busy(repo.path, published.uuid)


@pytest.mark.parametrize("change", ["current", "rollback", "next", "pruned"])
async def test_targeted_success_recovers_its_exact_copy_after_interrupted_settlement(
        repo, worker, monkeypatch, change):
    engine, probe, older, _ = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError, match="interrupted after activation"):
            await engine.step(probe)
    version = repo.head().active
    assert version != older and repo.sources(version)[_KEY] == repo.sources(older)[_KEY]
    assert "summaryDisposition" not in repo.sources()[_KEY]
    with engine.queue._db() as db:
        before = website_drafts.read(db)
    assert _KEY in before.active and before.trials
    if change == "rollback":
        repo.rollback(older)
    if change in ("next", "pruned"):
        following = repo.stage(version, {})
        repo.activate(following, version, max_versions=1 if change == "pruned" else 5)
        assert (version in repo.confirmed_versions()) == (change == "next")
    published = repo.head()
    assert not await restart(engine).step(probe)
    assert repo.head() == published and not import_idle.busy(repo.path, published.uuid)
    with engine.queue._db() as db:
        after = website_drafts.read(db)
    assert not after.trials and not after.active


@pytest.mark.parametrize("altered", [False, True])
async def test_an_older_identical_copy_does_not_confirm_a_discarded_candidate(repo, worker, monkeypatch, altered):
    engine, probe, older, waiting = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(engine.scheduler.publisher, "publish", _interrupt)
        assert await engine.step(probe)
    assert repo.head().active == waiting and not repo.head().pending
    repo.rollback(older)
    with engine.queue._db() as db:
        if altered:
            draft = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (_KEY,)).fetchone()[0])
            draft["_cutover"]["confirmed"] = True
            db.execute("UPDATE official_drafts SET data=? WHERE path=?", (official._checkpoint(draft), _KEY))
        before = website_drafts.read(db)
    assert before.active and before.trials and not await restart(engine).step(probe)
    with engine.queue._db() as db:
        after = website_drafts.read(db)
    assert after.active == before.active and after.trials == before.trials
    assert bool(after.cutovers) == altered
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, repo.head().uuid)


@pytest.mark.parametrize("after", [False, True])
async def test_retry_receipt_write_failure_preserves_the_right_side_of_activation(repo, worker, monkeypatch, after):
    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch)
    checkpoint = official._checkpoint
    failures = []

    def fail(value):
        if "_cutover" in value and bool(value["_cutover"].get("confirmed")) == after:
            failures.append(repo.head())
            raise sqlite3.OperationalError("queue full")
        return checkpoint(value)

    with monkeypatch.context() as patch:
        patch.setattr(official, "_checkpoint", fail)
        assert await engine.step(probe)
    at_write, = failures
    assert bool(at_write.pending) != after
    assert not repo.head().pending and (repo.head().active == waiting) != after
    active = repo.head().active
    if not after:
        assert at_write.pending not in repo.confirmed_versions()
    await drain(restart(engine), probe)
    assert (repo.head().active == active) == after and repo.head().active != waiting
    assert not waits.trials(engine.queue) and not import_idle.busy(repo.path, repo.head().uuid)


async def test_a_superseding_retry_keeps_its_checkpoint_when_an_old_activation_is_recovered(
        repo, worker, monkeypatch, tmp_path):
    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    stale = waits.trials(engine.queue)
    with engine.queue._db() as db:
        draft = official._restore(db.execute("SELECT data FROM official_drafts WHERE path=?", (_KEY,)).fetchone()[0])
    receipt = draft["_cutover"]
    assert receipt["confirmed"] and receipt["version"] == repo.head().active
    local, = repo.maintenance(WEBSITE_RECEIPTS)
    for selection in (None, repo.head().active):
        target = tmp_path / f"published-{selection}.sqlite3"
        backup.export_database(repo.path, target, version=selection)
        exported = target.read_bytes()
        assert b"_cutover" not in exported and receipt["proof"].encode() not in exported
        assert WEBSITE_RECEIPTS.encode() not in exported and local.encode() not in exported
    repo.rollback(waiting)
    _authorize(engine)
    newer = restart(engine)
    assert await newer.step(probe)
    with newer.queue._db() as db:
        before = website_drafts.read(db)
    assert before.trials != stale and before.active
    waits.recover(newer.queue, stale)
    with newer.queue._db() as db:
        assert website_drafts.read(db) == before
    await drain(newer, probe)
    assert not import_idle.busy(repo.path, repo.head().uuid)


@pytest.mark.parametrize("backfill", [False, True])
@pytest.mark.parametrize("missing_proof", [False, True])
async def test_lost_activation_and_pruned_candidate_require_independent_confirmation(
        repo, worker, monkeypatch, backfill, missing_proof):
    engine, probe, _, _ = await _retry_same_copy(repo, worker, monkeypatch, backfill=backfill)
    publish = engine.scheduler.publisher.publish

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise sqlite3.OperationalError("activation acknowledgement lost")

    monkeypatch.setattr(engine.scheduler.publisher, "publish", interrupted)
    assert await engine.step(probe)
    candidate = repo.head().active
    proofs = repo.maintenance(WEBSITE_RECEIPTS)
    assert list(proofs.values()) == [candidate]
    repo.activate(repo.stage(candidate, {}), candidate, max_versions=1)
    assert candidate not in repo.confirmed_versions()
    if missing_proof:
        # Simulate the independent loss of sealed local evidence after pruning.
        repo.clear_website(repo.head().uuid, proofs)
    with engine.queue._db() as db:
        before = website_drafts.read(db)
    assert before.active and before.trials and not await restart(engine).step(probe)
    with engine.queue._db() as db:
        after = website_drafts.read(db)
    if missing_proof:
        assert after == before
        with pytest.raises(RuntimeError, match="处理"):
            import_idle.busy(repo.path, repo.head().uuid)
    else:
        assert not after.active and not after.trials and not repo.maintenance(WEBSITE_RECEIPTS)
        assert not import_idle.busy(repo.path, repo.head().uuid)


@pytest.mark.parametrize("failure", ["orphan", "discard", "restart"])
async def test_unpublished_website_reservation_retries_after_discard_or_crash(
        repo, worker, monkeypatch, tmp_path, failure):
    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch, backfill=True)
    reserve = repo.reserve_website

    def interrupted(*args):
        reserve(*args)
        raise sqlite3.OperationalError("lost between library and queue")

    with monkeypatch.context() as patch:
        if failure == "orphan":
            patch.setattr(repo, "reserve_website", interrupted)
        else:
            patch.setattr(engine.scheduler.publisher, "publish", _interrupt)
            if failure == "restart":
                patch.setattr(repo, "discard", lambda _: None)
        assert await engine.step(probe)
    staged, = repo.maintenance(WEBSITE_RECEIPTS).values()
    assert staged < 0 and repo.head().active == waiting
    with engine.queue._db() as db:
        pending = website_drafts.read(db)
    assert bool(pending.cutovers) == (failure != "orphan")
    if pending.cutovers:
        waits.recover(engine.queue, {})
        assert list(repo.maintenance(WEBSITE_RECEIPTS).values()) == [staged]
    if failure == "restart":
        assert repo.head().pending == -staged
        waits.recover(engine.queue, waits.trials(engine.queue))
        with engine.queue._db() as db:
            assert website_drafts.read(db) == pending
        repo.initialize(tmp_path / "existing")
    assert not repo.head().pending
    await drain(restart(engine), probe)
    assert repo.head().active > -staged and not repo.maintenance(WEBSITE_RECEIPTS)
    assert not waits.trials(engine.queue) and not import_idle.busy(repo.path, repo.head().uuid)


@pytest.mark.parametrize("damage", ["missing", "unrelated", "seal"])
async def test_unknown_website_activation_survives_backfill_source_switch_and_manual_retry(
        repo, worker, monkeypatch, damage):
    from vastarmorai_service_manager.materials_sync import official_history, repository, schema

    engine, probe, _, waiting = await _retry_same_copy(repo, worker, monkeypatch, backfill=True)
    with monkeypatch.context() as patch:
        patch.setattr(waits, "settle", _interrupt)
        with pytest.raises(sqlite3.OperationalError):
            await engine.step(probe)
    proof, = repo.maintenance(WEBSITE_RECEIPTS)
    with engine.queue._db() as db:
        before = website_drafts.read(db)
    assert before.cutovers
    origin, = before.trials
    with pytest.raises(catalog.StaleRevision, match="回执"):
        waits.charge(engine.queue, origin, before.trials[origin], MissingSummary("滞后请求"), 1)
    with schema.writer(repo.path) as db:
        if damage == "seal":
            db.execute("UPDATE publication SET seed_digest='invalid'")
        else:
            updates = {proof: False}
            if damage == "unrelated":
                updates["a" * 64] = repo.head().active
            repository._update_observations(db, WEBSITE_RECEIPTS, updates)
    if damage == "seal":
        with pytest.raises(ValueError, match="摘要"):
            await restart(engine).step(probe)
    else:
        _edit(repo, {_KEY: _DOC.replace("AH-TEST", "OTHER-CARD")})
        official.request(engine.scheduler, repo.head().revision)
        assert not await restart(engine).step(probe)
        with engine.queue._db() as db, pytest.raises(ValueError, match="回执"):
            official_history.select(db, _KEY, None)
        repo.rollback(waiting)
        with pytest.raises(catalog.StaleRevision, match="回执"):
            _authorize(engine)
        official.request(engine.scheduler, repo.head().revision)
        assert not await restart(engine).step(probe)
    with engine.queue._db() as db:
        after = website_drafts.read(db)
    assert before.cutovers == after.cutovers and before.trials == after.trials
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, repo.head().uuid)
