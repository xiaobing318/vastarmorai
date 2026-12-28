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
from vastarmorai_service_manager.materials_sync import (
    backup, catalog, official_store, official_understanding as official, official_wait as waits, preview_store,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository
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
