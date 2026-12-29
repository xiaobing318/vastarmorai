"""A website retry can pause before its first recoverable checkpoint."""

from types import SimpleNamespace

import pytest

from tests.test_destination_website_drafts import _checkpoint, _save
from tests.test_import_materials import profile
from tests.test_knowledge_worker import service
from tests.test_materials_reviews import BRAND, KEY
from tests.test_official_pending_safety import _read, _site
from tests.test_official_understanding import worker
from vastarmorai_service_manager.materials_sync import (
    import_idle, official_store, official_understanding, official_wait,
)


@pytest.fixture
def repo(profile, tmp_path):
    _, repository, _, _ = profile
    seed = tmp_path / "website-seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(f'''+++
section = "AboutVASTARMOR"
title = "品牌愿景"
source_url = "{BRAND}"
page_type = "brand_vision"
source_status = "body_verified"
transcription_status = "not_required"
+++

# 品牌愿景
''', encoding="utf-8")
    repository.initialize(seed)
    _site(repository)
    return repository


def _retry(engine, parked):
    repo = engine.repository
    if parked:
        _save(repo, _checkpoint(repo))
    revision = repo.head().revision
    binding = official_store.read(repo, KEY, revision)["origin"]
    marker = dict(official_wait._trial(binding), state="waiting", attempts=3, location="图片 总览")
    official_store.publish(repo, engine.scheduler.publisher, revision, {}, lambda: False,
                           dispositions={KEY: official_wait.outcome(marker)})
    revision = repo.head().revision
    official_wait.retry(engine.scheduler, revision, KEY, official_wait._wait_id(revision, marker))
    return official_wait.trials(engine.queue)[binding]


async def _pause(engine, probe, monkeypatch, parked):
    trial = _retry(engine, parked)

    def fail(*args, **kwargs):
        raise OSError("读取原件失败")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(official_store, "read", fail)
        for attempt in range(3):
            assert import_idle.busy(engine.repository.path, engine.queue.uid)
            engine.retry = 0
            assert await engine.step(probe)
            assert engine.failures[engine.stamps[KEY]] == attempt + 1
        assert not await engine.step(probe)
    with engine.queue._db() as db:
        draft = db.execute("SELECT data FROM official_drafts WHERE path=?", (KEY,)).fetchone()
        assert bool(draft) == parked
        if parked:
            assert '"_holds"' in draft[0] and "executionProcessor" not in draft[0]
    return trial


@pytest.mark.parametrize("parked", [False, True])
async def test_import_does_not_keep_waiting_for_a_retry_paused_before_the_first_save(
        profile, worker, monkeypatch, parked):
    engine, probe = worker
    await _pause(engine, probe, monkeypatch, parked)
    plan = SimpleNamespace(config=profile[0], run_id="a" * 32, target=engine.repository.path,
                           target_uuid=engine.queue.uid)
    monkeypatch.setattr(import_idle, "running", lambda _: {"runId": plan.run_id})
    clock = SimpleNamespace(sleep=lambda _: pytest.fail("等待不会自行恢复的任务"))
    monkeypatch.setattr(import_idle, "time", clock)
    monkeypatch.setattr(import_idle, "_request_stop", lambda *_: pytest.fail("暂停时不能请求停服"))
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.wait(plan, lambda _: None, lambda: None)


@pytest.mark.parametrize("change", ["execution", "backfill"])
async def test_same_execution_retains_the_pause_but_recovery_can_publish(worker, monkeypatch, change):
    engine, probe = worker
    repo = engine.repository
    trial = await _pause(engine, probe, monkeypatch, False)
    restarted = official_understanding.OfficialWorker(engine.vision)
    revision = repo.head().revision
    restarted._reset(revision, False)
    assert restarted.failures[engine.stamps[KEY]] == 3
    with pytest.raises(RuntimeError, match="处理"):
        import_idle.busy(repo.path, engine.queue.uid)
    if change == "execution":
        engine.vision.identities["text"] += "-updated"
    else:
        official_understanding.request(engine.scheduler, revision)
    restarted._reset(revision, change == "backfill")
    assert not restarted.failures
    assert (restarted.stamps[KEY] != engine.stamps[KEY]) == (change == "execution")
    assert import_idle.busy(repo.path, engine.queue.uid)
    _read(repo, "reader-B")
    official_wait.settle(engine.queue, [(trial["binding"], trial["id"])])
    assert not import_idle.busy(repo.path, engine.queue.uid)


@pytest.mark.parametrize("changed", ["source", "round", "execution", "review", "conflict"])
def test_only_the_failed_execution_of_this_retry_and_source_can_stop_waiting(worker, changed):
    engine, _ = worker
    repo = engine.repository
    trial = _retry(engine, False)
    engine._reset(repo.head().revision, False)
    binding, base, execution = trial["binding"], trial["base"], engine.execution
    source = repo.sources()[KEY]
    if changed == "source":
        binding = "a" * 64
    elif changed == "round":
        base = "b" * 64
    elif changed == "execution":
        execution = "c" * 64
    elif changed == "review":
        source["reviewedFacts"] = [{"status": "approved"}]
    else:
        source["conflicts"] = ["other"]
    stale = official_wait.failure_stamp(execution, binding, base, source)
    assert stale != engine.stamps[KEY]
    with engine.queue._db() as db:
        db.execute("INSERT INTO official_failures(path,stamp,attempts,execution) VALUES(?,?,3,?)",
                   (KEY, stale, engine.execution))
    assert import_idle.busy(repo.path, engine.queue.uid)


def test_only_the_worker_can_reset_an_inconsistent_private_failure(worker):
    engine, _ = worker
    repo = engine.repository
    trial = _retry(engine, False)
    execution = official_understanding._processor(engine.vision.execution or engine.vision.identities)
    stamp = official_wait.failure_stamp(execution, trial["binding"], trial["base"], repo.sources()[KEY])
    with engine.queue._db() as db:
        official_wait.failure_rows(db, initialize=True)
        db.execute("INSERT INTO official_failures VALUES(?,?,3,'different')", (KEY, stamp))
    before = engine.queue.path.read_bytes()
    assert import_idle.busy(repo.path, engine.queue.uid)
    assert engine.queue.path.read_bytes() == before
    engine._reset(repo.head().revision, False)
    assert not engine.failures and engine.stamps[KEY] == stamp
    with engine.queue._db() as db:
        assert not official_wait.failure_rows(db).fetchall()


@pytest.mark.parametrize("current", [False, True])
def test_a_late_checkpoint_of_the_previous_round_cannot_pick_the_failure_stamp(worker, current):
    engine, _ = worker
    repo = engine.repository
    earlier = _checkpoint(repo, parked=False)
    trial = _retry(engine, False)
    engine._reset(repo.head().revision, False)
    _save(repo, earlier)
    stamp = official_wait.failure_stamp(engine.execution, trial["binding"],
                                        trial["base"] if current else "", repo.sources()[KEY])
    assert (stamp == engine.stamps[KEY]) == current
    with engine.queue._db() as db:
        db.execute("INSERT INTO official_failures(path,stamp,attempts,execution) VALUES(?,?,3,?)",
                   (KEY, stamp, engine.execution))
    if current:
        with pytest.raises(RuntimeError, match="处理"):
            import_idle.busy(repo.path, engine.queue.uid)
    else:
        assert import_idle.busy(repo.path, engine.queue.uid)
