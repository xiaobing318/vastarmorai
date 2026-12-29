"""Lifecycle, scheduling and two-phase publication without network access."""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from tests.fixtures.manual_store import repo as materials_database
from vastarmorai_mcp_materials.database import Head
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.admin_settings import AdminSettings, CrawlLimitsConflict
from vastarmorai_service_manager.materials_sync import publisher, runtime
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler, daily_slots
from vastarmorai_service_manager.request_gate import Writes


def test_builtin_only_for_managed_catalog(tmp_path):
    config = state.default_config_path()
    service = {"type": "materials", "settings": {"root": str(state.paths().data / "src/vastarmorai-materials")}}
    assert runtime.is_builtin(config, service)
    service["settings"]["root"] = str(tmp_path / "src/vastarmorai-materials")
    assert not runtime.is_builtin(config, service)
    assert not runtime.is_builtin(config, {"type": "websearch"})


def test_beijing_slots():
    prior, following = daily_slots(datetime.fromisoformat("2026-12-16T18:59:59+00:00"), "03:00")
    assert prior.isoformat() == "2026-12-16T03:00:00+08:00"
    assert following.isoformat() == "2026-12-17T03:00:00+08:00"
    assert daily_slots(datetime.fromisoformat("2026-12-16T19:00:00+00:00"), "03:00")[0] == following


@pytest.mark.parametrize("worker_caught_up", [False, True])
def test_admin_index_readiness_belongs_to_the_returned_revision(materials_database, monkeypatch, worker_caught_up):
    from starlette.requests import Request
    from vastarmorai_service_manager.materials_sync.admin import MaterialsAdmin

    repo = materials_database
    service = Scheduler(repo, Mock(), dict, logging.getLogger(__name__), hybrid=True)
    service.set_available(True)
    admin = MaterialsAdmin(SimpleNamespace(controller=SimpleNamespace(materials_sync=service), db=repo.path), Writes())
    request = Request({"type": "http", "path": "/status", "headers": [], "query_string": b""})
    index = service.embedding

    def read():
        result = json.loads(admin.read(request).body)
        assert "_indexedRevision" not in result
        return result

    initial = repo.head()
    index._indexed(initial.revision)
    index._report("ready", 3, 3, "")
    assert read()["hybridStatus"] == "ready"
    overview = repo.overview

    def switch_after_scheduler_snapshot():
        repo.activate(repo.stage(initial.active, {}), initial.active)
        if worker_caught_up:
            index._indexed(repo.head().revision)
            index._report("ready", 4, 4, "")
        return overview()

    with monkeypatch.context() as patch:
        patch.setattr(repo, "overview", switch_after_scheduler_snapshot)
        switched = read()
    assert switched["revision"] == repo.head().revision != initial.revision
    assert switched["hybridStatus"] == "waiting"
    progress = switched["indexProgress"]
    assert progress["done"] == progress["total"] == 0 and progress["reason"]
    if worker_caught_up:
        current = read()
        assert current["hybridStatus"] == "ready" and current["indexProgress"]["done"] == 4
    else:
        assert read()["hybridStatus"] == "waiting"
        repo.rollback(initial.active)
        assert repo.head().active == initial.active and repo.head().revision != initial.revision
        assert read()["hybridStatus"] == "waiting"
        index._report("building", 1, 3, "")
        current = read()
        assert current["hybridStatus"] == "building" and current["indexProgress"]["done"] == 1


@pytest.fixture
def scheduler(monkeypatch):
    from vastarmorai_service_manager import materials_sync

    engine = SimpleNamespace(run=Mock(return_value={"complete": True, "candidate": None}))
    monkeypatch.setattr(materials_sync, "engine", engine, raising=False)
    repo = Mock()
    repo.last_slot.return_value = None
    repo.head.return_value = SimpleNamespace(active=1, previous=None, pending=None, revision="current")
    config = {"enabled": True, "dailyAt": "03:00"}
    publish = Mock()
    publish.capture.return_value = SimpleNamespace(readers=("test",))
    service = Scheduler(repo, publish, lambda: dict(config), logging.getLogger("test"))
    service._writes = Writes()
    service.set_available(True)
    try:
        yield service, config, engine
    finally:
        service.stop()
        assert not service._writes.active
        assert not service._writes.materials_busy


def _settings_store(service, **changes):
    path = state.default_config_path()
    document = state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    document["materialsSync"].update(changes)
    state.write_json(path, document)
    service.settings = lambda: runtime.read_schedule(path)
    return AdminSettings(path)


def test_reasoning_change_is_model_bound_and_only_retires_effective_changes(scheduler, materials_database, monkeypatch):
    from vastarmorai_service_manager.materials_sync import preview_policy, preview_store, vision
    from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake

    service, _, _ = scheduler
    service.repository = materials_database
    store = _settings_store(service)
    other = AdminSettings(store.path)
    original = store.materials_snapshot()
    identity = "b" * 64
    manual = {"reasoningEffort": "fast", "reasoningModel": identity}
    with pytest.raises(ValueError):
        service.save_settings(store, original["revision"], manual)
    service.intake = Intake(materials_database)
    service.vision = worker = vision.VisionRuntime(SimpleNamespace(store=store), service)
    worker.writes = service._writes
    worker._weights = dict(model=identity, text="text", visual="visual", transcription="ocr")
    monkeypatch.setattr(vision.model, "alive", lambda target: True)
    levels = ("fast", "thorough")
    worker._bind((1, 2, 3), levels)
    assert worker.reasoning()["effective"] == "thorough"
    initial = worker.preview_generation
    assert initial
    for invalid in ({"reasoningEffort": "bogus"}, {"reasoningModel": "a" * 64}, {"reasoningModel": ""}):
        with pytest.raises(ValueError):
            service.save_settings(store, original["revision"], manual | invalid)
        assert other.materials_snapshot() == original
    highest = service.save_settings(store, original["revision"], {
        **manual, "validityEffort": "fast", "reasoningEffort": "thorough",
        "reviewEffort": "thorough", "previewEffort": "thorough",
    })
    assert highest["settings"]["reasoningEffort"] == "thorough"
    assert worker.current()
    assert worker.reasoning()["savedByStage"] == worker.reasoning()["effectiveByStage"] == {
        "validity": "fast", "understand": "thorough", "verify": "thorough", "public_review": "thorough",
    }
    with preview_store.connection(service.intake) as db:
        assert preview_policy.read(db).generation == initial
    with pytest.raises(ValueError):
        service.save_settings(store, highest["revision"], {"reasoningEffort": "fast"})
    saved = service.save_settings(store, highest["revision"], manual)
    assert not worker.current()
    with preview_store.connection(service.intake) as db:
        assert preview_policy.read(db).generation == initial
    assert not other.reset_reasoning(identity, {"reasoningEffort": "thorough"}, current=lambda: True)
    assert not other.reset_reasoning("a" * 64, {"reasoningEffort": "fast"}, current=lambda: True)
    assert other.materials_snapshot() == saved
    later = service.save_settings(store, saved["revision"], {"idleSeconds": 40})
    assert later["settings"] == saved["settings"] | {"idleSeconds": 40}
    worker._bind((1, 2, 3), levels)
    assert worker.reasoning()["effective"] == "fast"
    assert worker.preview_generation == initial
    review = service.save_settings(store, later["revision"], {"reviewEffort": "fast", "reasoningModel": identity})
    worker._bind((1, 2, 3), levels)
    assert worker.reasoning()["effectiveByStage"]["verify"] == "fast"
    assert worker.preview_generation == initial
    changed = service.save_settings(store, review["revision"], {
        "validityEffort": "thorough", "previewEffort": "fast", "reasoningModel": identity,
    })
    with preview_store.connection(service.intake) as db:
        assert not preview_policy.read(db).enabled("visual")
    worker._bind((1, 2, 3), levels)
    second = worker.preview_generation
    assert second and second != initial
    assert worker.reasoning()["effectiveByStage"] == {
        "validity": "thorough", "understand": "fast", "verify": "fast", "public_review": "fast",
    }
    partial = service.save_settings(store, changed["revision"], {"reasoningEffort": "auto"})
    assert partial["settings"]["reasoningModel"] == identity
    worker._bind((1, 2, 3), levels)
    assert worker.preview_generation == second
    restored = service.save_settings(store, partial["revision"], {
        "validityEffort": "auto", "reviewEffort": "auto", "previewEffort": "auto",
    })
    assert restored["settings"] == original["settings"] | {"idleSeconds": 40}
    worker._bind((1, 2, 3), levels)
    assert worker.reasoning()["effective"] == "thorough" and worker.preview_generation not in (initial, second)
    service.save_settings(store, restored["revision"], manual)
    worker._weights["model"] = "c" * 64
    worker._bind((1, 2, 4), levels)
    assert worker.reasoning()["effective"] == "thorough" and worker.reasoning()["notice"]
    assert other.materials_snapshot() == restored


@pytest.mark.parametrize("failure", ["retirement", "save"])
def test_reasoning_write_failure_reprobes_without_saving(scheduler, monkeypatch, failure):
    from vastarmorai_service_manager.materials_sync import preview_store

    service, _, _ = scheduler
    store = _settings_store(service)
    original = store.materials_snapshot()
    service.vision = Mock(scheduler=service)
    service.vision.reasoning.return_value = {"ready": True, "effectiveByStage": {"public_review": "strong"},
                                            "levels": ["quick", "strong"]}
    retire = Mock(side_effect=OSError if failure == "retirement" else None)
    write = Mock(side_effect=OSError)
    monkeypatch.setattr(preview_store, "invalidate_reasoning", retire)
    monkeypatch.setattr(state, "write_json", write)
    with pytest.raises(OSError):
        service.save_settings(store, original["revision"], {"previewEffort": "quick", "reasoningModel": "a" * 64})
    assert write.call_count == int(failure == "save")
    retire.assert_called_once()
    service.vision.reasoning_changed.assert_called_once_with(
        frozenset({"public_review"}), settings=original["settings"])
    assert store.materials_snapshot() == original


@pytest.mark.parametrize("action", ["scheduled", "update", "check", "supplement"])
def test_all_crawls_reserve_one_snapshot_through_report_persistence(scheduler, action):
    service, _, engine = scheduler
    limits = CrawlLimits(requests_per_second=6, max_in_flight=17, parser_threads=7,
                         network_retries=0, max_round_minutes=90, max_requests=7500)
    store = _settings_store(service, enabled=True, **limits.as_dict())
    snapshot = store.materials_snapshot()
    changes = {"enabled": True, "dailyAt": "03:00", "parserThreads": "auto"}
    started, release = threading.Event(), threading.Event()

    def persist(*args):
        started.set()
        assert release.wait(5)

    service.repository.finish.side_effect = persist
    try:
        if action == "scheduled":
            service.tick(datetime.fromisoformat("2026-12-17T05:01:00+08:00"))
        else:
            service.submit(action)
        assert started.wait(5)
        arguments = engine.run.call_args.kwargs
        assert arguments["limits"] == limits and "requests_per_second" not in arguments
        assert arguments["check"] == (action == "check")
        assert arguments["supplement"] == (action == "supplement")
        with pytest.raises(CrawlLimitsConflict):
            service.save_settings(store, snapshot["revision"], changes)
        assert store.materials_snapshot() == snapshot
        with pytest.raises(RuntimeError, match="忙"):
            service.submit("check")
    finally:
        release.set()
        service._worker.join(5)
    service.save_settings(store, snapshot["revision"], changes)
    service.submit("update")
    service._worker.join(5)
    assert engine.run.call_args.kwargs["limits"] == replace(limits, parser_threads="auto")
    assert arguments["limits"] == limits


def test_admission_waits_for_settings_replace_and_sees_every_change(scheduler, monkeypatch):
    service, _, engine = scheduler
    store = _settings_store(service)
    snapshot = store.materials_snapshot()
    settings = {**snapshot["settings"], **CrawlLimits().as_dict()}
    saving, submitting, release = threading.Event(), threading.Event(), threading.Event()
    write = state.write_json

    def pause_replace(path, document):
        if path == store.path:
            saving.set()
            assert release.wait(5)
        write(path, document)

    def submit():
        submitting.set()
        return service.submit("check")

    monkeypatch.setattr(state, "write_json", pause_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(service.save_settings, store, snapshot["revision"], settings)
        try:
            assert saving.wait(5) and service._lock.locked()
            start = pool.submit(submit)
            assert submitting.wait(5)
            service.repository.start.assert_not_called()
        finally:
            release.set()
        assert save.result(timeout=5)["settings"] == settings
        start.result(timeout=5)
    service._worker.join(5)
    assert engine.run.call_args.kwargs["limits"] == CrawlLimits()


@pytest.mark.parametrize("cancelled", [False, True])
def test_live_progress_is_coalesced_by_phase_time_and_finish(scheduler, monkeypatch, cancelled):
    service, _, engine = scheduler
    clock = Mock(return_value=10.0)
    monkeypatch.setattr("vastarmorai_service_manager.materials_sync.scheduler.monotonic", clock)

    def run(repo, *, progress, **kwargs):
        for i in range(5):
            clock.return_value = 10.0 + i * 0.5
            progress({"phase": "pages" if i < 3 else "assets", "done": i})
            assert service.status()["progress"]["done"] == i
        if cancelled:
            raise CancelledError
        return {"complete": True}

    engine.run.side_effect = run
    service.submit("update")
    service._worker.join(5)
    assert [call.args[1]["done"] for call in service.repository.progress.call_args_list] == [0, 2, 3, 4]
    assert service.repository.finish.call_args.args[1] == ("cancelled" if cancelled else "success")


def test_export_delays_the_scheduled_run_without_consuming_it(scheduler):
    service, _, engine = scheduler
    now = datetime.fromisoformat("2026-12-17T05:01:00+08:00")
    service._writes.materials_busy = True
    with pytest.raises(RuntimeError, match="导出"):
        service.submit("update")
    service.tick(now)
    assert not service.repository.start.called
    service._writes.materials_busy = False
    service.tick(now)
    service._worker.join(5)
    assert engine.run.call_count == 1
    service.tick(now)
    assert service.repository.start.call_count == 1


def test_failed_admission_releases_export_slot(scheduler):
    service, _, _ = scheduler
    service.repository.start.side_effect = OSError("disk full")
    with pytest.raises(OSError):
        service.submit("check")
    assert not service._writes.materials_busy
    assert not service._writes.active


def test_schedule_preserves_unrelated_files(tmp_path, monkeypatch):
    from vastarmorai_service_manager.materials_sync.scheduler import save_activation

    monkeypatch.setattr(state, "data_dir", lambda _: tmp_path)
    marker = tmp_path / "materials.activation.json"
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="归属"):
        save_activation(tmp_path / "config.json", "03:00")
    assert marker.read_text(encoding="utf-8") == "{}"


def _saved_schedule(service, previous, daily_at, when, monkeypatch):
    from vastarmorai_service_manager.materials_sync import scheduler as scheduling

    store = _settings_store(service, enabled=previous[0], dailyAt=previous[1])
    service._schedule = previous
    save = scheduling.save_activation
    monkeypatch.setattr(scheduling, "save_activation",
                        lambda *args, **kwargs: save(*args, now=datetime.fromisoformat(when), **kwargs))
    store.save_materials(store.materials_snapshot()["revision"], {"enabled": True, "dailyAt": daily_at})
    service.repository.advance_slot.assert_not_called()


def test_plan_saved_before_first_builtin_instance_skips_only_earlier_slots(scheduler, tmp_path, monkeypatch):
    from vastarmorai_service_manager.materials_sync.scheduler import activation_slot, save_activation

    service, config, engine = scheduler
    monkeypatch.setattr(state, "data_dir", lambda _: tmp_path)
    path = tmp_path / "config.json"
    save_activation(path, "03:00", datetime.fromisoformat("2026-12-17T04:00:00+08:00"))
    assert activation_slot(path, {**config, "dailyAt": "05:00"}) is None
    assert activation_slot(path, {**config, "enabled": False}) is None
    config["skipThrough"] = activation_slot(path, config)
    service.tick(datetime.fromisoformat("2026-12-17T04:01:00+08:00"))
    service.repository.advance_slot.assert_called_once_with("2026-12-17T03:00:00+08:00")
    assert service._worker is None
    service.tick(datetime.fromisoformat("2026-12-19T04:01:00+08:00"))
    service._worker.join(5)
    assert engine.run.call_count == 1
    assert service.repository.start.call_args.args[1:] == ("scheduled", "2026-12-19T03:00:00+08:00")


def test_hot_enable_then_immediate_restart_does_not_catch_up(scheduler, monkeypatch):
    service, _, engine = scheduler
    _saved_schedule(service, (False, "03:00"), "03:00", "2026-12-17T03:30:00+08:00", monkeypatch)
    restart = Scheduler(service.repository, service.publisher, service.settings, service.log)
    restart._writes = Writes()
    restart.set_available(True)
    restart.tick(datetime.fromisoformat("2026-12-17T03:30:01+08:00"))
    service.repository.advance_slot.assert_called_once_with("2026-12-17T03:00:00+08:00")
    assert restart._worker is None
    engine.run.assert_not_called()


@pytest.mark.parametrize("old", [(False, "03:00"), (True, "04:00")])
def test_enabling_or_retiming_just_before_deadline_runs_the_new_slot_once(scheduler, monkeypatch, old):
    service, _, engine = scheduler
    _saved_schedule(service, old, "03:00", "2026-12-17T02:59:59+08:00", monkeypatch)
    after = datetime.fromisoformat("2026-12-17T03:00:01+08:00")
    service.tick(after)
    service._worker.join(5)
    service.tick(after)
    service.repository.advance_slot.assert_called_once_with("2026-12-16T03:00:00+08:00")
    assert service.repository.start.call_args.args[2] == "2026-12-17T03:00:00+08:00"
    assert engine.run.call_count == 1


def test_failed_retime_does_not_consume_deferred_old_slot(scheduler, monkeypatch):
    from vastarmorai_service_manager.materials_sync import scheduler as scheduling

    service, _, engine = scheduler
    original = scheduling.save_activation
    _saved_schedule(service, (False, "03:00"), "03:00", "2026-12-17T02:59:59+08:00", monkeypatch)
    service._running = "manual"
    after = datetime.fromisoformat("2026-12-17T03:30:00+08:00")
    service.tick(after)
    assert service._last == "2026-12-16T03:00:00+08:00"
    monkeypatch.setattr(scheduling, "save_activation", lambda *a, **kw: original(*a, now=after, **kw))
    store = AdminSettings(state.default_config_path())
    write = state.write_json

    def fail_config(path, document):
        if path == store.path:
            raise OSError("disk full")
        write(path, document)

    monkeypatch.setattr(state, "write_json", fail_config)
    with pytest.raises(OSError, match="disk full"):
        store.save_materials(store.materials_snapshot()["revision"], {"enabled": True, "dailyAt": "03:15"})
    assert service.settings()["skipThrough"] == "2026-12-16T03:00:00+08:00"
    service._running = None
    service.tick(after)
    service._worker.join(5)
    service.tick(after)
    assert service.repository.start.call_args.args[2] == "2026-12-17T03:00:00+08:00"
    assert engine.run.call_count == 1


@pytest.mark.parametrize("decision", ["reject", "revoke", "approve"])
def test_review_does_not_require_live_readers_to_commit_a_deny(scheduler, monkeypatch, decision):
    from vastarmorai_service_manager.materials_sync import reviews

    service, _, _ = scheduler
    events = []

    def capture():
        events.append("capture")
        raise RuntimeError("reader unavailable")

    def apply(*args, **kwargs):
        events.append("apply")
        return {"complete": True, "candidate": None if decision == "reject" else 2}

    monkeypatch.setattr(reviews, "validate", Mock())
    monkeypatch.setattr(reviews, "apply", apply)
    service.publisher.capture.side_effect = capture
    task = service.submit("review", review={"version": 1, "revision": "current", "ids": ["entry"],
                                            "action": decision})
    service._worker.join(5)
    expected = {"reject": ["apply"], "revoke": ["apply", "capture"], "approve": ["capture"]}
    assert events == expected[decision]
    assert service.repository.finish.call_args.args[:2] == (task, "success" if decision == "reject" else "failed")
    service.publisher.publish.assert_not_called()


def test_review_uses_the_same_single_flight_publication(scheduler, monkeypatch):
    from vastarmorai_service_manager.materials_sync import reviews

    service, _, engine = scheduler
    request = {"version": 1, "revision": "current", "ids": ["entry"], "action": "approve"}
    validate = Mock(side_effect=ValueError("stale"))
    monkeypatch.setattr(reviews, "validate", validate)
    with pytest.raises(ValueError):
        service.submit("review", review=request)
    assert not service.repository.start.called
    validate.side_effect = None
    result = {"candidate": 2, "complete": True, "counts": {"records": 1}}
    apply = Mock(return_value=result)
    monkeypatch.setattr(reviews, "apply", apply)
    task = service.submit("review", review=request)
    service._worker.join(5)
    service.repository.start.assert_called_once_with(task, "review", None)
    apply.assert_called_once_with(service.repository, **request, cancelled=service._cancelled)
    service.publisher.publish.assert_called_once_with(service.publisher.capture.return_value, 1, 2,
                                                       service._cancelled, task=task, report=result)
    assert service._last is None
    engine.run.assert_not_called()
    assert service.repository.finish.call_args.args[:2] == (task, "success")


@pytest.mark.parametrize("failure", ["", "cursor", "publish"])
def test_supplement_commits_cursor_only_after_publication(scheduler, monkeypatch, failure):
    from vastarmorai_service_manager.materials_sync import external

    service, _, engine = scheduler
    events = []
    report = {"candidate": 2, "complete": True, "external": {"articles": 1}}
    engine.run.return_value = report
    service.repository.finish.side_effect = lambda *args: events.append("finish")

    def committed(repo, data):
        events.append("cursor")
        if failure == "cursor":
            raise OSError("cache unavailable")

    monkeypatch.setattr(external, "committed", committed)
    if failure == "publish":
        service.publisher.publish.side_effect = RuntimeError("preload failed")
    task = service.submit("supplement")
    service._worker.join(5)
    assert engine.run.call_args.kwargs["supplement"] and not engine.run.call_args.kwargs["check"]
    assert events == (["finish"] if failure == "publish" else ["finish", "cursor"])
    expected = "failed" if failure == "publish" else "success"
    assert service.repository.finish.call_args.args[:2] == (task, expected)
    assert service._last is None and not service._writes.failed


def test_metadata_commit_uses_captured_reader_set_and_revision(scheduler):
    service, _, engine = scheduler
    def collect(repo, *, refresh, **_):
        refresh(1, sources={}, assets={}, links={})
        return {"complete": True, "candidate": None}

    engine.run.side_effect = collect
    service.publisher.refresh.side_effect = RuntimeError("reader set changed")
    task = service.submit("update")
    service._worker.join(5)
    service.publisher.refresh.assert_called_once_with(service.publisher.capture.return_value, 1,
                                                      sources={}, assets={}, links={})
    assert service.repository.finish.call_args.args[:2] == (task, "failed")
    assert not service.repository.refresh.called
    assert not service.publisher.publish.called


def test_persistent_slot_catchup_once_and_manual_is_independent(scheduler):
    service, config, engine = scheduler
    now = datetime.fromisoformat("2026-12-17T05:01:00+08:00")
    service.tick(now)
    service._worker.join(5)
    assert service.repository.start.call_args.args[2] == "2026-12-17T03:00:00+08:00"
    service.tick(now)
    assert engine.run.call_count == 1
    service.submit("check")
    service._worker.join(5)
    assert engine.run.call_args.kwargs["check"]
    assert not service.publisher.publish.called
    restart = Scheduler(service.repository, service.publisher, service.settings, service.log)
    restart._writes = Writes()
    restart._last = service._last
    restart.set_available(True)
    restart.tick(now)
    assert restart._worker is None
    config["enabled"] = False
    service.tick(now)
    assert service.status()["nextAt"] is None
    config.update(enabled=True, dailyAt="04:00")
    service.tick(now)
    service.repository.advance_slot.assert_called_once_with("2026-12-17T04:00:00+08:00")
    assert service.status()["nextAt"] == "2026-12-18T04:00:00+08:00"
    assert engine.run.call_count == 2


def test_admission_single_flight_and_maintenance_cancellation(scheduler):
    service, _, engine = scheduler
    ready = threading.Event()
    release = threading.Event()

    def block(repo, *, cancelled, progress, **_):
        progress({"pages": 10})
        ready.set()
        assert release.wait(5)
        assert cancelled()
        raise CancelledError

    engine.run.side_effect = block
    task = service.submit("update")
    assert ready.wait(5)
    assert service._writes.materials_busy
    assert service.status()["progress"] == {"pages": 10}
    with pytest.raises(RuntimeError):
        service.submit("update")
    assert not service._writes.drain()
    assert service._writes.active == 1
    release.set()
    service._worker.join(5)
    service.repository.finish.assert_called_once_with(task, "cancelled", {})
    assert service._writes.drain()
    with pytest.raises(RuntimeError):
        service.submit("check")
    service._writes.resume()
    service.set_available(False)
    with pytest.raises(RuntimeError):
        service.submit("update")


@pytest.mark.parametrize("point", ["preload", "stop", "after_commit"])
def test_publication_finalization_is_atomic_and_respects_a_lost_ack(scheduler, materials_database, point):
    service, _, engine = scheduler
    service.repository = repo = materials_database
    parent = repo.head().active

    def publish(targets, old, version, cancelled, *, task, report):
        if point == "stop":
            service._stop.set()
            assert cancelled()
            raise CancelledError
        if point == "after_commit":
            repo.activate(version, old, task=task, report=dict(report))
            # A late completion must never discard the next operation.
            repo.prepare_rollback(old)
            raise RuntimeError("lost acknowledgement")
        raise RuntimeError("topology changed")

    engine.run.side_effect = lambda *a, **kw: {"complete": True, "candidate": repo.stage(parent, {})}
    service.publisher.publish.side_effect = publish
    task = service.submit("update")
    service._worker.join(5)
    assert not service._worker.is_alive() and not service._writes.failed
    status = {"preload": "failed", "stop": "interrupted", "after_commit": "success"}[point]
    assert repo.report(task)["status"] == status
    if point == "after_commit":
        assert repo.head().active == repo.report(task)["report"]["published"] != parent
        assert repo.head().pending == parent
        assert service.status()["error"] is None
    else:
        assert repo.head().pending is None and repo.head().active == parent
        assert repo.confirmed_versions() == (parent,)
        if point == "preload":
            assert service.status()["error"] == "topology changed"


@pytest.mark.parametrize("committed", [False, True])
def test_shutdown_during_publication_recovers_exact_task_and_pointer(scheduler, materials_database, committed):
    service, _, engine = scheduler
    service.repository = repo = materials_database
    parent = repo.head().active
    publishing = threading.Event()

    def publish(targets, old, version, cancelled, *, task, report):
        if committed:
            repo.activate(version, old, task=task, report=dict(report))
        publishing.set()
        assert service._stop.wait(5)
        if cancelled():
            raise CancelledError

    engine.run.side_effect = lambda *a, **kw: {"complete": True, "candidate": repo.stage(parent, {})}
    service.publisher.publish.side_effect = publish
    task = service.submit("update")
    assert publishing.wait(5) and service._writes.active == 1
    service._writes.begin_stop()
    service.stop()
    assert service._writes.finish_stop(timeout=0) == 0
    assert not service._worker.is_alive()
    repo.initialize(repo.path.parent / "unused-seed")
    result = repo.report(task)
    assert result["status"] == ("success" if committed else "interrupted")
    assert repo.head().pending is None
    if committed:
        assert repo.head().active == result["report"]["published"] != parent
    else:
        assert repo.head().active == parent and repo.confirmed_versions() == (parent,)


def test_rollback_validates_displayed_pair(scheduler):
    service, _, _ = scheduler
    service.repository.head.return_value.previous = 2
    with pytest.raises(ValueError):
        service.submit("rollback", expected=(2, 1))
    service.repository.prepare_rollback.return_value = 2
    service.submit("rollback", expected=(1, 2))
    service._worker.join(5)
    assert service.publisher.publish.call_args.args[1:3] == (1, 2)


def test_switching_to_retained_version_requires_matching_revision(scheduler):
    service, _, engine = scheduler
    service.repository.head.return_value = Head(4, 3, None, 6, "test", 7)
    revision = service.repository.head().revision
    service.repository.confirmed_versions.return_value = (4, 3, 2)
    for target, token in ((2, None), (2, "obsolete"), (1, revision), (4, revision), (True, revision)):
        with pytest.raises(ValueError):
            service.submit("rollback", expected=(4, target), revision=token)
    service.repository.start.assert_not_called()
    service.repository.prepare_rollback.return_value = 2
    task = service.submit("rollback", expected=(4, 2), revision=revision)
    service._worker.join(5)
    service.repository.prepare_rollback.assert_called_once_with(2)
    assert service.publisher.publish.call_args.args[1:3] == (4, 2)
    assert service.publisher.publish.call_args.kwargs["task"] == task
    engine.run.assert_not_called()


@pytest.mark.parametrize("failure", [None, "route", "operation", "epoch", "uuid", "cancel"])
def test_both_rounds_observe_only_the_original_version(monkeypatch, failure):
    identity = processes.identity(os.getpid())
    readers = tuple(publisher.Reader(str(port), port, identity["pid"], identity["createTime"],
                                     identity["executablePath"]) for port in (10231, 10232))
    targets = publisher.Targets("test", 4, b"revision", readers)
    repo = Mock()
    repo.head.return_value = head = Head(1, None, 2, 3, "test", 4)
    observations = []
    version = 1

    def command(payload):
        nonlocal version
        assert payload["head"] == head and payload["targets"] == targets
        if "task" not in payload:
            assert len(observations) == 2
            return targets
        assert len(observations) == 4
        if failure == "route":
            raise RuntimeError("发布已撤回")
        assert payload["task"] == "test" and "published" not in payload["report"]
        payload["report"].update(published=2, prunedVersions=[])
        version = 2
        return targets

    def respond(self, url):
        observations.append((version, httpx.URL(url).port))
        stale = len(observations) == 4
        return httpx.Response(200, json={
            "materialsVersion": version, "materialsPrepared": 2,
            "materialsOperation": 3 if stale and failure == "operation" else 4,
            "materialsEpoch": 2 if stale and failure == "epoch" else 3,
            "materialsUuid": "other" if stale and failure == "uuid" else "test",
        })

    monkeypatch.setattr(httpx.Client, "get", respond)
    coordinator = publisher.Publisher(repo, command, timeout=1)
    report = {"complete": True}

    def publish():
        coordinator.publish(targets, 1, 2, lambda: failure == "cancel" and len(observations) == 4,
                            task="test", report=report)

    if failure:
        with pytest.raises(CancelledError if failure == "cancel" else RuntimeError):
            publish()
        assert version == 1 and "published" not in report
    else:
        publish()
        assert version == 2 and report == {"complete": True, "published": 2, "prunedVersions": []}
    for observed in (observations[:2], observations[2:]):
        assert sorted(observed) == [(1, 10231), (1, 10232)]


def test_disabling_schedule_cancels_scheduled_job_only(scheduler):
    service, config, engine = scheduler
    ready = threading.Event()
    resume = threading.Event()
    now = datetime.fromisoformat("2026-12-17T07:00:00+08:00")

    def wait_for_disable(repo, *, cancelled, **_):
        ready.set()
        assert resume.wait(5) and cancelled()
        raise CancelledError

    engine.run.side_effect = wait_for_disable
    service.tick(now)
    assert ready.wait(5)
    config["enabled"] = False
    service.tick(now)
    resume.set()
    service._worker.join(5)
    assert service.repository.finish.call_args.args[1] == "cancelled"
    engine.run.side_effect = None
    service.submit("update")
    service._worker.join(5)
    assert service.repository.finish.call_args.args[1] == "success"


@pytest.mark.parametrize("scheduled", [False, True])
def test_only_a_successful_disable_cancels_an_active_scheduled_task(scheduler, scheduled):
    service, _, engine = scheduler
    store = _settings_store(service, enabled=True)
    current = store.materials_snapshot()
    started, release = threading.Event(), threading.Event()

    def run(repo, *, cancelled, **kwargs):
        started.set()
        assert release.wait(5)
        if cancelled():
            raise CancelledError
        return {"complete": True}

    engine.run.side_effect = run
    if scheduled:
        service.tick(datetime.fromisoformat("2026-12-17T07:00:00+08:00"))
    else:
        service.submit("update")
    try:
        assert started.wait(5)
        disable = {"enabled": False, "dailyAt": "09:30"}
        with pytest.raises(CrawlLimitsConflict):
            service.save_settings(store, current["revision"], {**disable, "maxInFlight": 1})
        assert not service._cancelled()
        updated = service.save_settings(store, current["revision"], disable)
        assert updated["settings"] == current["settings"] | disable
        assert service._cancelled() == scheduled
    finally:
        release.set()
        service._worker.join(5)
    assert service.repository.finish.call_args.args[1] == ("cancelled" if scheduled else "success")


@pytest.mark.parametrize("operation", ["refresh", "activate"])
def test_reenabling_schedule_cannot_commit_a_cancelled_queued_command(scheduler, monkeypatch, operation):
    from vastarmorai_service_manager.materials_sync import external

    service, _, engine = scheduler
    store = _settings_store(service, enabled=True)
    original = store.path.read_bytes()
    manager = SimpleNamespace(
        run_id="test", route_generation=1, config=SimpleNamespace(path=store.path), store=store,
        materials_sync=service, preparation=SimpleNamespace(writes=service._writes), stop_event=threading.Event(),
    )
    queued, release, finished = threading.Event(), threading.Event(), threading.Event()

    def command(payload):
        if "refresh" in payload or "task" in payload:
            queued.set()
            assert release.wait(5)
        return runtime.publication_command(manager, payload)

    def collect(repo, *, refresh, **kwargs):
        report = {"complete": True, "external": {"articles": 1}}
        if operation == "refresh":
            refresh(1, sources={}, assets={})
        else:
            repo.head.return_value = Head(1, None, 2, 6, "test", 10)
            report["candidate"] = 2
        return report

    monkeypatch.setattr(runtime, "_readers", lambda manager: ("reader",))
    monkeypatch.setattr(external, "committed", Mock())
    service.publisher = publisher.Publisher(service.repository, command)
    monkeypatch.setattr(service.publisher, "_wait", Mock())
    service.repository.finish.side_effect = lambda *args: finished.set()
    engine.run.side_effect = collect
    service.tick(datetime.fromisoformat("2026-12-17T07:00:00+08:00"))
    try:
        assert queued.wait(5)
        before = store.materials_snapshot()
        off = service.save_settings(store, before["revision"], {"enabled": False, "dailyAt": "03:00"})
        service.save_settings(store, off["revision"], before["settings"])
        assert store.path.read_bytes() == original
        # The supervisor must not acquire the scheduler lock while holding the settings lock.
        with service._lock:
            release.set()
            assert finished.wait(5)
    finally:
        release.set()
        service._worker.join(5)
    service.repository.refresh.assert_not_called()
    service.repository.activate.assert_not_called()
    # The owner releases its candidate in the same transaction as finish.
    service.repository.discard.assert_not_called()
    assert service.repository.finish.call_args.args[1] == "cancelled"
    external.committed.assert_not_called()


def test_publication_serializes_configuration_changes_and_drain(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    config = state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    config["materialsSync"]["maxVersions"] = 5
    state.write_json(path, config)
    identity = processes.identity(os.getpid())
    repository = Mock()
    manager = SimpleNamespace(
        run_id="this-run", route_generation=1, database_readers={"materials"}, stop_event=threading.Event(),
        config=SimpleNamespace(path=path), store=SimpleNamespace(_locked=nullcontext),
        instance_states={"materials": {"status": "running", "port": 12340}},
        mcp_owners={"materials": identity},
        runtime={"processes": {"materials": identity}, "endpoints": {"materials": "local"}},
        materials_sync=SimpleNamespace(repository=repository, available=True, scheduled_task_cancelled=False),
        preparation=SimpleNamespace(writes=Writes()),
    )
    monkeypatch.setattr(processes, "listener_ownership", lambda *a, **kwargs: "owned")
    targets = runtime.publication_command(manager, {})
    repository.head.return_value = head = Head(1, None, 2, 6, "test", 10)
    payload = {"targets": targets, "head": head}
    runtime.publication_command(manager, payload)
    repository.activate.assert_not_called()
    manager.route_generation += 1
    confirm = {**payload, "task": "abc", "report": {"complete": False, "candidate": 2}}
    with pytest.raises(RuntimeError, match="已更改"):
        runtime.publication_command(manager, confirm)
    manager.route_generation -= 1
    state.write_json(path, {**config, "materialsSync": {**config["materialsSync"], "dailyAt": "21:00"}})
    with pytest.raises(RuntimeError, match="已更改"):
        runtime.publication_command(manager, confirm)
    path.write_text('{"enabled": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="已更改"):
        runtime.publication_command(manager, confirm)
    state.write_json(path, config)
    manager.preparation.writes.drain()
    with pytest.raises(RuntimeError):
        runtime.publication_command(manager, confirm)
    manager.preparation.writes.resume()
    repository.head.return_value = Head(1, None, 2, 7, "test", 10)
    with pytest.raises(RuntimeError, match="核验状态"):
        runtime.publication_command(manager, confirm)
    repository.activate.assert_not_called()
    repository.head.return_value = head
    runtime.publication_command(manager, confirm)
    repository.activate.assert_called_once_with(2, 1, generation=10, expected_epoch=6, max_versions=5,
                                               task="abc", report=confirm["report"], receipt=None)


def test_two_readers_switch_history_and_publish_partial_update(scheduler, monkeypatch):
    """Exercise the real publication, retention, task and read paths in one process."""
    from vastarmorai_mcp_materials.config import MaterialSettings
    from vastarmorai_mcp_materials.database_index import DatabaseIndex
    from vastarmorai_service_manager.materials_sync.repository import Repository

    service, _, engine = scheduler
    path = state.default_config_path()
    config = state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    state.write_json(path, config)
    seed = path.parent / "seed"
    key = "ServiceSupport/WarrantyPolicy/index.md"
    (seed / key).parent.mkdir(parents=True)
    raw = '''+++
title = "质保政策"
section = "ServiceSupport"
source_url = "https://www.vastarmor.com.cn/policy/"
source_status = "body_verified"
page_type = "warranty_policy"
verified_at = 2026-12-17
+++
质保政策第 1 版。
'''
    (seed / key).write_text(raw, encoding="utf-8")
    service.repository = store = Repository(state.data_dir(path) / "materials.sqlite3")
    store.initialize(seed)
    settings = MaterialSettings(seed, 5, 10, 6000, 24000, database=store.path)
    readers = {port: DatabaseIndex(settings) for port in (10231, 10232)}
    identities = {str(port): processes.identity(os.getpid()) for port in readers}
    manager = SimpleNamespace(
        run_id="test", route_generation=1, stop_event=threading.Event(), database_readers=set(identities),
        config=SimpleNamespace(path=path), store=SimpleNamespace(_locked=nullcontext), mcp_owners=identities,
        instance_states={str(port): {"status": "running", "port": port} for port in readers},
        runtime={"processes": identities, "endpoints": identities},
        materials_sync=service, preparation=SimpleNamespace(writes=service._writes),
    )
    monkeypatch.setattr(processes, "listener_ownership", lambda *a, **kwargs: "owned")
    service.publisher = publisher.Publisher(store, lambda data: runtime.publication_command(manager, data), timeout=2)
    observations = []
    lose_ack = False

    def respond(self, url):
        index = readers[httpx.URL(url).port]
        index.refresh_if_changed()
        observations.append(index.search("ServiceSupport", "质保")["materialsVersion"])
        if lose_ack and len(observations) == 4:
            return httpx.Response(503)
        return httpx.Response(200, json=index.health())

    def collect(repo, **kwargs):
        active = store.head().active
        version = engine.run.call_count + 1
        candidate = repo.stage(active, {key: raw.replace("第 1", f"第 {version}")})
        return {"candidate": candidate, "complete": version != 4, "parent": active,
                "collection": {"durationMs": {"pages": 10}}}

    monkeypatch.setattr(httpx.Client, "get", respond)
    engine.run.side_effect = collect
    for parent, target in ((1, 2), (2, 3), (3, 1), (1, 4)):
        observations.clear()
        if target == 1:
            task = service.submit("rollback", expected=(3, 1), revision=store.head().revision)
        else:
            task = service.submit("update")
        service._worker.join(5)
        assert not service._worker.is_alive()
        assert observations == [parent] * 4
        assert store.head().active == target and store.head().pending is None
        assert all(reader.health()["materialsVersion"] == target for reader in readers.values())
        outcome = store.report(task)
        assert outcome["status"] == "success" and outcome["report"]["published"] == target
        if target != 1:
            durations = outcome["report"]["collection"]["durationMs"]
            assert durations["pages"] == 10 and min(durations["preload"], durations["publish"]) >= 0
        else:
            assert "collection" not in outcome["report"]
    assert store.confirmed_versions() == (4, 3, 1)
    assert outcome["report"]["parent"] == 1 and not outcome["report"]["complete"]
    assert outcome["report"]["prunedVersions"] == [2] and "部分" in service.status()["error"]

    # A lost second acknowledgement must leave the readers on v4 and keep v1.
    observations.clear()
    lose_ack = True
    task = service.submit("update")
    service._worker.join(5)
    assert observations == [4] * 4 and store.report(task)["status"] == "failed"
    assert store.confirmed_versions() == (4, 3, 1)
    assert store.head().pending is None and store.head().active == 4
    assert all(reader.health()["materialsPrepared"] is None for reader in readers.values())


def test_missing_embedding_weights_do_not_prevent_lexical_search(tmp_path, monkeypatch):
    from vastarmorai_service_manager.config import load_config
    from vastarmorai_service_manager.materials_sync import activity
    from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime

    config = load_config(Path(__file__).resolve().parents[1] / "vastarmorai.json", validate_files=False)
    manager = Mock(config=replace(config, models_root=tmp_path))
    runtime = EmbeddingRuntime(True, logging.getLogger("test"))
    gate = Mock()
    gate.ready.return_value = False
    monkeypatch.setattr(activity, "IdleGate", Mock(return_value=gate))
    runtime.launch(manager)
    assert runtime.status == "waiting" and runtime.arguments()
    notified = threading.Event()
    original = runtime._report

    def notify(*args):
        original(*args)
        if runtime.status == "unavailable":
            notified.set()

    monkeypatch.setattr(runtime, "_report", notify)
    try:
        runtime.start(Mock(available=True, settings=lambda: {}), Writes())
        assert notified.wait(5)
        assert "缺少" in runtime.snapshot()["indexProgress"]["reason"]
        gate.ready.assert_not_called()
        manager.admin_command.assert_not_called()
        manager.spawn.assert_not_called()
    finally:
        runtime.stop()
