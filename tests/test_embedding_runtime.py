"""The optional model can start, fail and restart without restarting MCP."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
import logging
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import embedding_model, embedding_runtime, embeddings
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.request_gate import Writes
from vastarmorai_service_manager.supervisor import cleanup_runtime_files


def material(root):
    return MaterialSettings(root, 2, 10, 600, 1000, embedding_state=root / "materials-embedding.json")


def test_ephemeral_descriptor_replacement_and_cleanup():
    directory = state.paths().state / ("1" * 32)
    settings = material(directory)
    path = settings.embedding_state
    key = directory / "materials-embedding-0123456789abcdef.key"
    first = EmbeddingSettings(41234, "a" * 64, 123, 1.23, "custom", str(key), 1024)
    assert current_embedding(settings) is None
    assert current_embedding(replace(settings, embedding_state=None, embedding=first)) == first
    state.write_json(path, asdict(first))
    key.write_text("b" * 64)
    (directory / "embedding-cache-0123456789abcdef").mkdir()
    (directory / "materials-embedding.ini").touch()
    assert current_embedding(settings) == first
    second = replace(first, port=41235, pid=124, started=2.34)
    state.write_json(path, asdict(second))
    assert current_embedding(settings) == second
    for bad in ({}, {**asdict(first), "pid": True}, {**asdict(first), "port": 65536},
                {**asdict(first), "digest": "a" * 2048}, {**asdict(first), "dimensions": None},
                {**asdict(first), "api_key_file": str(directory.parent / key.name)}):
        state.write_json(path, bad)
        assert current_embedding(settings) is None
    path.write_text("{", encoding="utf-8")
    assert current_embedding(settings) is None
    cleanup_runtime_files(directory.parent, {"runId": directory.name})
    assert not directory.exists()


def test_disabled_worker_is_inert():
    worker = EmbeddingRuntime(False, logging.getLogger("test"))
    worker.launch(Mock())
    worker.start(Mock(), Writes())
    assert worker.snapshot()["hybridStatus"] == "disabled"
    assert not worker.arguments() and worker._worker is None
    worker.stop()


def test_embedding_width_follows_calibrated_snapshot_and_reserves_a_query_slot():
    engine = EmbeddingRuntime(True, Mock())
    engine._scheduler = SimpleNamespace(vision=SimpleNamespace())
    preset = SimpleNamespace(options={"parallel": "8"})
    assert engine._parallelism(preset) == 1
    for value, expected in ((2, 2), (1, 1), (7, 7), (8, 7), (True, 1), (None, 1), (-1, 1)):
        engine._scheduler.vision.embedding_parallelism = value
        assert engine._parallelism(preset) == expected
    engine._scheduler.vision.embedding_parallelism = 4
    preset.options["parallel"] = "1"
    assert engine._parallelism(preset) == 1


def test_sparse_embedding_widths_are_selected_after_slot_and_queue_limits():
    engine = EmbeddingRuntime(True, Mock())
    approved = {1, 3}
    select = Mock(side_effect=lambda limit: max(n for n in approved if n <= limit))
    engine._scheduler = SimpleNamespace(vision=SimpleNamespace(embedding_parallelism=3, embedding_width=select))
    preset = SimpleNamespace(options={"parallel": "8"})
    assert engine._parallelism(preset) == 3
    assert engine._parallelism(preset, 2) == 1
    select.assert_called_with(2)
    preset.options["parallel"] = "3"  # Exactly two idle slots after reserving one.
    assert engine._parallelism(preset, 7) == 1
    select.assert_called_with(2)
    approved.add(2)
    assert engine._parallelism(preset, 7) == 2
    select.side_effect = None
    select.return_value = 3
    assert engine._parallelism(preset, 7) == 1


async def test_only_owning_task_can_release_a_vision_lease():
    engine = EmbeddingRuntime(False, Mock())
    assert engine.vision_allowed(reserve=True, background=True)

    async def competing():
        engine.release_vision()
        return engine.vision_allowed(reserve=True)

    assert not await asyncio.create_task(competing())
    await asyncio.to_thread(engine.release_vision)
    assert not engine.vision_allowed(reserve=True)
    engine.release_vision()
    assert engine.vision_allowed(reserve=True)
    engine.release_vision()


def test_reloading_waits_for_a_turn_taken_during_unavailability(monkeypatch):
    engine = EmbeddingRuntime(True, Mock())
    engine._writes = Writes()
    engine._scheduler = SimpleNamespace(available=True, vision=SimpleNamespace(allow_embedding_overlap=True))
    engine._report("unavailable", 0, 0, "")
    assert engine.vision_allowed(reserve=True, background=True)
    engine._placement("local", "CPU", 0, "")
    engine._report("starting", 0, 0, "")
    assert not engine.vision_allowed(background=True)
    with monkeypatch.context() as patch:
        wait = Mock(side_effect=lambda _: engine.release_vision())
        patch.setattr(engine._stop, "wait", wait)
        assert engine._await_vision_release()
        wait.assert_called_once()
    assert not engine.vision_allowed(reserve=True, background=True)
    engine._stop.set()
    assert not engine._await_vision_release()


@pytest.mark.parametrize("device,allow,background,overlap", [
    ("ROCm0", True, True, False), ("CPU", False, True, False), ("CPU", True, False, False),
    ("CPU", True, True, True),
])
def test_only_calibrated_cpu_index_and_background_gpu_vision_overlap(device, allow, background, overlap):
    engine = EmbeddingRuntime(True, Mock())
    engine._writes = Writes()
    vision = SimpleNamespace(allow_embedding_overlap=allow)
    engine._scheduler = SimpleNamespace(available=True, settings=lambda: {}, vision=vision)
    engine._placement("local", device, 3, "")
    engine._report("ready", 2, 2, "")
    gate, index = Mock(), Mock()
    gate.ready.return_value = True
    assert engine.vision_allowed(reserve=True, background=background)
    engine._advance_knowledge(index, gate)
    assert index.advance.called is overlap
    assert engine._idle(gate) is overlap
    assert engine.vision_allowed(background=background) is overlap
    engine.release_vision()
    assert engine._idle(gate)
    assert not engine.vision_allowed(reserve=True)
    assert engine.vision_allowed(reserve=True, background=True) is (allow and device == "CPU")
    vision.allow_embedding_overlap = False
    assert not engine.vision_allowed(background=True)
    engine.release_vision()


def test_knowledge_lease_survives_unrelated_release_and_rechecks_overlap_between_chunks():
    engine = EmbeddingRuntime(True, Mock())
    engine._writes = Writes()
    vision = SimpleNamespace(allow_embedding_overlap=True)
    engine._scheduler = SimpleNamespace(available=True, settings=lambda: {}, vision=vision)
    engine._placement("local", "CPU", 3, "")
    engine._report("ready", 1, 1, "")
    gate, index = Mock(), Mock()
    gate.ready.return_value = True

    def advance(idle):
        assert idle() and engine.vision_allowed(reserve=True, background=True)
        vision.allow_embedding_overlap = False
        assert not idle()
        engine.release_vision()
        assert not engine.vision_allowed(reserve=True)

    index.advance.side_effect = advance
    engine._advance_knowledge(index, gate)
    assert engine.vision_allowed(reserve=True)
    engine.release_vision()


def test_only_indexing_waits_for_idle_and_hot_settings(monkeypatch):
    worker = EmbeddingRuntime(True, logging.getLogger("test"))
    supervisor = Mock()
    worker.launch(supervisor)
    writes = worker._writes = Writes()
    settings = {"idleSeconds": 15}
    worker._scheduler = Mock(available=True, settings=lambda: dict(settings))
    gate = Mock()
    gate.ready.return_value = True
    assert worker._idle(gate)
    gate.ready.assert_called_once_with(15)
    for field in ("draining", "closed", "materials_busy"):
        setattr(writes, field, True)
        assert not worker._idle(gate)
        setattr(writes, field, False)
    worker._scheduler.available = False
    assert not worker._idle(gate)
    worker._scheduler.available = True
    settings["idleSeconds"] = 25
    gate.ready.return_value = False
    assert not worker._idle(gate)
    gate.ready.assert_called_with(25)
    writes.materials_busy = True
    preset = SimpleNamespace(name="custom")
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: preset)
    monkeypatch.setattr(embedding_model, "fingerprint", lambda *_: "a" * 64)
    monkeypatch.setattr(worker, "_device", lambda _: ("ROCm1", ""))
    serve = Mock()
    monkeypatch.setattr(worker, "_serve", serve)
    worker._generation(gate)
    serve.assert_called_once_with(gate, preset, "a" * 64, "ROCm1", "")
    writes.draining = True
    assert worker.command({"argv": [], "port": 1234}) is None
    supervisor.spawn.assert_not_called()


@pytest.mark.parametrize("mode, states, expected", [
    ("cpu", [], None),
    ("auto", [{}], None),
    ("auto", [OSError()], None),
    ("auto", [None, {"SmartXH": 1}, {"SmartXH": 1}], "ROCm1"),
    ("auto", [{"SmartXH": 1}, {"SmartXH": 2}], None),
])
def test_only_fit_against_confirmed_stable_residents(monkeypatch, mode, states, expected):
    worker = EmbeddingRuntime(True, logging.getLogger("test"))
    manager = Mock()
    manager.config.raw = {"embeddingServer": {"device": mode}, "startup": {"llamaReadyTimeoutSeconds": 5}}
    manager.sampler.loaded_models = AsyncMock(side_effect=states)
    worker.launch(manager)
    worker._scheduler = Mock(available=True)
    worker._writes = Writes()
    fit = Mock(return_value="ROCm1")
    monkeypatch.setattr(embedding_model, "choose_device", fit)
    device, reason = worker._device(Mock())
    assert device == expected and bool(reason) == (expected is None)
    assert fit.call_count == int(len(states) > 1)
    assert manager.sampler.loaded_models.await_count == len(states)


def test_resources_use_verified_embedding_observation_and_expire_without_a_new_probe(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(embedding_runtime, "time", SimpleNamespace(monotonic=clock, time=lambda: 100 + clock()))
    resident = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(embedding_runtime, "_resident", resident)
    gate = Mock()
    gate.ready.return_value = False
    runtime = EmbeddingRuntime(True, logging.getLogger(__name__))
    worker = (12345, 101, 1.)
    monitor = embedding_runtime._HealthMonitor(Mock(), Mock(), worker, gate, verified=runtime._verified)
    runtime._placement("one", "GPU", 0, "", limits={"slots": 8})
    runtime._placement("one", "GPU", 512, "", "observed")
    first = runtime.resource_model()
    assert first["status"] == "loaded" and first["slots"] == 8
    assert first["statusAt"] == first["at"] == 100
    for tick in (5, 10, 15):
        clock.return_value = tick
        monitor()
        assert runtime.resource_model() == first
    clock.return_value = 16
    assert runtime.resource_model() == {**first, "status": "unavailable"}
    assert resident.call_count == 3
    clock.return_value = 20
    resident.side_effect = None
    resident.return_value = worker
    monitor()
    assert runtime.resource_model() == {**first, "at": 120, "statusAt": 120}
    runtime._retiring = True
    runtime._verified()
    assert runtime.resource_model() == {**first, "at": 120, "statusAt": 120, "status": "unavailable"}
    runtime._retiring = False
    runtime._placement("two", "", 0, "")
    assert "slots" not in runtime.resource_model()
    runtime._placement("two", "CPU", 0, "", limits={"slots": 1})
    assert runtime.resource_model()["generation"] != first["generation"]
    restarted = EmbeddingRuntime(True, logging.getLogger(__name__))
    restarted._placement("one", "GPU", 0, "", limits={"slots": 8})
    restarted._placement("one", "GPU", 512, "", "observed")
    assert restarted.resource_model()["generation"] != first["generation"]


def test_ready_health_checks_are_periodic_and_exclude_foreground_load(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(embedding_runtime, "time", SimpleNamespace(monotonic=clock))
    healthy = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(embedding_runtime, "_resident", healthy)
    gate = Mock()
    gate.ready.return_value = True
    monitor = embedding_runtime._HealthMonitor(Mock(), Mock(), (12345, 101, 1.0), gate)
    for tick in range(15):
        clock.return_value = tick
        monitor()
    assert healthy.call_count == 2
    clock.return_value = 15
    gate.ready.return_value = False
    monitor()
    gate.ready.return_value = True
    for tick in (20, 25, 30, 35, 40):
        clock.return_value = tick
        healthy.side_effect = None if tick == 30 else TimeoutError
        healthy.return_value = (12345, 101, 1.0)
        monitor()
    clock.return_value = 45
    with pytest.raises(RuntimeError, match="连续三次"):
        monitor()
    assert healthy.call_count == 9


@pytest.mark.parametrize("exit_reason", ["timeout", "exit", "unhealthy"])
def test_restart_waits_for_retirement_and_revokes_identity(monkeypatch, exit_reason, caplog):
    from vastarmorai_service_manager.materials_sync import activity

    caplog.set_level(logging.DEBUG, logger="test")
    worker = EmbeddingRuntime(True, logging.getLogger("test"))
    root = state.paths().state / ("a" * 32)
    root.mkdir(parents=True)
    supervisor = Mock(directory=root)
    supervisor.config.executable = Path("llama-server")
    supervisor.config.raw = state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    scheduler = Mock(available=True, settings=lambda: {})
    gate = Mock()
    gate.ready.return_value = True
    settings = material(root)
    trace = []
    resumed = threading.Event()
    acknowledged = threading.Event()
    retired = threading.Event()
    counter = 0
    keys = []
    caches = []

    def spawn(*args, embedding_cache):
        nonlocal counter
        counter += 1
        assert embedding_cache.parent == root and not list(embedding_cache.iterdir())
        caches.append(embedding_cache)
        if counter == 1 and exit_reason == "timeout":
            (embedding_cache / "unexpected").touch()
        key = next(root.glob("materials-embedding-*.key"))
        keys.append(key.read_text())
        assert keys[-1] not in str(args)
        trace.append(("spawn", counter, current_embedding(settings)))
        child = Mock(record={"pid": 100 + counter, "createTime": float(counter)})
        child.process.poll.return_value = None
        return child

    def release(role):
        trace.append(("release", role, current_embedding(settings)))
        retired.set()
        acknowledged.wait(5)

    def run_index(path, embedding, cancelled, writes, report, idle, *, log, monitor, parallelism, indexed_revision):
        assert parallelism() == 1
        assert worker.capacity_identity() == [
            "ROCm1" if counter == 1 else "CPU", "custom", 1024, embedding.digest
        ]
        trace.append(("started", embedding.pid, current_embedding(settings)))
        if counter == 1:
            report("ready", 1, 1, "")
            if exit_reason == "timeout":
                raise TimeoutError
            if exit_reason == "unhealthy":
                for _ in range(3):
                    assert not cancelled()
                    monitor._next = 0
                    monitor()
            return
        report("ready", 1, 1, "")
        resumed.set()
        worker._stop.wait(10)

    supervisor.spawn.side_effect = spawn
    supervisor.release_child.side_effect = release
    supervisor.admin_command.side_effect = lambda action, name, payload: worker.command(payload)
    monkeypatch.setattr(activity, "IdleGate", Mock(return_value=gate))
    resident = (11111, 201, 1.5)
    monkeypatch.setattr(embedding_runtime, "_wait_ready", lambda *_: resident)

    def check_resident(*_):
        if exit_reason == "unhealthy" and len(trace) == 2:
            raise TimeoutError
        return resident

    monkeypatch.setattr(embedding_runtime, "_resident", check_resident)
    monkeypatch.setattr(embedding_runtime, "probe_embeddings", lambda s: replace(s, dimensions=1024))
    preset = SimpleNamespace(name="custom", input_bytes_limit=512, options={"parallel": "8"})
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: preset)
    fingerprints = Mock(side_effect=["a" * 64, "b" * 64])
    monkeypatch.setattr(embedding_model, "fingerprint", fingerprints)
    monkeypatch.setattr(embedding_model, "server_args", lambda *_: ["llama-server"])
    monkeypatch.setattr(worker, "_device", lambda _: ("ROCm1", ""))
    monkeypatch.setattr(embeddings, "run_index", run_index)
    worker.launch(supervisor)
    try:
        worker.start(scheduler, Writes())
        worker.start(scheduler, Writes())
        assert retired.wait(5)
        assert counter == 1 and current_embedding(settings) is None
        assert worker.snapshot()["hybridStatus"] == "unavailable"
        assert worker.capacity_identity() == ["", "", 0, ""]
        assert not worker.vision_allowed(reserve=True, background=True)
        assert "materials-index retired" not in caplog.text
        acknowledged.set()
        assert resumed.wait(6)
        assert "materials-index retired" in caplog.text
        if exit_reason == "unhealthy":
            assert "连续三次" in caplog.text
        assert worker.snapshot()["hybridStatus"] == "ready"
        assert worker.snapshot()["indexProgress"] == {"done": 1, "total": 1, "reason": ""}
        assert [event[0] for event in trace] == ["spawn", "started", "release", "spawn", "started"]
        assert trace[0][2] is None and trace[1][2].pid == 101
        assert trace[2] == ("release", "embedding", None)
        assert trace[3][2] is None and current_embedding(settings).pid == 102
        assert current_embedding(settings).input_bytes == 512
        assert current_embedding(settings).digest == "b" * 64
        assert len(set(caches)) == 2
        assert worker.snapshot()["embeddingDevice"] == "CPU"
        assert worker.capacity_identity() == ["CPU", "custom", 1024, "b" * 64]
        assert "b" * 64 not in str(worker.snapshot())
        assert len(set(keys)) == 2 and not any(key in caplog.text for key in keys)
    finally:
        acknowledged.set()
        worker.stop()
    gate.close.assert_called_once()
    assert current_embedding(settings) is None
    assert not list(root.glob("*.key")) and not caches[1].exists()
    if exit_reason == "timeout":
        assert (caches[0] / "unexpected").is_file()
    else:
        assert not caches[0].exists()


def test_readiness_rejects_foreign_listener(monkeypatch):
    child = Mock(record={"name": "embedding", "pid": 123, "createTime": 1.0, "executablePath": "ignored"})
    child.process.poll.return_value = None
    monkeypatch.setattr(embedding_runtime.processes, "listener_ownership", lambda *a, **kw: "foreign")
    with pytest.raises(RuntimeError, match="端口"):
        embedding_runtime._wait_ready(child, Mock(port=12345, pid=123), threading.Event(), 3)
