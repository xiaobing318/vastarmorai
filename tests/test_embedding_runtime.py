"""The optional model can start, fail and restart without restarting MCP."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
import json
import logging
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import httpx
import pytest

from vastarmorai_mcp_materials import embedding_client
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import embedding_model, embedding_placement, embedding_runtime, embeddings
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.materials_sync.knowledge_embeddings import ImageServiceFailed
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


@pytest.mark.parametrize("device", ["ROCm0", "CPU"])
@pytest.mark.parametrize("revision", ["published", None])
def test_only_pinned_background_turns_can_share_a_revision(device, revision):
    engine = EmbeddingRuntime(True, Mock())
    engine._writes = Writes()
    engine._scheduler = SimpleNamespace(available=True, settings=lambda: {})
    engine._placement("local", device, 3, "")
    engine._report("building", 1, 2, "")
    gate, index = Mock(), Mock()
    gate.ready.return_value = True
    assert engine.vision_allowed(reserve=True, background=True, revision=revision)
    engine._advance_knowledge(index, gate)
    assert index.advance.called == bool(revision)
    assert engine._idle(gate) == bool(revision)
    engine._pin_batch("different")
    assert not engine._idle(gate)
    assert engine.vision_allowed(background=True)  # Do not preempt the active vision owner.
    engine.release_vision()
    assert engine._idle(gate)
    assert not engine.vision_allowed(reserve=True)
    assert not engine.vision_allowed(reserve=True, background=True, revision="published")
    engine._pin_batch(None)


def test_knowledge_lease_survives_unrelated_release_and_rechecks_idle_between_chunks():
    engine = EmbeddingRuntime(True, Mock())
    engine._writes = Writes()
    vision = SimpleNamespace(allow_embedding_overlap=True)
    engine._scheduler = SimpleNamespace(available=True, settings=lambda: {}, vision=vision)
    engine._placement("local", "CPU", 3, "")
    engine._report("ready", 1, 1, "")
    gate, index = Mock(), Mock()
    gate.ready.return_value = True

    def advance(idle, *, batch_revision, expected_revision):
        batch_revision("published")
        assert idle() and not engine.vision_allowed(reserve=True, background=True)
        gate.ready.return_value = False
        assert not idle()
        engine.release_vision()
        assert not engine.vision_allowed(reserve=True)
        batch_revision(None)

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
    preset = SimpleNamespace(name="custom", watch_files=Mock())
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: preset)
    monkeypatch.setattr(embedding_model, "fingerprint", lambda *_: "a" * 64)
    monkeypatch.setattr(worker, "_device", lambda _: ("ROCm1", ""))
    serve = Mock()
    monkeypatch.setattr(worker, "_serve", serve)
    worker._generation(gate)
    serve.assert_called_once_with(gate, preset, "a" * 64, "ROCm1", "", ANY)
    writes.draining = True
    assert worker.command({"argv": [], "port": 1234}) is None
    supervisor.spawn.assert_not_called()


@pytest.mark.parametrize("mode, states, expected", [
    ("cpu", [], None),
    ("gpu", [{}], None),
    ("gpu", [OSError()], None),
    ("gpu", [None, {"SmartXH": 1}, {"SmartXH": 1}], "ROCm1"),
    ("gpu", [{"SmartXH": 1}, {"SmartXH": 2}], None),
])
def test_only_fit_against_confirmed_stable_residents(monkeypatch, mode, states, expected):
    worker = EmbeddingRuntime(True, logging.getLogger("test"))
    manager = Mock(directory=Path("."))
    manager.config.raw = {"embeddingServer": {"device": mode}, "startup": {"llamaReadyTimeoutSeconds": 5}}
    manager.sampler.loaded_models = AsyncMock(side_effect=states)
    worker.launch(manager)
    worker._scheduler = Mock(available=True)
    worker._writes = Writes()
    fit = Mock(return_value="ROCm1")
    monkeypatch.setattr(embedding_placement, "choose_device", fit)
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


@pytest.mark.parametrize("exit_reason", ["timeout", "exit", "unhealthy", "main-timeout", "main-changed"])
def test_restart_waits_for_retirement_and_revokes_identity(monkeypatch, exit_reason, caplog):
    from vastarmorai_service_manager.materials_sync import activity

    caplog.set_level(logging.DEBUG, logger="test")
    worker = EmbeddingRuntime(True, logging.getLogger("test"))
    root = state.paths().state / ("a" * 32)
    root.mkdir(parents=True)
    supervisor = Mock(directory=root)
    supervisor.config.path = state.paths().config / "vastarmorai.json"
    supervisor.config.executable = Path("llama-server")
    async def main_status():
        if len(trace) == 2:
            if exit_reason == "main-timeout":
                raise TimeoutError
            if exit_reason == "main-changed":
                return {"new": (11111, 202, 1.6)}
        return {}

    supervisor.sampler.loaded_models = AsyncMock(side_effect=main_status)
    supervisor.config.raw = state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    scheduler = Mock(available=True, settings=lambda: {})
    gate = Mock(limit=6, foreground=0, pressure_history=())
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

    def run_index(path, embedding, cancelled, writes, report, idle, *, log, monitor, parallelism, indexed_revision,
                  batch_revision, readers_ready):
        assert parallelism.snapshot()["parallelLimit"] == 6
        assert parallelism() == 1
        assert worker.capacity_identity()[:3] == ["ROCm1" if counter == 1 else "CPU", "custom", 1024]
        assert len(worker.capacity_identity()[3]) == 64 and worker.capacity_identity()[3] != embedding.digest
        assert worker.resource_target() == (worker.resource_model()["generation"], embedding, resident)
        trace.append(("started", embedding.pid, current_embedding(settings)))
        if counter == 1:
            report("ready", 1, 1, "")
            if exit_reason == "timeout":
                raise TimeoutError
            if exit_reason in {"unhealthy", "main-timeout", "main-changed"}:
                for _ in range(100):
                    if cancelled():
                        break
                    threading.Event().wait(.01)
                assert cancelled()
            return
        report("ready", 1, 1, "")
        resumed.set()
        worker._stop.wait(10)

    supervisor.spawn.side_effect = spawn
    supervisor.release_child.side_effect = release
    supervisor.admin_command.side_effect = lambda action, name, payload: worker.command(payload)
    monkeypatch.setattr(activity, "IdleGate", Mock(side_effect=[gate, Mock(), Mock()]))
    if exit_reason in {"unhealthy", "main-timeout", "main-changed"}:
        original = embedding_runtime._HealthMonitor.__call__

        def unhealthy(self):
            for _ in range(3):
                self._next = 0
                original(self)

        monkeypatch.setattr(embedding_runtime._HealthMonitor, "__call__", unhealthy)
        monkeypatch.setattr(embedding_runtime, "_HEALTH_INTERVAL", 0.01)
    resident = (11111, 201, 2.5)
    monkeypatch.setattr(embedding_runtime, "_wait_ready", lambda *_: resident)

    def check_resident(*_):
        if exit_reason == "unhealthy" and len(trace) == 2:
            raise TimeoutError
        return resident

    monkeypatch.setattr(embedding_runtime, "_resident", check_resident)
    monkeypatch.setattr(embedding_runtime, "request_slots",
                        lambda s, **kwargs: [{"id": i, "is_processing": False} for i in range(s.parallel)])
    def probe(s, *, warmup, before_warmup):
        assert warmup
        before_warmup()
        return replace(s, dimensions=1024)

    monkeypatch.setattr(embedding_runtime, "probe_embeddings", probe)
    profile = json.loads((Path(__file__).resolve().parents[1] / "configure/embeddinggemma-2.embedding.json").read_text())
    preset = embedding_model.Preset("custom", (), (), {**embedding_model._CAPACITY, "kv-unified": "true"}, 512, profile)
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: preset)
    fingerprints = Mock(side_effect=["a" * 64, "b" * 64])
    monkeypatch.setattr(embedding_model, "fingerprint", fingerprints)
    monkeypatch.setattr(embedding_model, "server_args", lambda *_: ["llama-server"])
    gpu = Mock(label="ROCm1", pci=(), totals=(), targets=(), fingerprint="fake")
    gpu.ini_options.return_value = {"device": "ROCm1"}
    monkeypatch.setattr(worker, "_device", lambda _: (gpu, ""))
    monkeypatch.setattr(embeddings, "run_index", run_index)
    from vastarmorai_service_manager.materials_sync import vision_resources
    monkeypatch.setattr(vision_resources.Sampler, "sample", Mock(side_effect=OSError))
    worker.launch(supervisor)
    try:
        worker.start(scheduler, Writes())
        worker.start(scheduler, Writes())
        assert retired.wait(5)
        assert counter == 1 and current_embedding(settings) is None
        assert worker.snapshot()["hybridStatus"] == "unavailable"
        assert worker.capacity_identity() == ["", "", 0, ""]
        assert worker.resource_target() is None
        assert not worker.vision_allowed(reserve=True, background=True)
        assert "materials-index retired" not in caplog.text
        acknowledged.set()
        assert resumed.wait(6)
        assert "materials-index retired" in caplog.text
        if exit_reason in {"unhealthy", "main-timeout"}:
            assert "连续三次" in caplog.text
        if exit_reason == "main-changed":
            assert "主模型进程已更改" in caplog.text
        assert worker.snapshot()["hybridStatus"] == "ready"
        assert worker.snapshot()["indexProgress"] == {"done": 1, "total": 1, "reason": ""}
        assert [event[0] for event in trace] == ["spawn", "started", "release", "spawn", "started"]
        assert trace[0][2] is None and trace[1][2].pid == 101
        assert trace[2] == ("release", "embedding", None)
        assert trace[3][2] is None and current_embedding(settings).pid == 102
        assert current_embedding(settings).parallel == 8
        assert current_embedding(settings).worker_pid == resident[1]
        assert current_embedding(settings).input_bytes == 512
        assert current_embedding(settings).digest == "b" * 64
        assert len(set(caches)) == 2
        assert worker.snapshot()["embeddingDevice"] == "CPU"
        assert worker.capacity_identity()[:3] == ["CPU", "custom", 1024]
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


def test_main_timeouts_accumulate_only_until_a_complete_success(monkeypatch):
    worker = (22222, 123, 5.0)
    monkeypatch.setattr(embedding_runtime, "_resident", lambda *_: worker)
    verify = Mock(side_effect=[TimeoutError, TimeoutError, None, httpx.ReadTimeout("slow"), TimeoutError, TimeoutError])
    monitor = embedding_runtime._HealthMonitor(Mock(), Mock(), worker, Mock(), verified=verify)
    for _ in range(5):
        monitor._next = 0
        monitor()
    monitor._next = 0
    with pytest.raises(RuntimeError, match="连续三次"):
        monitor()


@pytest.mark.parametrize("cause,attempts", [
    (embedding_placement.LowMargin("余量不足"), 2),
    (ValueError("显卡身份已变化"), 1),
    (OSError("显存读数不可用"), 1),
    (embedding_runtime._MainChanged(), 1),
    (ImageServiceFailed("图像嵌入服务故障"), 1),
])
def test_only_verified_shortfall_permits_one_smaller_retry(monkeypatch, cause, attempts):
    worker = EmbeddingRuntime(True, Mock())
    worker.launch(Mock())
    worker._scheduler, worker._writes = Mock(available=True), Writes()
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: Mock())
    monkeypatch.setattr(embedding_model, "fingerprint", lambda *_: "a" * 64)
    worker._device = Mock(side_effect=[(Mock(label="GPU"), ""), (Mock(label="GPU"), "")])
    worker._serve = Mock(side_effect=[cause] * attempts + [None])
    worker._generation(Mock())
    assert worker._device.call_count == attempts
    assert worker._serve.call_count == attempts + 1
    assert worker._serve.call_args.args[3] is None
    assert "改用 CPU" in worker._serve.call_args.args[4]


@pytest.fixture
def loading_worker(tmp_path, monkeypatch):
    directory = state.paths().state / ("7" * 32)
    directory.mkdir(parents=True)
    manager = Mock(directory=directory)
    manager.config.raw = {"startup": {"llamaReadyTimeoutSeconds": 2}}
    manager.sampler.loaded_models = AsyncMock(return_value={})
    runtime = EmbeddingRuntime(True, Mock())
    runtime.launch(manager)
    runtime._scheduler, runtime._writes = Mock(available=True), Writes()
    path = tmp_path / "projection.gguf"
    path.write_bytes(b"GGUFone")
    weight = tmp_path / "weight.gguf"
    weight.write_bytes(b"GGUFmodel")
    profile = json.loads((Path(__file__).resolve().parents[1] / "configure/embeddinggemma-2.embedding.json").read_text())
    preset = embedding_model.Preset("encoder", (weight,), (path,),
                                    {**embedding_model._CAPACITY, "kv-unified": "true"}, 512, profile)
    gpu = Mock(label="GPU")
    resident = (11111, 201, 2.5)
    manager.spawn.return_value = Mock(record={"pid": 100, "createTime": 1.0})
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: preset)
    monkeypatch.setattr(embedding_model, "server_args", lambda *_: ["llama-server"])
    monkeypatch.setattr(embedding_runtime, "_wait_ready", lambda *_: resident)
    monkeypatch.setattr(embedding_runtime, "_resident", lambda *_: resident)
    manager.admin_command.side_effect = lambda action, name, payload: runtime.command(payload)
    monkeypatch.setattr(embedding_placement, "check_launch", Mock())
    return runtime, preset, gpu, resident


@pytest.mark.parametrize("failure", range(5), ids=["loaded", "query", "long", "image", "warmed"])
def test_low_margin_prevents_next_request_and_publication(loading_worker, monkeypatch, failure):
    runtime, preset, gpu, _ = loading_worker
    gate = Mock()
    gate.ready.side_effect = [False, True, False] + [True, True] * 3
    checks, sent = [], []

    def margin(stage):
        if stage == "预热前":
            # Do not mistake a failed idle probe for a granted warmup turn.
            assert gate.ready.call_count == 2 * len(sent) + 5
        checks.append(stage)
        if len(checks) == failure + 1:
            raise embedding_placement.LowMargin(stage)

    def text(settings, prompts, *, timeout):
        sent.append("query" if not sent else "long")
        return [[1.0]]

    gpu.check_margin.side_effect = margin
    monkeypatch.setattr(embedding_client, "router_request",
                        lambda *a, **kw: {"modalities": {"vision": True}, "total_slots": 8})
    monkeypatch.setattr(embedding_client, "request_embeddings", text)
    monkeypatch.setattr(embedding_client, "request_image", lambda *a, **kw: sent.append("image"))
    with pytest.raises(embedding_placement.LowMargin):
        runtime._serve(gate, preset, "a" * 64, gpu, "", preset.watch_files())
    assert checks == ["加载后", "预热前", "预热前", "预热前", "预热后"][:failure + 1]
    assert sent == ["query", "long", "image"][:max(0, failure - 1)]
    runtime._manager.release_child.assert_called_once_with("embedding")
    assert not list(runtime._manager.directory.iterdir())
    assert runtime.resource_target() is None


def _idle_slots():
    return [{"id": i, "is_processing": False} for i in range(8)]


def test_two_complete_slot_observations_are_bound_to_one_worker(monkeypatch):
    worker = (11111, 201, 1.5)
    resident = Mock(return_value=worker)
    read = Mock(side_effect=[_idle_slots(), _idle_slots()[::-1]])
    monkeypatch.setattr(embedding_runtime, "_resident", resident)
    monkeypatch.setattr(embedding_runtime, "request_slots", read)
    embedding_runtime._check_slots(Mock(), SimpleNamespace(parallel=8), worker)
    assert read.call_count == 2 and resident.call_count == 3


@pytest.mark.parametrize("bad", ["missing", "duplicate", "gap", "busy", "wrong-type", "worker"])
@pytest.mark.parametrize("observation", [1, 2])
def test_invalid_post_warmup_slot_evidence_cannot_publish(
        loading_worker, monkeypatch, bad, observation):
    runtime, preset, gpu, worker = loading_worker
    gate = Mock()
    gate.ready.return_value = True
    monkeypatch.setattr(embedding_runtime, "probe_embeddings",
                        lambda s, **kw: replace(s, dimensions=1024))
    invalid = _idle_slots()
    if bad == "missing":
        invalid.pop()
    elif bad == "duplicate":
        invalid[-1]["id"] = 2
    elif bad == "gap":
        invalid[-1]["id"] = 8
    elif bad == "busy":
        invalid[-1]["is_processing"] = True
    elif bad == "wrong-type":
        invalid[0]["id"] = False
    else:
        swapped = (*worker[:2], worker[2] + 1)
        monkeypatch.setattr(embedding_runtime, "_resident", Mock(side_effect=[worker] * observation + [swapped]))
    read = Mock(side_effect=[_idle_slots()] * (observation - 1) + [invalid])
    monkeypatch.setattr(embedding_runtime, "request_slots", read)
    with pytest.raises(RuntimeError if bad == "worker" else ValueError):
        runtime._serve(gate, preset, "a" * 64, gpu, "", preset.watch_files())
    assert read.call_count == observation
    assert not list(runtime._manager.directory.iterdir())
    assert runtime.resource_target() is None and not runtime.capacity_identity()[-1]
    runtime._manager.release_child.assert_called_once_with("embedding")


@pytest.mark.parametrize("changed", ["main", "weights", "maintenance"])
def test_recheck_after_idle_wait_prevents_a_stale_warmup(loading_worker, monkeypatch, changed):
    runtime, preset, gpu, resident = loading_worker
    gate = Mock()

    def idle(seconds):
        if changed == "main":
            runtime._manager.sampler.loaded_models.return_value = {"new": resident}
        if changed == "weights":
            preset.model.write_bytes(b"GGUFnew")
        return True

    def margin(stage):
        if stage == "预热前" and changed == "maintenance":
            runtime._writes.draining = True

    def probe(settings, *, warmup, before_warmup):
        before_warmup()
        pytest.fail("A stale warmup was admitted")

    gate.ready.side_effect = idle
    gpu.check_margin.side_effect = margin
    monkeypatch.setattr(embedding_runtime, "probe_embeddings", probe)
    verify = preset.watch_files()
    if changed == "maintenance":
        runtime._serve(gate, preset, "a" * 64, gpu, "", verify)
    else:
        with pytest.raises(embedding_runtime._MainChanged if changed == "main" else embedding_model.WeightsChanged):
            runtime._serve(gate, preset, "a" * 64, gpu, "", verify)
    runtime._manager.release_child.assert_called_once_with("embedding")
    assert not list(runtime._manager.directory.iterdir())


@pytest.mark.parametrize("stage", ["fit", "retry", "queued", "warmup", "maintenance", "budget", "resident"])
def test_loading_rechecks_weights_residency_and_admission(tmp_path, monkeypatch, loading_worker, stage):
    runtime, preset, gpu, resident = loading_worker
    manager = runtime._manager
    directory = manager.directory

    def swap():
        temporary = tmp_path / "other.gguf"
        temporary.write_bytes(b"GGUFtwo")
        temporary.replace(preset.mmproj)

    def device(preset, previous=None):
        if stage == "fit" or previous is not None:
            swap()
        return gpu, ""

    def command(action, name, payload):
        if payload:
            if stage == "queued":
                swap()
            if stage == "resident":
                manager.sampler.loaded_models.return_value = {"other": resident}
        return runtime.command(payload)

    def probe(settings, *, warmup, before_warmup):
        before_warmup()
        if stage == "maintenance":
            runtime._writes.draining = True
            before_warmup()
            pytest.fail("A new warmup started during maintenance")
        if stage == "warmup":
            swap()
        if stage == "retry":
            raise embedding_placement.LowMargin()
        return replace(settings, dimensions=1024)

    def launch(placement):
        if stage == "budget":
            raise ValueError("显存读数不可用")

    monkeypatch.setattr(embedding_placement, "check_launch", launch)
    monkeypatch.setattr(embedding_runtime, "probe_embeddings", probe)
    monkeypatch.setattr(runtime, "_device", device)
    manager.admin_command.side_effect = command
    gate = Mock()
    gate.ready.side_effect = [False, True, True]
    if stage in ("resident", "budget"):
        with pytest.raises(embedding_runtime._MainChanged if stage == "resident" else ValueError):
            runtime._serve(gate, preset, "a" * 64, gpu, "", preset.watch_files())
    elif stage == "maintenance":
        runtime._generation(gate)
        assert gate.ready.call_count == 3
    else:
        with pytest.raises(embedding_model.WeightsChanged):
            runtime._generation(gate)
    assert not (directory / "materials-embedding.json").exists()
    assert not list(directory.glob("*.key"))
    assert runtime.resource_target() is None
    assert manager.spawn.call_count == int(stage in {"retry", "warmup", "maintenance"})
