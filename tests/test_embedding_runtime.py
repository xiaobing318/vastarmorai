"""The optional model can start, fail and restart without restarting MCP."""
from __future__ import annotations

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

    def run_index(path, embedding, cancelled, writes, report, idle, *, log, monitor):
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
    monkeypatch.setattr(embedding_model, "read_preset", lambda _: SimpleNamespace(name="custom", input_bytes_limit=512))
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
