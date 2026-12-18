"""The optional model can start, fail and restart without restarting MCP."""
from __future__ import annotations

from dataclasses import asdict, replace
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import embedding_runtime, embeddings
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.request_gate import Writes
from vastarmorai_service_manager.supervisor import cleanup_runtime_files


def material(root):
    return MaterialSettings(root, 2, 10, 600, 1000, embedding_state=root / "materials-embedding.json")


def test_ephemeral_descriptor_replacement_and_cleanup():
    directory = state.paths().state / ("1" * 32)
    settings = material(directory)
    path = settings.embedding_state
    first = EmbeddingSettings(41234, "a" * 64, 123, 1.23)
    assert current_embedding(settings) is None
    assert current_embedding(replace(settings, embedding_state=None, embedding=first)) == first
    state.write_json(path, asdict(first))
    assert current_embedding(settings) == first
    second = replace(first, port=41235, pid=124, started=2.34)
    state.write_json(path, asdict(second))
    assert current_embedding(settings) == second
    for bad in ({}, {**asdict(first), "pid": True}, {**asdict(first), "port": 65536},
                {**asdict(first), "digest": "a" * 2048}):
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


def test_model_load_rechecks_idle_and_hot_settings(monkeypatch):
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
    monkeypatch.setattr(embeddings, "model_args", lambda *_: ([], "a" * 64))
    worker._generation(gate)
    gate.ready.assert_called_with(25)
    assert worker.status == "waiting"
    supervisor.admin_command.assert_not_called()
    assert worker.command({"checked": time.monotonic() - 1}) is None
    supervisor.spawn.assert_not_called()


def test_ready_health_checks_are_periodic_and_exclude_foreground_load(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(embedding_runtime, "time", SimpleNamespace(monotonic=clock))
    healthy = Mock(return_value=False)
    monkeypatch.setattr(embedding_runtime, "_healthy", healthy)
    gate = Mock()
    gate.ready.return_value = True
    monitor = embedding_runtime._HealthMonitor(Mock(), 12345, gate)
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
        healthy.return_value = tick == 30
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
    supervisor = Mock(directory=root)
    supervisor.config.executable = Path("llama-server")
    scheduler = Mock(available=True, settings=lambda: {})
    gate = Mock()
    gate.ready.return_value = True
    settings = material(root)
    trace = []
    resumed = threading.Event()
    acknowledged = threading.Event()
    retired = threading.Event()
    counter = 0

    def spawn(*args):
        nonlocal counter
        counter += 1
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
    monkeypatch.setattr(embedding_runtime, "_wait_ready", lambda *_: None)
    monkeypatch.setattr(embedding_runtime, "_healthy", lambda *_: False)
    monkeypatch.setattr(embeddings, "model_args", lambda *_: (["llama-server"], "a" * 64))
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
    finally:
        acknowledged.set()
        worker.stop()
    gate.close.assert_called_once()
    assert current_embedding(settings) is None


def test_readiness_rejects_foreign_listener(monkeypatch):
    child = Mock(record={"name": "embedding", "pid": 123, "createTime": 1.0, "executablePath": "ignored"})
    child.process.poll.return_value = None
    monkeypatch.setattr(embedding_runtime.processes, "listener_ownership", lambda *a, **kw: "foreign")
    with pytest.raises(RuntimeError, match="端口"):
        embedding_runtime._wait_ready(child, 12345, threading.Event())
