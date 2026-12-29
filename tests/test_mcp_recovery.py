"""Exercise MCP recovery through the supervisor without starting the product stack."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.frozen_smoke import deployment_ports
from vastarmorai_service_manager import mcp_recovery, processes, state, supervisor
from vastarmorai_service_manager.admin_settings import AdminSettings
from vastarmorai_service_manager.config import load_config


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "isolated"))
    path = state.default_config_path()
    config = json.loads((Path(__file__).resolve().parents[1] / "vastarmorai.json").read_bytes())
    models = tmp_path / "模型 目录"
    models.mkdir()
    (models / "example.gguf").touch()
    preset = tmp_path / "test.ini"
    preset.write_text("[example]\nmodel = example.gguf\n", encoding="utf-8")
    config["llamaServer"].update(modelsRoot=str(models), modelsPreset=str(preset))
    service = next(item for item in config["mcpServers"] if item["type"] == "websearch")
    config["mcpServers"] = [service]
    service["settings"].pop("referencesFile", None)
    service["preferredPort"] = deployment_ports(8).start
    service["portSearchLimit"] = 8
    config["startup"].update(mcpReadyTimeoutSeconds=8, pollIntervalMilliseconds=50)
    state.write_json(path, config)
    manager = supervisor.Supervisor(load_config(path, validate_files=False))
    manager.store = AdminSettings(path)
    manager.directory.mkdir(parents=True)
    manager.runtime["status"] = "running"
    manager.accepting_commands = True
    monkeypatch.setattr(manager, "log", lambda role: logging.getLogger(role))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(mcp_recovery, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return manager, service["id"], clock


def queue_failure(manager, name):
    manager.instance_states[name].update(status="failed")
    manager.recovery.schedule(name, "unexpected exit")


def test_attempt_budget_and_explicit_reset(machine, monkeypatch):
    manager, name, clock = machine
    starts = []

    def unavailable(service):
        starts.append(clock.now)
        manager.checkpoint()  # A nested poll must not start another attempt.
        raise mcp_recovery.StartupUnavailable("not ready")

    monkeypatch.setattr(manager, "start_mcp", unavailable)
    queue_failure(manager, name)
    for due in (1, 6, 36):
        count = len(starts)
        clock.now = due - 0.01
        manager.recovery.tick()
        assert len(starts) == count
        clock.now = due
        manager.recovery.tick()
        assert manager.admin_snapshot()[name]["restarts"] == count + 1
    clock.now = 1000
    manager.recovery.tick()
    assert starts == [1, 6, 36]
    assert "10 分钟" in manager.admin_snapshot()[name]["error"]
    assert manager._resource_services() == [{"id": name, "status": "failed", "restarts": 3}]
    monkeypatch.setattr(manager, "start_instance", lambda service: starts.append(clock.now))
    manager.change_instance("start", name, {})
    assert starts == [1, 6, 36, 1000]
    assert manager.admin_snapshot()[name]["restarts"] == 0


def test_three_recovered_instances_exit_again_then_operator_reconfigures(machine, monkeypatch):
    manager, name, clock = machine
    starts = []
    monkeypatch.setattr(manager, "start_instance", lambda service: starts.append(clock.now))
    for stamp in (1, 6, 36, 1000):
        queue_failure(manager, name)
        clock.now = stamp
        manager.recovery.tick()
    assert starts == [1, 6, 36]
    assert "已暂停" in manager.instance_states[name]["error"]
    settings = {"provider": "auto", "fallbackToFree": False}
    manager.change_instance("settings", name, {"revision": manager.store.launch_snapshot()[1],
                                                "settings": settings})
    assert starts == [1, 6, 36, 1000]
    assert manager.admin_snapshot()[name]["restarts"] == 0


def test_sliding_window_drops_only_expired_attempts(machine, monkeypatch):
    manager, name, clock = machine
    starts = []
    monkeypatch.setattr(manager, "start_instance", lambda service: starts.append(clock.now))
    for stamp in (1, 6):
        queue_failure(manager, name)
        clock.now = stamp
        manager.recovery.tick()
    clock.now = 601
    queue_failure(manager, name)
    clock.now = 602
    manager.recovery.tick()
    assert starts == [1, 6]
    clock.now = 606
    manager.recovery.tick()
    assert starts == [1, 6, 606]


def test_uninterrupted_startup_failures_cannot_age_out_their_own_budget(machine, monkeypatch):
    manager, name, clock = machine
    starts = []

    def slow(service):
        starts.append(clock.now)
        clock.now += 601
        raise mcp_recovery.StartupUnavailable("no discovery")

    monkeypatch.setattr(manager, "start_mcp", slow)
    queue_failure(manager, name)
    for delay in (1, 5, 30, 900, 900):
        clock.now += delay
        manager.recovery.tick()
    assert starts == [1, 607, 1238]
    assert "已暂停" in manager.admin_snapshot()[name]["error"]


@pytest.mark.parametrize("reason", [
    "timeout", "wrapped", "503", "503_then_timeout", "refused", "absent", "changed", "uncertain", "replaced",
])
def test_only_confirmed_mcp_listener_timeout_is_eligible_for_cooldown(machine, monkeypatch, reason):
    manager, name, clock = machine
    port = manager.config.raw["mcpServers"][0]["preferredPort"]
    runtime_path = manager.directory / f"{name}.runtime.json"
    state.write_json(runtime_path, {"serviceId": name, "pid": 12, "port": port})
    manager.recovery.starting = name
    manager.recovery._revision = manager.store.launch_snapshot()[1]
    record = {"name": name, "pid": 12}
    manager.runtime["processes"][name] = record
    child = SimpleNamespace(record=record, process=SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(manager, "checkpoint", lambda: None)
    monkeypatch.setattr(manager.stop_event, "wait", lambda delay: setattr(clock, "now", clock.now + delay))
    monkeypatch.setattr(processes, "identity", lambda pid: {"pid": pid, "createTime": 1})
    monkeypatch.setattr(processes, "is_alive", lambda item: True)

    def ownership(host, candidate, current, *, expected_pid):
        assert candidate == port and current is record and expected_pid == 12
        if reason == "absent":
            return "none"
        return "foreign" if reason == "changed" and clock.now else "owned"

    def read(url, timeout):
        if reason == "503_then_timeout" and not clock.now:
            raise urllib.error.HTTPError(url, 503, "empty index", None, None)
        clock.now += timeout
        if reason == "503":
            raise urllib.error.HTTPError(url, 503, "not available", None, None)
        if reason == "refused":
            raise ConnectionRefusedError
        if reason == "wrapped":
            raise urllib.error.URLError(TimeoutError())
        if reason == "uncertain":
            record["identityUncertain"] = True
        if reason == "replaced":
            manager.runtime["processes"][name] = record.copy()
        raise TimeoutError

    monkeypatch.setattr(processes, "listener_ownership", ownership)
    monkeypatch.setattr(supervisor, "read_http", read)
    with pytest.raises(RuntimeError) as caught:
        manager.wait_mcp(name, child, runtime_path, port, 1)
    assert isinstance(caught.value, mcp_recovery.ReadinessTimeout) == (reason in {"timeout", "wrapped"})
    assert name not in manager.mcp_owners


@pytest.fixture
def cooldown(machine, monkeypatch):
    manager, name, clock = machine
    starts = []

    def unavailable(service):
        starts.append(clock.now)
        raise mcp_recovery.ReadinessTimeout("slow listener")

    monkeypatch.setattr(manager, "start_mcp", unavailable)
    queue_failure(manager, name)
    for clock.now in (1, 6, 36, 635.99):
        manager.recovery.tick()
    assert starts == [1, 6, 36] and "冷却 600 秒" in manager.admin_snapshot()[name]["error"]
    clock.now = 636
    return manager, name, clock, starts


def test_failed_cooldown_probe_never_rearms_the_sliding_budget(cooldown, caplog):
    manager, name, clock, starts = cooldown
    with caplog.at_level(logging.INFO):
        for clock.now in (636, 1236, 1237, 3600):
            manager.recovery.tick()
    assert starts == [1, 6, 36, 636]
    assert manager.admin_snapshot()[name]["restarts"] == 4
    assert "已暂停" in manager.admin_snapshot()[name]["error"]
    assert manager.run_id in caplog.text and "probe=True" in caplog.text and "elapsedMs=" in caplog.text


@pytest.mark.parametrize("elapsed, retry", [(599.99, False), (600, True)])
def test_probe_stability_uses_observed_exit_before_delayed_route_ack(cooldown, monkeypatch, elapsed, retry):
    manager, name, clock, starts = cooldown

    def ready(service):
        starts.append(clock.now)
        manager.instance_states[name].update(status="running")

    monkeypatch.setattr(manager, "start_instance", ready)
    manager.recovery.tick()
    assert starts[-1] == 636
    manager.runtime["processes"][name] = {"name": name}
    manager.runtime["endpoints"][name] = "http://127.0.0.1/mcp"
    monkeypatch.setattr(manager, "release_child", manager.runtime["processes"].pop)
    monkeypatch.setattr(manager, "publish_routes", lambda: setattr(clock, "now", clock.now + 15))
    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: clock.now))
    clock.now += elapsed
    manager.stop_instance(name, final_status="failed", error="exit", unexpected=True)
    clock.now += 1
    manager.recovery.tick()
    assert len(starts) == (5 if retry else 4)
    if not retry:
        assert "未稳定运行" in manager.instance_states[name]["error"]


@pytest.mark.parametrize("cause", ["operator", "configuration", "model", "retirement"])
def test_cooldown_probe_revalidates_control_state_and_files(cooldown, cause):
    manager, name, clock, starts = cooldown
    if cause == "operator":
        manager.change_instance("stop", name, {})
    elif cause == "configuration":
        document, _ = manager.store.launch_snapshot()
        document["startup"]["mcpReadyTimeoutSeconds"] += 1
        state.write_json(manager.config.path, document)
    elif cause == "model":
        (manager.config.models_root / "example.gguf").unlink()
    else:
        manager.retirements[name] = supervisor.Retirement(1, None, "failed", None)
    manager.recovery.tick()
    clock.now += 600
    manager.recovery.tick()
    assert starts == [1, 6, 36]
    assert manager.instance_states[name]["status"] == ("stopped" if cause == "operator" else "failed")


def test_cooldown_probe_waits_for_import_even_before_admission_closes(cooldown):
    from vastarmorai_service_manager.materials_sync import import_idle
    from vastarmorai_service_manager.request_gate import Writes

    manager, _, _, starts = cooldown
    manager.preparation = SimpleNamespace(request=None, writes=Writes())
    path = manager.directory / import_idle.REQUEST
    lease = {"runId": manager.run_id, "token": "a" * 32, "owner": processes.identity(os.getpid()),
             "waiting": True, "expires": time.monotonic_ns() + 30_000_000_000}
    state.write_json(path, lease)
    manager.recovery.tick()
    assert starts == [1, 6, 36]
    state.write_json(path, {**lease, "expires": 0})
    manager.recovery.tick()
    assert starts == [1, 6, 36, 636]


@pytest.mark.parametrize("reason", ["disabled", "removed", "changed", "invalid", "stopped"])
def test_disk_changes_and_manual_stop_cancel_pending_attempt(machine, monkeypatch, reason):
    manager, name, clock = machine
    queue_failure(manager, name)
    monkeypatch.setattr(manager, "start_instance", lambda service: pytest.fail("must stay down"))
    if reason == "stopped":
        manager.change_instance("stop", name, {})
    else:
        document, _ = manager.store.launch_snapshot()
        service = document["mcpServers"][0]
        if reason == "disabled":
            service["enabled"] = False
        elif reason == "removed":
            service["id"] += "-new"
        elif reason == "changed":
            service["settings"]["fallbackToFree"] = False
        else:
            service["preferredPort"] = -1
        state.write_json(manager.config.path, document)
    clock.now = 1
    manager.recovery.tick()
    row = manager.admin_snapshot()[name]
    assert row["restarts"] == 0
    if reason == "stopped":
        assert row["status"] == "stopped"
    else:
        assert "已暂停" in row["error"]


def test_no_restart_during_maintenance_stop_or_queued_command(machine, monkeypatch):
    manager, name, clock = machine
    queue_failure(manager, name)
    clock.now = 1
    starts = []
    monkeypatch.setattr(manager, "start_instance", lambda service: starts.append(service["id"]))
    manager.commands.put(object())
    manager.recovery.tick()
    manager.commands.get_nowait()
    manager.stop_event.set()
    manager.recovery.tick()
    manager.stop_event.clear()
    with monkeypatch.context() as patch:
        patch.setattr(supervisor.lifecycle_gate, "maintenance_pending", lambda: True)
        manager.recovery.tick()
    manager.preparation = SimpleNamespace(request=None, writes=SimpleNamespace(draining=True, closed=False))
    manager.recovery.tick()
    manager.preparation = None
    assert not starts
    manager.recovery.tick()
    assert starts == [name]


def test_operator_stop_preempts_readiness_wait(machine, monkeypatch):
    manager, name, clock = machine
    queue_failure(manager, name)
    clock.now = 1
    queued = threading.Event()
    interrupt = manager.recovery.command_queued

    def observe_command(identity):
        interrupt(identity)
        queued.set()

    with ThreadPoolExecutor(max_workers=1) as worker:
        def start_mcp(service):
            worker.submit(manager.admin_command, "stop", name, {})
            assert queued.wait(timeout=5)
            manager.checkpoint()
            pytest.fail("did not preempt readiness")

        monkeypatch.setattr(manager.recovery, "command_queued", observe_command)
        monkeypatch.setattr(manager, "start_mcp", start_mcp)
        try:
            manager.recovery.tick()
        finally:
            manager.process_command()
    clock.now += 1000
    manager.recovery.tick()
    assert manager.admin_snapshot()[name]["status"] == "stopped"
    assert not manager.admin_snapshot()[name]["enabled"]


def test_two_due_services_restart_only_from_the_outer_loop(machine, monkeypatch):
    manager, name, clock = machine
    second = name + "-other"
    services = manager.config.raw["mcpServers"]
    services.append({**deepcopy(services[0]), "id": second})
    state.write_json(manager.config.path, manager.config.raw)
    manager.instance_states[second] = deepcopy(manager.instance_states[name])
    starts = []

    def unavailable(service):
        starts.append(service["id"])
        manager.checkpoint()
        raise mcp_recovery.StartupUnavailable("not ready")

    monkeypatch.setattr(manager, "start_mcp", unavailable)
    for identity in (name, second):
        queue_failure(manager, identity)
    clock.now = 1
    manager.checkpoint()
    assert not starts
    manager.recovery.tick()
    assert starts == [name]
    manager.recovery.tick()
    assert starts == [name, second]
    assert all(row["restarts"] == 1 for row in manager.admin_snapshot().values())


def test_stale_exit_cannot_retire_a_replacement(machine, monkeypatch):
    manager, name, _ = machine
    old = {"pid": 123, "name": name}
    manager.children.append(SimpleNamespace(record=old, process=SimpleNamespace(poll=lambda: 0, returncode=0)))
    manager.runtime["processes"][name] = old.copy()
    manager.runtime["endpoints"][name] = "http://127.0.0.1:12345/mcp"
    monkeypatch.setattr(manager, "persist", lambda: None)
    monkeypatch.setattr(manager, "stop_instance", lambda *args, **kwargs: pytest.fail("stale exit"))
    manager.checkpoint()


@pytest.mark.parametrize("cause", ["settings", "identity", "listener", "command", "missing", "access", "uncertain"])
def test_prepublication_race_never_routes_an_unverified_replacement(machine, monkeypatch, cause):
    manager, name, clock = machine
    queue_failure(manager, name)
    clock.now = 1
    launched = []

    def start_mcp(service):
        launched.append(name)
        manager.runtime["processes"][name] = {"name": name, "pid": 1}
        if cause == "access":
            raise processes.psutil.AccessDenied(1)
        if cause == "uncertain":
            manager.runtime["processes"][name]["identityUncertain"] = True
        if cause != "missing":
            manager.mcp_owners[name] = {"pid": 1, "createTime": 1}
        if cause == "settings":
            manager.store.set_enabled(name, False)
        if cause == "command":
            with manager.commands_lock:
                manager.recovery.command_queued(name)
        return "http://127.0.0.1:12345/mcp"

    monkeypatch.setattr(manager, "start_mcp", start_mcp)
    monkeypatch.setattr(manager, "publish_routes", lambda: pytest.fail("unverified route"))
    monkeypatch.setattr(processes, "identity", lambda pid: {"createTime": 2 if cause == "identity" else 1})
    monkeypatch.setattr(processes, "is_alive", lambda record: True)
    monkeypatch.setattr(processes, "listener_ownership", lambda *args, **kwargs:
                        "foreign" if cause == "listener" else "owned")
    monkeypatch.setattr(processes, "terminate_owned", lambda record: True)
    monkeypatch.setattr(supervisor, "tree_stopped", lambda record: True)
    manager.recovery.tick()
    clock.now = 120
    manager.recovery.tick()
    assert launched == [name]
    assert name not in manager.runtime["endpoints"] and name not in manager.runtime["processes"]
    assert "已暂停" in manager.admin_snapshot()[name]["error"]


def test_recovery_requires_route_ack_and_verified_cleanup(machine, monkeypatch):
    manager, name, clock = machine
    record = {"pid": 1, "name": name}
    manager.children.append(SimpleNamespace(record=record, process=SimpleNamespace(
        pid=1, poll=lambda: 7, returncode=7), join_output=lambda: None))
    manager.runtime["processes"][name] = record
    manager.runtime["endpoints"][name] = "http://127.0.0.1:12345/mcp"
    starts = []
    monkeypatch.setattr(manager, "start_instance", lambda service: starts.append(service["id"]))
    monkeypatch.setattr(manager, "persist", lambda force=False: manager.refresh_snapshot())
    monkeypatch.setattr(processes, "terminate_owned", lambda record: False)
    monkeypatch.setattr(supervisor, "tree_stopped", lambda record: False)

    def delayed_ack():
        manager.route_generation += 1
        manager.write_routes()
        raise RuntimeError("pending ack")

    monkeypatch.setattr(manager, "publish_routes", delayed_ack)
    manager.checkpoint()
    assert not state.read_json(manager.routes_file)["mcpUrls"]
    for generation in (True, 0, 2, 1):
        state.write_json(manager.ack_file, {"generation": generation})
        manager.next_reconcile = 0
        manager.checkpoint()
        clock.now += 60
        manager.recovery.tick()
        assert not starts and manager.retirements[name].record is record
    monkeypatch.setattr(supervisor, "tree_stopped", lambda record: True)
    manager.next_reconcile = 0
    manager.checkpoint()
    assert not starts and not manager.children and name not in manager.runtime["processes"]
    clock.now += 1
    manager.recovery.tick()
    assert starts == [name]


@pytest.mark.parametrize("name", ["gateway", "llama"])
def test_core_exit_is_still_fatal(machine, name):
    manager, _, _ = machine
    manager.children.append(SimpleNamespace(record={"name": name}, process=SimpleNamespace(
        poll=lambda: 8, returncode=8)))
    manager.runtime["endpoints"][name] = "http://127.0.0.1:12345"
    with pytest.raises(RuntimeError, match=name):
        manager.checkpoint()


# An isolated child implements just the private discovery file and a health response.
_CHILD = """
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

class Probe(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.send_header('Content-Length', '0')
        self.end_headers()

name = sys.argv[sys.argv.index('--service-id') + 1]
directory = Path(sys.argv[sys.argv.index('--run-directory') + 1])
config = json.loads((directory / (name + '.config.json')).read_bytes())
with HTTPServer(('127.0.0.1', config['server']['preferredPort']), Probe) as server:
    temp = directory / (name + '.tmp')
    temp.write_text(json.dumps({'serviceId': name, 'pid': os.getpid(), 'port': server.server_port}))
    temp.replace(directory / (name + '.runtime.json'))
    server.serve_forever()
"""


def test_owned_loopback_process_exits_recovers_and_stays_stopped(machine, monkeypatch):
    manager, name, clock = machine

    def command(role, *args):
        assert role == "_mcp"
        return [sys.executable, "-I", "-B", "-c", _CHILD, *args]

    monkeypatch.setattr(supervisor, "role_command", command)
    try:
        manager.start_instance(manager.config.raw["mcpServers"][0])
        first = manager.children[0]
        first.process.terminate()
        first.process.wait(timeout=10)
        manager.checkpoint()
        assert supervisor.tree_stopped(first.record) and not manager.children
        assert not state.read_json(manager.routes_file)["mcpUrls"]
        clock.now = 1
        manager.recovery.tick()
        row = manager.admin_snapshot()[name]
        assert row["status"] == "running" and row["restarts"] == 1
        replacement = manager.children[0]
        assert replacement.record["ownershipToken"] != first.record["ownershipToken"]
        route = state.read_json(manager.routes_file)
        assert route["generation"] == 3
        assert route["mcpOwners"][name] == manager.mcp_owners[name]
        assert processes.listener_ownership("127.0.0.1", row["port"], replacement.record,
                                            expected_pid=route["mcpOwners"][name]["pid"]) == "owned"
        manager.change_instance("stop", name, {})
        clock.now += 1000
        manager.recovery.tick()
        assert not manager.children and not manager.jobs
        assert not manager.runtime["endpoints"] and not manager.runtime["processes"]
        assert supervisor.tree_stopped(replacement.record)
        assert processes.listener_ownership("127.0.0.1", row["port"], replacement.record) == "none"
        assert not state.read_json(manager.routes_file)["mcpUrls"]
    finally:
        manager.release_child(name)
