"""Exercise MCP recovery through the supervisor without starting the product stack."""
from __future__ import annotations

import json
import logging
import sys
import threading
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
