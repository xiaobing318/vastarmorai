"""Install transactions, run ownership and shutdown durability without a real package install."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.responses import Response

from vastarmorai_service_manager import __version__, lifecycle_gate as gate, processes, state
from vastarmorai_service_manager.analytics_sampler import UsageSampler
from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.request_gate import WriteGate, Writes
from vastarmorai_service_manager.supervisor import Supervisor, stop_orphaned

ROOT = Path(__file__).resolve().parents[1]
RUN = "a" * 32


@pytest.fixture
def installed(tmp_path, monkeypatch):
    package = tmp_path / "package"
    package.mkdir()
    (package / "runtime.lock").touch()
    (package / "generation").write_text("b" * 32 + "\n", encoding="ascii")
    (package / "version").write_text(__version__, encoding="utf-8")
    monkeypatch.setattr(gate, "_installed", lambda: True)
    monkeypatch.setattr(gate, "_staged", lambda: package)
    monkeypatch.setattr(gate, "_package", lambda: package)
    monkeypatch.setattr(gate, "_catalog", lambda: tmp_path / "catalog")
    monkeypatch.setattr(gate, "local_app_data", lambda: tmp_path)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "显式目录"))
    monkeypatch.setattr(gate, "_check_windows_processes", lambda: None)
    return package


def running() -> Path:
    config = state.default_config_path()
    root = state.state_dir(config)
    state.write_state(root, {
        "runId": RUN, "configPath": str(config), "status": "running",
        "supervisor": processes.identity(os.getpid()),
    })
    gate.register(config, root, RUN)
    return root


@pytest.mark.skipif(os.name == "nt", reason="Requires native Linux dpkg registration")
@pytest.mark.parametrize("status,version,arch,ok", [
    ("half-configured", __version__, "amd64", False),
    ("unpacked", __version__, "amd64", False),
    ("installed", "0.11.0", "amd64", False),
    ("installed", __version__, "arm64", False),
    ("installed", __version__, "amd64", True),
])
def test_native_gate_checks_dpkg_after_postinst(installed, monkeypatch, status, version, arch, ok):
    from vastarmorai_service_manager import maintenance_system as system

    def query(argv, **kwargs):
        assert argv[0] == "/usr/bin/dpkg-query" and argv[-1] == "vastarmorai"
        assert "LD_LIBRARY_PATH" not in kwargs["env"]
        return subprocess.CompletedProcess(argv, 0, f"{status}\t{version}\t{arch}", "")

    monkeypatch.setattr(system.subprocess, "run", query)
    monkeypatch.setattr(system, "Path", lambda value: installed / Path(value).name)
    monkeypatch.setattr(gate, "_staged", lambda: None)
    if ok:
        with gate.runtime_lease():
            pass
    else:
        with pytest.raises(RuntimeError), gate.runtime_lease(readonly=True):
            pytest.fail("unconfigured package started after the marker disappeared")


def test_other_windows_remain_open_until_commit_and_restore_their_profiles(installed, monkeypatch):
    first = state.default_config_path()
    monkeypatch.setenv("LLAMA_API_KEY", "never-write-this-value")
    with gate.register_window(first), ExitStack() as closing:
        monkeypatch.setenv("VASTARMORAI_HOME", str(installed.parent / "other-home"))
        second = state.default_config_path()
        closing.enter_context(gate.register_window(second))
        with gate.maintenance_intent(target_version="0.12.1"):
            snapshot = gate.registered_windows()
            assert len(snapshot) == 2
            assert "never-write-this-value" not in json.dumps(snapshot)
            assert all(item["gui"]["name"] == "gui" for item in snapshot)
            assert len({item["home"] for item in snapshot}) == 2
            assert gate.maintenance_pending() and not gate.windows_should_exit()
            with pytest.raises(RuntimeError, match="维护"), gate.register_window(second):
                pytest.fail("new main window during maintenance")
            closing.close()
            remaining = gate.commit_windows()
            assert [item["runtimeConfig"] for item in remaining] == [str(first)]
            assert gate.windows_should_exit()
        assert not gate.maintenance_pending() and not gate.windows_should_exit()
    assert not list((gate._catalog() / "windows").iterdir())


def test_preflight_failure_never_commits_window_exit(installed):
    with gate.register_window(state.default_config_path()):
        with pytest.raises(TimeoutError), gate.maintenance_intent():
            assert gate.registered_windows()
            assert not gate.windows_should_exit()
            raise TimeoutError("simulated drain failure")
        assert not gate.windows_should_exit() and not gate.maintenance_pending()


def test_changed_window_rejects_the_entire_handoff(installed):
    with gate.register_window(state.default_config_path()), gate.maintenance_intent():
        original, = gate.registered_windows()
        path = gate._catalog() / "windows" / f"{original['windowId']}.json"
        changed = [] if original["authVariables"] else ["LLAMA_API_KEY"]
        state.write_json(path, {**original, "authVariables": changed})
        with pytest.raises(RuntimeError, match="窗口登记"):
            gate.commit_windows()
        assert not gate.windows_should_exit()


def test_intent_allows_stop_but_no_start_or_early_install(installed):
    root = running()
    with gate.maintenance_intent() as records:
        assert len(records) == 1 and records[0]["status"] == "running"
        assert Path(records[0]["stateDir"]) == root
        assert Path(records[0]["home"]) == state.paths().home
        assert gate.maintenance_pending()
        with pytest.raises(RuntimeError, match="另一个维护助手"), gate.maintenance_intent():
            pytest.fail("concurrent helpers")
        with pytest.raises(RuntimeError, match="维护"), gate.runtime_lease():
            pytest.fail("new startup during update")
        with pytest.raises(RuntimeError, match="维护"):
            gate.register(state.default_config_path(), root, "b" * 32)
        with gate.runtime_lease(readonly=True):
            with pytest.raises(RuntimeError, match="仍有用户"):
                gate.confirm_idle(timeout=0)
        with pytest.raises(RuntimeError, match="持久化"):
            gate.confirm_idle(timeout=0)
        gate.retire(RUN)
        gate.confirm_idle(timeout=0)
    assert not gate.maintenance_pending()
    with pytest.raises(RuntimeError, match="意图"):
        gate.confirm_idle(timeout=0)


def test_msi_marker_blocks_readers_and_only_owner_can_clear_it(installed):
    args = (__version__, os.getpid())
    with gate.runtime_lease(), gate.runtime_lease():
        with pytest.raises(RuntimeError, match="关闭"):
            gate.msi_enter("A", *args, remove=False)
    previous = gate.generation()
    gate.msi_enter("A", *args, remove=False, expected_generation=previous)
    marker = state.read_json(installed / "maintenance")
    assert marker["client"]["pid"] == os.getpid() and marker["source"] == previous
    assert gate.maintenance_pending()
    assert not gate.msi_leave("B", *args, remove=False)
    assert not gate.msi_leave("A", *args, remove=True)
    with pytest.raises(RuntimeError, match="维护"), gate.runtime_lease(readonly=True):
        pytest.fail("CLI leaked through MSI transaction")
    with pytest.raises(RuntimeError, match="事务"):
        gate.msi_enter("B", *args, remove=False)
    assert state.read_json(installed / "maintenance") == marker
    assert gate.msi_leave("A", *args, remove=False)
    assert gate.generation() == marker["transaction"] != previous
    assert not gate.maintenance_pending()
    with pytest.raises(RuntimeError, match="代际"):
        gate.msi_enter("A", *args, remove=False, expected_generation=previous)
    gate.msi_enter("A", *args, remove=True)
    assert gate.msi_leave("A", *args, remove=True, abort=True, purge=lambda: pytest.fail("rollback purge"))
    assert gate.generation() == marker["transaction"]


def test_purge_refuses_interleaved_reinstall_and_holds_the_stable_lock(installed):
    with gate.maintenance_intent():
        with pytest.raises(RuntimeError, match="已保留"), gate.purge_lease():
            pytest.fail("payload still installed")
        (installed / "generation").unlink()
        (installed / "version").unlink()
        with gate.purge_lease():
            with pytest.raises(BlockingIOError), gate._lease(exclusive=True):
                pytest.fail("reinstall interleaved")
    assert (installed / "runtime.lock").is_file()


def test_native_msi_cleanup_runs_before_unlock(installed):
    def cleanup():
        assert (installed / "maintenance").is_file()
        with pytest.raises(BlockingIOError), gate._lease(exclusive=True):
            pytest.fail("lost the stable lock during native purge")
        raise OSError("preserved")

    args = ("A", __version__, os.getpid())
    gate.msi_enter(*args, remove=True)
    with pytest.raises(OSError, match="preserved"):
        gate.msi_leave(*args, remove=True, purge=cleanup)
    assert not (installed / "maintenance").exists()
    assert not (installed / "generation").exists()


def test_same_version_reinstall_invalidates_an_intent(installed):
    with gate.maintenance_intent():
        (installed / "generation").write_text("c" * 32, encoding="ascii")
        with pytest.raises(RuntimeError, match="代际"):
            gate.confirm_idle(timeout=0)


def test_reboot_is_durable_until_a_verified_new_boot_or_repair(installed, monkeypatch):
    monkeypatch.setattr(gate, "_verify_recovery", lambda: None)
    gate.require_reboot(__version__)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="重启"), gate.runtime_lease(readonly=True):
            pytest.fail("reboot still required")
    monkeypatch.setattr(processes.psutil, "boot_time", lambda: time.time() + 10)
    with gate.runtime_lease():
        assert not (gate._catalog() / "reboot.json").exists()


def test_missing_locks_are_never_manufactured_on_start(installed):
    (installed / "runtime.lock").unlink()
    with pytest.raises(FileNotFoundError):
        gate.bootstrap()
    assert not (installed / "runtime.lock").exists()


def test_handoff_pins_the_generation_across_parent_exit(installed, monkeypatch):
    ready = installed / "child.ready"
    program = "import pathlib,sys,time;pathlib.Path(sys.argv[1]).touch();time.sleep(15)"
    options = {}
    with gate._lease(exclusive=False) as handle:
        monkeypatch.setattr(gate, "_boot_handle", handle)
        with processes.startup_handoff(options):
            child = subprocess.Popen([sys.executable, "-I", "-B", "-c", program, str(ready)], **options)
    try:
        deadline = time.monotonic() + 8
        while not ready.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(0.02)
        assert ready.is_file()
        with pytest.raises(BlockingIOError), gate._lease(exclusive=True):
            pytest.fail("parent exited before child acquired the lock")
    finally:
        child.terminate()
        child.wait(timeout=5)
    with gate._lease(exclusive=True):
        pass


def test_dead_helper_requires_matching_registration_and_payload(installed, monkeypatch):
    from vastarmorai_service_manager import maintenance_system as system

    intent = gate._catalog() / "intent.json"
    with gate.maintenance_intent(target_version="0.12.1"):
        saved = state.read_json(intent)
    state.write_json(intent, saved)
    monkeypatch.setattr(processes, "identity_state", lambda record: "unknown")
    assert gate.maintenance_pending() and intent.is_file()
    monkeypatch.setattr(processes, "identity_state", lambda record: "dead")
    (installed / "version").write_text("0.11.0", encoding="utf-8")
    with pytest.raises(RuntimeError, match="版本"), gate.runtime_lease():
        pytest.fail("stale generation")
    assert gate.maintenance_pending() and intent.is_file()
    (installed / "version").write_text(__version__, encoding="utf-8")
    monkeypatch.setattr(system, "registration", lambda: None)
    assert gate.maintenance_pending() and intent.is_file()
    suffix = ".exe" if os.name == "nt" else ""
    package = SimpleNamespace(version=__version__, directory=installed, generation=gate.generation(),
                              command=lambda role: installed / f"vastarmorai-{role}{suffix}")
    monkeypatch.setattr(system, "registration", lambda: package)
    (installed / "VERSION.txt").write_text(__version__, encoding="utf-8")
    assert gate.maintenance_pending() and intent.is_file()
    for role in ("cli", "gui", "maintenance"):
        package.command(role).touch()
    assert gate.maintenance_pending() and intent.is_file()
    (installed / "_internal").mkdir()
    state.write_json(installed / "defaults/vastarmorai.json", {})
    state.write_json(installed / "manifest.json", {
        "product": "vastarmorai", "version": __version__, "architecture": "x86_64",
        "platform": "windows" if os.name == "nt" else "linux", "bundleFormat": "installer",
    })
    assert not gate.maintenance_pending() and not intent.exists()


def test_aborted_msi_repair_does_not_clear_interrupted_gate(installed, monkeypatch):
    args = (__version__, os.getpid())
    gate.msi_enter("A", *args, remove=False)
    original = state.read_json(installed / "maintenance")
    monkeypatch.setattr(processes, "identity_state", lambda _: "dead")
    gate.msi_enter("B", *args, remove=False)
    assert gate.msi_leave("B", *args, remove=False, abort=True)
    assert state.read_json(installed / "maintenance") == original
    assert gate.maintenance_pending()


def test_mismatched_transaction_cannot_confirm_or_release_another_intent(installed):
    path = gate._catalog() / "intent.json"
    with gate.maintenance_intent():
        replacement = {**state.read_json(path), "transaction": "f" * 32}
        state.write_json(path, replacement)
        with pytest.raises(RuntimeError, match="意图"):
            gate.confirm_idle(timeout=0)
    assert state.read_json(path) == replacement


def test_only_authentication_source_names_are_registered(installed, monkeypatch):
    for variable in ("LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE"):
        monkeypatch.setenv(variable, "synthetic-secret-never-persist")
    running()
    with gate.maintenance_intent() as records:
        assert records[0]["authVariables"] == ["LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE"]
        assert records[0]["supervisor"]["pid"] == os.getpid()
        assert "synthetic-secret" not in json.dumps(records)
        assert "synthetic-secret" not in (gate._catalog() / "runs" / f"{RUN}.json").read_text()


@pytest.mark.parametrize("problem", ["state", "home", "config", "mismatched-run", "identity", "corrupt"])
def test_unverified_registration_prevents_maintenance(installed, monkeypatch, problem):
    root = running()
    registrant = gate._catalog() / "runs" / f"{RUN}.json"
    if problem == "state":
        state.write_json(registrant, {**state.read_json(registrant), "stateDir": str(root.parent)})
    elif problem == "home":
        state.write_json(registrant, {**state.read_json(registrant), "home": str(installed / "other")})
    elif problem == "config":
        external = installed / "other.json"
        state.write_json(registrant, {
            **state.read_json(registrant), "runtimeConfig": str(external), "stateDir": str(state.state_dir(external)),
        })
    elif problem == "mismatched-run":
        state.write_state(root, {**state.read_state(root), "runId": "b" * 32})
    elif problem == "identity":
        monkeypatch.setattr(processes, "identity_state", lambda record: "unknown")
    else:
        state.write_json(registrant, {})
    with pytest.raises(RuntimeError), gate.maintenance_intent():
        pytest.fail("unverified service")
    assert not gate.maintenance_pending()


def test_drain_transaction_requires_live_owner_and_same_generation(installed):
    with gate.maintenance_intent():
        transaction = gate.maintenance_transaction()
        assert gate.valid_transaction(transaction)
        assert not gate.valid_transaction("missing")
        marker = gate._catalog() / "intent.json"
        original = state.read_json(marker)
        stale = {**original["owner"], "createTime": original["owner"]["createTime"] - 60}
        state.write_json(marker, {**original, "owner": stale})
        assert not gate.valid_transaction(transaction)
        state.write_json(marker, original)
        (installed / "generation").write_text("c" * 32, encoding="ascii")
        assert not gate.valid_transaction(transaction)
        with pytest.raises(RuntimeError, match="代际"):
            gate.maintenance_transaction()
    assert not gate.valid_transaction(transaction)


def _interrupted_retirement(installed):
    root = running()
    last = state.read_state(root)
    # The PID has been reused. The old supervisor no longer exists.
    last["supervisor"]["createTime"] -= 60
    last["status"] = "stopped"
    state.finish_state(root, last)
    return root, gate._catalog() / "runs" / f"{RUN}.json"


@pytest.mark.parametrize("source", [False, True], ids=["installed", "source"])
def test_restart_after_interrupted_retirement_preserves_upgrade_path(installed, monkeypatch, source):
    from vastarmorai_service_manager.supervisor import StopRequested

    root, prior = _interrupted_retirement(installed)
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs",
                             raw=json.loads((ROOT / "vastarmorai.json").read_bytes()))
    supervisor = Supervisor(config, run_id="c" * 32)
    publish = supervisor.persist
    observed = []

    def checked_persist(**options):
        assert not prior.exists()
        publish(**options)

    def start_and_stop():
        supervisor.runtime["status"] = "running"
        supervisor.persist(force=True)
        if not source:
            with gate.maintenance_intent() as records:
                observed.extend(record["runId"] for record in records)
        else:
            assert not list((gate._catalog() / "runs").iterdir())
        raise StopRequested

    monkeypatch.setattr(supervisor, "persist", checked_persist)
    monkeypatch.setattr(supervisor, "start_services", start_and_stop)
    with monkeypatch.context() as launch:
        launch.setattr(gate, "_installed", lambda: not source)
        assert supervisor.run() == 0
    assert observed == ([] if source else [supervisor.run_id])
    assert state.read_json(root / "last-run.json")["runId"] == supervisor.run_id
    with gate.maintenance_intent(target_version="0.12.1") as records:
        assert not records
        gate.confirm_idle(timeout=0)


@pytest.mark.parametrize("source", [False, True], ids=["installed", "source"])
def test_detached_launch_recovers_before_reserving_a_new_run(installed, monkeypatch, source):
    from vastarmorai_service_manager import cli, config

    root, prior = _interrupted_retirement(installed)
    profile = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs",
                              raw=json.loads((ROOT / "vastarmorai.json").read_bytes()))
    monkeypatch.setattr(config, "load_config", lambda *args, **kwargs: profile)

    def interrupted_launch(*args, **kwargs):
        assert not prior.exists() and state.read_state(root) is None
        raise OSError("simulated launch interruption")

    monkeypatch.setattr(cli.subprocess, "Popen", interrupted_launch)
    with monkeypatch.context() as launch, pytest.raises(OSError, match="launch interruption"):
        launch.setattr(gate, "_installed", lambda: not source)
        cli._start_with_assets(profile.path, detach=True, restart=False)
    with gate.maintenance_intent() as records:
        assert not records


@pytest.mark.parametrize("unrelated", [False, True])
def test_source_only_does_not_create_native_catalog(installed, monkeypatch, unrelated):
    monkeypatch.setattr(gate, "_installed", lambda: False)
    other = gate._catalog() / "runs" / ("e" * 32 + ".json")
    if unrelated:
        state.write_json(other, {"runId": "e" * 32})
    config = state.default_config_path()
    root = state.state_dir(config)
    state.write_json(root / "last-run.json", {"runId": RUN})
    with state.LauncherLock(root):
        gate.recover_retirement(config, root)
        gate.register(config, root, RUN)
        gate.retire(RUN)
    assert not (gate._catalog() / "launcher.lock").exists()
    assert gate._catalog().exists() == other.exists() == unrelated


@pytest.mark.parametrize("source", [False, True], ids=["installed", "source"])
@pytest.mark.parametrize("problem", ["owner", "config", "cleanup", "home"])
def test_restart_preserves_unverified_retirement(installed, monkeypatch, problem, source):
    root, prior = _interrupted_retirement(installed)
    monkeypatch.setattr(gate, "_installed", lambda: not source)
    path = root / "last-run.json"
    last = state.read_json(path)
    if problem == "owner":
        last["supervisor"] = processes.identity(os.getpid())
    elif problem == "home":
        state.write_json(prior, {**state.read_json(prior), "home": str(installed / "other")})
    elif problem == "config":
        last["configPath"] = str(installed / "unrelated.json")
    else:
        last["cleanupError"] = "synthetic persistence error"
    state.write_json(path, last)
    with state.LauncherLock(root), pytest.raises(RuntimeError, match="停机尚未确认"):
        gate.recover_retirement(state.default_config_path(), root)
    assert prior.is_file() and state.read_json(path) == last


def test_recover_interrupted_retirement(installed, monkeypatch):
    root = running()
    state.finish_state(root, {**state.read_state(root), "status": "stopped"})
    monkeypatch.setattr(processes, "identity_state", lambda record: "dead")
    with gate.maintenance_intent() as records:
        assert records == []
    assert not list((gate._catalog() / "runs").iterdir())


def test_orphan_recovery_is_not_evidence_of_successful_maintenance(installed):
    root = running()
    with gate.maintenance_intent():
        record = {**state.read_state(root), "supervisor": None, "status": "cleanup_failed"}
        state.write_state(root, record)
        assert not stop_orphaned(root, record)
        assert state.read_state(root) == record
    assert stop_orphaned(root, record)
    with gate.maintenance_intent() as records:
        assert not records


@pytest.mark.parametrize("status", [204, 503])
async def test_wait_for_inflight_writes_and_block_new_requests(monkeypatch, status):
    entered, finish = asyncio.Event(), asyncio.Event()
    writes = Writes()

    async def endpoint(scope, receive, send):
        if scope["path"] == "/in-flight":
            entered.set()
            await finish.wait()
        await Response(status_code=status)(scope, receive, send)

    transport = httpx.ASGITransport(app=WriteGate(endpoint, writes=writes))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        first = asyncio.create_task(client.post("/in-flight"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            monkeypatch.setattr(gate, "maintenance_pending", lambda: True)
            assert (await client.put("/new")).json() == {"error": "maintenance"}
            assert (await client.get("/health")).status_code == status
            assert (await client.post("/vastarmorai/tasks/finish")).status_code == status
            if status == 503:
                with pytest.raises(RuntimeError, match="写入失败"):
                    writes.drain(0)
            else:
                assert not writes.drain(0)
            assert (await client.post("/vastarmorai/tasks/finish")).status_code == status
        finally:
            finish.set()
            assert (await first).status_code == status
    if status >= 500:
        with pytest.raises(RuntimeError, match="写入失败"):
            writes.drain(1)
    else:
        writes.drain(1)


def test_sampler_and_stop_propagate_failed_writes(installed, monkeypatch):
    def broken(*_):
        raise sqlite3.DatabaseError("synthetic persistence failure")

    sampler = UsageSampler(SimpleNamespace(confirm_stopped=broken), "http://127.0.0.1:31812",
                           processes.identity(os.getpid()), RUN)
    sampler.stop()
    with pytest.raises(sqlite3.DatabaseError):
        sampler.confirm_stopped()
    sampler.reopen = True
    with pytest.raises(RuntimeError, match="持久化"):
        sampler.confirm_stopped()
    raw = json.loads((ROOT / "vastarmorai.json").read_bytes())
    manager = Supervisor(SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs", raw=raw))
    manager.sampler = sampler
    monkeypatch.setattr(manager, "log", lambda _: SimpleNamespace(exception=lambda *args: None))
    with gate.maintenance_intent():
        assert not manager.shutdown()
        assert "统计数据" in manager.runtime["cleanupError"]


def test_config_changed_during_preflight_aborts_before_start(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = tmp_path / "config/vastarmorai.json"
    config.parent.mkdir(exist_ok=True)
    raw = json.loads((ROOT / "vastarmorai.json").read_bytes())
    config.write_text(json.dumps(raw), encoding="utf-8")
    manager = Supervisor(load_config(config, validate_files=False, validate_mcp_files=False))
    raw["admin"]["port"] = 31741
    config.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="运行配置已更改"):
        manager.run()
    assert not (manager.root / "runtime.json").exists()


def test_cooperative_gateway_shutdown_records_ack_before_maintenance(tmp_path, monkeypatch):
    from vastarmorai_service_manager import gateway

    directory = tmp_path / RUN
    app = SimpleNamespace(state=SimpleNamespace(directory=directory, writes=Writes(), shutdown_complete=False))
    request = {"runId": RUN, "token": "a" * 32}
    monkeypatch.setattr(gate, "maintenance_pending", lambda: True)
    state.write_json(tmp_path / "maintenance-request.json", request)
    state.write_json(directory / "gateway.stop", request)

    class Server:
        started = True
        should_exit = False

        def __init__(self, *_):
            pass

        def run(self):
            deadline = time.monotonic() + 3
            while not self.should_exit and time.monotonic() < deadline:
                time.sleep(0.05)
            app.state.shutdown_complete = True

    monkeypatch.setattr(gateway.uvicorn, "Server", Server)
    gateway.serve_gateway(app)
    assert app.state.writes.closed
    assert state.read_json(directory / "gateway.closed") == request
    assert not any(thread.name == "gateway-stop" for thread in threading.enumerate())


def test_explicit_stop_recovers_committed_maintenance_after_supervisor_crash(installed, monkeypatch):
    from vastarmorai_service_manager import cli

    config = state.default_config_path()
    root = running()
    process = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"], cwd=installed,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
    )
    try:
        with gate.maintenance_intent():
            request = {"runId": RUN, "token": gate.maintenance_transaction()}
            state.write_json(root / "maintenance-request.json", request)
            state.write_json(root / "maintenance-response.json", {**request, "status": "ready"})
            with state.LauncherLock(root):
                state.request_maintenance_stop(root, RUN, request["token"])
            with pytest.raises(RuntimeError, match="维护期间"):
                cli.stop(config, expected_run_id=RUN)
        for name in ("maintenance-request.json", "maintenance-response.json"):
            (root / name).unlink()
        record = state.read_state(root)
        record.update(status="cleanup_failed", cleanupError="test", processes={"gateway": processes.identity(process.pid)})
        state.write_state(root, record)
        for value in ("alive", "unknown"):
            with monkeypatch.context() as patcher, pytest.raises(RuntimeError, match="核验"):
                patcher.setattr(processes, "identity_state", lambda _: value)
                cli.stop(config, expected_run_id=RUN)
        record["supervisor"]["createTime"] -= 100
        state.write_state(root, record)
        assert cli.stop(config, expected_run_id="b" * 32) == 0
        assert process.poll() is None and state.stop_requested(root, RUN)
        assert cli.stop(config, expected_run_id=RUN) == 0
        process.wait(timeout=5)
        assert not state.stop_requested(root, RUN) and state.read_state(root) is None
        assert state.read_json(root / "last-run.json")["cleanupError"] == "test"
        with gate.maintenance_intent(target_version="0.12.1") as records:
            assert records == []
            gate.confirm_idle(timeout=0)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
