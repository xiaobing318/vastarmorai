from __future__ import annotations

import json
import copy
import io
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import psutil
import pytest

from vastarmorai_mcp_runtime.paths import bind_home, home_environment, home_lease, linux_home_file
from vastarmorai_service_manager import cli, installation, processes, state
from vastarmorai_service_manager.cli import build_parser
from vastarmorai_service_manager.config import startup_timeout
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION
from vastarmorai_service_manager.supervisor import port_available, stop_orphaned
from tests.frozen_smoke import deployment_ports, fake_process_kinds, install_posix_fake_llama, rpc_payload


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux CPU affinity")
def test_model_launch_inherits_mask_without_changing_parent(monkeypatch):
    available = os.sched_getaffinity(0)
    cpu = min(available)
    command = [sys.executable, "-B", "-c", "import os; print(*sorted(os.sched_getaffinity(0)))"]
    with processes._start_child(command, (cpu,), stdout=subprocess.PIPE) as child:
        try:
            assert child.communicate(timeout=10)[0].strip() == str(cpu).encode()
        finally:
            if child.poll() is None:
                child.kill()
    assert os.sched_getaffinity(0) == available
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unverified child launched"))
    with pytest.raises(processes.AffinityUnavailable):
        processes._start_child(command, (max(available) + 1,))
    assert os.sched_getaffinity(0) == available


@pytest.mark.parametrize("pids,expected", [
    ([None, 42], "owned"), ([None, None, None], "foreign"), ([43], "foreign"), ([None, 43], "foreign"),
])
def test_listener_snapshot_requires_verified_pid(monkeypatch, pids, expected):
    address = SimpleNamespace(ip="127.0.0.1", port=12345)
    snapshots = iter(pids)
    monkeypatch.setattr(processes, "all_alive", lambda record: [record])
    monkeypatch.setattr(psutil, "net_connections", lambda kind: [
        SimpleNamespace(pid=next(snapshots), status=psutil.CONN_LISTEN, laddr=address)])
    assert processes.listener_ownership(address.ip, address.port, {"pid": 42}, expected_pid=42) == expected
    assert not list(snapshots)


@pytest.mark.skipif(os.name != "nt", reason="Windows shared-file deletion semantics")
@pytest.mark.parametrize("filename", ["runtime.json", "stop-request.json"])
def test_retire_state_with_concurrent_reader(tmp_path, monkeypatch, filename):
    record = {"runId": "retiring"}
    state.write_state(tmp_path, record)
    state.request_stop(tmp_path, record["runId"])
    path = tmp_path / filename
    unlink = Path.unlink
    with path.open("rb") as reader:
        def release_after_first_attempt(target, *args, **kwargs):
            try:
                return unlink(target, *args, **kwargs)
            finally:
                if target == path:
                    reader.close()

        monkeypatch.setattr(Path, "unlink", release_after_first_attempt)
        state.finish_state(tmp_path, record)
    assert state.read_state(tmp_path) is None
    assert not (tmp_path / "stop-request.json").exists()
    assert state.read_json(tmp_path / "last-run.json") == record


def test_deployment_ports_avoid_occupied_and_default_ephemeral_ranges(monkeypatch):
    first = deployment_ports(5)
    choose = random.randint
    attempts = []

    def candidate(low, high):
        attempts.append((low, high))
        return first.start if len(attempts) == 1 else choose(low, high)

    monkeypatch.setattr(random, "randint", candidate)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", first[-1]))
        occupied.listen()
        ports = deployment_ports(5)
    assert len(attempts) >= 2
    assert first[-1] not in ports
    assert len(ports) == 5
    assert 1024 <= ports[0] < ports[-1] < 31810


@pytest.fixture(scope="session")
def fake_executable(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("fake llama executable")
    source = ROOT / "tests" / "fake-llama-server.py"
    if os.name != "nt":
        target = directory / "bin" / "llama-server"
        install_posix_fake_llama(target, source)
        return target
    environment = os.environ.copy()
    environment["PYINSTALLER_CONFIG_DIR"] = str(directory / "pyinstaller-cache")
    temporary = directory / "temporary"
    temporary.mkdir()
    environment["TMP"] = environment["TEMP"] = str(temporary)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
         "--name", "llama-server", "--distpath", str(directory / "dist"),
         "--workpath", str(directory / "build"), "--specpath", str(directory), str(source)],
        cwd=directory, env=environment, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    installation = directory / "installation"
    installation.mkdir()
    (directory / "dist" / "llama-server").rename(installation / "bin")
    return installation / "bin" / "llama-server.exe"


@pytest.mark.skipif(os.name == "nt", reason="Exercises the POSIX fake llama launcher")
def test_fake_llama_runs_with_spaces_and_quotes_in_python_path(tmp_path, monkeypatch):
    python = tmp_path / "Python 安装's directory" / "python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(python))
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, os, sys\nprint(json.dumps([os.getppid(), sys.argv[1:]]))\nsys.exit(17)\n",
        encoding="utf-8",
    )
    binary = tmp_path / "fake service" / "llama-server"
    install_posix_fake_llama(binary, probe)
    monkeypatch.setenv("PATH", "")
    arguments = ["--example", "two words", "", "it's quoted"]
    result = subprocess.run([binary, *arguments], cwd=tmp_path, capture_output=True, timeout=10)
    assert result.returncode == 17
    parent_pid, received = json.loads(result.stdout)
    assert parent_pid != os.getpid()  # The supervised shell stays alive while Python runs.
    assert received == arguments


class Deployment:
    def __init__(self, config: Path):
        self.config = config

    def command(self, *arguments: str, timeout: float = 90, env: dict[str, str] | None = None):
        return subprocess.run(
            [sys.executable, "-B", "-m", "vastarmorai_service_manager", *arguments, "--RuntimeConfig", str(self.config)],
            cwd=self.config.parent, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="strict", timeout=timeout,
        )

    def update_arguments(self, arguments: list[str]) -> None:
        raw = json.loads(self.config.read_text(encoding="utf-8"))
        raw["llamaServer"]["arguments"] = arguments
        self.config.write_text(json.dumps(raw), encoding="utf-8")

    def runtime(self):
        return state.read_state(state.state_dir(self.config))

    def last_run(self):
        return state.read_json(state.state_dir(self.config) / "last-run.json")

    def setup_admin(self, client: httpx.Client, runtime: dict) -> str:
        directory = state.state_dir(self.config)
        path = directory / runtime["runId"] / "admin-setup.code"
        setup = client.get("setup").raise_for_status().json()
        assert setup["setupRequired"] is True
        assert setup["codePath"] == path.relative_to(directory.parent.parent).as_posix()
        assert client.get("services").status_code == 401
        password = os.urandom(24).hex()
        response = client.post("setup", json={"code": path.read_text().strip(), "password": password})
        assert response.raise_for_status().json() == {"authenticated": False}
        assert not path.exists()
        assert client.get("services").status_code == 401
        session = client.post("login", json={"password": password}).raise_for_status()
        client.headers["X-CSRF-Token"] = session.json()["csrfToken"]
        return password


def test_source_process_uses_temporary_home_for_keys_and_recovery(tmp_path):
    home = tmp_path / "test home 中文"
    environment = dict(os.environ, VASTARMORAI_HOME=str(home))
    probe = """
from pathlib import Path
import sys
from vastarmorai_service_manager import installation, state
from vastarmorai_service_manager.admin_settings import AdminSettings
from vastarmorai_mcp_websearch.config import installation_key_file

root = Path(sys.argv[1]).resolve() / 'config'
config = installation.initialize()
assert config == state.default_config_path() == root / 'vastarmorai.json'
settings = AdminSettings(config)
assert installation_key_file() == settings.secrets_path == root / 'vastarmorai-secrets.json'
assert settings.pending == state.io_directory(root / '.settings/pending.json')
"""
    subprocess.run([sys.executable, "-B", "-c", probe, home], cwd=tmp_path, env=environment, check=True, timeout=30)


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_executable: Path):
    home = tmp_path / "deployment with spaces 中文"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setenv("VASTARMORAI_FAKE_RECORD_FILE", str(tmp_path / "fake-records.jsonl"))
    config = installation.initialize()
    assert config == home / "config/vastarmorai.json"
    directory = config.parent
    models = directory / "models"
    models.mkdir()
    (directory / "models.ini").write_text("[test-model]\nctx-size = 64\n", encoding="utf-8")
    materials = directory / "materials" / "Products"
    materials.mkdir(parents=True)
    (materials / "index.md").write_text(
        '+++\ntitle = "Test product"\nsource_url = "https://example.test/product"\n'
        'page_type = "test_page"\ncollected_at = "2026-08-15"\nverified_at = "2026-08-15"\n'
        'source_status = "body_verified"\n'
        'language = "zh-CN"\nrelated_urls = []\ntranscription_status = "not_required"\n'
        '+++\n\n# Test\n\nA test product.\n', encoding="utf-8",
    )
    raw = json.loads(config.read_text(encoding="utf-8"))
    gateway, llama, materials_port, _spare, admin = deployment_ports(5)
    raw["llamaServer"].update({
        "installDirectory": str(fake_executable.parent.parent), "modelsRoot": "./models",
        "modelsPreset": "./models.ini", "preferredPort": llama, "arguments": ["--ui-mcp-proxy"],
    })
    raw["mcpServers"] = [service for service in raw["mcpServers"] if service["type"] == "materials"]
    raw["mcpServers"][0]["settings"]["root"] = "./materials"
    raw["gateway"]["port"] = gateway
    raw["admin"] = {"port": admin}
    raw["mcpServers"][0]["preferredPort"] = materials_port
    raw["startup"].update({
        "llamaPortSearchLimit": 10, "mcpReadyTimeoutSeconds": 15,
        "llamaReadyTimeoutSeconds": 15, "gatewayReadyTimeoutSeconds": 15,
        "pollIntervalMilliseconds": 50,
    })
    config.write_text(json.dumps(raw), encoding="utf-8")
    instance = Deployment(config)
    try:
        yield instance
    finally:
        current = instance.runtime()
        if current:
            try:
                instance.command("--Stop", timeout=60)
            finally:
                current = instance.runtime()
                if current:
                    for record in reversed(list(current.get("processes", {}).values())):
                        processes.terminate_owned(record)
                    supervisor = current.get("supervisor")
                    if processes.is_alive(supervisor):
                        processes.terminate_owned(supervisor)
                    stop_orphaned(state.state_dir(config), current)
        previous = instance.last_run()
        if previous:
            assert not [item for record in previous.get("processes", {}).values()
                        for item in processes.all_alive(record)], "Test left an owned child alive"


def require_ok(result) -> None:
    diagnostics = ""
    if result.returncode:
        config = Path(result.args[-1])
        for path in (config.parent.parent / "state/logs").glob("*/*.log"):
            diagnostics += f"\n{path.name}\n{path.read_text(encoding='utf-8', errors='replace')[-12000:]}"
    assert result.returncode == 0, result.stdout + result.stderr + diagnostics


def test_argument_positions_and_no_arguments_default():
    assert build_parser().parse_args([]).command == "start"
    assert build_parser().parse_args(["--RuntimeConfig", "one.json", "--Status"]).config == "one.json"
    assert build_parser().parse_args(["--Status", "--RuntimeConfig", "two.json"]).config == "two.json"


def test_full_service_id_in_deep_state_and_log_directories(tmp_path: Path):
    from vastarmorai_service_manager.logging_utils import close_logger, create_role_logger

    service_id = "vastarmorai-mcp-" + "x" * 48
    # Supply the native I/O path to cleanup too, including on Windows hosts
    # where paths longer than MAX_PATH otherwise cannot be removed by pytest.
    with tempfile.TemporaryDirectory(dir=state.io_directory(tmp_path)) as directory:
        root = Path(directory) / ("d" * 128)
        run_id = "b" * 32
        runtime_path = root / run_id / f"{service_id}.runtime.json"
        assert len(str(runtime_path)) > 260
        state.write_json(runtime_path, {"serviceId": service_id})
        state.write_json(runtime_path, {"pid": 123})
        assert state.read_json(runtime_path) == {"pid": 123}
        assert list(runtime_path.parent.iterdir()) == [runtime_path]
        logger = create_role_logger(root / "logs", run_id, service_id, {"maxBytes": 1})
        try:
            logger.info("first")
            logger.info("second")
        finally:
            close_logger(logger)
        assert (root / "logs" / run_id / f"{service_id}.log.1").is_file()


def test_detached_lifecycle_keeps_argv_and_logs(deployment: Deployment, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLAMA_ARG_NO_UI", "1")
    deployment.update_arguments([
        "--ui-mcp-proxy", "--future-option", "中文 and spaces", "--future-empty", "",
        "--future-quote", 'value"quoted', "--future-trailing", "C:\\future path\\",
        "--fake-spawn-child",
    ])
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    assert runtime and runtime["status"] == "running"
    home = deployment.config.parent.parent
    assert Path(runtime["logDirectory"]).resolve() == (home / "state/logs" / runtime["runId"]).resolve()
    directory = state.state_dir(deployment.config)
    assert directory.parent == state.io_directory(home / "state")
    gateway = runtime["endpoints"]["gateway"]
    httpx.post(gateway + "/vastarmorai/archive/open", json={"convId": "test-home"}, trust_env=False,
               headers={"Origin": gateway, "X-Archive-Source": "ab" * 32}).raise_for_status()
    assert (state.io_directory(home / "data") / directory.name / "sessions.sqlite3").is_file()
    assert not (directory / "sessions.sqlite3").exists()
    with pytest.raises(RuntimeError), home_lease(exclusive=True):
        pytest.fail("An active supervisor must prevent deletion of its HOME")
    assert processes.is_alive(runtime["supervisor"])
    deadline = time.monotonic() + 5
    records_path = Path(os.environ["VASTARMORAI_FAKE_RECORD_FILE"])
    while time.monotonic() < deadline:
        records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
        if any(item["kind"] == "grandchild" for item in records):
            break
        time.sleep(0.05)
    assert any(item["kind"] == "grandchild" for item in records)
    arguments = next(item["arguments"] for item in records if item["kind"] == "server")
    assert next(item["noUiEnvironment"] for item in records if item["kind"] == "server") is None
    assert "--ui-mcp-proxy" not in arguments
    assert arguments[-9:] == [
        "--future-option", "中文 and spaces", "--future-empty", "",
        "--future-quote", 'value"quoted', "--future-trailing", "C:\\future path\\",
        "--fake-spawn-child",
    ]
    setup_file = directory / runtime["runId"] / "admin-setup.code"
    setup_code = setup_file.read_text().strip()
    report = deployment.command("--Status", "--Json")
    require_ok(report)
    status = json.loads(report.stdout)
    assert status["status"] == "running"
    assert Path(status["adminSetupCodePath"]) == setup_file
    if setup_code in report.stdout or setup_code in report.stderr:
        pytest.fail("Status exposed the setup code")
    require_ok(deployment.command("--Stop"))
    assert deployment.runtime() is None
    assert not setup_file.exists()
    for path in Path(runtime["logDirectory"]).glob("*.log"):
        if setup_code in path.read_text(encoding="utf-8", errors="replace"):
            pytest.fail("Runtime logs exposed the setup code")
    for record in records:
        assert not psutil.pid_exists(record["pid"])
    logged = deployment.command("--Logs", "--Role", "llama")
    require_ok(logged)
    assert "fake llama stdout" in logged.stdout and "fake llama stderr" in logged.stdout
    assert "child_pid=" in logged.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux persistent setting")
def test_running_instance_keeps_home_across_reconfiguration(deployment, tmp_path, monkeypatch):
    original = deployment.config.parent.parent
    new = tmp_path / "next"
    with monkeypatch.context() as env:
        env.setenv("HOME", str(tmp_path / "profile"))
        setting = linux_home_file()
        setting.parent.mkdir(parents=True)
        setting.write_text(f"VASTARMORAI_HOME={original}\n", encoding="utf-8")
        setting.chmod(0o600)
        with bind_home():
            # A window opened before the edit still needs to start and stop its own stack.
            setting.write_text(f"VASTARMORAI_HOME={new}\n", encoding="utf-8")
            assert deployment.command("--Start", "--Detach").returncode == 1
            require_ok(deployment.command("--Start", "--Detach", env=home_environment(os.environ, internal=True)))
            runtime = deployment.runtime()
            assert runtime["status"] == "running"
            assert Path(runtime["configPath"]) == deployment.config
            assert Path(runtime["logDirectory"]).is_relative_to(original)
            records = Path(os.environ["VASTARMORAI_FAKE_RECORD_FILE"]).read_text(encoding="utf-8").splitlines()
            assert next(r["homeHandoff"] for r in map(json.loads, records) if r["kind"] == "server") is None
            require_ok(deployment.command("--Stop", "--RunId", runtime["runId"],
                                          env=home_environment(os.environ, internal=True)))
            assert deployment.runtime() is None
        assert state.paths().home == new
        assert not new.exists()


def test_invalid_restart_preserves_the_running_instance_and_cleanup_commands(deployment: Deployment, monkeypatch):
    require_ok(deployment.command("--Start", "--Detach"))
    first = deployment.runtime()["runId"]
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    materials = raw["mcpServers"][0]
    offline = {**materials, "id": "vastarmorai-mcp-offline", "enabled": False,
               "settings": {**materials["settings"], "root": "./absent-materials"}}
    raw["mcpServers"].append(offline)
    deployment.config.write_text(json.dumps(raw), encoding="utf-8")
    require_ok(deployment.command("--Restart", "--Detach"))
    run_id = deployment.runtime()["runId"]
    assert run_id != first
    # A Windows ACL can deny writes even when os.access() and a directory stat succeed.
    config_bytes = deployment.config.read_bytes()
    with monkeypatch.context() as guard:
        def deny_log_write(*, dir):
            assert Path(dir).name.startswith(".vastarmorai-log-check-")
            raise PermissionError("log write denied")

        guard.setattr(tempfile, "TemporaryFile", deny_log_write)
        with pytest.raises(PermissionError, match="log write denied"):
            cli.start(deployment.config, detach=True, restart=True)
    assert deployment.config.read_bytes() == config_bytes
    assert deployment.runtime()["runId"] == run_id
    assert processes.is_alive(deployment.runtime()["supervisor"])
    assert not list(Path(deployment.runtime()["logDirectory"]).parent.glob(".vastarmorai-log-check-*"))
    missing_preset = {**raw["llamaServer"], "modelsPreset": "./absent.ini"}
    invalid_logging = {**raw["logging"], "directory": "./logs"}
    drive_relative = {**materials, "settings": {**materials["settings"], "root": "C:materials"}}
    invalid_configs = [
        (json.dumps({**raw, "configurationVersion": 5}), f"Unsupported configurationVersion (expected {CONFIGURATION_VERSION})"),
        (json.dumps({**raw, "llamaServer": missing_preset}), "Missing models preset"),
        (json.dumps({**raw, "mcpServers": [materials, {**offline, "enabled": True}]}), "Missing materials.root"),
        (json.dumps({**raw, "mcpServers": [drive_relative]}), "Drive-relative paths"),
        (json.dumps({**raw, "logging": invalid_logging}), "logging (additionalProperties)"),
        ("not valid JSON", "Cannot read configuration"),
    ]
    for content, message in invalid_configs:
        original = content.encode()
        deployment.config.write_bytes(original)
        failure = deployment.command("--Restart", "--Detach")
        assert failure.returncode != 0 and message in failure.stderr
        assert deployment.config.read_bytes() == original
        status = deployment.command("--Status", "--Json")
        require_ok(status)
        running = json.loads(status.stdout)
        assert running["runId"] == run_id and running["status"] == "running"
        assert running["supervisorAlive"]
    require_ok(deployment.command("--Stop"))
    require_ok(deployment.command("--Logs", "--Lines", "5"))


def configure_two_material_services(deployment: Deployment, *, search_limit: int = 100) -> list[str]:
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    first = raw["mcpServers"][0]
    first["portSearchLimit"] = search_limit
    second = copy.deepcopy(first)
    second["id"] = "vastarmorai-mcp-other"
    second["settings"]["root"] = "./other"
    raw["mcpServers"].append(second)
    original = deployment.config.parent / "materials" / "Products" / "index.md"
    other = deployment.config.parent / "other" / "Products" / "index.md"
    other.parent.mkdir(parents=True)
    other.write_text(original.read_text(encoding="utf-8").replace("example.test/product", "example.test/other"),
                     encoding="utf-8")
    deployment.config.write_text(json.dumps(raw), encoding="utf-8")
    return [first["id"], second["id"]]


def test_two_material_services_have_independent_sessions_and_content(deployment: Deployment):
    services = configure_two_material_services(deployment)
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    assert runtime["endpoints"][services[0]] != runtime["endpoints"][services[1]]
    assert all(processes.is_alive(runtime["processes"][name]) for name in services)
    gateway = runtime["endpoints"]["gateway"]
    endpoints = [f"{gateway}/{name}/mcp" for name in services]
    initialize = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "lifecycle", "version": "1"}},
    }
    headers = {"origin": gateway, "accept": "application/json, text/event-stream"}
    sessions = []
    with httpx.Client(trust_env=False, headers=headers, timeout=10) as client:
        for name, url in zip(services, endpoints, strict=True):
            response = client.post(url, json=initialize)
            assert rpc_payload(response)["result"]["serverInfo"]["name"] == name
            session = {"mcp-session-id": response.headers["mcp-session-id"], "mcp-protocol-version": "2025-06-18"}
            sessions.append(session)
            client.post(url, headers=session, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
                        ).raise_for_status()
        for path in ("/vastarmorai/mcp", "/vastarmorai-mcp-unknown/mcp"):
            assert client.post(gateway + path, json=initialize).status_code == 404
        for index, url in enumerate(endpoints):
            call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "get_products_info", "arguments": {"query": "", "limit": 1},
            }}
            assert client.post(url, headers=sessions[1 - index], json=call).status_code == 404
            result = rpc_payload(client.post(url, headers=sessions[index], json=call))["result"]
            assert not result.get("isError")
            expected = ["https://example.test/product", "https://example.test/other"]
            assert [row["sourceUrl"] for row in result["structuredContent"]["results"]] == [expected[index]]
        for url, session in zip(endpoints, sessions, strict=True):
            client.delete(url, headers=session).raise_for_status()
    for name in services:
        log = deployment.command("--Logs", "--Role", name)
        require_ok(log)
        assert f"[{name}.log]" in log.stdout
    require_ok(deployment.command("--Stop", "--RunId", runtime["runId"]))
    assert deployment.runtime() is None


def test_second_mcp_port_exhaustion_keeps_first_and_gateway(deployment: Deployment):
    services = configure_two_material_services(deployment, search_limit=1)
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    assert runtime["status"] == "running"
    assert runtime["services"][services[1]]["status"] == "failed"
    assert services[1] not in runtime["endpoints"]
    assert processes.is_alive(runtime["processes"][services[0]])
    assert httpx.get(runtime["endpoints"]["gateway"] + "/" + services[1] + "/mcp",
                     trust_env=False).status_code == 503
    health = httpx.get(runtime["endpoints"]["gateway"] + "/vastarmorai/health", trust_env=False)
    assert health.raise_for_status().json()["materialsStatus"] == "degraded"


def test_second_mcp_exit_isolated_from_whole_stack(deployment: Deployment):
    services = configure_two_material_services(deployment)
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    record = runtime["processes"][services[1]]
    assert processes.terminate_owned(record)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = deployment.runtime()
        result = current["services"][services[1]]
        if result["status"] == "running" and result["restarts"]:
            break
        time.sleep(0.1)
    assert result["status"] == "running" and result["restarts"] == 1
    assert not processes.is_alive(record)
    assert services[1] in current["endpoints"]
    assert processes.is_alive(current["processes"][services[1]])
    assert current["status"] == "running"
    for role in ("llama", "gateway", services[0]):
        assert processes.is_alive(runtime["processes"][role])
    gateway = current["endpoints"]["gateway"]
    health = httpx.get(gateway + "/vastarmorai/health", trust_env=False)
    assert health.raise_for_status().json()["materialsStatus"] == "ok"


def test_admin_stops_only_one_and_remembers_it(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH

    names = configure_two_material_services(deployment)
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    admin = runtime["endpoints"]["admin"]
    mcp = f'{runtime["endpoints"]["gateway"]}/{names[0]}/mcp'
    with httpx.Client(base_url=admin + API_PATH, headers={"Origin": admin},
                      timeout=45, trust_env=False) as client:
        password = deployment.setup_admin(client, runtime)
        for action in ("stop", "stop", "start", "restart", "stop"):
            client.post(f"services/{names[0]}/{action}", json={}).raise_for_status()
            assert client.get("services").raise_for_status().json()["materialsStatus"] == "ok"
            snapshot = deployment.runtime()
            assert processes.is_alive(runtime["processes"][names[1]])
            assert processes.is_alive(runtime["processes"]["llama"])
            assert (names[0] in snapshot["endpoints"]) == (action != "stop")
            if action == "stop":
                assert httpx.get(mcp, trust_env=False).status_code == 503
    require_ok(deployment.command("--Restart", "--Detach"))
    current = deployment.runtime()
    assert names[0] not in current["processes"]
    assert current["services"][names[0]]["status"] == "stopped"
    assert processes.is_alive(current["processes"][names[1]])
    with httpx.Client(base_url=admin + API_PATH, headers={"Origin": admin}, trust_env=False) as client:
        assert client.get("setup").raise_for_status().json()["setupRequired"] is False
        assert client.post("login", json={"password": password}).raise_for_status().json()["authenticated"]


def test_hybrid_checks_missing_model_before_idle_and_keeps_lexical_search(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH

    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    raw["mcpServers"][0]["settings"]["root"] = str(ROOT / "src/vastarmorai-materials")
    raw["materialsSync"].update(hybrid=True, idleSeconds=3600)
    state.write_json(deployment.config, raw)
    require_ok(deployment.command("--Start", "--Detach"))
    runtime = deployment.runtime()
    admin = runtime["endpoints"]["admin"]
    assert "embedding" not in runtime["processes"]
    with httpx.Client(base_url=admin + API_PATH, headers={"Origin": admin}, trust_env=False) as client:
        deployment.setup_admin(client, runtime)
        deadline = time.monotonic() + 20
        while True:
            status = client.get("materials-sync/status").raise_for_status().json()
            if status["hybridStatus"] == "unavailable":
                break
            assert time.monotonic() < deadline, status
            time.sleep(0.25)
        assert "缺少" in status["indexProgress"]["reason"] and "缺少" in status["embeddingReason"]
        assert status["embeddingDimensions"] == 0 and status["embeddingDevice"] == ""
        assert client.get("services").raise_for_status().json()["materialsStatus"] == "ok"
        assert client.get("materials-sync/documents").raise_for_status().json()["items"]
    current = deployment.runtime()
    assert current["processes"]["llama"]["pid"] == runtime["processes"]["llama"]["pid"]
    assert "embedding" not in current["processes"]


def test_runtime_operation_has_a_new_deadline():
    from vastarmorai_service_manager.supervisor import Supervisor

    supervisor = SimpleNamespace(runtime={"status": "running"}, startup_deadline=0)
    assert Supervisor.stage_deadline(supervisor, 10) > time.monotonic() + 9
    supervisor.runtime["status"] = "starting"
    assert Supervisor.stage_deadline(supervisor, 10) == 0


def test_upgrade_requires_password_rotation_and_gateway_settings_wait_for_restart(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH, Credential

    # Match an old v4 installation, including its legacy proxy argument.
    raw = state.read_json(deployment.config)
    for key in ("maxModelRequestMiB", "maxConcurrentModelRequests", "modelRequestBodyTimeoutSeconds", "enableCorsProxy"):
        raw["gateway"].pop(key)
    state.write_json(deployment.config, raw)
    state.write_json(state.data_dir(deployment.config) / "admin-auth.json", Credential.create(b"xbyang").serialize())
    require_ok(deployment.command("--Start", "--Detach"))
    first = deployment.runtime()
    admin = first["endpoints"]["admin"]
    gateway = first["endpoints"]["gateway"]
    with httpx.Client(base_url=admin + API_PATH, headers={"Origin": admin}, trust_env=False) as client:
        assert client.post("login", json={"password": "xbyang"}).status_code == 403
        assert client.get("gateway-settings").status_code == 401
        assert httpx.get(gateway + "/", trust_env=False).status_code == 200
        assert httpx.get(gateway + "/cors-proxy", trust_env=False).status_code == 403
        password = deployment.setup_admin(client, first)
        before = client.get("gateway-settings").raise_for_status().json()
        assert before["effective"] == before["saved"] == before["defaults"]
        settings = {"maxModelRequestMiB": 1, "maxConcurrentModelRequests": 2,
                    "modelRequestBodyTimeoutSeconds": 30, "enableCorsProxy": True}
        saved = client.put("gateway-settings", json={
            "revision": before["revision"], "settings": settings,
        }).raise_for_status().json()
        assert saved["restartRequired"] and saved["effective"] == before["effective"]
        assert saved["saved"] == settings
        assert httpx.get(gateway + "/cors-proxy", trust_env=False).status_code == 403

        require_ok(deployment.command("--Restart", "--Detach"))
        assert client.get("gateway-settings").status_code == 401
        assert client.post("login", json={"password": password}).raise_for_status().json()["authenticated"]
        active = client.get("gateway-settings").raise_for_status().json()
        assert not active["restartRequired"] and active["effective"] == active["saved"] == settings
    # A missing relay target tests the new setting without contacting any remote service.
    response = httpx.get(gateway + "/cors-proxy", trust_env=False)
    assert response.status_code == 400 and response.json()["error"] == "invalid_target"
    oversized = httpx.post(gateway + "/v1/chat/completions", content=b"x" * (1024**2 + 1), trust_env=False)
    assert oversized.status_code == 413
    records = Path(os.environ["VASTARMORAI_FAKE_RECORD_FILE"]).read_text(encoding="utf-8").splitlines()
    launches = [json.loads(line) for line in records]
    assert [row["arguments"].count("--ui-mcp-proxy") for row in launches if row["kind"] == "server"] == [0, 1]


def test_save_applies_disk_edits_to_running_instance(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH

    names = configure_two_material_services(deployment)
    require_ok(deployment.command("--Start", "--Detach"))
    first = deployment.runtime()
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    raw["mcpServers"][0]["settings"]["defaultLimit"] = 2
    deployment.config.write_text(json.dumps(raw), encoding="utf-8")
    admin = first["endpoints"]["admin"]
    with httpx.Client(base_url=admin + API_PATH, headers={"Origin": admin},
                      timeout=45, trust_env=False) as client:
        deployment.setup_admin(client, first)
        snapshot = client.get("services").json()
        selected = next(row for row in snapshot["services"] if row["id"] == names[0])
        assert selected["effectiveSettings"]["defaultLimit"] != 2
        client.put(f"services/{names[0]}/settings", json={
            "settings": selected["settings"], "revision": snapshot["revision"],
        }).raise_for_status()
    second = deployment.runtime()
    assert not processes.is_alive(first["processes"][names[0]])
    assert processes.is_alive(first["processes"][names[1]])
    assert second["services"][names[0]]["effectiveSettings"]["defaultLimit"] == 2


def test_corrupt_usage_store_blocks_start_without_overwriting_data(deployment: Deployment):
    directory = state.data_dir(deployment.config)
    directory.mkdir(parents=True, exist_ok=True)
    store = directory / "analytics.sqlite3"
    store.write_bytes(b"corrupt test store")
    result = deployment.command("--Start", "--Detach")
    assert result.returncode != 0 and "analytics.sqlite3" in result.stderr
    assert store.read_bytes() == b"corrupt test store"
    assert deployment.runtime() is None


def test_occupied_admin_listener_fails_before_any_children_start(deployment: Deployment):
    port = json.loads(deployment.config.read_text(encoding="utf-8"))["admin"]["port"]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        result = deployment.command("--Start", "--Detach")
        assert result.returncode == 1
        assert "管理服务固定端口" in result.stdout + result.stderr
        assert deployment.last_run()["processes"] == {}


def test_disabled_mcp_preferred_port_available_to_llama(monkeypatch):
    from vastarmorai_service_manager import supervisor

    machine = SimpleNamespace(config=SimpleNamespace(raw={
        "llamaServer": {"preferredPort": 31812},
        "mcpServers": [{"preferredPort": 31813, "enabled": False}, {"preferredPort": 31814}],
    }))
    monkeypatch.setattr(supervisor, "port_available", lambda host, port: port != 31812)
    assert list(supervisor.Supervisor.candidate_ports(machine, 31812, 3)) == [31813]


def test_candidate_search_stops_at_last_tcp_port(monkeypatch):
    from vastarmorai_service_manager import supervisor

    machine = SimpleNamespace(config=SimpleNamespace(raw={
        "llamaServer": {"preferredPort": 65534}, "mcpServers": [],
    }))
    monkeypatch.setattr(supervisor, "port_available", lambda host, port: port != 65534)
    assert list(supervisor.Supervisor.candidate_ports(machine, 65534, 10)) == [65535]


def test_delayed_route_ack_retires_only_the_previous_owned_generation(tmp_path, monkeypatch):
    from vastarmorai_service_manager.supervisor import Retirement, Supervisor

    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = SimpleNamespace(path=state.default_config_path(), log_dir=tmp_path / "state/logs", raw=raw)
    manager = Supervisor(config)
    name = raw["mcpServers"][0]["id"]
    old = {"pid": 12345}
    manager.runtime["processes"][name] = old
    manager.runtime["endpoints"][name] = "http://127.0.0.1:12345/mcp"
    manager.route_generation = 3

    def delayed_ack():
        manager.route_generation += 1
        manager.write_routes()
        raise RuntimeError("delayed acknowledgement")

    monkeypatch.setattr(manager, "publish_routes", delayed_ack)
    released = []
    monkeypatch.setattr(manager, "release_child", released.append)
    with pytest.raises(RuntimeError, match="delayed acknowledgement"):
        manager.stop_instance(name)
    assert name not in manager.runtime["endpoints"] and name in manager.retirements
    for ack in (3, 8):
        state.write_json(manager.ack_file, {"generation": ack})
        manager.next_reconcile = 0
        manager.reconcile_retirements()
        assert released == []
    state.write_json(manager.ack_file, {"generation": 4})
    manager.next_reconcile = 0
    manager.reconcile_retirements()
    assert released == [name] and manager.retirements == {}
    manager.retirements[name] = Retirement(4, old, "stopped", None)
    manager.runtime["processes"][name] = {"pid": 12345}
    manager.next_reconcile = 0
    manager.reconcile_retirements()
    assert released == [name]


def test_unconfirmed_start_publishes_new_withdrawal_and_reclaims_after_ack(tmp_path, monkeypatch):
    from vastarmorai_service_manager.supervisor import Supervisor

    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = SimpleNamespace(path=state.default_config_path(), log_dir=tmp_path / "state/logs", raw=raw)
    manager = Supervisor(config)
    service = raw["mcpServers"][0]
    name = service["id"]
    manager.runtime["processes"][name] = {"pid": 12345}
    manager.mcp_owners[name] = {"pid": 12345, "createTime": 1}
    url = "http://127.0.0.1:12345/mcp"
    monkeypatch.setattr(manager, "start_mcp", lambda service: url)
    snapshots = []

    def timeout_ack():
        manager.route_generation += 1
        manager.write_routes()
        snapshots.append(state.read_json(manager.routes_file)["mcpUrls"])
        raise RuntimeError("ack timeout")

    releases = []
    monkeypatch.setattr(manager, "publish_routes", timeout_ack)
    monkeypatch.setattr(manager, "release_child", releases.append)
    with pytest.raises(RuntimeError, match="ack timeout"):
        manager.start_instance(service)
    assert snapshots == [{name: url}, {}]
    assert manager.instance_states[name]["status"] == "stopping"
    state.write_json(manager.ack_file, {"generation": 1})
    manager.reconcile_retirements()
    assert releases == []
    manager.next_reconcile = 0
    state.write_json(manager.ack_file, {"generation": 2})
    manager.reconcile_retirements()
    assert releases == [name]
    assert manager.instance_states[name]["status"] == "failed"
    assert name not in manager.runtime["endpoints"]


@pytest.mark.parametrize("runtime_error", [False, True])
def test_orphan_cleanup_uses_final_state_and_preserves_supervisor_diagnostic(tmp_path, monkeypatch, runtime_error):
    runtime = {"runId": "c" * 32, "status": "cleanup_failed", "exitCode": 1,
               "processes": {"mcp": {"pid": 12345}}}
    if runtime_error:
        runtime["error"] = "llama exited"
    state.write_state(tmp_path, runtime)
    monkeypatch.setattr(processes, "terminate_owned", lambda _: False)
    monkeypatch.setattr(processes, "all_alive", lambda _: [])
    assert stop_orphaned(tmp_path, runtime)
    result = state.read_json(tmp_path / "last-run.json")
    assert result["supervisorExitCode"] == 1
    assert result["exitCode"] == int(runtime_error)
    assert result["status"] == ("failed" if runtime_error else "stopped")


@pytest.mark.parametrize("uncertain", [False, True])
def test_normal_stop_checks_final_ownership_after_termination_timeout(tmp_path, monkeypatch, uncertain):
    from vastarmorai_service_manager.supervisor import Supervisor

    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = SimpleNamespace(path=state.default_config_path(), log_dir=tmp_path / "state/logs", raw=raw)
    manager = Supervisor(config)
    manager.runtime["processes"]["llama"] = {"name": "llama", "identityUncertain": uncertain}
    monkeypatch.setattr(manager, "persist", lambda **_: None)
    monkeypatch.setattr(processes, "terminate_owned", lambda _: False)
    monkeypatch.setattr(processes, "all_alive", lambda _: [])
    assert manager.shutdown() is not uncertain


def test_external_topology_edit_keeps_removed_instance_stoppable(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH

    removed, remaining = configure_two_material_services(deployment)
    require_ok(deployment.command("--Start", "--Detach"))
    initial = deployment.runtime()
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    new_name = raw["mcpServers"][0]["id"] = "vastarmorai-mcp-replacement"
    deployment.config.write_text(json.dumps(raw), encoding="utf-8")
    origin = initial["endpoints"]["admin"]
    with httpx.Client(base_url=origin + API_PATH, headers={"Origin": origin},
                      timeout=45, trust_env=False) as client:
        deployment.setup_admin(client, initial)
        services = {s["id"]: s for s in client.get("services").json()["services"]}
        assert services[removed]["configurationStatus"] == "removed"
        assert services[removed]["status"] == "running"
        assert services[new_name]["configurationStatus"] == "pendingRestart"
        assert client.post(f"services/{new_name}/start", json={}).status_code == 409
        client.post(f"services/{removed}/stop", json={}).raise_for_status()
        assert not processes.is_alive(initial["processes"][removed])
        assert processes.is_alive(initial["processes"][remaining])
        assert httpx.get(f'{initial["endpoints"]["gateway"]}/{removed}/mcp',
                         trust_env=False).status_code == 503
        raw["mcpServers"][1].update(type="websearch", settings={"provider": "auto"}, enabled=True)
        deployment.config.write_text(json.dumps(raw), encoding="utf-8")
        current = client.get("services").json()
        changed = next(row for row in current["services"] if row["id"] == remaining)
        assert changed["configurationStatus"] == "typeChanged"
        assert changed["type"] == "materials" and changed["configuredType"] == "websearch"
        for action in ("start", "restart"):
            assert client.post(f"services/{remaining}/{action}", json={}).status_code == 409
            assert processes.is_alive(initial["processes"][remaining])
        assert client.put(f"services/{remaining}/settings", json={
            "settings": {"provider": "auto"}, "revision": current["revision"],
        }).status_code == 409
        client.post(f"services/{remaining}/stop", json={}).raise_for_status()
        assert not processes.is_alive(initial["processes"][remaining])
        assert json.loads(deployment.config.read_text(encoding="utf-8"))["mcpServers"][1]["enabled"]


def test_start_failure_rolls_back_every_child(deployment: Deployment):
    deployment.update_arguments(["--ui-mcp-proxy", "--fake-fail", "--fake-spawn-child"])
    result = deployment.command("--Start", "--Detach")
    assert result.returncode == 1
    assert deployment.runtime() is None, json.dumps(deployment.runtime(), ensure_ascii=False)
    previous = deployment.last_run()
    assert previous["status"] == "failed"
    assert "error" in previous
    assert Path(previous["logDirectory"]).is_dir()
    assert not (state.state_dir(deployment.config) / previous["runId"] / "admin-setup.code").exists()


def test_total_startup_timeout_waits_for_process_tree_cleanup(
    deployment: Deployment, monkeypatch: pytest.MonkeyPatch,
):
    deployment.update_arguments(["--fake-delay", "120", "--fake-spawn-child"])
    budget = startup_timeout(json.loads(deployment.config.read_text(encoding="utf-8")))
    fake_records = Path(os.environ["VASTARMORAI_FAKE_RECORD_FILE"])
    observed_tree = []
    expired_at = None

    def launcher_monotonic():
        nonlocal expired_at
        if expired_at is None:
            runtime = deployment.runtime() or {}
            llama = runtime.get("processes", {}).get("llama")
            if llama:
                members = processes.all_alive(llama)
                kinds = fake_process_kinds(fake_records, 0, {item["pid"] for item in members})
                if {"server", "child", "grandchild"} <= kinds:
                    observed_tree.extend(members)
                    expired_at = time.monotonic()
        return time.monotonic() + (budget if expired_at is not None else 0)

    # Expire the launcher's deadline once the real process tree is present.
    # The detached supervisor and its per-stage health checks use the real clock.
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=launcher_monotonic, sleep=time.sleep))
    with pytest.raises(RuntimeError, match="等待后台启动超时，本次实例及所属进程已停止"):
        cli.start(deployment.config, detach=True)
    assert expired_at is not None and time.monotonic() - expired_at < 30
    assert all(processes.identity_state(member) == "dead" for member in observed_tree)
    assert deployment.runtime() is None
    previous = deployment.last_run()
    assert previous and previous["status"] in {"failed", "stopped"}
    assert "llama" in previous["processes"]
    for record in previous["processes"].values():
        assert not processes.all_alive(record)
    assert not processes.is_alive(previous["supervisor"])


def test_timeout_cleanup_never_stops_a_newer_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = state.default_config_path()
    root = state.state_dir(config)
    current = {"runId": "b" * 32, "status": "running", "processes": {}}
    state.write_state(root, current)
    assert cli.stop(config, expected_run_id="a" * 32) == 0
    assert state.read_state(root) == current
    assert not (root / "stop-request.json").exists()


@pytest.mark.parametrize("explicit_timeout", [None, 45.0])
def test_default_stop_budget_scales_with_registered_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_timeout: float | None,
):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    config = state.default_config_path()
    root = state.state_dir(config)
    record = {"runId": "a" * 32, "supervisor": {"pid": 1}, "processes": {str(i): {} for i in range(6)}}
    state.write_state(root, record)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    monkeypatch.setattr(state, "read_state", lambda _: record if elapsed < 100 else None)
    monkeypatch.setattr(processes, "is_alive", lambda _: elapsed < 100)
    monkeypatch.setattr(processes, "identity_state", lambda _: "alive" if elapsed < 100 else "dead")
    if explicit_timeout is None:
        assert cli.stop(config, expected_run_id=record["runId"]) == 0
        assert elapsed >= 100
    else:
        with pytest.raises(RuntimeError, match="等待停止超时"):
            cli.stop(config, timeout=explicit_timeout, expected_run_id=record["runId"])
        assert 45 <= elapsed < 46


def test_next_start_retires_dead_runtime_files(deployment: Deployment):
    require_ok(deployment.command("--Start", "--Detach"))
    previous = deployment.runtime()
    old_directory = state.state_dir(deployment.config) / previous["runId"]
    assert (old_directory / "models.ini").is_file()
    assert (old_directory / "admin-setup.code").is_file()
    psutil.Process(previous["supervisor"]["pid"]).kill()
    deadline = time.monotonic() + 10
    while processes.is_alive(previous["supervisor"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not processes.is_alive(previous["supervisor"])
    # Linux has no Windows Job close semantics. Leave a fully dead stale record
    # on both platforms without deleting the generated files under examination.
    for record in previous["processes"].values():
        assert processes.terminate_owned(record), json.dumps(record, ensure_ascii=False)
    require_ok(deployment.command("--Start", "--Detach"))
    assert deployment.runtime()["runId"] != previous["runId"]
    assert not old_directory.exists()
    require_ok(deployment.command("--Stop"))


def test_fixed_gateway_port_conflict_does_not_kill_external_listener(deployment: Deployment):
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    with socket.socket() as sentinel:
        sentinel.bind(("127.0.0.1", raw["gateway"]["port"]))
        sentinel.listen()
        result = deployment.command("--Start", "--Detach")
        assert result.returncode == 1
        assert "已被占用" in result.stdout + result.stderr
        assert sentinel.getsockname()[1] == raw["gateway"]["port"]
    assert deployment.runtime() is None


def test_internal_port_conflict_uses_next_port(deployment: Deployment):
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    with socket.socket() as sentinel:
        sentinel.bind(("127.0.0.1", raw["llamaServer"]["preferredPort"]))
        sentinel.listen()
        require_ok(deployment.command("--Start", "--Detach"))
        assert deployment.runtime()["endpoints"]["llama"] != (
            f"http://127.0.0.1:{raw['llamaServer']['preferredPort']}"
        )
        require_ok(deployment.command("--Stop"))


def test_gateway_reservation_precedes_internal_port_search(deployment: Deployment):
    raw = json.loads(deployment.config.read_text(encoding="utf-8"))
    gateway_port = raw["gateway"]["port"]
    # The fixture reserves three fallback candidates before the admin port.
    raw["gateway"]["port"] = raw["llamaServer"]["preferredPort"] = gateway_port
    service = raw["mcpServers"][0]
    service["preferredPort"] = gateway_port
    raw["mcpServers"].append({
        "id": "vastarmorai-mcp-websearch", "type": "websearch", "preferredPort": gateway_port,
        "portSearchLimit": 10, "settings": {"provider": "auto"},
    })
    deployment.config.write_text(json.dumps(raw), encoding="utf-8")
    require_ok(deployment.command("--Start", "--Detach"))
    endpoints = deployment.runtime()["endpoints"]
    gateway = f"http://127.0.0.1:{gateway_port}"
    assert endpoints["gateway"] == gateway
    mcp_listeners = [endpoints[item["id"]].removesuffix("/mcp") for item in raw["mcpServers"]]
    assert len({gateway, endpoints["llama"], *mcp_listeners}) == 4
    require_ok(deployment.command("--Stop"))


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX TIME_WAIT bind semantics")
def test_port_probe_allows_time_wait_but_not_a_live_listener(unused_tcp_port):
    from vastarmorai_mcp_materials.cli import reserve_server_socket

    config = SimpleNamespace(server=SimpleNamespace(host="127.0.0.1", preferred_port=unused_tcp_port, port_search_limit=1))
    listener, port = reserve_server_socket(config)
    with listener:
        assert not port_available("127.0.0.1", port)
        with pytest.raises(RuntimeError, match="No free MCP port"):
            reserve_server_socket(config)
        with socket.create_connection(("127.0.0.1", port)) as client:
            connection, _ = listener.accept()
            with connection:
                # The server closes first, leaving its local port in TIME_WAIT.
                connection.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
    assert port_available("127.0.0.1", port)
    restarted, next_port = reserve_server_socket(config)
    with restarted:
        assert next_port == port


def test_background_failure_stops_process_tree(deployment: Deployment):
    deployment.update_arguments(["--ui-mcp-proxy", "--fake-spawn-child", "--fake-exit-after", "5"])
    require_ok(deployment.command("--Start", "--Detach"))
    deadline = time.monotonic() + 20
    while deployment.runtime() is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert deployment.runtime() is None
    assert deployment.last_run()["status"] == "failed"


def test_stale_pid_never_terminates_unrelated_process(tmp_path: Path):
    sentinel = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(120)"])
    try:
        record = processes.identity(sentinel.pid, "sentinel")
        record["createTime"] -= 10
        runtime = {"runId": "1" * 32, "status": "running", "processes": {"llama": record}}
        state.write_state(tmp_path, runtime)
        assert stop_orphaned(tmp_path, runtime)
        assert sentinel.poll() is None
        assert state.read_state(tmp_path) is None
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=5)


def test_cleanup_failure_preserves_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    record = processes.identity(os.getpid(), "sentinel")
    runtime = {"runId": "2" * 32, "status": "running", "processes": {"llama": record}}
    state.write_state(tmp_path, runtime)
    monkeypatch.setattr(processes, "terminate_owned", lambda _: False)
    assert not stop_orphaned(tmp_path, runtime)
    assert state.read_state(tmp_path)["status"] == "cleanup_failed"
    assert processes.is_alive(record)


def test_unreadable_process_identity_is_not_treated_as_exited(monkeypatch: pytest.MonkeyPatch):
    record = {"pid": 7000, "createTime": 1, "executablePath": "unused", "ownedProcesses": []}
    monkeypatch.setattr(processes.psutil, "Process", lambda *_: (_ for _ in ()).throw(psutil.AccessDenied(7000)))
    assert processes.identity_state(record) == "unknown"
    assert not processes.terminate_owned(record, timeout=0.01)
    assert record["identityUncertain"]


def test_empty_executable_during_exit_is_not_resolved_to_working_directory(monkeypatch: pytest.MonkeyPatch):
    candidate = SimpleNamespace(status=lambda: psutil.STATUS_RUNNING, create_time=lambda: 1, exe=lambda: "")
    monkeypatch.setattr(processes.psutil, "Process", lambda _: candidate)
    with pytest.raises(psutil.AccessDenied):
        processes.identity(7000)
    record = {"pid": 7000, "createTime": 1, "executablePath": str(Path.cwd())}
    assert processes.identity_state(record) == "unknown"


@pytest.mark.parametrize("created_at", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_creation_time_never_matches_a_process(monkeypatch: pytest.MonkeyPatch, created_at: float):
    candidate = SimpleNamespace(status=lambda: psutil.STATUS_RUNNING, create_time=lambda: 1, exe=lambda: sys.executable)
    monkeypatch.setattr(processes.psutil, "Process", lambda _: candidate)
    record = {"pid": 7000, "createTime": created_at, "executablePath": sys.executable}
    assert processes.identity_state(record) == "dead"


@pytest.mark.parametrize("uncertainty", ["identityUncertain", "unverifiedGroupPids"])
def test_cleanup_waits_for_uncertain_exit_without_signalling(monkeypatch: pytest.MonkeyPatch, uncertainty: str):
    record = {"pid": 7000, "processGroup": 7000}
    checks = 0

    def members(current):
        nonlocal checks
        checks += 1
        current[uncertainty] = (True if uncertainty == "identityUncertain" else [7000]) if checks == 1 else False
        return []

    def unexpected_signal(*_, **__):
        raise AssertionError("Uncertain or exited processes must not receive a signal")

    monkeypatch.setattr(processes, "all_alive", members)
    monkeypatch.setattr(processes.os, "killpg", unexpected_signal, raising=False)
    monkeypatch.setattr(processes.psutil, "Process", unexpected_signal)
    assert processes.terminate_owned(record, timeout=0.2)
    assert checks >= 2


@pytest.mark.parametrize("exit_state,expected", [
    (psutil.STATUS_ZOMBIE, "dead"), (psutil.STATUS_DEAD, "dead"),
    (psutil.STATUS_RUNNING, "unknown"), ("denied", "unknown"),
])
def test_identity_rechecks_exit_after_process_metadata_becomes_unreadable(
    monkeypatch: pytest.MonkeyPatch, exit_state: str, expected: str,
):
    reads = 0

    def status():
        nonlocal reads
        reads += 1
        if reads == 1:
            return psutil.STATUS_RUNNING
        if exit_state == "denied":
            raise psutil.AccessDenied(7000)
        return exit_state

    def unreadable_executable():
        raise psutil.AccessDenied(7000)

    candidate = SimpleNamespace(status=status, create_time=lambda: 1, exe=unreadable_executable)
    monkeypatch.setattr(processes.psutil, "Process", lambda _: candidate)
    record = {"pid": 7000, "createTime": 1, "executablePath": "unused"}
    assert processes.identity_state(record) == expected


def test_doctor_is_readonly_and_handles_non_utf8_parent(deployment: Deployment):
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "0"
    environment["PYTHONIOENCODING"] = "cp1252"
    before = set(deployment.config.parent.parent.rglob("*"))
    result = deployment.command("--Doctor", env=environment)
    require_ok(result)
    assert "模型预设" in result.stdout
    assert set(deployment.config.parent.parent.rglob("*")) == before
    assert not state.state_dir(deployment.config).exists()


def test_foreground_monitor_accepts_external_stop(deployment: Deployment):
    monitor = subprocess.Popen(
        [sys.executable, "-B", "-m", "vastarmorai_service_manager", "--Start", "--RuntimeConfig", str(deployment.config)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            current = deployment.runtime()
            if current and current.get("status") == "running":
                break
            assert monitor.poll() is None
            time.sleep(0.1)
        else:
            pytest.fail("Foreground monitor did not become ready")
        require_ok(deployment.command("--Stop"))
        stdout, stderr = monitor.communicate(timeout=15)
        assert monitor.returncode == 0, stdout.decode("utf-8") + stderr.decode("utf-8")
    finally:
        if monitor.poll() is None:
            deployment.command("--Stop", timeout=60)
            monitor.terminate()
            monitor.wait(timeout=5)


def test_group_discovery_finds_unrecorded_child_without_live_leader(monkeypatch: pytest.MonkeyPatch):
    root = {"pid": 7000, "createTime": 1, "executablePath": "unused",
            "name": "llama", "processGroup": 7000, "ownershipToken": "expected", "ownedProcesses": []}
    orphan = {"pid": 7001, "createTime": 2, "executablePath": "unused", "name": "orphan"}
    with monkeypatch.context() as patch:
        patch.setattr(processes.os, "name", "posix")
        patch.setattr(processes.os, "getpgid", lambda _: 7000, raising=False)
        patch.setattr(processes, "is_alive", lambda item: item["pid"] == 7001)
        patch.setattr(processes, "identity", lambda *_: dict(orphan))
        patch.setattr(processes.psutil, "process_iter", lambda: [
            SimpleNamespace(pid=7001, environ=lambda: {"VASTARMORAI_PROCESS_TOKEN": "expected"})
        ])
        processes.refresh_owned(root)
    assert root["ownedProcesses"] == [orphan]
    assert not root["unverifiedGroupPids"]


def test_group_discovery_refuses_reused_foreign_group(monkeypatch: pytest.MonkeyPatch):
    root = {"pid": 7000, "createTime": 1, "executablePath": "unused",
            "name": "llama", "processGroup": 7000, "ownershipToken": "expected", "ownedProcesses": []}
    with monkeypatch.context() as patch:
        patch.setattr(processes.os, "name", "posix")
        patch.setattr(processes.os, "getpgid", lambda _: 7000, raising=False)
        patch.setattr(processes, "is_alive", lambda _: False)
        patch.setattr(processes, "identity", lambda *_: {
            "pid": 7001, "createTime": 2, "executablePath": "unused", "name": "foreign"
        })
        patch.setattr(processes.psutil, "process_iter", lambda: [
            SimpleNamespace(pid=7001, environ=lambda: {"VASTARMORAI_PROCESS_TOKEN": "different"},
                            status=lambda: psutil.STATUS_RUNNING)
        ])
        assert not processes.terminate_owned(root, timeout=0.01)
    assert root["unverifiedGroupPids"] == [7001]


def test_group_discovery_keeps_known_leader_owned_during_exit(monkeypatch: pytest.MonkeyPatch):
    root = {"pid": 7000, "createTime": 1, "executablePath": "unused",
            "name": "llama", "processGroup": 7000, "ownershipToken": "expected", "ownedProcesses": []}

    def inaccessible_environment():
        raise AssertionError("An identified leader must not need its exiting process environment")

    with monkeypatch.context() as patch:
        patch.setattr(processes.os, "name", "posix")
        patch.setattr(processes.os, "getpgid", lambda _: 7000, raising=False)
        patch.setattr(processes, "is_alive", lambda _: False)
        patch.setattr(processes, "identity", lambda *_: {
            "pid": 7000, "createTime": 1, "executablePath": "unused", "name": "llama-group-child",
        })
        patch.setattr(processes.psutil, "process_iter", lambda: [
            SimpleNamespace(pid=7000, environ=inaccessible_environment)
        ])
        processes.refresh_owned(root)
    assert not root["unverifiedGroupPids"]
    assert not root["ownedProcesses"]


@pytest.mark.parametrize("environment_denied", [False, True])
@pytest.mark.parametrize("exit_state,uncertain", [
    (psutil.STATUS_ZOMBIE, False), (psutil.STATUS_DEAD, False),
    ("gone", False), (psutil.STATUS_RUNNING, True), ("denied", True),
])
def test_group_discovery_rechecks_unidentified_members_during_exit(
    monkeypatch: pytest.MonkeyPatch, environment_denied: bool, exit_state: str, uncertain: bool,
):
    root = {"pid": 7000, "createTime": 1, "executablePath": "unused",
            "name": "llama", "processGroup": 7000, "ownershipToken": "expected", "ownedProcesses": []}

    def environment():
        if environment_denied:
            raise psutil.AccessDenied(7001)
        return {}

    def status():
        if exit_state == "gone":
            raise psutil.NoSuchProcess(7001)
        if exit_state == "denied":
            raise psutil.AccessDenied(7001)
        return exit_state

    with monkeypatch.context() as patch:
        patch.setattr(processes.os, "name", "posix")
        patch.setattr(processes.os, "getpgid", lambda _: 7000, raising=False)
        patch.setattr(processes, "is_alive", lambda _: False)
        patch.setattr(processes, "identity", lambda *_: {
            "pid": 7001, "createTime": 2, "executablePath": "unused", "name": "unidentified",
        })
        patch.setattr(processes.psutil, "process_iter", lambda: [
            SimpleNamespace(pid=7001, environ=environment, status=status)
        ])
        processes.refresh_owned(root)
    assert root["unverifiedGroupPids"] == ([7001] if uncertain else [])


@pytest.mark.parametrize("cleanup_result", ["success", "incomplete", "error"])
def test_posix_spawn_identity_failure_recovers_or_retains_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_result: str,
):
    events = []
    recovered = []
    retained = []
    original = psutil.AccessDenied(7000)
    child = SimpleNamespace(
        pid=7000, stdout=io.BytesIO(), stderr=io.BytesIO(),
        kill=lambda: events.append("kill"), wait=lambda **_: events.append("wait"),
    )

    def cleanup(record):
        events.append("cleanup")
        recovered.append(record)
        if cleanup_result == "error":
            raise OSError("injected cleanup failure")
        return cleanup_result == "success"

    with pytest.raises(psutil.AccessDenied) as captured:
        with monkeypatch.context() as patch:
            patch.setattr(processes.os, "name", "posix")
            patch.setattr(processes.subprocess, "Popen", lambda *_, **__: child)
            patch.setattr(processes, "identity", lambda *_: (_ for _ in ()).throw(original))
            patch.setattr(processes, "terminate_owned", cleanup)
            processes.spawn_owned(
                ["fake"], name="failed", cwd=tmp_path, job=SimpleNamespace(),
                on_created=retained.append, on_output=lambda *_: None,
            )
    assert captured.value is original
    assert events == ["kill", "wait", "cleanup"]
    assert recovered[0]["processGroup"] == child.pid
    assert recovered[0]["ownershipToken"]
    assert "createTime" not in recovered[0]
    assert child.stdout.closed and child.stderr.closed
    if cleanup_result == "success":
        assert not retained
    else:
        assert retained == recovered
        assert captured.value.cleanup_record is retained[0]
        if cleanup_result == "error":
            assert any("injected cleanup failure" in note for note in captured.value.__notes__)


@pytest.mark.skipif(os.name == "nt", reason="Requires native POSIX process groups and /proc ownership")
@pytest.mark.parametrize("failure_phase", ["identity", "registration", "exited-leader"])
def test_posix_spawn_failure_cleans_already_created_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_phase: str,
):
    pid_file = tmp_path / "spawn-failure-child.pid"
    script = (
        "import subprocess,sys,time; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']); "
        f"Path({str(pid_file)!r}).write_text(str(child.pid)); "
        + ("sys.exit(0)" if failure_phase == "exited-leader" else "time.sleep(120)")
    )
    real_identity = processes.identity
    first = True
    observed = []

    def fail_identity(pid, name=""):
        nonlocal first
        if first:
            first = False
            deadline = time.monotonic() + 10
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert pid_file.exists()
            observed.append(real_identity(int(pid_file.read_text()), "descendant"))
            if failure_phase == "identity":
                raise psutil.AccessDenied(pid)
            if failure_phase == "exited-leader":
                deadline = time.monotonic() + 5
                while psutil.Process(pid).status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
                    time.sleep(0.01)
                raise psutil.NoSuchProcess(pid)
        return real_identity(pid, name)

    def register(_):
        if failure_phase == "registration":
            raise OSError("injected state write failure")

    job = processes.WindowsJob()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(processes, "identity", fail_identity)
            with pytest.raises((psutil.Error, OSError)):
                processes.spawn_owned(
                    [sys.executable, "-B", "-c", script], name="failure-test", cwd=tmp_path,
                    job=job, on_created=register, on_output=lambda *_: None,
                )
        assert observed and not processes.is_alive(observed[0])
    finally:
        for record in observed:
            if processes.is_alive(record):
                psutil.Process(record["pid"]).kill()
        job.close()


@pytest.mark.skipif(os.name == "nt", reason="Requires native POSIX process groups and /proc ownership")
def test_posix_orphan_ignoring_sigterm_is_found_and_killed(tmp_path: Path):
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess,sys,time; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(120)']); "
        f"Path({str(pid_file)!r}).write_text(str(child.pid)); time.sleep(0.3)"
    )
    records = []
    job = processes.WindowsJob()
    managed = processes.spawn_owned(
        [sys.executable, "-B", "-c", script], name="orphan-test", cwd=tmp_path, job=job,
        on_created=records.append, on_output=lambda *_: None,
    )
    orphan = None
    try:
        managed.process.wait(timeout=10)
        assert records[0]["ownedProcesses"] == []
        orphan = processes.identity(int(pid_file.read_text()), "orphan")
        assert processes.terminate_owned(records[0], timeout=0.2)
        assert not processes.is_alive(orphan)
    finally:
        processes.terminate_owned(records[0], timeout=0.2)
        if orphan and processes.is_alive(orphan):
            psutil.Process(orphan["pid"]).kill()
        managed.join_output()
        job.close()


def test_monitor_settings_and_tail_survive_a_real_supervisor_restart(deployment: Deployment):
    from vastarmorai_service_manager.admin_auth import API_PATH

    config = deployment.config.read_bytes()
    require_ok(deployment.command("--Start", "--Detach"))
    initial = deployment.runtime()
    origin = initial["endpoints"]["admin"]
    target = {"windowMinutes": 9, "intervalMs": 100}
    with httpx.Client(base_url=origin + API_PATH, headers={"Origin": origin}, trust_env=False) as client:
        password = deployment.setup_admin(client, initial)
        view = client.get("resource-settings").raise_for_status().json()
        saved = client.put("resource-settings", json={"settings": target, "revision": view["revision"]})
        assert saved.raise_for_status().json()["settings"] == target
        before = client.get("resources").raise_for_status().json()

    # Close the only admin session before collecting the tail of the first run.
    deadline = time.monotonic() + 5
    with httpx.Client(base_url=origin + API_PATH, headers={"Origin": origin}, trust_env=False) as client:
        client.post("login", json={"password": password}).raise_for_status()
        while True:
            tail = client.get("resources", params={"cursor": before["cursor"]}).raise_for_status().json()
            if len(tail["samples"]) >= 2:
                break
            assert time.monotonic() < deadline, "缺少后台采样"
            time.sleep(.05)
        assert not tail["reset"] and tail["storage"]["dropped"] == 0
        assert all(s["intervalMs"] == 100 for s in tail["samples"][-2:])
    assert deployment.config.read_bytes() == config
    require_ok(deployment.command("--Restart", "--Detach"))
    current = deployment.runtime()
    assert initial["runId"] != current["runId"]
    origin = current["endpoints"]["admin"]
    with httpx.Client(base_url=origin + API_PATH, headers={"Origin": origin}, trust_env=False) as client:
        client.post("login", json={"password": password}).raise_for_status()
        restored = client.get("resource-settings").raise_for_status().json()
        assert restored["settings"] == target
        report = client.get("resources", params={"cursor": tail["cursor"]}).raise_for_status().json()
        assert report["reset"] and report["samples"] and not report["storage"]["dropped"]
        samples = report["samples"]
        # The readings are unchanged, but a restart cannot vouch for live volume availability.
        assert all({**sample, "volumesStale": True} in samples for sample in tail["samples"])
        assert any(s["breakBefore"] and s["at"] > tail["samples"][-1]["at"] for s in samples)
