"""Never invoke a package manager, an installed executable or privilege elevation here."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import (
    __version__, lifecycle_gate, maintenance, maintenance_data, maintenance_runtime, maintenance_system as system, state,
)
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION, DATA_FORMATS
from vastarmorai_service_manager.update_package import Package


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected attempt to launch a real child process")

    monkeypatch.setattr(system.subprocess, "Popen", unexpected)
    monkeypatch.setattr(system.subprocess, "run", unexpected)
    root = tmp_path.resolve() / "vastarmorai"
    monkeypatch.setenv("VASTARMORAI_HOME", str(root))
    paths = state.paths()
    monkeypatch.setattr(lifecycle_gate, "result_path", lambda: tmp_path / "result.json", raising=False)
    monkeypatch.setattr(system, "notify", lambda message: None)
    monkeypatch.setattr(lifecycle_gate, "local_app_data", lambda: root.parent)
    names = ("config", "data", "state", "cache")
    for name in names:
        location = getattr(paths, name)
        location.mkdir(parents=True)
        (location / "private").write_bytes(b"user data")
    state.write_json(paths.config / "managed-configs.json", {"version": 1, "profiles": []})
    state.write_json(paths.config / "vastarmorai.schema.json", {})
    state.write_json(paths.config / "layout.json", {
        "layoutVersion": 1, "applicationVersion": __version__, "profiles": {},
        "formats": DATA_FORMATS,
        "managedFiles": ["config/layout.json", "config/vastarmorai.json", "config/managed-configs.json",
                         "config/vastarmorai.schema.json"],
        "managedPaths": {key: str(getattr(paths, key)) for key in names},
        "importedFrom": {"directory": str(root.parent / "legacy")},
    })
    state.write_json(paths.config / "vastarmorai.json", {
        "configurationVersion": CONFIGURATION_VERSION,
        "llamaServer": {"modelsRoot": "../../models", "installDirectory": "../../llama.cpp",
                        "modelsPreset": "../../chat.ini"},
        "embeddingServer": {"modelsPreset": "../../embedding.ini"},
        "mcpServers": [{"type": "materials", "settings": {"root": "../../materials"}}],
    })
    return paths


@pytest.fixture
def package(tmp_path):
    path = tmp_path / "已核验.deb"
    path.write_bytes(b"native")
    major, minor, patch = system.version_key(__version__)
    return Package(path, f"{major}.{minor}.{patch + 1}", "f" * 64, 6)


@pytest.fixture
def trace(monkeypatch, isolated, tmp_path):
    log = []
    config = isolated.config / "vastarmorai.json"
    records = []
    other = state.paths(tmp_path / "另一数据目录")
    for letter, status, user in (("a", "running", isolated), ("b", "stopping", other)):
        path = user.config / "vastarmorai.json"
        records.append({
            "runtimeConfig": str(path), "runId": letter * 32, "home": str(user.home),
            "stateDir": str(state.state_dir(path, base=user.state)), "status": status, "authVariables": [],
        })

    @contextmanager
    def intent(*, target_version):
        log.append("lock")
        try:
            yield records
        finally:
            log.append("unlock")

    def service(args, *, env, **kwargs):
        record = next(record for record in records if args[-1] == record["runtimeConfig"])
        assert args[-2] == "--RuntimeConfig"
        assert env["VASTARMORAI_HOME"] == record["home"]
        if "_maintenance_stop" in args:
            assert args[2] == "--RunId"
            assert kwargs["input"] == b"e" * 32
            assert "e" * 32 not in args and "e" * 32 not in env.values()
            assert record["runId"] == args[3]
            log.append("stop-" + args[3][0])
        else:
            assert args[1:3] == ["--Start", "--Detach"]
            log.append("start")
        return SimpleNamespace(returncode=0)

    def verify(version):
        log.append("verify-" + version)
        return system.Installation(version)

    monkeypatch.setattr(maintenance, "available", lambda: True)
    monkeypatch.setattr(lifecycle_gate, "registered_windows", list, raising=False)
    monkeypatch.setattr(lifecycle_gate, "commit_windows", list, raising=False)
    monkeypatch.setattr(maintenance, "drained", lambda records: nullcontext(
        {r["runId"]: "e" * 32 for r in records if r["status"] != "stopping"}
    ))
    monkeypatch.setattr(lifecycle_gate, "purge_lease", nullcontext, raising=False)
    monkeypatch.setattr(maintenance, "_handoff", lambda folder: True)
    monkeypatch.setattr(maintenance, "_start", lambda command, folder: log.append("gui"))
    monkeypatch.setattr(system, "verify_installation", verify)
    monkeypatch.setattr(system, "verify_package", lambda p: log.append("inspect"))
    monkeypatch.setattr(system, "apply", lambda previous, p: log.append("apply"))
    monkeypatch.setattr(system, "verify_removed", lambda previous: log.append("removed"))
    monkeypatch.setattr(system.subprocess, "run", service)
    monkeypatch.setattr(lifecycle_gate, "maintenance_intent", intent)
    monkeypatch.setattr(lifecycle_gate, "confirm_idle", lambda: log.append("idle"))
    return SimpleNamespace(config=config, log=log, records=records)


def test_maintenance_handoff_then_restore_only_running(tmp_path, trace, package):
    maintenance._maintain(tmp_path, trace.config, package, False)
    assert trace.log == [
        "verify-" + __version__, "inspect", "lock", "stop-a", "idle", "apply",
        "verify-" + package.version, "unlock", "start", "gui",
    ]
    assert package.version in maintenance.result_message()
    assert maintenance.result_message() is None


@pytest.mark.parametrize("purge", [True, False])
def test_remove_never_restarts_and_purges_only_after_success(tmp_path, trace, isolated, purge):
    externals = [tmp_path / name for name in ("legacy", "models", "llama.cpp", "materials", "external")]
    for external in externals:
        external.write_bytes(b"preserve")
    maintenance._maintain(tmp_path, trace.config, None, purge)
    assert trace.log[-1] == "unlock"
    assert trace.log.count("removed") == (2 if purge else 1)
    assert trace.config.exists() == (not purge)
    for path in (isolated.config, isolated.state, isolated.cache, isolated.data):
        assert (path / "private").exists()
    for external in externals:
        assert external.read_bytes() == b"preserve"


@pytest.mark.parametrize("failure", ["idle", "apply", "registered"])
def test_remove_failure_preserves_data(tmp_path, trace, isolated, monkeypatch, failure):
    def fail(*args):
        raise RuntimeError(failure)

    if failure == "idle":
        monkeypatch.setattr(lifecycle_gate, "confirm_idle", fail)
    elif failure == "apply":
        monkeypatch.setattr(system, "apply", fail)
    else:
        monkeypatch.setattr(system, "verify_removed", fail)
    maintenance._maintain(tmp_path, trace.config, None, True)
    assert failure in maintenance.result_message()
    assert trace.log[-1] == "gui"
    if failure == "idle":
        assert "apply" not in trace.log and "start" not in trace.log
    else:
        assert "start" in trace.log
    assert (isolated.data / "private").exists()


def test_unacknowledged_or_interrupted_handoff_never_replays(tmp_path, trace, package, monkeypatch):
    monkeypatch.setattr(maintenance, "_handoff", lambda folder: False)
    maintenance._maintain(tmp_path, trace.config, package, False)
    assert trace.log[-2:] == ["lock", "unlock"]
    state.write_json(maintenance._journal(), {"target": package.version, "runs": []})
    assert "中断" in maintenance.result_message()
    assert maintenance.result_message() is None
    assert "apply" not in trace.log


def test_mismatched_package_stops_before_shutdown(package, monkeypatch):
    monkeypatch.setattr(system, "inspect_package", lambda p: Package(p, package.version, "a" * 64, 6))
    with pytest.raises(RuntimeError, match="SHA-256"):
        system.verify_package(package)
    with pytest.raises(RuntimeError, match="版本"):
        system.verify_package(Package(package.path, __version__, package.sha256, 6))


@pytest.mark.parametrize("reason", ["changed", "model", "materials", "imported", "pending", "link"])
def test_purge_refuses_unsafe_or_unenrolled_roots(isolated, reason, monkeypatch):
    marker = isolated.config / "layout.json"
    config = isolated.config / "vastarmorai.json"
    if reason == "changed":
        state.write_json(marker, {**state.read_json(marker), "managedPaths": {}})
    elif reason == "model":
        data = state.read_json(config)
        data["llamaServer"]["modelsRoot"] = str(isolated.cache / "models")
        state.write_json(config, data)
    elif reason == "materials":
        data = state.read_json(config)
        data["mcpServers"][0]["settings"]["root"] = str(isolated.data / "src/user-files")
        state.write_json(config, data)
    elif reason == "imported":
        state.write_json(marker, {**state.read_json(marker), "importedFrom": {"state": str(isolated.data)}})
    elif reason == "pending":
        state.write_json(isolated.config / "layout-pending.json", {})
    else:
        original = Path.is_junction
        monkeypatch.setattr(Path, "is_junction", lambda p: p == isolated.data or original(p))
    if reason in {"model", "materials"}:
        path = {"model": "cache/models", "materials": "data/src/user-files"}[reason]
        source = isolated.config.parent / path / "keep"
        source.parent.mkdir(parents=True)
        source.touch()
        layout = state.read_json(marker)
        layout["managedFiles"].append(path + "/keep")
        state.write_json(marker, layout)
        with home_lease(exclusive=True):
            maintenance_data.purge()
        assert source.is_file() and not config.exists()
    else:
        with home_lease(exclusive=True), pytest.raises(RuntimeError):
            maintenance_data.purge()
        assert config.is_file()
    assert (isolated.cache / "private").exists()


@pytest.mark.parametrize("server", ["llamaServer", "embeddingServer"])
def test_missing_model_server_blocks_cleanup(isolated, server):
    config = isolated.config / "vastarmorai.json"
    raw = state.read_json(config)
    del raw[server]
    state.write_json(config, raw)
    with home_lease(exclusive=True), pytest.raises(RuntimeError, match="无法检查模型"):
        maintenance_data.purge()
    assert config.is_file()


def test_pkexec_uses_stream_not_package_path(package, monkeypatch):
    calls = []

    def invoke(args, *, stdin, **kwargs):
        calls.append(args)
        if args[3] == "upgrade":
            assert stdin.read() == b"native"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(system.subprocess, "run", invoke)
    previous = system.Installation(__version__, generation="a" * 32)
    system._pkexec(previous, package)
    system._pkexec(previous, None)
    prefix = ["/usr/bin/pkexec", "--disable-internal-agent", "/usr/lib/vastarmorai/maintain"]
    assert calls == [
        [*prefix, "upgrade", __version__, previous.generation, package.version, package.sha256],
        [*prefix, "remove", __version__, previous.generation],
    ]


def test_windows_msi_protocol_and_purge_conditions(monkeypatch, tmp_path):
    code = "{9027B0EB-41D9-4727-8D75-F94C873E134F}"
    calls = []
    def enter(owner, version, pid, *, remove, expected_generation):
        assert remove and expected_generation == "a" * 32
        calls.append("begin")

    def leave(owner, version, pid, *, remove, abort, pending_reboot, purge):
        calls.append("end")
        if owner != code:
            return False
        if purge:
            assert remove and not abort and not pending_reboot
            purge()
        return True

    monkeypatch.setattr(lifecycle_gate, "msi_enter", enter)
    monkeypatch.setattr(lifecycle_gate, "msi_leave", leave)
    monkeypatch.setattr(system, "registration", lambda: None)
    monkeypatch.setattr(system.Installation, "command", lambda self, role: tmp_path / role)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "do-not-purge"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "untrusted-default"))

    def purge(*, user):
        assert user.home == tmp_path / "vastarmorai"
        with pytest.raises(RuntimeError), home_lease(user.home):
            pytest.fail("MSI must hold the default HOME exclusively")
        calls.append("purge")

    monkeypatch.setattr(maintenance_data, "purge", purge)
    args = [code, __version__, "123", "--remove"]
    assert maintenance._msi(["--msi-begin", *args, "a" * 32]) == 0
    assert maintenance._msi(["--msi-abort", *args, "--purge-after-uninstall"]) == 2
    assert maintenance._msi(["--msi-end", *args]) == 0
    assert maintenance._msi(["--msi-end", *args, "--purge-after-uninstall"]) == 0
    assert calls == ["begin", "end", "end", "purge"]
    assert not (tmp_path / "do-not-purge").exists()
    with home_lease(tmp_path / "vastarmorai"):
        assert maintenance._msi(["--msi-end", *args, "--purge-after-uninstall"]) == 1
    assert calls[-1] == "end"
    assert maintenance._msi(["--msi-end", *args, "--purge-after-uninstall", "--pending-reboot"]) == 0
    assert calls[-1] == "end"
    args[0] = code.lower()
    assert maintenance._msi(["--msi-end", *args, "--purge-after-uninstall"]) == 1
    assert calls[-1] == "end"


def test_msiexec_passive_and_reboot_required_is_not_success(monkeypatch, tmp_path):
    installation = system.Installation(__version__, "{9027B0EB-41D9-4727-8D75-F94C873E134F}", "a" * 32)
    monkeypatch.setattr(system, "WINDOWS", True)
    reboots = []
    monkeypatch.setattr(lifecycle_gate, "require_reboot", reboots.append, raising=False)
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setattr(system, "verify_installation", lambda version: installation)

    def invoke(args, **kwargs):
        assert args == [tmp_path / "System32/msiexec.exe", "/x", installation.product_code,
                        f"VASTARMORAIOLDGENERATION={installation.generation}", "/passive", "/norestart"]
        return SimpleNamespace(returncode=3010)

    monkeypatch.setattr(system.subprocess, "run", invoke)
    with pytest.raises(RuntimeError, match="重启"):
        system.apply(installation, None)
    assert reboots == [None]


def test_partial_stop_preserves_paths_for_manual_recovery(tmp_path, trace, monkeypatch):
    trace.records[1]["status"] = "running"

    def stop(installation, record, *, stop, token):
        assert stop and token == "e" * 32
        if record["runId"].startswith("b"):
            raise RuntimeError("正在排空")

    monkeypatch.setattr(maintenance, "_service", stop)
    maintenance._maintain(tmp_path, trace.config, None, True)
    assert "apply" not in trace.log
    message = maintenance.result_message()
    assert "未自动恢复" in message and str(trace.config) in message


def test_gui_stages_private_copy_then_acknowledges_verified_package(tmp_path, trace, package, monkeypatch):
    stage = tmp_path / "private"
    stage.mkdir()
    monkeypatch.setattr(state, "application_root", lambda: tmp_path)
    monkeypatch.setattr(maintenance.tempfile, "mkdtemp", lambda prefix: str(stage))
    (tmp_path / maintenance._HELPER).write_bytes(b"standalone helper")
    start_gui = maintenance._start

    def launch(command, directory):
        assert command == [stage / maintenance._HELPER, "--run"]
        assert directory == stage
        assert command[0].read_bytes() == b"standalone helper"
        state.write_json(stage / "ready.json", {"error": ""})

    monkeypatch.setattr(maintenance, "_start", launch)
    maintenance.launch(trace.config, package=package.path, sha256=package.sha256,
                       size=package.size, version=package.version)
    request = state.read_json(stage / "request.json")
    assert request["operation"] == "upgrade" and request["package"]["path"] == str(package.path)
    assert request["home"] == str(state.paths().home)
    assert state.read_json(stage / "accepted.json") == {"accepted": True}
    monkeypatch.setattr(maintenance, "_start", start_gui)
    assert maintenance._run(stage) == 0
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "unconfirmed"))
    assert maintenance._run(stage) == 1
    assert trace.log.count("apply") == 1
    assert trace.log[-1] == "gui"


def test_dpkg_query_partial_install_and_unknown_failure_are_not_success(monkeypatch):
    def query(status, code=0, error=""):
        monkeypatch.setattr(system.subprocess, "run", lambda *a, **kw: SimpleNamespace(
            stdout=f"{status}\t0.12.0\tamd64", stderr=error, returncode=code,
        ))
        return system._debian_installation()

    assert query("config-files") is None
    assert query("", 1, "dpkg-query: no packages found matching vastarmorai") is None
    with pytest.raises(RuntimeError):
        query("", 1, "package database unavailable")
    with pytest.raises(RuntimeError):
        query("half-configured")


def test_verified_registration_still_requires_matching_cli(tmp_path, monkeypatch):
    binary = tmp_path / "stub"
    binary.touch()
    monkeypatch.setattr(system, "registration", lambda: system.Installation(__version__))
    monkeypatch.setattr(system.Installation, "command", lambda self, role: binary)
    monkeypatch.setattr(system.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout="vastarmorai-cli 0.11.0", returncode=0,
    ))
    with pytest.raises(RuntimeError, match="程序版本"):
        system.verify_installation(__version__)


def test_package_changed_before_authorization_is_rejected(package):
    package.path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="发生了变化"):
        system._pkexec(system.Installation(__version__), package)


def test_catalog_keeps_unclaimed_files_and_protects_stopped_configs(isolated):
    from tests.fixtures.setup import _registered_profile

    first = isolated.config / "vastarmorai.json"
    second = _registered_profile(isolated, first)
    raw = state.read_json(first)
    model = isolated.data / "src/models"
    model.mkdir(parents=True)
    (model / "external.gguf").touch()
    raw["llamaServer"]["modelsRoot"] = str(model)
    state.write_json(second, raw)
    marker = isolated.config / "layout.json"
    layout = state.read_json(marker)
    layout["managedFiles"].extend(["data/src/models/external.gguf", second.relative_to(isolated.home).as_posix()])
    state.write_json(marker, layout)
    entries = []
    for config in (first, second):
        data = state.state_dir(config, base=isolated.data)
        runtime = state.state_dir(config, base=isolated.state)
        for root in (data, runtime):
            root.mkdir()
            (root / "sentinel").touch()
        for name in ("analytics.sqlite3", "sessions.sqlite3", "admin-auth.json", "resource-monitor.json",
                     "resources.sqlite3", "resources.sqlite3-journal", "resources.sqlite3-shm", "resources.sqlite3-wal"):
            (data / name).touch()
        (runtime / "last-run.json").touch()
        prior = ["analytics.sqlite3"]
        if config == second:
            prior.extend(["resource-monitor.json", "resources.sqlite3"])
        entries.append({
            "config": str(config), "data": str(data), "runtime": str(runtime), "logs": str(isolated.state / "logs"),
            "preexisting": {"runtime": [], "logs": [], "data": prior},
        })
    state.write_json(isolated.config / "managed-configs.json", {"version": 1, "profiles": entries})
    run = isolated.state / "logs" / ("f" * 32)
    state.write_json(run / ".vastarmorai-log-run.json", {
        "application": "vastarmorai", "runId": run.name, "formatVersion": 1, "createdAt": 1,
    })
    for name in ("launcher.log", "embedding.log.2", "vastarmorai-mcp-materials.log.2", "personal.log"):
        (run / name).touch()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    for entry in entries:
        data, runtime = Path(entry["data"]), Path(entry["runtime"])
        assert (data / "sentinel").is_file() and (runtime / "sentinel").is_file()
        assert (data / "analytics.sqlite3").is_file()
        for name in ("resource-monitor.json", "resources.sqlite3", "resources.sqlite3-journal",
                     "resources.sqlite3-shm", "resources.sqlite3-wal"):
            assert (data / name).is_file() == (entry["config"] == str(second))
        assert not (data / "sessions.sqlite3").exists()
        assert not (data / "admin-auth.json").exists() and not (runtime / "last-run.json").exists()
    assert (model / "external.gguf").is_file() and not second.exists()
    assert not first.exists()
    assert {file.name for file in run.iterdir()} == {"personal.log"}


def test_uncertain_reinstall_after_uninstall_cancels_cleanup(tmp_path, trace, monkeypatch):
    @contextmanager
    def reinstall():
        assert trace.log[-1] == "removed" and "unlock" not in trace.log
        raise RuntimeError("安装状态已变化")
        yield

    notices = []
    monkeypatch.setattr(lifecycle_gate, "purge_lease", reinstall)
    monkeypatch.setattr(system, "notify", notices.append)
    maintenance._maintain(tmp_path, trace.config, None, True)
    assert notices and "未能全部清理" in notices[0]
    assert trace.config.is_file()
    assert "start" not in trace.log and "gui" not in trace.log


def test_preflight_auth_isolation_and_no_serialized_secrets(tmp_path, trace, package, monkeypatch):
    first, second = trace.records
    installation = system.Installation(__version__)
    executable = installation.directory / ("vastarmorai-cli.exe" if system.WINDOWS else "vastarmorai-cli")
    first["authVariables"] = ["LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE"]
    first["supervisor"] = {"pid": 10, "name": "supervisor", "executablePath": str(executable)}
    second["status"] = "running"
    monkeypatch.setenv("LLAMA_API_KEY", "other-launcher-placeholder")
    monkeypatch.setattr(maintenance_runtime.processes, "identity_state", lambda identity: "alive")
    expected = {"LLAMA_API_KEY": "simulated-private-value", "LLAMA_ARG_API_KEY_FILE": "private-relative.txt"}
    process = SimpleNamespace(username=lambda: "owner", environ=lambda: expected.copy())
    monkeypatch.setattr(maintenance_runtime.psutil, "Process", lambda *pid: process)

    def call(command, *, env, **kwargs):
        actual = {key: env[key] for key in maintenance_runtime.AUTH_NAMES if key in env}
        if "--Start" in command and env["VASTARMORAI_HOME"] == first["home"]:
            assert actual == expected
        else:
            assert not actual
        return SimpleNamespace(returncode=0)

    written = []
    original = state.write_json

    def write(path, value):
        original(path, value)
        written.append(path.read_text())

    monkeypatch.setattr(state, "write_json", write)
    monkeypatch.setattr(system.subprocess, "run", call)
    maintenance._maintain(tmp_path, trace.config, package, False)
    assert "apply" in trace.log
    assert written and all(value not in text for text in written for value in expected.values())


def test_unreadable_auth_aborts_before_first_stop(tmp_path, trace, package, monkeypatch):
    first, _ = trace.records
    first["authVariables"] = ["LLAMA_API_KEY"]
    first["supervisor"] = {"pid": 90, "name": "supervisor", "executablePath": str(tmp_path / "foreign")}
    with pytest.raises(RuntimeError, match="鉴权环境"):
        maintenance._maintain(tmp_path, trace.config, package, False)
    assert "apply" not in trace.log and "stop-a" not in trace.log


@pytest.mark.parametrize("reply", ["ready", "failed", "stale"])
def test_drain_requires_fresh_confirmations_from_all_runs(tmp_path, monkeypatch, reply):
    records = [{"status": "running", "stateDir": str(tmp_path / key), "runId": key * 32}
               for key in ("c", "d")]
    original = state.write_json

    def respond(path, request):
        original(path, request)
        status = "ready" if path.parent.name == "c" else reply
        result = {**request, "status": "ready" if status == "stale" else status}
        if status == "stale":
            result["token"] = "0" * 32
        original(path.with_name("maintenance-response.json"), result)

    monkeypatch.setattr(state, "write_json", respond)
    monkeypatch.setattr(lifecycle_gate, "maintenance_transaction", lambda: "e" * 32)
    if reply == "ready":
        with maintenance_runtime.drained(records, timeout=0) as tokens:
            assert tokens == {record["runId"]: "e" * 32 for record in records}
            assert all((Path(r["stateDir"]) / "maintenance-request.json").exists() for r in records)
    else:
        with pytest.raises(RuntimeError), maintenance_runtime.drained(records, timeout=0):
            pytest.fail("Stop must not begin before all fresh acknowledgements")
    assert not list(tmp_path.rglob("maintenance-request.json"))


def test_unclaimed_update_and_webengine_cache_sentinels_survive(isolated):
    updates = isolated.cache / "updates"
    name = "vastarmorai-0.12.0-linux-x86_64.deb"
    state.write_json(updates / "managed-packages.json", {"version": 1, "files": [name]})
    (updates / name).touch()
    layout = isolated.config / "layout.json"
    contents = state.read_json(layout)
    contents["managedFiles"].append(f"cache/updates/{name}")
    state.write_json(layout, contents)
    (updates / "vastarmorai-0.13.0-linux-x86_64.deb").touch()
    app = isolated.cache / "webengine" / ("a" * 32)
    state.write_json(app / ".vastarmorai-webengine.json", {"version": 1, "key": app.name})
    (app / "storage").mkdir()
    (app / "storage/Cookies").touch()
    (app / "storage/personal").touch()
    with home_lease(exclusive=True):
        assert updates in maintenance_data.purge()
    # An older name-only inventory cannot establish who owns the current file.
    assert (updates / name).exists() and not (app / "storage/Cookies").exists()
    assert (updates / "vastarmorai-0.13.0-linux-x86_64.deb").exists()
    assert (app / "storage/personal").exists()


def test_installer_layout_round_trip_removes_only_owned_paths(tmp_path, monkeypatch):
    from tests.fixtures.setup import sandbox
    from vastarmorai_service_manager import installation

    user = sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle_gate, "local_app_data", lambda: user.config.parent.parent)
    sentinel = user.data / "src/vastarmorai-materials/operator.md"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"preexisting")
    config = installation.initialize()
    sessions = state.data_dir(config) / "sessions.sqlite3"
    sessions.parent.mkdir(parents=True, exist_ok=True)
    sessions.touch()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert sentinel.read_bytes() == b"preexisting"
    assert not config.exists() and not sessions.exists()
    assert not (user.data / "src/vastarmorai-materials/index.md").exists()


@pytest.mark.parametrize("outcome", ["upgrade", "rollback", "drain-failed", "handoff-failed"])
def test_windows_reopen_only_after_commit_and_preserve_separate_environments(
    tmp_path, trace, monkeypatch, package, outcome,
):
    primary = {
        **trace.records[0], "stateDir": str(state.state_dir(trace.config)), "windowId": "1" * 32,
    }
    secondary = {**trace.records[1], "windowId": "2" * 32, "authVariables": ["LLAMA_API_KEY"]}
    closed_manually = {**secondary, "windowId": "3" * 32, "runtimeConfig": str(tmp_path / "third.json")}
    monkeypatch.setattr(lifecycle_gate, "registered_windows", lambda: [primary, secondary, closed_manually])
    monkeypatch.setattr(lifecycle_gate, "commit_windows", lambda: trace.log.append("commit") or [primary, secondary])
    monkeypatch.setattr(maintenance, "capture_auth", lambda _, item:
                        {"LLAMA_API_KEY": "window-credential-placeholder"} if item == secondary else {})
    monkeypatch.setattr(maintenance, "_handoff", lambda _: trace.log.append("handoff") or outcome != "handoff-failed")

    @contextmanager
    def drain(_):
        if outcome == "drain-failed":
            raise RuntimeError("排空失败")
        trace.log.append("drained")
        yield {trace.records[0]["runId"]: "e" * 32}

    monkeypatch.setattr(maintenance, "drained", drain)
    opened = []
    monkeypatch.setattr(maintenance, "_start",
                        lambda cmd, cwd, **kwargs: opened.append((cmd, cwd, kwargs.get("environment"))))
    if outcome == "rollback":
        def cancel(*args):
            raise RuntimeError("已取消安装")

        monkeypatch.setattr(system, "apply", cancel)
    if outcome == "drain-failed":
        with pytest.raises(RuntimeError, match="排空失败"):
            maintenance._maintain(tmp_path, trace.config, package, False)
    else:
        maintenance._maintain(tmp_path, trace.config, package, False)
    if outcome.endswith("-failed"):
        assert "commit" not in trace.log and "stop-a" not in trace.log
        assert not opened
        return
    assert trace.log.index("drained") < trace.log.index("handoff") < trace.log.index("commit")
    assert trace.log.index("commit") < trace.log.index("stop-a")
    assert len(opened) == 2
    (command, directory, env), (main, _, _) = opened
    assert command[1:] == ["--RuntimeConfig", secondary["runtimeConfig"], "--ResumeWindow"]
    assert main[1:] == ["--RuntimeConfig", str(trace.config)]
    assert directory.name == (package.version if outcome == "upgrade" else __version__)
    assert env["VASTARMORAI_HOME"] == secondary["home"]
    assert env["LLAMA_API_KEY"] == "window-credential-placeholder"
    assert env["LLAMA_API_KEY"] not in maintenance._journal().read_text()


@pytest.mark.parametrize("damage", ["external", "unregistered", "logs", "database", "history", "inventory"])
def test_invalid_catalog_cancels_cleanup_before_handoff(tmp_path, isolated, trace, damage):
    entry = {
        "config": str(trace.config), "data": str(state.data_dir(trace.config)),
        "runtime": str(state.state_dir(trace.config)), "logs": str(isolated.state / "logs"),
        "preexisting": {"runtime": [], "logs": [], "data": []},
    }
    if damage == "external":
        entry["config"] = str(tmp_path / "external.json")
    elif damage == "unregistered":
        entry["config"] = str(isolated.config / "unregistered.json")
    elif damage == "logs":
        entry["logs"] = str(isolated.state / "alternate")
    elif damage == "history":
        entry["protectedPaths"] = [str(isolated.data / "../models")]
    elif damage == "inventory":
        del entry["preexisting"]["runtime"]
    else:
        entry["data"] = str(state.paths(tmp_path / "other").data)
    state.write_json(isolated.config / "managed-configs.json", {"version": 1, "profiles": [entry]})
    with pytest.raises(RuntimeError, match="登记"):
        maintenance._maintain(tmp_path, trace.config, None, True)
    assert "stop-a" not in trace.log and "apply" not in trace.log
    assert trace.config.is_file()


def test_source_process_using_home_blocks_uninstall_and_restores_services(tmp_path, isolated, trace):
    with home_lease(isolated.home):
        maintenance._maintain(tmp_path, trace.config, None, True)
    assert "stop-a" in trace.log and "idle" in trace.log
    assert "apply" not in trace.log and trace.log[-2:] == ["start", "gui"]
    assert trace.config.exists() and "锁定" in maintenance.result_message()


def test_shared_drain_then_exclusive_purge_only_for_origin(tmp_path, isolated, trace, monkeypatch):
    secondary = trace.records[1]
    secondary["status"] = "running"
    other = Path(secondary["home"])
    state.write_json(Path(secondary["runtimeConfig"]), {"user": "another"})
    assert other != isolated.home

    @contextmanager
    def drain(records):
        for home in (isolated.home, other):
            with pytest.raises(RuntimeError), home_lease(home, exclusive=True):
                pytest.fail("all participating homes must be locked during drain")
        yield {record["runId"]: "e" * 32 for record in records}

    def apply(*_):
        with pytest.raises(RuntimeError), home_lease(isolated.home):
            pytest.fail("the initiating home must be fenced before native uninstall")
        with home_lease(other, exclusive=True):
            trace.log.append("apply")

    monkeypatch.setattr(maintenance, "drained", drain)
    monkeypatch.setattr(system, "apply", apply)
    maintenance._maintain(tmp_path, trace.config, None, True)
    assert "stop-b" in trace.log and "apply" in trace.log and not trace.config.exists()
    assert state.read_json(Path(secondary["runtimeConfig"])) == {"user": "another"}
    assert (isolated.home / ".home.lock").is_file()


@pytest.mark.parametrize("change", ["layout", "hardlink", "config"])
def test_purge_rechecks_layout_after_drain(tmp_path, isolated, trace, monkeypatch, change):
    def alter():
        if change == "layout":
            state.write_json(isolated.config / "layout.json", {"managedPaths": {}})
        else:
            target = trace.config if change == "config" else isolated.config / "vastarmorai.schema.json"
            (tmp_path / "foreign-link").hardlink_to(target)

    monkeypatch.setattr(lifecycle_gate, "confirm_idle", alter)
    maintenance._maintain(tmp_path, trace.config, None, True)
    assert "apply" not in trace.log and trace.config.exists()
    if change == "config":
        assert "start" not in trace.log and "gui" not in trace.log
        assert "未能恢复窗口" in maintenance.result_message()
    else:
        assert trace.log[-2:] == ["start", "gui"]
