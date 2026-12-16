"""Both packaged MCP providers must respect the same standalone and managed boundaries."""
import os
import sys
from types import SimpleNamespace

import pytest

from vastarmorai_mcp_materials import cli as materials
from vastarmorai_mcp_runtime.paths import home_lease, linux_home_file, paths
from vastarmorai_mcp_websearch import cli as websearch
from vastarmorai_service_manager import cli, state, supervisor


@pytest.mark.parametrize(("module", "provider", "loader", "server"), [
    (materials, "materials", "load_server_config", "_serve"),
    (websearch, "websearch", "load_config", "serve"),
])
def test_mcp_entrypoints_hold_home_lease_and_isolate_discovery_files(
    tmp_path, monkeypatch, module, provider, loader, server,
):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    calls = []
    setting = linux_home_file() if sys.platform == "linux" else None
    if setting:
        setting.parent.mkdir(parents=True)
        setting.write_text(f"VASTARMORAI_HOME={tmp_path / 'selected'}\n", encoding="utf-8")
        setting.chmod(0o600)

    async def serve(config, runtime):
        if setting and not calls:
            setting.unlink()
            assert paths().home == tmp_path / "selected"
        with pytest.raises(RuntimeError), home_lease(exclusive=True):
            pytest.fail("cannot purge while MCP is active")
        calls.append(runtime)

    monkeypatch.setattr(module, loader, lambda _: object())
    monkeypatch.setattr(module, server, serve)
    standalone = paths().state / "standalone" / "service.json"
    module.main(["--config", "unused", "--runtime-file", str(standalone)])
    assert calls == [standalone]
    if setting:
        assert paths().home == tmp_path / "user"
        setting.write_text(f"VASTARMORAI_HOME={tmp_path / 'selected'}\n", encoding="utf-8")
        setting.chmod(0o600)
    state.write_json(standalone, {"instanceId": "active"})
    for target in (standalone, paths().state / "runtime.json", tmp_path / "outside.json"):
        with pytest.raises((SystemExit, FileExistsError, ValueError)):
            module.main(["--config", "unused", "--runtime-file", str(target)])
    assert state.read_json(standalone) == {"instanceId": "active"}
    assert calls == [standalone]

    path = state.default_config_path()
    root = state.state_dir(path)
    run_id = "c" * 32
    state.write_state(root, {"runId": run_id, "configPath": str(path)})
    directory = root / run_id
    directory.mkdir()
    service = "vastarmorai-mcp-" + provider
    args = ["_mcp", "--service-id", service, "--type", provider, "--run-directory"]
    with pytest.raises(ValueError):
        cli._private_role([*args, str(tmp_path)])
    assert cli._private_role([*args, str(directory)]) == 0
    assert calls == [standalone, directory / f"{service}.runtime.json"]
    with home_lease(exclusive=True):
        pass


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX link-based discovery publication")
@pytest.mark.parametrize("complete", [True, False])
def test_supervisor_waits_for_single_link_discovery_until_deadline(tmp_path, monkeypatch, complete):
    service = "vastarmorai-mcp-materials"
    temporary = tmp_path / "record.tmp"
    runtime = tmp_path / f"{service}.runtime.json"
    state.write_json(temporary, {"pid": os.getpid(), "port": 8383, "serviceId": service})
    runtime.hardlink_to(temporary)  # Pause publication between link() and unlink().
    now = 0.0
    deadline = 0.375

    def wait(seconds):
        nonlocal now
        assert 0 < seconds <= deadline - now
        now += seconds
        if complete:
            temporary.unlink()

    read_json = state.read_json

    def read_published(path):
        assert not temporary.exists()
        return read_json(path)

    def healthy(*args, **kwargs):
        assert kwargs["expected_pid"] == os.getpid()

    monkeypatch.setattr(state, "read_json", read_published)
    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: now))
    manager = SimpleNamespace(
        checkpoint=lambda: None, stop_event=SimpleNamespace(wait=wait), poll=0.25,
        wait_health=healthy, mcp_owners={},
    )
    child = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
    if complete:
        url = supervisor.Supervisor.wait_mcp(manager, service, child, runtime, 8383, deadline)
        assert url == "http://127.0.0.1:8383/mcp"
        assert manager.mcp_owners[service]["pid"] == os.getpid()
    else:
        with pytest.raises(RuntimeError, match="超时"):
            supervisor.Supervisor.wait_mcp(manager, service, child, runtime, 8383, deadline)
        assert now == deadline
        assert not manager.mcp_owners
        assert runtime.samefile(temporary)
