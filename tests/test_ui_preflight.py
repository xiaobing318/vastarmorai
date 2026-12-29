import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.fixtures.gateway import MCP_URLS, _root_config, _set_upstream_client
from vastarmorai_service_manager import cli, config, gateway, state, supervisor, ui_assets


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "开发 checkout"
    root.mkdir()
    monkeypatch.setattr(ui_assets, "ROOT", root)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    return root


@pytest.fixture
def built(checkout):
    batch = {"batch": "f" * 32, "skipBrowser": False}
    with ui_assets.ui_write_lock(checkout):
        for name in ("admin", "chat"):
            folder = checkout / "ui" / name / "dist"
            folder.mkdir(parents=True)
            (folder / "index.html").write_text(f"<html><head></head><body>{name}</body></html>")
            (folder / f"{name}.js").write_text(f"{name}-only")
            batch[name] = {"inputs": "0" * 64, "output": ui_assets.directory_digest(folder)}
        marker = checkout / ".build-tools/ui/batch.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps(batch))
    return checkout


def _assert_write_denied(root):
    with pytest.raises(ValueError, match="停止源码实例"):
        with ui_assets.ui_write_lock(root):
            pytest.fail("switched resources still in use")


def test_missing_compiled_ui_is_reported_before_start(checkout):
    with pytest.raises(ValueError, match="--BuildUi"):
        cli.start(state.default_config_path())
    assert not list(checkout.iterdir())


def test_frozen_preflight_uses_only_packaged_assets(checkout, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(checkout), raising=False)
    with pytest.raises(ValueError, match="发行包"):
        ui_assets.require_ui_assets()
    for name in ("admin-ui", "chat-ui"):
        folder = checkout / name
        folder.mkdir()
        (folder / "index.html").write_text("<html></html>")
    ui_assets.require_ui_assets()
    assert not (checkout / ".build-tools").exists()


def test_readers_pin_one_batch_and_damaged_resources_prevent_restart(built, monkeypatch):
    calls = []
    path = state.default_config_path()

    def assert_held(*_):
        _assert_write_denied(built)
        calls.append(True)
        return 0

    monkeypatch.setattr(config, "load_config", lambda *a, **kw: SimpleNamespace(path=path, log_dir=built / "logs"))
    monkeypatch.setattr(cli, "stop", assert_held)
    monkeypatch.setattr(cli, "run_supervisor", assert_held)
    assert cli.start(path, restart=True) == 0
    assert len(calls) == 2

    with ui_assets.ui_write_lock(built):
        with pytest.raises(ValueError, match="切换"):
            ui_assets.require_ui_assets()
        (ui_assets.chat_ui_dir() / "chat.js").write_text("damaged")
    with pytest.raises(ValueError, match="--BuildUi"):
        cli.start(path, restart=True)
    assert len(calls) == 2


def test_incomplete_batch_rejected_until_commit(built):
    folder = built / ".build-tools/ui"
    marker = folder / "batch.json"
    batch = json.loads(marker.read_text())
    with ui_assets.ui_write_lock(built):
        (folder / "pending.json").write_text(json.dumps({"batch": "a" * 32}))
    with pytest.raises(ValueError, match="Incomplete"):
        ui_assets.require_ui_assets()
    with ui_assets.ui_write_lock(built):
        batch["batch"] = "a" * 32
        marker.write_text(json.dumps(batch))
    with ui_assets.ui_read_lock() as active:
        assert active == batch
        ui_assets.require_ui_assets()
    marker.write_text("{")
    with pytest.raises(ValueError, match="--BuildUi"):
        ui_assets.require_ui_assets()


@pytest.mark.parametrize("lock", ["ui_read_lock", "ui_write_lock"])
def test_lease_blocks_writes_across_processes_and_recovers_after_kill(built, lock):
    ready = built / "ready"
    program = """
import sys, time
from pathlib import Path
from vastarmorai_service_manager import ui_assets
with getattr(ui_assets, sys.argv[1])(Path(sys.argv[2])):
    Path(sys.argv[3]).touch()
    time.sleep(60)
"""
    with subprocess.Popen([sys.executable, "-I", "-B", "-c", program, lock, str(built), str(ready)]) as process:
        try:
            deadline = time.monotonic() + 15
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists()
            if lock == "ui_read_lock":
                ui_assets.require_ui_assets()
            _assert_write_denied(built)
            assert (ui_assets.chat_ui_dir() / "chat.js").read_text() == "chat-only"
        finally:
            process.kill()
            process.wait(timeout=10)
    with ui_assets.ui_write_lock(built):
        assert (built / ".build-tools/locks/ui.lock").is_file()


def test_gateway_holds_lease_before_constructing_chat_assets_until_exit(built, monkeypatch):
    def create_app(*args):
        _assert_write_denied(built)
        return SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(host="127.0.0.1", port=1)))

    def run(*a, **kw):
        _assert_write_denied(built)
        raise RuntimeError("simulated startup failure")

    monkeypatch.setattr(gateway, "read_gateway_config", lambda *_: {})
    monkeypatch.setattr(gateway, "running_gateway", create_app)
    monkeypatch.setattr(gateway.uvicorn, "run", run)
    with pytest.raises(SystemExit) as error:
        gateway.main(["--config", "fixture", "--llama-url", "http://127.0.0.1:1"])
    assert error.value.code == 1
    with ui_assets.ui_write_lock(built):
        pass


async def test_gateway_serves_only_chat_resources(built):
    app = gateway.create_gateway_app(
        {**_root_config(), "usageDb": str(built / "usage.sqlite3")}, "http://127.0.0.1:8283", MCP_URLS,
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    async with httpx.AsyncClient(transport=transport) as upstream:
        _set_upstream_client(app, upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="https://chat.example") as browser:
            assert (await browser.get("/chat.js")).text == "chat-only"
            for path in ("/admin.js", "/admin-ui/admin.js", "/vastarmorai/admin/api/session"):
                response = await browser.get(path)
                assert response.status_code == 404
                assert "admin-only" not in response.text


def test_supervisor_interrupt_releases_batch_after_shutdown(built, monkeypatch):
    template = Path(__file__).resolve().parents[1] / "vastarmorai.json"
    instance = SimpleNamespace(path=state.default_config_path(), log_dir=built / "logs", raw=json.loads(template.read_bytes()))
    monkeypatch.setattr(config, "load_config", lambda *args, **kw: instance)
    monkeypatch.setattr("vastarmorai_service_manager.admin_settings.AdminSettings.recover_pending", lambda self: None)

    def interrupt(self):
        _assert_write_denied(built)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)

    monkeypatch.setattr(supervisor.Supervisor, "start_services", interrupt)
    assert supervisor.run_supervisor(instance.path) == 130
    with ui_assets.ui_write_lock(built):
        pass
