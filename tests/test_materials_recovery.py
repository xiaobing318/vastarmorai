"""Exercise recovery checks offline with a synthetic database, virtual time and no system signals."""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_installed as installed, materials_recovery as probe, model_presets
from tests.materials_exchange import _DOCUMENT, _IMAGE, _KEY
from vastarmorai_service_manager import state
from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.preset import portable_preset


_FIRST, _SECOND = installed._PRIMARY, installed._SECOND
_GATEWAY = "http://127.0.0.1:32101"
_ADMIN = "http://127.0.0.1:32102"
_PRODUCT = _DOCUMENT


class _Stack:
    def __init__(self, root: Path):
        self.home = root / "home"
        self.path = self.home / "config/vastarmorai.json"
        seed = self.home / "data/src/vastarmorai-materials"
        (seed / _KEY).parent.mkdir(parents=True)
        (seed / _KEY).write_text(_PRODUCT, encoding="utf-8")
        (seed / "Products/图.png").write_bytes(_IMAGE)
        self.db = state.data_dir(self.path, base=self.home / "data") / "materials.sqlite3"
        Repository(self.db).initialize(seed)
        self.head = probe.database.head(self.db)
        raw = state.read_json(installed.smoke.PROJECT / "vastarmorai.json")
        raw["gateway"].update(host="127.0.0.1", port=32101, enableCorsProxy=False)
        raw.update(publicUrl=_GATEWAY + "/", admin={"host": "127.0.0.1", "port": 32102})
        raw["materialsSync"].update(enabled=False, hybrid=False, idleSeconds=3600)
        raw["logging"]["level"] = "DEBUG"
        raw["startup"]["llamaPortSearchLimit"] = 1
        raw["llamaServer"].update(installDirectory=str(root), modelsRoot=str(root), preferredPort=32103)
        preset = self.path.parent / raw["llamaServer"]["modelsPreset"]
        preset.parent.mkdir()
        preset.write_text(portable_preset(model_presets.reference(model_presets.DEFAULT)),
                          encoding="utf-8", newline="")
        raw["mcpServers"][0]["settings"]["root"] = str(seed)
        installed._offline_services(raw, self.home, restart=False, dual=True)
        for port, service in enumerate(raw["mcpServers"], 32104):
            service.update(preferredPort=port, portSearchLimit=1)
        state.write_json(self.path, raw)
        self.config = load_config(self.path, validate_files=False, validate_mcp_files=False)
        self.folder = state.state_dir(self.path, base=self.home / "state")
        self.directory = self.folder / ("a" * 32)
        self.directory.mkdir(parents=True)
        (self.directory / "models.ini").write_text(self.config.render_preset(validate_files=False),
                                                    encoding="utf-8", newline="")
        self.now, self.pending, self.generation = 100.0, None, 0
        self.fault, self.frozen, self.listener = "", False, "owned"
        self.sent, self.closed, self.queries, self.commands, self.events = [], [], [], [], []

    def publish(self, status: str, attempts: int = 0):
        self.generation += 1
        self.status, self.attempts = status, attempts
        self.program = self.home.parent / "bundle/vastarmorai-cli" if self.frozen else Path(sys.executable).resolve()
        self.endpoints = {"admin": _ADMIN, "gateway": _GATEWAY, "public": _GATEWAY + "/",
                          "llama": "http://127.0.0.1:32103"}
        self.services, self.children, self.owners, self.urls = {}, {}, {}, {}
        for row in self.config.raw["mcpServers"]:
            name, port = row["id"], row["preferredPort"]
            mode = "running" if name == _FIRST else status
            error = None
            if mode == "failed":
                error = (f"退出，{(1, 5, 30)[attempts]} 秒后尝试自动恢复" if attempts < 3
                         else "10 分钟内已尝试恢复 3 次，自动恢复已暂停")
            self.services[name] = dict(status=mode, restarts=attempts if name == _SECOND else 0, error=error,
                                       port=port if mode == "running" else None,
                                       effectiveSettings=row["settings"] if mode == "running" else None)
            if mode == "running":
                self.urls[name] = f"http://127.0.0.1:{port}/mcp"
                self.endpoints[name] = self.urls[name]
                state.write_json(self.directory / f"{name}.config.json", self.config.mcp_config(row))
        for pid, name in ((10, "supervisor"), (11, "gateway"), (12, "llama"), (13, _FIRST),
                          (100 + self.generation, _SECOND)):
            if name == _SECOND and status != "running":
                continue
            created = self.now if name == _SECOND else 90.
            record = dict(name=name, pid=pid, createTime=created, executablePath=str(self.program),
                          ownershipToken=f"{pid:032x}", processGroup=pid)
            if name == "supervisor":
                self.supervisor = record
            else:
                self.children[name] = record
            if name in self.urls:
                self.owners[name] = dict(pid=pid, createTime=created)
                state.write_json(self.directory / f"{name}.runtime.json", dict(
                    pid=pid, serviceId=name, host="127.0.0.1", port=self.services[name]["port"], url=self.urls[name]))
        state.write_state(self.folder, dict(supervisor=self.supervisor, processes=self.children, services=self.services,
                                          status="running", runId=self.directory.name, configPath=str(self.path),
                                          endpoints=self.endpoints))
        expected = [_FIRST] if status == "stopped" else [_FIRST, _SECOND]
        state.write_json(self.directory / "mcp-routes.json", dict(generation=self.generation, mcpUrls=self.urls,
                         mcpOwners=self.owners, databaseReaders=sorted(self.urls), expectedMaterials=expected))
        state.write_json(self.directory / "mcp-routes.ack.json", {"generation": self.generation})

    def process(self, pid):
        if pid == 10:
            children = [SimpleNamespace(pid=p["pid"]) for p in self.children.values()]
            if self.fault == "extra":
                children.append(SimpleNamespace(pid=404))
            return SimpleNamespace(children=lambda: children)
        if pid in (11, 12):
            return SimpleNamespace(children=lambda **kwargs: [])
        name = next(k for k, v in self.children.items() if v["pid"] == pid)
        prefix = [str(self.program)] if self.frozen else [sys.executable, "-m", "vastarmorai_service_manager"]
        env = dict(VASTARMORAI_HOME=str(self.home), HOME=str(self.home.parent / "profile"),
                   VASTARMORAI_PROCESS_TOKEN=self.children[name]["ownershipToken"])
        args = [*prefix, "_mcp", "--service-id", name, "--type", "materials",
                "--run-directory", str(self.directory), "--builtin-materials"]
        if self.fault == "command":
            args.pop()
        if self.fault == "token":
            env["VASTARMORAI_PROCESS_TOKEN"] = "foreign"
        return SimpleNamespace(cmdline=lambda: args, cwd=lambda: self.program.parent if self.frozen else state.application_root(),
                               environ=lambda: env, uids=lambda: SimpleNamespace(effective=42),
                               children=lambda: [], ppid=lambda: 101 if self.fault == "parent" else 10)

    def sleep(self, seconds):
        self.now += seconds
        if self.fault == "restart" and self.status == "stopped":
            self.publish("running")
        if self.pending and self.now >= self.pending:
            self.pending = None
            self.publish("running", self.attempts + 1)

    def opened(self, pid):
        assert pid == self.children[_SECOND]["pid"]
        if self.fault == "reuse":
            self.children[_SECOND]["ownershipToken"] = "b" * 32
            state.write_state(self.folder, dict(state.read_state(self.folder), processes=self.children))
        return 50

    def terminate(self, fd, sig):
        assert (fd, sig) == (50, signal.SIGTERM)
        self.sent.append(self.children[_SECOND]["pid"])
        if self.attempts < 3:
            self.pending = self.now + (0.3 if self.fault == "early" else (1, 5, 30)[self.attempts])
        self.publish("failed", self.attempts)

    def request(self, request):
        if request.method == "POST":
            action = request.url.path.rsplit("/", 1)[-1]
            assert request.url.path == f"{probe.API_PATH}/services/{_SECOND}/{action}"
            self.commands.append(action)
            raw = state.read_json(self.path)
            raw["mcpServers"][1]["enabled"] = action == "start"
            state.write_json(self.path, raw)
            self.publish("running" if action == "start" else "stopped")
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/resources"):
            services = [dict(id=k, status=v["status"], restarts=v["restarts"]) for k, v in self.services.items()]
            return httpx.Response(200, json=dict(services=services, servicesAt=self.now, servicesStale=self.fault == "stale"))
        services = [dict(row, id=k, enabled=row["status"] != "stopped", configurationStatus="current")
                    for k, row in self.services.items()]
        return httpx.Response(200, json=dict(services=services, materialsStatus="degraded" if self.status == "failed" else "ok"))

    @asynccontextmanager
    async def connect(self, gateway, model, *, reader):
        assert gateway == _GATEWAY and model == model_presets.DEFAULT and reader in self.urls

        async def call(name, args):
            assert name == "get_products_info" and args == {"query": "AH-CI"}
            self.queries.append(reader)
            info = dict(status="ok", materialsVersion=self.head.active, materialsEpoch=self.head.epoch,
                        results=[dict(relativePath=_KEY, content=_PRODUCT)])
            return SimpleNamespace(isError=False, structuredContent=info)

        yield SimpleNamespace(session=SimpleNamespace(call_tool=call))

    def event(self, step, **metrics):
        self.events.append((step, metrics))


@pytest.fixture
def stack(tmp_path, monkeypatch):
    # Model Linux path identity even on Windows, whose launcher would add an extended-length prefix.
    monkeypatch.setattr(state, "io_directory", lambda path: path)
    with installed.workspace(tmp_path, "recovery-") as folder:
        root = folder / "stack"
        installed._INITIALIZED[root] = installed._prepare_profile(root, False)
        fake = _Stack(root)
        monkeypatch.setattr(probe, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
        monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: fake.now, sleep=fake.sleep,
                            clock_gettime=lambda _: fake.now, CLOCK_BOOTTIME=7))
        monkeypatch.setattr(probe, "signal", SimpleNamespace(pidfd_send_signal=fake.terminate, SIGTERM=signal.SIGTERM))
        monkeypatch.setattr(probe, "os", SimpleNamespace(pidfd_open=fake.opened, close=fake.closed.append,
                            getpgid=lambda pid: pid, geteuid=lambda: 42, path=os.path, sysconf=lambda _: 100))
        monkeypatch.setattr(probe, "psutil", SimpleNamespace(Process=fake.process, boot_time=lambda: 0))
        monkeypatch.setattr(probe, "processes", SimpleNamespace(
            identity=lambda pid, name: fake.children[name], is_alive=lambda record: True,
            identity_state=lambda record: "dead", listener_ownership=lambda *args, **kwargs: fake.listener))
        monkeypatch.setattr(model_presets, "owned_runtime", lambda *args: None)
        monkeypatch.setattr(probe.customer_stack, "connect", fake.connect)
        monkeypatch.setattr(probe, "httpx", SimpleNamespace(post=lambda *args, **kwargs:
                            httpx.Response(503, json={"error": "mcp_service_unavailable"})))
        with installed.AdminClient(_ADMIN, lambda: None, transport=httpx.MockTransport(fake.request)) as client:
            client._password, client._renew_at = "temporary", float("inf")
            fake.args = client, _GATEWAY, fake.db, model_presets.DEFAULT
            yield fake


@pytest.mark.parametrize("frozen", [False, True])
def test_deployed_readers_recover_thrice_then_require_operator(stack, frozen):
    stack.frozen = frozen
    stack.publish("running")
    probe.exercise(*stack.args, run=stack)
    assert stack.sent == [101, 103, 105, 107] and stack.closed == [50] * 4
    assert stack.commands == ["start", "stop", "start"] and stack.now >= 100 + 36 + 62
    assert [m["delaySeconds"] for k, m in stack.events if k == "mcp-recovered"] == [1, 5, 30]
    assert stack.queries.count(_FIRST) == 8 and stack.queries.count(_SECOND) == 6
    assert stack.events[-1][0] == "mcp-verified"


@pytest.mark.parametrize("fault", [
    "command", "token", "parent", "listener", "workspace", "run", "ack", "reuse", "database", "config", "extra",
])
def test_unproven_process_never_receives_a_signal(stack, fault):
    stack.publish("running")
    recovery = probe._Recovery(*stack.args)
    stack.fault = fault
    if fault == "listener":
        stack.listener = "foreign"
    if fault == "workspace":
        installed._INITIALIZED.pop(stack.home.parent)
    if fault == "run":
        state.write_state(stack.folder, dict(state.read_state(stack.folder), runId="b" * 32))
    if fault == "ack":
        state.write_json(stack.directory / "mcp-routes.ack.json", {"generation": 0})
    if fault == "database":
        path = stack.db.with_suffix(".registration.json")
        state.write_json(path, dict(state.read_json(path), inode=0))
    if fault == "config":
        state.write_json(stack.directory / f"{_SECOND}.config.json", {})
    with pytest.raises(ValueError):
        recovery.terminate(0)
    assert not stack.sent and not stack.commands
    assert stack.closed == ([50] if fault == "reuse" else [])


@pytest.mark.parametrize(("fault", "message", "signals", "commands"), [
    ("early", "过早", 1, []),
    ("stale", "资源页", 0, []),
    ("restart", "网关路由", 4, ["start", "stop"]),
])
def test_wrong_recovery_rejected_before_next_action(stack, fault, message, signals, commands):
    stack.publish("running")
    stack.fault = fault
    with pytest.raises(ValueError, match=message):
        probe.exercise(*stack.args, run=stack)
    assert len(stack.sent) == signals and stack.closed == [50] * signals and stack.commands == commands
