"""Linux fault probes restricted to individually verified children of the private test stack."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
import os
from pathlib import Path
import re
import signal
import sys
import time

import httpx
import psutil

from scripts.temporary_workspace import _directory_id
from tests import customer_stack, materials_installed as installed, model_presets
from tests.materials_latency import _events, _parse_events
from tests.validation_report import Report
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.documents import parse_document
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_mcp_runtime.runtime import published_runtime_path
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.config import LauncherConfig, _allowed_origins, validate_configuration
from vastarmorai_service_manager.materials_sync import ownership


_PRIMARY, _TARGET = installed._PRIMARY, installed._SECOND
_DELAYS = (1, 5, 30)


def _require(ok, message: str) -> None:
    # A safety check must still run under python -O.
    if not ok:
        raise ValueError(message)


def _owner(record: dict) -> tuple:
    return (record["name"], record["pid"], record["createTime"], record["executablePath"],
            record.get("ownershipToken"))


def _verify_reader(record: dict, supervisor: dict, directory: Path, service: dict) -> None:
    name, port = service["id"], service["preferredPort"]
    pid, token = record["pid"], record["ownershipToken"]
    _require(type(pid) is int and pid > 1 and record["name"] == name and record["processGroup"] == pid
             and re.fullmatch("[a-f0-9]{32}", token) and record["createTime"] >= supervisor["createTime"]
             and record["executablePath"] == supervisor["executablePath"], "资料进程标识与监管器不符")
    _require(processes.listener_ownership("127.0.0.1", port, record, expected_pid=pid) == "owned"
             and not any(record.get(k) for k in ("ownedProcesses", "identityUncertain", "unverifiedGroupPids")),
             "资料监听进程归属不明或有额外子进程")
    process = psutil.Process(pid)
    home = directory.parents[2]
    env = process.environ()
    args = process.cmdline()
    role = ["_mcp", "--service-id", name, "--type", "materials", "--run-directory", str(directory),
            "--builtin-materials"]
    prefix = args[:-len(role)]
    program = Path(record["executablePath"])
    source = prefix == [args[0], "-m", "vastarmorai_service_manager"] and program == Path(sys.executable).resolve()
    frozen = prefix == [str(program)] and program.name == "vastarmorai-cli"
    _require((source or frozen) and Path(args[0]).resolve() == program and args[len(prefix):] == role
             and Path(process.cwd()) == (state.application_root() if source else program.parent)
             and env.get("VASTARMORAI_PROCESS_TOKEN") == token and env.get("VASTARMORAI_HOME") == str(home)
             and env.get("HOME") == str(home.parent / "profile") and process.uids().effective == os.geteuid()
             and process.ppid() == supervisor["pid"] and os.getpgid(pid) == pid and not process.children()
             and all(record[k] == v for k, v in processes.identity(pid, name).items()),
             "资料进程的运行目录、启动参数、父进程或身份已变化")


def _witness(db: Path, head: database.Head) -> tuple[str, str]:
    with database.reader(db) as reader:
        for path, raw in reader.execute(
                "SELECT path,raw FROM documents WHERE version=? AND section='Products' "
                "AND restriction='' AND status='body_verified' ORDER BY path", (head.active,)):
            product = parse_document(path, raw)
            if product.metadata.get("page_type") == "product_detail" and len(product.skus) == 1:
                return path, next(iter(product.skus)).upper()
    raise ValueError("当前隔离资料库缺少可核对的公开产品编号")


async def _query(gateway: str, model: str, reader: str, head: database.Head, witness: tuple[str, str]) -> None:
    path, sku = witness
    async with asyncio.timeout(30), customer_stack.connect(gateway, model, reader=reader) as chat:
        reply = await chat.session.call_tool("get_products_info", {"query": sku})
        result = reply.structuredContent or {}
        _require(not reply.isError and result.get("status") in ("ok", "partial")
                 and (result.get("materialsVersion"), result.get("materialsEpoch")) == (head.active, head.epoch)
                 and any(row["relativePath"] == path and sku in row["content"].upper()
                         for row in result.get("results", [])),
                 "资料查询没有返回当前发布版本的有效结果")


class _Recovery:
    def __init__(self, client: installed.AdminClient, gateway: str, db: Path, model: str):
        from tests.materials_capture import IDLE_SECONDS

        _require(sys.platform == "linux" and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
                 "恢复验收需要支持进程描述符的 Linux")
        self.client, self.gateway, self.db, self.model = client, gateway, db, model
        self.root = db.parents[3]
        self.home = self.root / "home"
        self.path = self.home / "config/vastarmorai.json"
        self.identity = installed._INITIALIZED.get(self.root)
        _require(self.identity and installed._identity(self.root) == self.identity
                 and db == state.data_dir(self.path, base=self.home / "data") / "materials.sqlite3",
                 "资料库不属于本次隔离部署")
        self.registration = ownership.registration(db)
        _require(self.registration and ownership.registered(db, self.registration), "资料库与隔离部署的登记不符")
        self.folder = state.state_dir(self.path, base=self.home / "state")
        raw = validate_configuration(self.path)
        installed._offline_services(raw, self.home, restart=True, dual=True)
        sync, llama = raw["materialsSync"], raw["llamaServer"]
        admin = f"http://127.0.0.1:{raw['admin']['port']}"
        self.endpoints = {"gateway": gateway, "public": gateway + "/", "admin": admin,
                          "llama": f"http://127.0.0.1:{llama['preferredPort']}"}
        self.readers = {row["id"]: row for row in raw["mcpServers"]}
        self.urls = {name: f"http://127.0.0.1:{row['preferredPort']}/mcp" for name, row in self.readers.items()}
        ports = [raw["gateway"]["port"], raw["admin"]["port"], llama["preferredPort"],
                 *(s["preferredPort"] for s in self.readers.values())]
        _require(isinstance(client, installed.AdminClient) and client._password and str(client.base_url) == admin
                 and client.base_url == client._origin and raw["admin"]["host"] == raw["gateway"]["host"] == "127.0.0.1"
                 and len(set(ports)) == 5 and min(ports) >= 1024
                 and gateway == f"http://127.0.0.1:{raw['gateway']['port']}" and raw["publicUrl"] == gateway + "/"
                 and not raw["gateway"]["enableCorsProxy"] and not sync["enabled"] and not sync["hybrid"]
                 and sync["idleSeconds"] == IDLE_SECONDS and raw["logging"]["level"] == "DEBUG"
                 and raw["startup"]["llamaPortSearchLimit"] == 1 and llama["modelsPreset"] == f"./configure/{model}.ini"
                 and all(s["enabled"] and s["portSearchLimit"] == 1 for s in self.readers.values()),
                 "需要独立的双资料服务、固定端口、指定模型和已登录的管理会话")
        # Resolve just this profile. Loading the default user settings would consult the runner's HOME.
        model_presets.packaged(self.path, model)
        self.config = LauncherConfig(self.path, raw, Path(llama["installDirectory"]) / "bin/llama-server",
                                     Path(llama["modelsRoot"]), self.path.parent / llama["modelsPreset"],
                                     self.path.parent / raw["embeddingServer"]["modelsPreset"],
                                     self.home / "state/logs", _allowed_origins(raw))
        runtime = state.read_state(self.folder)
        client._verify_owner()
        model_presets.owned_runtime(self.path, runtime, self.root / "profile")
        self.run_id = runtime["runId"]
        self.directory = self.folder / self.run_id
        self.directories = {p: _directory_id(p) for p in (db.parent, self.folder, self.directory)}
        self.supervisor = runtime["supervisor"]
        self.fixed = {k: _owner(runtime["processes"][k]) for k in ("gateway", "llama", _PRIMARY)}
        self.workers = self._workers(runtime)
        self.head = database.head(db)
        self.witness = _witness(db, self.head)
        _require(self.head.pending is None and self.head.uuid == self.registration["uuid"],
                 "资料库存在未发布的变更或登记不符")
        self.generation = state.read_json(self.directory / "mcp-routes.json")["generation"]

    def _workers(self, runtime: dict) -> set[tuple]:
        router = psutil.Process(runtime["processes"]["llama"]["pid"])
        return {_owner(processes.identity(p.pid)) for p in router.children(recursive=True)}

    def read(self) -> dict:
        runtime = state.read_state(self.folder)
        _require(runtime and runtime["status"] == "running" and runtime["runId"] == self.run_id
                 and runtime["configPath"] == str(self.path) and _owner(runtime["supervisor"]) == _owner(self.supervisor)
                 and all(_owner(runtime["processes"][k]) == v for k, v in self.fixed.items())
                 and set(runtime["services"]) == {_PRIMARY, _TARGET}
                 and runtime["services"][_PRIMARY]["status"] == "running"
                 and runtime["services"][_PRIMARY]["restarts"] == 0
                 and not state.stop_requested(self.folder, self.run_id), "运行批次或常驻进程已变化")
        return runtime

    def routes(self, runtime: dict, status: str) -> None:
        names = [_PRIMARY, _TARGET] if status == "running" else [_PRIMARY]
        urls = {k: self.urls[k] for k in names}
        owners = {k: {field: runtime["processes"][k][field] for field in ("pid", "createTime")} for k in names}
        _require(runtime["endpoints"] == {**self.endpoints, **urls}
                 and set(runtime["processes"]) == {"gateway", "llama", *names}
                 and state.read_json(self.directory / "mcp-routes.json") == {
                     "generation": self.generation, "mcpUrls": urls, "mcpOwners": owners,
                     "databaseReaders": sorted(names), "expectedMaterials": names if status == "stopped" else list(self.urls),
                 } and state.read_json(self.directory / "mcp-routes.ack.json")["generation"] == self.generation,
                 "网关路由、监听归属和已确认的路由版本不一致")

    def verify(self, status: str, attempts: int) -> dict:
        _require(installed._INITIALIZED.get(self.root) == self.identity and installed._identity(self.root) == self.identity
                 and all(_directory_id(p) == identity for p, identity in self.directories.items())
                 and ownership.registration(self.db) == self.registration and ownership.registered(self.db, self.registration)
                 and database.head(self.db) == self.head, "隔离目录或资料库发布记录已变化")
        expected = deepcopy(self.config.raw)
        expected["mcpServers"][1]["enabled"] = status != "stopped"
        _require(validate_configuration(self.path) == expected and self.client.base_url == self.client._origin
                 and checked_path(self.directory / "models.ini").read_text("utf-8", newline="") ==
                 self.config.render_preset(validate_files=False), "隔离服务启动配置已变化")
        self.client._verify_owner()
        runtime = self.read()
        self.routes(runtime, status)
        children = runtime["processes"]
        supervisor = psutil.Process(self.supervisor["pid"])
        _require(processes.is_alive(self.supervisor) and {p.pid for p in supervisor.children()} ==
                 {record["pid"] for record in children.values()} and all(processes.is_alive(p) for p in children.values())
                 and not psutil.Process(children["gateway"]["pid"]).children()
                 and self._workers(runtime) == self.workers,
                 "监管器存在意外子进程或有进程已退出")
        for name, service in self.readers.items():
            row = runtime["services"][name]
            if name == _TARGET:
                _require(row["status"] == status and row["restarts"] == attempts, "资料实例状态或恢复计数不符")
            if name not in children:
                _require(row["port"] is None and row["effectiveSettings"] is None, "已撤出的实例仍保留有效设置")
                continue
            discovery = published_runtime_path(self.directory / f"{name}.runtime.json")
            record = children[name]
            _require(row["port"] == service["preferredPort"] and row["effectiveSettings"] == service["settings"]
                     and state.read_json(self.directory / f"{name}.config.json") == self.config.mcp_config(service)
                     and discovery and {"pid": record["pid"], "serviceId": name, "host": "127.0.0.1",
                                        "port": row["port"], "url": self.urls[name]}.items() <=
                     state.read_json(discovery).items(), "资料子进程的配置或启动记录不符")
            _verify_reader(record, self.supervisor, self.directory, service)
        return runtime

    def terminate(self, attempts: int) -> tuple[dict, float, float]:
        target = self.verify("running", attempts)["processes"][_TARGET]
        fd = os.pidfd_open(target["pid"])
        try:
            # Pin first, then verify again. No PID or group signal fallback, including on failure.
            current = self.verify("running", attempts)["processes"][_TARGET]
            _require(_owner(current) == _owner(target), "资料进程在打开描述符后已更换")
            # On Linux psutil timestamps start ticks relative to the kernel's whole-second btime.
            created_after = psutil.boot_time() + time.clock_gettime(time.CLOCK_BOOTTIME)
            sent = time.monotonic()
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            return target, sent, created_after
        finally:
            os.close(fd)

    def withdrawn(self, old: dict, attempts: int, delay: int | None) -> None:
        deadline = time.monotonic() + 20
        while True:
            runtime = self.read()
            row = runtime["services"][_TARGET]
            if row["status"] == "failed" and _TARGET not in runtime["processes"]:
                break
            _require(time.monotonic() < deadline and row["restarts"] == attempts, "未观察到资料服务退出和路由撤出")
            time.sleep(.04)
        self.generation += 1
        self.routes(runtime, "failed")
        reply = httpx.post(self.gateway + f"/{_TARGET}/mcp", json={}, trust_env=False, timeout=3)
        reason = f"，{delay} 秒后尝试自动恢复" if delay else "10 分钟内已尝试恢复 3 次，自动恢复已暂停"
        _require(reply.status_code == 503 and reply.json() == {"error": "mcp_service_unavailable"}
                 and processes.identity_state(old) == "dead" and processes.is_alive(runtime["processes"][_PRIMARY])
                 and row["restarts"] == attempts and reason in row["error"], "撤出期间的网关响应或重试安排不符")

    def replacement(self, old: dict, attempts: int, delay: int, sent: float, created_after: float) -> float:
        deadline = sent + delay + self.config.raw["startup"]["mcpReadyTimeoutSeconds"] + 20
        while True:
            runtime = self.read()
            row = runtime["services"][_TARGET]
            _require(time.monotonic() < deadline and row["restarts"] <= attempts, "恢复超时或发生了额外尝试")
            if row["status"] == "running":
                break
            time.sleep(.1)
        elapsed = time.monotonic() - sent
        current = runtime["processes"][_TARGET]
        _require(current["ownershipToken"] != old["ownershipToken"] and elapsed >= delay
                 and current["createTime"] >= created_after + delay - 1 / os.sysconf("SC_CLK_TCK"),
                 "实例过早重启或未更换进程身份")
        self.generation += 1
        return elapsed

    def stable(self, status: str, attempts: int) -> None:
        runtime = self.verify(status, attempts)
        services = self.client.get(API_PATH + "/services", timeout=5).raise_for_status().json()
        rows = {r["id"]: r for r in services["services"]}
        _require(set(rows) == set(self.readers) and rows[_TARGET]["enabled"] == (status != "stopped")
                 and services["materialsStatus"] == ("degraded" if status == "failed" else "ok")
                 and all(row["configurationStatus"] == "current" and all(
                     row[k] == runtime["services"][name][k] for k in ("status", "port", "error", "effectiveSettings"))
                         for name, row in rows.items()), "管理接口与资料实例实际状态不一致")
        for reader in self.readers:
            if reader in runtime["processes"]:
                asyncio.run(_query(self.gateway, self.model, reader, self.head, self.witness))
        expected = [{"id": _PRIMARY, "status": "running", "restarts": 0},
                    {"id": _TARGET, "status": status, "restarts": attempts}]
        deadline = time.monotonic() + 16
        while True:
            sample = self.client.get(API_PATH + "/resources", timeout=5).raise_for_status().json()
            if sample["servicesStale"] is False and sample["servicesAt"] and sample["services"] == expected:
                return
            _require(time.monotonic() < deadline, "资源页没有采集到当前状态与恢复计数")
            time.sleep(.4)

    def hold(self, status: str, attempts: int) -> None:
        # Observe beyond the longest scheduled backoff. A short-lived restart also changes the generation.
        deadline = time.monotonic() + max(_DELAYS) + 1
        self.stable(status, attempts)
        while time.monotonic() < deadline:
            runtime = self.read()
            self.routes(runtime, status)
            row = runtime["services"][_TARGET]
            _require(row["status"] == status and row["restarts"] == attempts
                     and processes.is_alive(runtime["processes"][_PRIMARY]), "等待期间资料进程状态意外变化")
            time.sleep(.25)
        self.verify(status, attempts)

    def command(self, action: str, *, previous: str) -> None:
        before = self.verify(previous, 3 if previous == "failed" else 0)
        reply = self.client.post(API_PATH + f"/services/{_TARGET}/{action}", json={}).raise_for_status()
        _require(reply.json().get("ok") is True, "资料实例管理操作失败")
        self.generation += 1
        if action == "stop":
            _require(processes.identity_state(before["processes"][_TARGET]) == "dead", "手动停止后仍有资料进程")
            self.hold("stopped", 0)
        else:
            self.stable("running", 0)


def exercise(client: installed.AdminClient, gateway: str, db: Path, model: str, *, run: Report) -> None:
    """The caller holds workspace(), deployment() and the recording report throughout this probe."""
    probe = _Recovery(client, gateway, db, model)
    probe.stable("running", 0)
    original = database.snapshot(db)
    run.event("mcp-ready", readers=2, documents=len(original.documents))
    for attempts, delay in enumerate((*_DELAYS, None)):
        old, sent, created_after = probe.terminate(attempts)
        probe.withdrawn(old, attempts, delay)
        run.event("mcp-withdrawn", restarts=attempts, seconds=round(time.monotonic() - sent, 3))
        if delay is None:
            probe.hold("failed", attempts)
            run.event("mcp-paused", restarts=attempts, observedSeconds=max(_DELAYS) + 1)
            break
        elapsed = probe.replacement(old, attempts + 1, delay, sent, created_after)
        probe.stable("running", attempts + 1)
        run.event("mcp-recovered", restarts=attempts + 1, delaySeconds=delay, readySeconds=round(elapsed, 3))
    for action, previous in (("start", "failed"), ("stop", "running"), ("start", "stopped")):
        probe.command(action, previous=previous)
        run.event(f"mcp-{previous}-{action}", restarts=0)
    probe.verify("running", 0)
    with database.reader(db) as reader:
        _require(reader.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                 and not reader.execute("PRAGMA foreign_key_check").fetchall(), "恢复后资料库完整性检查失败")
    _require(database.snapshot(db) == original, "恢复后资料库与原版本不一致")
    run.event("mcp-verified", readers=2, automaticRestarts=len(_DELAYS), databaseUnchanged=True)


def _inflight(events: list[tuple[int, str, int | str]], pid: int, now: int, timeout_seconds: int) -> bool:
    """An accepted connection alone could be a health check, metrics read or slot sample."""
    if len(events) < 2:
        return False
    (start, dispatch, _), (sent, stage, owner) = events[-2:]
    return (dispatch == "dispatch" and stage == "sent" and owner == pid
            and start <= sent <= now < start + timeout_seconds * 1_000_000_000)


def _stall(home: Path, runtime: dict, timeout_seconds: int) -> int | None:
    """Stop only an in-flight text request in this runner's own temporary profile."""
    workspace = home.parents[1]
    marker = state.read_json(workspace / ".vastarmorai-test")
    service = runtime["processes"]["embedding"]
    pid, port = service["pid"], service["port"]
    supervisor = runtime["supervisor"]
    if (not marker or marker["path"] != str(workspace.resolve())
            or marker["process"]["pid"] != os.getpid() or not processes.is_alive(marker["process"])
            or Path(runtime["configPath"]) != home / "config/vastarmorai.json"
            or service["name"] != "embedding" or not service.get("ownershipToken")):
        raise ValueError("Refusing to stop an unowned process")
    fd = os.pidfd_open(pid)
    try:
        owner = psutil.Process(pid)
        if (not processes.is_alive(supervisor) or not processes.is_alive(service)
                or owner.ppid() != supervisor["pid"]
                or owner.environ().get("VASTARMORAI_PROCESS_TOKEN") != service["ownershipToken"]
                or processes.listener_ownership("127.0.0.1", port, service, expected_pid=pid) != "owned"):
            raise ValueError("Embedding process identity changed")
        log = home / "state/logs" / runtime["runId"] / "supervisor.log"
        deadline = time.monotonic() + timeout_seconds + 5
        while time.monotonic() < deadline:
            time.sleep(0.01)
            if any(c.laddr.port == port and c.status == psutil.CONN_ESTABLISHED
                   for c in owner.net_connections("tcp4")):
                try:
                    with log.open("rb") as stream:
                        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 32768))
                        events = _parse_events(stream.read(65536).decode("utf-8", errors="replace"))
                except FileNotFoundError:
                    continue  # The log may be rotating.
                started = time.monotonic_ns()
                if not _inflight(events, pid, started, timeout_seconds):
                    continue
                try:
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                    time.sleep(timeout_seconds + 0.2)
                finally:
                    with suppress(ProcessLookupError):
                        signal.pidfd_send_signal(fd, signal.SIGCONT)
                return started
        return None
    finally:
        os.close(fd)


def _verify(events: list[tuple[int, str, int | str]], pid: int, stopped: int, timeout_seconds: int) -> int | None:
    """A new inference after interruption requires a different, ready child."""
    interrupt = next((t for t, kind, _ in events if kind == "interrupted" and t >= stopped), None)
    before = [event for event in events if event[0] <= stopped]
    if interrupt is None or not _inflight(before, pid, stopped, timeout_seconds):
        print("NOT VERIFIED: no timeout observed in the controlled stall", flush=True)
        return None
    dispatched = before[-2][0]
    if any(stopped < t < interrupt for t, _, _ in events):
        print("NOT VERIFIED: a response or another request raced the controlled stall", flush=True)
        return None
    following = [(t, kind, child) for t, kind, child in events if t > interrupt
                 and kind in ("retired", "loading", "loaded", "dispatch")]
    assert [kind for _, kind, _ in following[:4]] == ["retired", "loading", "loaded", "dispatch"], following[:4]
    assert following[0][2] == pid and following[1][2] == following[2][2] != pid
    replacement = following[2][2]
    assert type(replacement) is int and replacement > 0
    elapsed = (interrupt - dispatched) / 1_000_000
    print(f"Embedding client interrupted after {elapsed:.3f} ms, retirement and restart (ns) {following[:4]}",
          flush=True)
    # A refused peer can fail immediately if the connection is still queued.
    # Allow the same socket cleanup reserve as the indexer.
    if not (stopped < interrupt < stopped + timeout_seconds * 1_000_000_000 + 200_000_000
            and timeout_seconds * 1000 - 50 <= elapsed <= timeout_seconds * 1000):
        print("NOT VERIFIED: interrupted outside the in-flight timeout scenario", flush=True)
        return None
    return replacement


def probe_timeout(home: Path, runtime: dict, settings: EmbeddingSettings) -> int | None:
    """Return only the PID verified by the retirement, loading and new dispatch sequence."""
    service = runtime["processes"]["embedding"]
    timeout_seconds = settings.background_timeout_seconds
    _require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 60 and service["port"] == settings.port
             and service["pid"] == settings.pid and abs(service["createTime"] - settings.started) < 0.001,
             "嵌入请求时限或进程身份与当前实例不符")
    logs = home / "state/logs"
    stopped = _stall(home, runtime, timeout_seconds)
    if stopped is None:
        print("NOT VERIFIED: no live embedding request detected", flush=True)
        return None
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        events = _events(logs, run_id=runtime["runId"])
        if any(kind == "dispatch" and t > stopped + timeout_seconds * 1_000_000_000 for t, kind, _ in events):
            replacement = _verify(events, service["pid"], stopped, timeout_seconds)
            if not replacement:
                return None
            assert processes.identity_state(service) == "dead"
            assert processes.is_alive(runtime["processes"]["llama"]) and processes.is_alive(runtime["supervisor"])
            return replacement
        time.sleep(0.25)
    raise TimeoutError("No inference after the isolated embedding fault")
