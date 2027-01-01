"""Long-lived supervisor shared by foreground and detached launches."""

from __future__ import annotations

import copy
import logging
import os
import platform
import queue
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.paths import checked_path, home_environment
from vastarmorai_mcp_runtime.runtime import published_runtime_path

from . import lifecycle_gate, model_cpu, processes, state
from .logging_utils import capture_child_output
from .mcp_recovery import McpRecovery, ReadinessTimeout, StartupUnavailable


class StopRequested(Exception):
    pass


@dataclass
class Retirement:
    generation: int
    record: dict[str, Any] | None
    status: str
    error: str | None
    exited_at: float | None = None


def role_command(role: str, *arguments: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, role, *arguments]
    return [sys.executable, "-m", "vastarmorai_service_manager", role, *arguments]


def logged_llama_arguments(argv: list[str]) -> list[str]:
    display = argv.copy()
    for index, argument in enumerate(argv):
        flag, sep, _ = argument.partition("=")
        if flag.replace("_", "-") == "--api-key":
            if sep:
                display[index] = flag + "=<redacted>"
            elif index + 1 < len(display):
                display[index + 1] = "<redacted>"
    return display


def port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def reserve_listener(host: str, port: int, label: str) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen()
        return listener
    except OSError as exc:
        listener.close()
        raise RuntimeError(f"{label}固定端口 {host}:{port} 已被占用") from exc


def read_http(url: str, timeout: float = 2.0) -> tuple[int, bytes]:
    # Loopback readiness must not inherit a machine's internet proxy settings.
    request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=timeout
    ) as response:
        return response.status, response.read(16 * 1024 * 1024)


def live_records(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    alive: list[dict[str, Any]] = []
    for record in runtime.get("processes", {}).values():
        alive.extend(processes.all_alive(record))
        if record.get("identityUncertain") or record.get("unverifiedGroupPids"):
            alive.append(record)
    supervisor = runtime.get("supervisor")
    if supervisor and processes.identity_state(supervisor) != "dead":
        alive.append(supervisor)
    return alive


def cleanup_runtime_files(root: Path, runtime: dict[str, Any]) -> None:
    run_id = str(runtime.get("runId", ""))
    if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
        return
    # A previously valid state root can be redirected while a service is running.
    directory = checked_path(root / run_id)
    from .admin_setup import CODE_NAME, STAGING_NAME
    from .providers import is_service_id

    for name in (CODE_NAME, STAGING_NAME, "models.ini", "gateway.json", "gateway.stop", "gateway.closed", "gateway.ready",
                 "gateway.accepted", "gateway.failed", "gateway.quit", "materials-import-stop.json",
                 "mcp-routes.json", "mcp-routes.ack.json", "materials-embedding.json", "materials-embedding.ini"):
        checked_path(directory / name).unlink(missing_ok=True)
    for path in checked_path(directory).glob("materials-embedding-*.key"):
        if re.fullmatch(r"materials-embedding-[a-f0-9]{16}\.key", path.name):
            checked_path(path).unlink(missing_ok=True)
    for path in (directory / "llama-cache", *directory.glob("embedding-cache-*")):
        if re.fullmatch(r"llama-cache|embedding-cache-[a-f0-9]{16}", path.name):
            try:
                checked_path(path).rmdir()
            except OSError:
                pass  # Preserve unknown cache contents.
    for suffix in (".config.json", ".runtime.json"):
        for path in checked_path(directory).glob(f"*{suffix}"):
            if is_service_id(path.name.removesuffix(suffix)):
                checked_path(path).unlink(missing_ok=True)
    try:
        checked_path(directory).rmdir()
    except OSError:
        pass  # Unknown files remain in their run directory.


def tree_stopped(record: dict[str, Any]) -> bool:
    return (not processes.all_alive(record) and not record.get("identityUncertain")
            and not record.get("unverifiedGroupPids"))


def _recover_tasks(root: Path, runtime: dict[str, Any]) -> None:
    from .taskflow import retire_dead_run

    config = runtime.get("configPath")
    if not config or "interruptedTasks" in runtime:
        return
    if state.state_dir(config) != root:
        raise RuntimeError("无法核验遗留聊天任务的配置归属")
    database = state.data_dir(config) / "analytics.sqlite3"
    runtime["interruptedTasks"] = retire_dead_run(database, runtime["runId"])


def stop_orphaned(root: Path, runtime: dict[str, Any], *, locked: bool = False) -> bool:
    """Called only when the recorded supervisor is no longer alive."""
    if not locked:
        with state.LauncherLock(root):
            current = state.read_state(root)
            if current is None or current.get("runId") != runtime.get("runId"):
                return True
            return stop_orphaned(root, current, locked=True)
    if processes.identity_state(runtime.get("supervisor")) != "dead" or lifecycle_gate.maintenance_pending():
        # Orphan cleanup cannot prove the last writes landed. Require an explicit
        # recovery outside the maintenance transaction before retrying the update.
        return False
    records = list(runtime.get("processes", {}).values())
    for record in reversed(records):
        processes.terminate_owned(record)
    if not all(tree_stopped(record) for record in records):
        runtime["status"] = "cleanup_failed"
        state.write_state(root, runtime)
        return False
    try:
        _recover_tasks(root, runtime)
    except (RuntimeError, OSError, ValueError) as exc:
        runtime.update(status="cleanup_failed", taskRecoveryError=str(exc))
        state.write_state(root, runtime)
        return False
    if runtime.get("exitCode") and runtime.get("status") == "cleanup_failed":
        runtime["supervisorExitCode"] = runtime["exitCode"]
    if runtime.get("status") in {"running", "degraded", "stopping"}:
        runtime.setdefault("cleanupError", "监管器退出前未确认写入完成，已回收遗留进程")
    runtime["status"] = "failed" if runtime.get("error") else "stopped"
    runtime["exitCode"] = int(runtime["status"] == "failed")
    runtime["stoppedAt"] = datetime.now(timezone.utc).isoformat()
    cleanup_runtime_files(root, runtime)
    state.finish_state(root, runtime, locked=True)
    lifecycle_gate.retire(runtime["runId"])
    return True


class Supervisor:
    def __init__(
        self, config: Any, run_id: str | None = None, *, startup_deadline: float | None = None,
    ):
        from .config import startup_timeout
        from .logging_utils import create_role_logger

        self.config = config
        self.root = state.state_dir(config.path)
        self.run_id = run_id or uuid.uuid4().hex
        self._live_key = secrets.token_hex(32)
        self.knowledge_keys: dict[str, str] = {}
        self.directory = self.root / self.run_id
        self.stop_event = threading.Event()
        self.children: list[processes.ManagedProcess] = []
        self.jobs: dict[str, processes.WindowsJob] = {}
        self.gateway_reservation: socket.socket | None = None
        self.admin_reservation: socket.socket | None = None
        self.admin = None
        self.preparation = None
        self.gateway_commit = None
        self.sampler = None
        self._allow_live = False
        self.cpu_partition: model_cpu.Partition | None = None
        self.resources = None
        self.materials_sync = None
        self.database_readers: set[str] = set()
        self.store = None
        self.route_generation = 0
        self.retirements: dict[str, Retirement] = {}
        self.recovery = McpRecovery(self)
        self.next_reconcile = 0.0
        self.mcp_owners: dict[str, dict[str, Any]] = {}
        self.routes_file = self.directory / "mcp-routes.json"
        self.ack_file = self.directory / "mcp-routes.ack.json"
        self.commands: queue.Queue = queue.Queue(maxsize=32)
        self.commands_lock = threading.Lock()
        self.accepting_commands = False
        self.instance_states = {
            service["id"]: {
                "status": "stopped", "port": None, "effectiveSettings": None,
                "lastAction": None, "error": None, "restarts": 0,
            }
            for service in config.raw["mcpServers"]
        }
        self.snapshot = copy.deepcopy(self.instance_states)
        self.loggers: dict[str, logging.Logger] = {}
        self.runtime: dict[str, Any] = {
            "runId": self.run_id,
            "status": "starting",
            "configPath": str(config.path),
            "startedAt": datetime.now(timezone.utc).isoformat(),
            "logDirectory": str(config.log_dir / self.run_id),
            "supervisor": processes.identity(os.getpid(), "supervisor"),
            "processes": {},
            "endpoints": {},
            "services": self.instance_states,
        }
        self.poll = config.raw["startup"]["pollIntervalMilliseconds"] / 1000
        self.logger_factory = create_role_logger
        self.last_persist = 0.0
        self.startup_deadline = (
            startup_deadline if startup_deadline is not None
            else time.monotonic() + startup_timeout(config.raw)
        )

    def log(self, role: str) -> logging.Logger:
        if role not in self.loggers:
            self.loggers[role] = self.logger_factory(
                self.config.log_dir, self.run_id, role, self.config.raw["logging"]
            )
        return self.loggers[role]

    def persist(self, force: bool = False) -> None:
        if not force and time.monotonic() - self.last_persist < 0.5:
            return
        self.refresh_snapshot()
        for role, record in self.runtime["processes"].items():
            processes.refresh_owned(record)
            job = self.jobs.get(role)
            if os.name != "nt" or job is None:
                continue
            known = {item["pid"] for item in [record, *record.get("ownedProcesses", [])]
                     if processes.is_alive(item)}
            for pid in set(job.pids()) - known:
                try:
                    item = processes.identity(pid, role + "-job-child")
                except (processes.psutil.Error, OSError):
                    continue
                if pid in job.pids():
                    record.setdefault("ownedProcesses", []).append(item)
        if force or not state.matches_state(self.root, self.runtime):
            state.write_state(self.root, self.runtime)
        self.last_persist = time.monotonic()

    def poll_preparation(self) -> None:
        if not self.preparation:
            return
        if not self.preparation.ready:
            self.preparation.poll(self.prepare_maintenance)
            return
        # Submission and reopening admission are mutually exclusive. A submitted
        # command belongs to the supervisor even if its helper has already exited.
        with state.LauncherLock(self.root):
            if not state.stop_requested(self.root, self.run_id):
                self.preparation.poll(self.prepare_maintenance)

    def check_stop(self) -> None:
        request = state.stop_request(self.root, self.run_id)
        if request and request != {"runId": self.run_id}:
            if (self.preparation and self.preparation.ready and self.preparation.request
                    and request == {**self.preparation.request, "maintenance": True}):
                if self.commit_gateway_stop():
                    raise StopRequested
                return
            # Never reinterpret a late, stale or malformed maintenance command as
            # an unconditional stop, including while publishing an MCP route.
            with state.LauncherLock(self.root):
                if state.stop_request(self.root, self.run_id) == request:
                    self.runtime["stopError"] = "维护停机与已确认的排空事务不匹配，未停止服务"
                    self.persist(force=True)
                    checked_path(self.root / "stop-request.json").unlink(missing_ok=True)
            return
        if request or self.stop_event.is_set():
            if not self.preparation or not lifecycle_gate.maintenance_pending():
                raise StopRequested

    def checkpoint(self) -> None:
        self.check_stop()
        if self.recovery.starting:
            self.recovery.check_wait()
        if self.runtime["status"] == "starting" and time.monotonic() >= self.startup_deadline:
            raise RuntimeError("服务启动总等待时间已耗尽")
        for child in self.children.copy():
            role = child.record["name"]
            # Optional embeddings are private. Their worker revokes the descriptor
            # and queues retirement before it can request another generation.
            if role in self.runtime["endpoints"] and child.process.poll() is not None:
                message = f"{role} 意外退出，退出码 {child.process.returncode}"
                if role not in self.instance_states:
                    raise RuntimeError(message)
                if self.runtime["processes"].get(role) is not child.record:
                    # An exit from an older generation must not retire a new route.
                    continue
                try:
                    self.stop_instance(role, final_status="failed", error=message, unexpected=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.instance_states[role].update(status="failed", error=f"{message}，{exc}")
                self.log("supervisor").error(message)
        self.reconcile_retirements()
        if not self.preparation or not self.preparation.request:
            self.persist()

    def stage_deadline(self, timeout: float) -> float:
        deadline = time.monotonic() + timeout
        return min(deadline, self.startup_deadline) if self.runtime["status"] == "starting" else deadline

    def spawn(self, role: str, argv: list[str], cwd: Path, *,
              embedding_cache: Path | None = None) -> processes.ManagedProcess:
        self.checkpoint()
        logger = self.log(role)
        external = role in ("llama", "embedding")

        child_pid = 0

        def record_created(record: dict[str, Any]) -> None:
            nonlocal child_pid
            child_pid = record["pid"]
            self.runtime["processes"][role] = record
            self.persist(force=True)

        if role in self.jobs:
            raise RuntimeError(f"{role} 的上一进程仍待回收")
        environment = home_environment(os.environ.copy(), internal=not external)
        job = self.jobs[role] = processes.WindowsJob()
        if role == "gateway":
            environment["VASTARMORAI_SESSION_LIVE_KEY"] = self._live_key
        else:
            environment.pop("VASTARMORAI_SESSION_LIVE_KEY", None)
        environment.pop("VASTARMORAI_KNOWLEDGE_PEER", None)
        if not external and "--builtin-materials" in argv:
            from .materials_sync.knowledge_verify import issue_peer

            environment["VASTARMORAI_KNOWLEDGE_PEER"] = issue_peer(self, role)
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONUTF8"] = "1"
        environment["VASTARMORAI_LOG_LEVEL"] = self.config.raw["logging"]["level"]
        if role == "embedding":
            from .materials_sync.embedding_model import clean_environment

            environment = clean_environment(environment)
            if embedding_cache is None or embedding_cache.parent != self.directory:
                raise ValueError("缺少本次嵌入进程的私有缓存目录")
            environment["LLAMA_CACHE"] = str(checked_path(embedding_cache))
        if role == "llama":
            from .resource_capability import allow_at_launch

            # The router also discovers cached models even without --models-dir.
            cache = checked_path(self.directory / "llama-cache")
            cache.mkdir(mode=0o700, exist_ok=True)
            environment["LLAMA_CACHE"] = str(cache)
            for key in (
                "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO",
                "LLAMA_ARG_DOCKER_REPO", "LLAMA_ARG_HOST", "LLAMA_ARG_PORT",
                "LLAMA_ARG_MODELS_DIR", "LLAMA_ARG_MODELS_PRESET", "LLAMA_ARG_API_PREFIX",
                "LLAMA_ARG_STATIC_PATH", "LLAMA_ARG_UI", "LLAMA_ARG_NO_UI",
                "LLAMA_ARG_UI_MCP_PROXY", "LLAMA_ARG_NO_UI_MCP_PROXY",
                "LLAMA_ARG_AGENT", "LLAMA_ARG_NO_AGENT",
            ):
                environment.pop(key, None)
            self._allow_live = allow_at_launch(environment)
            if not self._allow_live:
                self.cpu_partition = None
        if getattr(sys, "frozen", False):
            environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        dll_directory: str | None = None
        if external and getattr(sys, "frozen", False):
            bundled_root = Path(sys._MEIPASS).resolve()
            kept_paths = []
            for item in environment.get("PATH", "").split(os.pathsep):
                try:
                    if item and Path(item).resolve().is_relative_to(bundled_root):
                        continue
                except (ValueError, OSError):
                    pass
                kept_paths.append(item)
            environment["PATH"] = os.pathsep.join(kept_paths)
            if os.name == "nt":
                import ctypes

                buffer = ctypes.create_unicode_buffer(32768)
                ctypes.windll.kernel32.GetDllDirectoryW(len(buffer), buffer)
                dll_directory = buffer.value
                ctypes.windll.kernel32.SetDllDirectoryW(None)
            else:
                original = environment.get("LD_LIBRARY_PATH_ORIG")
                if original is None:
                    environment.pop("LD_LIBRARY_PATH", None)
                else:
                    environment["LD_LIBRARY_PATH"] = original
        def launch(cpus=()):
            args, env = argv, environment
            if cpus:
                args = [*argv, "--threads", str(threads)]
                env = dict(environment, HSA_OVERRIDE_CPU_AFFINITY_DEBUG="0")
            logger.info("启动 argv=%s cwd=%s", logged_llama_arguments(args) if external else args, cwd)
            return processes.spawn_owned(
                args, name=role, cwd=cwd, job=job, on_created=record_created,
                on_output=lambda stream, line: capture_child_output(
                    logger, child_pid, role, stream, line,
                ),
                env=env, cpus=cpus,
            )

        try:
            cpus = model_cpu.assigned(self, role) if external else ()
            threads = len(self.cpu_partition.cores(role)) if cpus else 0
            try:
                child = launch(cpus)
            except processes.AffinityUnavailable as exc:
                # No child exists yet. Once chat is running, never silently start
                # an unrestricted embedding worker under a partitioned binding.
                if role != "llama" or not cpus:
                    raise
                logger.warning("无法设置模型 CPU 分配，沿用原线程设置：%s", exc)
                self.cpu_partition = None
                child = launch()
            else:
                if cpus:
                    logger.info("模型 CPU 分配 %s threads=%d cpus=%s", role, threads, cpus)
        finally:
            if dll_directory is not None:
                import ctypes

                ctypes.windll.kernel32.SetDllDirectoryW(dll_directory or None)
        self.children.append(child)
        self.persist(force=True)
        return child

    def wait_health(
        self, child: processes.ManagedProcess, url: str, port: int, timeout: float,
        *, allow_port_retry: bool = False, expected_pid: int | None = None,
    ) -> bool:
        deadline = self.stage_deadline(timeout)
        timed_out = False
        responded = False
        while time.monotonic() < deadline:
            self.checkpoint()
            timed_out = False
            ownership = processes.listener_ownership("127.0.0.1", port, child.record, expected_pid=expected_pid)
            if ownership == "foreign":
                if allow_port_retry:
                    return False
                raise RuntimeError(f"端口 {port} 被其他进程占用")
            if child.process.poll() is not None:
                raise StartupUnavailable(f"{child.record['name']} 在就绪前退出，退出码 {child.process.returncode}")
            if ownership == "owned":
                try:
                    status, _ = read_http(url, min(2.0, max(0.1, deadline - time.monotonic())))
                    responded = True
                    if 200 <= status < 300 and processes.listener_ownership(
                        "127.0.0.1", port, child.record, expected_pid=expected_pid
                    ) == "owned" and processes.is_alive(child.record):
                        return True
                except urllib.error.HTTPError:
                    # An empty or unreadable index can return 503 before a later timeout.
                    responded = True
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    timed_out = isinstance(getattr(exc, "reason", exc), TimeoutError)
            self.stop_event.wait(min(self.poll, max(0, deadline - time.monotonic())))
        if timed_out and not responded and expected_pid is not None and self.recovery.starting == child.record["name"]:
            raise ReadinessTimeout(f"等待服务就绪超时：{url}")
        raise StartupUnavailable(f"等待服务就绪超时：{url}")

    def candidate_ports(self, preferred: int, limit: int):
        protected = {self.config.raw["llamaServer"]["preferredPort"]}
        protected.update(service["preferredPort"] for service in self.config.raw["mcpServers"]
                         if service.get("enabled", True))
        protected.discard(preferred)
        for port in range(preferred, min(65536, preferred + limit)):
            if port not in protected and port_available("127.0.0.1", port):
                yield port

    def start_mcp(self, service: dict[str, Any]) -> str:
        service_id = service["id"]
        from .materials_sync.runtime import create_scheduler, is_builtin

        builtin = is_builtin(self.config.path, service)
        if builtin and self.materials_sync is None:
            try:
                self.materials_sync = create_scheduler(self)
                if self.preparation:
                    self.materials_sync.start(self.preparation.writes)
            except StopRequested:
                raise
            except Exception as exc:
                raise RuntimeError(f"无法初始化内置资料库：{exc}") from exc
        extra = ["--builtin-materials", *self.materials_sync.embedding.arguments()] if builtin else []
        child_config = self.config.mcp_config(service, validate_files=not builtin)
        config_path = self.directory / f"{service_id}.config.json"
        runtime_path = self.directory / f"{service_id}.runtime.json"
        timeout = self.config.raw["startup"]["mcpReadyTimeoutSeconds"]
        deadline = self.stage_deadline(timeout)
        for candidate in self.candidate_ports(service["preferredPort"], service["portSearchLimit"]):
            if time.monotonic() >= deadline:
                break
            child_config["server"].update(preferredPort=candidate, portSearchLimit=1)
            state.write_json(config_path, child_config)
            checked_path(runtime_path).unlink(missing_ok=True)
            if self.recovery.starting == service_id:
                self.check_stop()
                self.recovery.check_wait()
            child = self.spawn(service_id, role_command(
                "_mcp", "--service-id", service_id, "--type", service["type"],
                "--run-directory", str(self.directory), *extra,
            ), state.application_root())
            try:
                url = self.wait_mcp(service_id, child, runtime_path, candidate, deadline)
                if builtin:
                    self.database_readers.add(service_id)
                return url
            except RuntimeError:
                if self.recovery.starting == service_id:
                    # A recovery attempt may launch at most one child.
                    raise
                if processes.listener_ownership("127.0.0.1", candidate, child.record) != "foreign":
                    raise
                self.release_child(service_id)
        raise StartupUnavailable(f"{service_id} 内部端口搜索范围已用尽")

    def wait_mcp(self, service_id: str, child: processes.ManagedProcess,
                 runtime_path: Path, candidate: int, deadline: float) -> str:
        while time.monotonic() < deadline:
            self.checkpoint()
            if child.process.poll() is not None:
                raise StartupUnavailable(f"{service_id} 在生成运行信息前退出，退出码 {child.process.returncode}")
            published = published_runtime_path(runtime_path)
            if published is not None:
                discovery = state.read_json(published)
                if discovery is not None:
                    break
            self.stop_event.wait(min(self.poll, max(0, deadline - time.monotonic())))
        else:
            raise StartupUnavailable(f"等待 {service_id} 运行信息超时")
        port = discovery.get("port")
        pid = discovery.get("pid")
        if (discovery.get("serviceId") != service_id or type(pid) is not int
                or type(port) is not int or port != candidate):
            raise RuntimeError(f"{service_id} 的运行信息与配置不匹配")
        # On Windows a venv launcher can own a separate interpreter process.
        # Require that this exact listener belongs to the verified child tree.
        base_url = f"http://127.0.0.1:{port}"
        try:
            owner = processes.identity(pid)
        except (processes.psutil.Error, OSError) as exc:
            raise RuntimeError(f"{service_id} 的监听进程无法验证") from exc
        try:
            self.wait_health(child, base_url + "/health", port, max(0, deadline - time.monotonic()), expected_pid=pid)
        except ReadinessTimeout:
            # The next outer frame releases the child and its ownership evidence.
            if self.runtime["processes"].get(service_id) is not child.record:
                raise RuntimeError(f"{service_id} 的进程归属记录已变化") from None
            self.recovery.verify_replacement(base_url, owner)
            raise
        if not processes.is_alive(owner):
            raise RuntimeError(f"{service_id} 的监听进程在就绪检查期间退出")
        self.mcp_owners[service_id] = {"pid": pid, "createTime": owner["createTime"]}
        return base_url + "/mcp"

    def release_child(self, role: str) -> None:
        record = self.runtime["processes"].get(role)
        if record:
            processes.terminate_owned(record)
        job = self.jobs.get(role)
        if job:
            if job.pids():
                job.terminate()
                deadline = time.monotonic() + 5
                while job.pids() and time.monotonic() < deadline:
                    self.stop_event.wait(0.05)
                if job.pids():
                    raise RuntimeError(f"{role} 的进程树未完全停止")
        if record and not tree_stopped(record):
            raise RuntimeError(f"{role} 的进程树未完全停止，保留归属记录")
        if job:
            job.close()
            self.jobs.pop(role)
        for child in self.children.copy():
            if child.record["name"] == role:
                child.join_output()
                self.children.remove(child)
        self.runtime["processes"].pop(role, None)
        self.mcp_owners.pop(role, None)
        self.knowledge_keys.pop(role, None)

    def expected_materials(self) -> list[str]:
        return [service["id"] for service in self.config.raw["mcpServers"]
                if service["type"] == "materials" and service.get("enabled", True)]

    def write_routes(self) -> None:
        urls = {name: url for name, url in self.runtime["endpoints"].items()
                if name in self.instance_states}
        owners = {name: self.mcp_owners[name] for name in urls}
        state.write_json(self.routes_file, {
            "generation": self.route_generation, "mcpUrls": urls, "mcpOwners": owners,
            "expectedMaterials": self.expected_materials(),
            "databaseReaders": sorted(self.database_readers.intersection(urls)),
        })

    def publish_routes(self) -> None:
        recovering = self.recovery.starting in self.runtime["endpoints"]
        if recovering:
            self.recovery.check_wait()
        self.route_generation += 1
        self.write_routes()
        if "gateway" not in self.runtime["processes"]:
            return
        deadline = self.stage_deadline(self.config.raw["startup"]["gatewayReadyTimeoutSeconds"])
        while time.monotonic() < deadline:
            self.check_stop()
            if recovering:
                self.recovery.check_wait()
            if not processes.is_alive(self.runtime["processes"]["gateway"]):
                raise RuntimeError("网关意外退出")
            ack = state.read_json(self.ack_file)
            if ack and type(ack.get("generation")) is int and ack["generation"] == self.route_generation:
                return
            self.stop_event.wait(min(self.poll, 0.05))
        raise RuntimeError("网关未确认路由变更")

    def start_instance(self, service: dict[str, Any]) -> None:
        name = service["id"]
        status = self.instance_states[name]
        status.update(status="starting", error=None)
        self.refresh_snapshot()
        try:
            url = self.start_mcp(service)
            self.recovery.verify_replacement(url)
        except (OSError, ValueError, RuntimeError, processes.psutil.Error) as exc:
            status.update(status="failed", error=str(exc), port=None, effectiveSettings=None)
            self.database_readers.discard(name)
            self.release_child(name)
            if isinstance(exc, processes.psutil.Error):
                raise RuntimeError(f"{name} 无法确认启动进程归属") from exc
            raise
        self.runtime["endpoints"][name] = url
        try:
            self.publish_routes()
        except (OSError, RuntimeError, ValueError) as exc:
            # Publication can have reached the gateway before its acknowledgement.
            # Withdraw a newer generation and wait for it before killing this process.
            self.stop_instance(name, final_status="failed", error=str(exc))
            raise
        status.update(status="running", port=urllib.parse.urlsplit(url).port,
                      effectiveSettings=copy.deepcopy(service["settings"]))
        if name in self.database_readers:
            self.materials_sync.set_available(True)

    def stop_instance(self, name: str, *, final_status: str = "stopped", error: str | None = None,
                      unexpected: bool = False) -> None:
        exited_at = time.monotonic() if unexpected else None
        status = self.instance_states[name]
        status["status"] = "stopping"
        if name in self.database_readers:
            self.database_readers.remove(name)
            self.materials_sync.set_available(bool(self.database_readers))
        self.refresh_snapshot()
        self.runtime["endpoints"].pop(name, None)
        self.retirements[name] = Retirement(self.route_generation + 1,
                                            self.runtime["processes"].get(name), final_status, error, exited_at)
        self.publish_routes()
        self.finish_retirement(name)

    def finish_retirement(self, name: str) -> None:
        retirement = self.retirements[name]
        if (name not in self.runtime["endpoints"]
                and self.runtime["processes"].get(name) is retirement.record):
            self.release_child(name)
            self.instance_states[name].update(status=retirement.status, port=None,
                                              error=retirement.error, effectiveSettings=None)
            if retirement.exited_at is not None and retirement.record and retirement.error:
                self.recovery.schedule(name, retirement.error, exited_at=retirement.exited_at)
        del self.retirements[name]

    def reconcile_retirements(self) -> None:
        if not self.retirements or time.monotonic() < self.next_reconcile:
            return
        self.next_reconcile = time.monotonic() + 0.5
        try:
            snapshot = state.read_json(self.routes_file)
            if not snapshot or snapshot.get("generation") != self.route_generation:
                self.write_routes()
            ack = state.read_json(self.ack_file)
            generation = ack.get("generation") if ack else None
            if type(generation) is not int or generation > self.route_generation:
                return
            for name, item in self.retirements.copy().items():
                if generation >= item.generation:
                    try:
                        self.finish_retirement(name)
                    except (OSError, RuntimeError) as exc:
                        self.instance_states[name].update(status="failed", error=str(exc))
        except (OSError, ValueError, RuntimeError) as exc:
            self.log("supervisor").warning("等候网关撤回确认或进程回收：%s", exc)

    def admin_snapshot(self) -> dict[str, dict[str, Any]]:
        with self.commands_lock:
            return copy.deepcopy(self.snapshot)

    def resource_snapshot(self, cursor: str | None = None) -> dict:
        if self.resources is None:
            raise RuntimeError("资源采集尚未就绪")
        report = self.resources.snapshot(cursor)
        scheduler = self.materials_sync
        if scheduler is None or report["stale"]:
            return report

        # These are live scheduling decisions, separate from the native slot
        # samples and their persisted history. Never publish per-request data.
        fields = ("parallelForeground", "parallelForegroundWaiting", "parallelBudget", "parallelLimit",
                  "parallelTarget", "parallelActive", "parallelBatch", "parallelReasonCode", "parallelReason")
        scheduling = {}
        if scheduler.vision:
            name, progress = scheduler.vision.scheduling()
            if name:
                main_fields = (*fields, "candidates", "compatible", "preparedWidth", "width", "waiting",
                               "parallelSubmitted")
                scheduling[f"main:{name}"] = {key: progress[key] for key in main_fields if key in progress}
        index = scheduler.embedding.snapshot()
        if joint := index.get("jointProgress"):
            report["jointProgress"] = {key: joint[key] for key in ("mode", "vision", "embedding", "reason")
                                       if key in joint}
        if index.get("embeddingModel") and (progress := index.get("embeddingProgress")):
            scheduling["embedding:" + index["embeddingModel"]] = {
                key: progress[key] for key in fields if key in progress
            }
        if scheduling:
            report["scheduling"] = scheduling
        return report

    def resource_settings(self) -> dict:
        if self.resources is None:
            raise RuntimeError("资源采集尚未就绪")
        return self.resources.settings()

    def save_resource_settings(self, body: dict) -> dict:
        if self.resources is None:
            raise RuntimeError("资源采集尚未就绪")
        return self.resources.save_settings(body)

    def _resource_services(self) -> list[dict]:
        with self.commands_lock:
            return [{"id": name, "status": row["status"], "restarts": row.get("restarts", 0)}
                    for name, row in self.snapshot.items()]

    def _resource_models(self) -> list[dict]:
        # The main router and embedding worker can publish the same model ID.
        models = [{**row, "role": "main"} for row in self.sampler.resource_models()]
        if self.materials_sync is not None:
            if embedding := self.materials_sync.embedding.resource_model():
                models.append({**embedding, "role": "embedding"})
        return models

    def refresh_snapshot(self) -> None:
        with self.commands_lock:
            self.snapshot = {
                service["id"]: copy.deepcopy({
                    **{key: service[key] for key in ("id", "type", "preferredPort", "settings")},
                    "enabled": service.get("enabled", True),
                    **self.instance_states[service["id"]],
                })
                for service in self.config.raw["mcpServers"]
            }

    def admin_command(self, action: str, service_id: str, payload: dict[str, Any]) -> Any:
        future: Future[Any] = Future()
        with self.commands_lock:
            if not self.accepting_commands or lifecycle_gate.maintenance_pending():
                raise RuntimeError("管理服务尚未就绪或正在停止")
            try:
                self.commands.put_nowait((future, action, service_id, payload))
                self.recovery.command_queued(service_id)
            except queue.Full as exc:
                raise RuntimeError("管理操作队列已满") from exc
        try:
            return future.result(timeout=30)
        except TimeoutError:
            # Never execute a stale, timed-out command. Once started, report its actual outcome.
            if future.cancel():
                raise RuntimeError("等待管理操作超时") from None
            return future.result()

    def process_command(self) -> None:
        try:
            future, action, service_id, payload = self.commands.get(timeout=min(self.poll, 0.25))
        except queue.Empty:
            return
        if not future.set_running_or_notify_cancel():
            return
        try:
            if action == "_materials" and not service_id:
                from .materials_sync.runtime import publication_command

                result = publication_command(self, payload)
            elif action == "_embedding" and not service_id:
                result = self.materials_sync.embedding.command(payload)
            else:
                result = self.change_instance(action, service_id, payload)
        except StopRequested:
            future.set_exception(RuntimeError("服务正在停止"))
            raise
        except Exception as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    def change_instance(self, action: str, name: str, payload: dict) -> None:
        from .config import load_config, validate_configuration

        if name not in self.instance_states:
            if any(item["id"] == name for item in validate_configuration(self.config.path)["mcpServers"]):
                raise RuntimeError("新增实例在整套服务重启后可用")
            raise KeyError("未知服务")
        running_config = {item["id"]: item for item in self.config.raw["mcpServers"]}
        expected_type = running_config[name]["type"]
        if action == "settings":
            affected = self.store.apply(name, payload["revision"], payload["settings"],
                                        payload.get("key", ""), expected_type=expected_type)
        elif action in {"start", "stop", "restart"}:
            try:
                self.store.set_enabled(name, action != "stop", expected_type=expected_type)
            except ValueError:
                # A deleted instance is already disabled on disk and may still own a live tree.
                if action != "stop" or any(item["id"] == name for item in
                                           validate_configuration(self.config.path)["mcpServers"]):
                    raise
            affected = [name]
        else:
            raise ValueError("未知管理操作")
        updated = load_config(self.config.path, validate_files=False, validate_mcp_files=False)
        new_services = {item["id"]: item for item in updated.raw["mcpServers"]}
        replaced = {identity for identity in running_config.keys() & new_services.keys()
                    if running_config[identity]["type"] != new_services[identity]["type"]}
        if name not in new_services and action != "stop":
            raise RuntimeError("实例已从配置移除")
        if name in replaced and action != "stop":
            raise RuntimeError("实例类型已修改，请重启整套服务")
        if action != "stop":
            affected = [identity for identity in affected if identity in new_services and identity not in replaced]
        if (action == "settings" and name not in affected and name in self.runtime["endpoints"]
                and name in new_services
                and self.instance_states[name]["effectiveSettings"] != new_services[name]["settings"]):
            # The operator can edit the file directly while this child keeps its launch settings.
            affected.append(name)
        # The launch-time topology stays fixed; edits of instance settings and enabled
        # are the only hot-reloadable fields.
        previous_materials = self.expected_materials()
        previous_generation = self.route_generation
        for identity in set(affected) | {name}:
            if identity in running_config and identity in new_services and identity not in replaced:
                desired = new_services[identity]
                running_config[identity].update(enabled=desired["enabled"], settings=desired["settings"])
        if action == "stop" and (name not in new_services or name in replaced):
            running_config[name]["enabled"] = False
        failures = []
        for identity in affected:
            if identity not in self.instance_states:
                continue
            status = self.instance_states[identity]
            was_running = identity in self.runtime["endpoints"]
            self.recovery.operator_action(identity, action)
            status["lastAction"] = action
            if action == "settings" and not was_running:
                if status["status"] != "failed" or not running_config[identity]["enabled"]:
                    continue
            try:
                if action == "start" and was_running and status["status"] == "running":
                    continue
                if identity in self.jobs or was_running or action == "stop":
                    self.stop_instance(identity)
                if action != "stop":
                    self.start_instance(running_config[identity])
            except (RuntimeError, OSError, ValueError) as exc:
                status.update(status="stopping" if identity in self.retirements else "failed", error=str(exc))
                if identity in self.retirements and action != "stop":
                    self.retirements[identity].status = "failed"
                    self.retirements[identity].error = str(exc)
                failures.append(identity)
        # Enabling a stopped instance can fail before there is an endpoint to publish.
        if self.route_generation == previous_generation and self.expected_materials() != previous_materials:
            self.publish_routes()
        self.persist(force=True)
        if failures:
            raise RuntimeError("以下服务操作失败：" + "、".join(failures))

    def start_services(self) -> None:
        from .admin import create_admin_app
        from .admin_listener import AdminListener
        from .admin_logs import RunLogs
        from .admin_settings import AdminSettings
        from .analytics import UsageSampler
        from .config import has_legacy_proxy_flags
        from .resource_monitor import ResourceMonitor
        from .resource_requests import recent_requests
        from .session_live_ipc import LivePeer

        raw = self.config.raw
        if has_legacy_proxy_flags(raw["llamaServer"]["arguments"]):
            self.log("supervisor").warning("已忽略旧版代理开关，请改用 gateway.enableCorsProxy")
        startup = raw["startup"]
        gateway = raw["gateway"]
        admin_port = raw["admin"]["port"]
        self.gateway_reservation = reserve_listener(gateway["host"], gateway["port"], "网关")
        self.admin_reservation = reserve_listener("127.0.0.1", admin_port, "管理服务")
        checked_path(self.directory).mkdir(parents=True, exist_ok=False, mode=0o700)
        preset = self.directory / "models.ini"
        with checked_path(preset).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(self.config.render_preset())
        gateway_config = self.directory / "gateway.json"
        self.store = AdminSettings(self.config.path)
        for service in raw["mcpServers"]:
            if service.get("enabled", True):
                try:
                    self.start_instance(service)
                except (ValueError, OSError, RuntimeError) as exc:
                    self.log("supervisor").error("%s 启动失败：%s", service["id"], exc)
        self.publish_routes()
        data = state.data_dir(self.config.path)
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        usage_path = data / "analytics.sqlite3"
        state.write_json(gateway_config, {
            **self.config.gateway_config(), "mcpUrls": dict(self.runtime["endpoints"]),
            "routeFile": str(self.routes_file), "routeAckFile": str(self.ack_file),
            "usageDb": str(usage_path), "adminPort": admin_port,
        })
        llama_url = None
        if self.database_readers:
            self.cpu_partition = model_cpu.select(self.config, preset, home_environment(os.environ.copy(), internal=False))
        first_port = raw["llamaServer"]["preferredPort"]
        for port in self.candidate_ports(first_port, startup["llamaPortSearchLimit"]):
            self.checkpoint()
            child = self.spawn("llama", self.config.llama_argv(port, preset),
                               self.config.executable.parent)
            candidate = f"http://127.0.0.1:{port}"
            try:
                ready = self.wait_health(child, candidate + "/health", port,
                                         startup["llamaReadyTimeoutSeconds"], allow_port_retry=True)
            except RuntimeError:
                if processes.listener_ownership("127.0.0.1", port, child.record) != "foreign":
                    raise
                ready = False
            if ready:
                llama_url = candidate
                break
            self.release_child("llama")
            self.persist(force=True)
            self.log("supervisor").warning("llama 端口 %s 被抢占，尝试下一端口", port)
        if llama_url is None:
            raise RuntimeError("llama 内部端口搜索范围已用尽")
        self.runtime["endpoints"]["llama"] = llama_url
        self.sampler = UsageSampler.for_path(
            usage_path, llama_url, self.runtime["processes"]["llama"], self.run_id,
            llama_args=raw["llamaServer"]["arguments"], llama_cwd=self.config.executable.parent,
            allow_live=self._allow_live,
            embedding=lambda: self.materials_sync.embedding if self.materials_sync is not None else None,
        )
        self.sampler.start()
        gateway_url = f"http://{gateway['host']}:{gateway['port']}"
        self.gateway_reservation.close()
        self.gateway_reservation = None
        gateway_child = self.spawn("gateway", role_command(
            "_gateway", "--config", str(gateway_config), "--llama-url", llama_url,
        ), state.application_root())
        self.wait_health(gateway_child, gateway_url + gateway["healthPath"], gateway["port"],
                         startup["gatewayReadyTimeoutSeconds"])
        self.checkpoint()
        root_timeout = min(
            startup["gatewayReadyTimeoutSeconds"], self.startup_deadline - time.monotonic(),
        )
        status, body = read_http(gateway_url + "/?vastarmorai-readiness=" + self.run_id,
                                 max(0.001, root_timeout))
        self.checkpoint()
        if not 200 <= status < 300 or body.count(b'id="vastarmorai-bootstrap"') != 1:
            raise RuntimeError("网关根页面未就绪，必须包含且仅包含一个 bootstrap 标记")
        self.runtime["endpoints"]["gateway"] = gateway_url
        self.runtime["endpoints"]["public"] = raw["publicUrl"]
        self.publish_routes()
        roles = list(self.instance_states)
        if raw.get("materialsSync", {}).get("hybrid"):
            roles.append("embedding")
        run_logs = RunLogs(self.config.log_dir, self.run_id, roles, raw["logging"]["backupCount"])
        peer = LivePeer(gateway["host"], gateway["port"], gateway_child.record, self._live_key)
        self.resources = ResourceMonitor(
            data, self.config.models_root, models=self._resource_models, services=self._resource_services,
            live=self.sampler.live,
            logger=self.log("supervisor"),
            requests=lambda: recent_requests(gateway["host"], gateway["port"], gateway_child.record, self._live_key),
        )
        self.resources.start()
        app = create_admin_app(self, self.config.path, data, admin_port, logs=run_logs, live_peer=peer,
                               run_directory=self.directory, effective_gateway=self.config.raw["gateway"])
        from .request_gate import Preparation

        self.preparation = Preparation(self.directory, app.state.writes, self.root / "maintenance-response.json")
        self.admin = AdminListener(app, self.admin_reservation)
        self.admin.start(startup["gatewayReadyTimeoutSeconds"])
        self.runtime["endpoints"]["admin"] = f"http://127.0.0.1:{admin_port}"
        self.runtime["status"] = "running"
        with self.commands_lock:
            self.accepting_commands = True
        if self.materials_sync is not None:
            self.materials_sync.start(app.state.writes)
        self.persist(force=True)
        message = f"服务已启动：{raw['publicUrl']}（本机 {gateway_url}/）"
        self.log("supervisor").info(message)
        print(message, flush=True)

    def prepare_maintenance(self, request: dict) -> bool:
        reply = state.read_json(self.directory / "gateway.ready")
        if not reply or any(reply.get(key) != request[key] for key in ("runId", "token")):
            return False
        if reply.get("status") != "ready":
            raise RuntimeError(reply.get("error") or "网关未确认写入完成")
        if self.sampler is not None and self.sampler.reopen:
            raise RuntimeError("Token 统计尚未完成持久化")
        if any(getattr(handler, "write_failed", False)
               for logger in self.loggers.values() for handler in logger.handlers):
            raise RuntimeError("日志写入失败")
        self.persist(force=True)
        return True

    def commit_gateway_stop(self, timeout: float = 35) -> bool:
        """Do not tear down any service until the gateway seals its final admission gate."""
        command = self.preparation.request.copy()
        accepted = self.directory / "gateway.accepted"
        failed = self.directory / "gateway.failed"
        state.write_json(self.directory / "gateway.stop", command)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if state.read_json(accepted) == command:
                self.runtime.pop("stopError", None)
                self.gateway_commit = command
                return True
            if state.read_json(failed) == command:
                break
            time.sleep(0.1)
        # A late acceptance and a timeout must never both win.
        with state.LauncherLock(self.root):
            if state.read_json(accepted) == command:
                self.runtime.pop("stopError", None)
                self.gateway_commit = command
                return True
            state.write_json(failed, command)
            self.preparation.ready = False
            self.stop_event.clear()
            self.runtime["stopError"] = "网关未确认排空，已取消停机，服务仍在运行"
            self.persist(force=True)
            if state.stop_requested(self.root, self.run_id):
                checked_path(self.root / "stop-request.json").unlink(missing_ok=True)
        return False

    def drain_gateway(self, *, timeout: float = 20) -> None:
        child = next(child for child in self.children if child.record["name"] == "gateway")
        try:
            code = child.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if self.gateway_commit is None:
                raise RuntimeError("网关未能按时退出，未确认写入完成") from exc
            raise RuntimeError("网关已确认排空，但未能按时退出，已中止维护") from exc
        reply = state.read_json(self.directory / "gateway.closed")
        if code or not reply:
            raise RuntimeError("网关未确认数据持久化")
        if self.gateway_commit is not None:
            if reply != self.gateway_commit:
                raise RuntimeError("网关未确认数据持久化")
        else:
            count = reply.get("interruptedTasks")
            if type(count) is not int or count < 0 or reply != {"runId": self.run_id, "interruptedTasks": count}:
                raise RuntimeError("网关返回的停机记录与当前运行不匹配")
            self.runtime["interruptedTasks"] = count

    def shutdown(self) -> bool:
        from .supervisor_shutdown import Shutdown

        with self.commands_lock:
            self.accepting_commands = False
            while not self.commands.empty():
                future, *_ = self.commands.get_nowait()
                if future.set_running_or_notify_cancel():
                    future.set_exception(RuntimeError("服务正在停止"))
        self.runtime["status"] = "stopping"
        maintaining = self.gateway_commit is not None or lifecycle_gate.maintenance_pending()
        cleanup = Shutdown(self, maintaining)
        cleanup.drain()
        cleanup.release()
        # Termination can time out just before exit. Decide from the final identities.
        cleaned = False
        with cleanup.step("无法确认进程已退出"):
            cleaned = (all(tree_stopped(record) for record in self.runtime["processes"].values())
                       and all(not job.pids() for job in self.jobs.values()))
        if cleaned and not maintaining and cleanup.failures:
            with cleanup.step("遗留聊天任务恢复失败"):
                _recover_tasks(self.root, self.runtime)
        if cleaned and self.sampler is not None:
            with cleanup.step("用量采集终止状态写入失败"):
                self.sampler.confirm_stopped()
        if any(getattr(handler, "write_failed", False)
               for logger in self.loggers.values() for handler in logger.handlers):
            cleanup.failures.append("日志写入失败")
        if cleanup.failures:
            self.runtime["cleanupError"] = "，".join(cleanup.failures)
            return False
        return cleaned

    def run(self) -> int:
        from .config import LauncherConfig, validate_configuration
        from .logging_utils import close_logger, prune_logs
        from .materials_sync.import_idle import poll_import_stop
        from .materials_sync.import_materials import recover_import_locked

        with state.LauncherLock(self.root):
            recover_import_locked(self.config.path)
            # Import uses the same lock and may have published a new profile
            # between the initial file preflight and this startup transaction.
            if isinstance(self.config, LauncherConfig) and validate_configuration(self.config.path) != self.config.raw:
                raise RuntimeError("启动期间运行配置已更改，请重新启动")
            existing = state.read_state(self.root)
            if existing and live_records(existing):
                launcher_record = existing.get("supervisor")
                launcher_ids = (
                    {item["pid"] for item in processes.all_alive(launcher_record)}
                    if launcher_record else set()
                )
                reserved = existing.get("runId") == self.run_id and (
                    not launcher_record or os.getpid() in launcher_ids
                )
                if not reserved:
                    raise RuntimeError("vastarmorai 已经运行，请使用 --Status 或 --Restart")
            elif existing:
                if not stop_orphaned(self.root, existing, locked=True):
                    raise RuntimeError("无法退役上次运行记录，请先执行 --Stop")
            lifecycle_gate.recover_retirement(self.config.path, self.root)
            self.log("supervisor")
            try:
                self.persist(force=True)
                lifecycle_gate.register(self.config.path, self.root, self.run_id)
            except BaseException:
                close_logger(self.log("supervisor"))
                raise
        interrupted = False

        def stop_on_signal(signum, _frame):
            nonlocal interrupted
            if signum in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
                interrupted = True
            self.stop_event.set()

        old_signals = {}
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            signum = getattr(signal, name, None)
            if signum is not None:
                old_signals[signum] = signal.signal(signum, stop_on_signal)
        code = 0
        try:
            from . import __version__

            self.log("supervisor").info(
                "运行实例 %s，配置 %s，vastarmorai=%s Python=%s platform=%s",
                self.run_id, self.config.path, __version__, platform.python_version(), platform.platform(),
            )
            active_ids = [self.run_id]
            for runtime_path in checked_path(self.root.parent).glob("*/runtime.json"):
                try:
                    saved = state.read_json(runtime_path)
                    if (saved and isinstance(saved.get("runId"), str)
                            and processes.is_alive(saved.get("supervisor"))):
                        active_ids.append(saved["runId"])
                except (ValueError, OSError, KeyError):
                    continue
            prune_logs(self.config.log_dir, self.config.raw["logging"]["retentionDays"],
                       active_run_ids=active_ids)
            self.start_services()
            while True:
                self.poll_preparation()
                poll_import_stop(self)
                self.checkpoint()
                self.process_command()
                self.recovery.tick()
        except (StopRequested, KeyboardInterrupt) as exc:
            if interrupted or isinstance(exc, KeyboardInterrupt):
                code = 130
            self.log("supervisor").info("收到停止请求")
        except BaseException as exc:
            code = 1
            self.runtime["error"] = str(exc)
            self.log("supervisor").exception("运行失败：%s", exc)
            print(f"vastarmorai: {exc}", file=sys.stderr, flush=True)
        finally:
            cleaned = False
            try:
                cleaned = self.shutdown()
            except BaseException as exc:
                code = 1
                self.runtime["cleanupError"] = str(exc)
                self.log("supervisor").exception("清理失败：%s", exc)
            for job in self.jobs.values():
                job.close()
            for logger in self.loggers.values():
                try:
                    close_logger(logger)
                except OSError as exc:
                    self.runtime["cleanupError"] = f"日志关闭失败：{exc}"
                    cleaned = False
            self.runtime["exitCode"] = code if cleaned else 1
            self.runtime["stoppedAt"] = datetime.now(timezone.utc).isoformat()
            try:
                if cleaned:
                    self.runtime["status"] = "failed" if code == 1 else "stopped"
                    cleanup_runtime_files(self.root, self.runtime)
                    with state.LauncherLock(self.root):
                        state.finish_state(self.root, self.runtime, locked=True)
                        lifecycle_gate.retire(self.run_id)
                else:
                    code = 1
                    self.runtime["status"] = "cleanup_failed"
                    state.write_state(self.root, self.runtime)
                    state.write_json(self.root / "last-run.json", self.runtime)
                    print("停止或数据持久化未完成，运行记录和日志已保留", file=sys.stderr, flush=True)
            except (OSError, ValueError) as exc:
                # Never try a fallback path or retire an unconfirmed instance.
                code = 1
                self.runtime.update(status="cleanup_failed", exitCode=code, cleanupError=str(exc))
                print(f"无法安全清理或保存运行记录：{exc}", file=sys.stderr, flush=True)
            finally:
                for signum, handler in old_signals.items():
                    signal.signal(signum, handler)
        return code


def run_supervisor(
    config_path: str | Path, run_id: str | None = None, *, startup_deadline: float | None = None,
) -> int:
    from .admin_settings import AdminSettings
    from .config import load_config
    from .ui_assets import ui_read_lock

    config_path = state.require_managed_config(Path(config_path))
    with ui_read_lock():
        AdminSettings(config_path).recover_pending()
        return Supervisor(load_config(config_path, validate_mcp_files=False),
                          run_id=run_id, startup_deadline=startup_deadline).run()
