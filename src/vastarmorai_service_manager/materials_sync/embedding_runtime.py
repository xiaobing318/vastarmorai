"""One restartable embedding worker per managed profile, subordinate to chat."""

from __future__ import annotations

import http.client
import logging
import threading
import time
from dataclasses import asdict
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials.config import EmbeddingSettings

from .. import lifecycle_gate, processes, state

if TYPE_CHECKING:
    from ..request_gate import Writes
    from ..supervisor import Supervisor
    from .activity import IdleGate
    from .scheduler import Scheduler


def _healthy(child: processes.ManagedProcess, port: int) -> bool:
    """Check the exact local listener without modifying the supervisor's process records."""
    record = {key: child.record[key] for key in ("name", "pid", "createTime", "executablePath")}

    def owned() -> bool:
        owner = processes.listener_ownership("127.0.0.1", port, record, expected_pid=record["pid"])
        if owner == "foreign":
            raise RuntimeError("嵌入服务端口被占用")
        return owner == "owned"

    if not owned():
        return False
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
    try:
        connection.request("GET", "/health")
        with connection.getresponse() as response:
            return response.status == 200 and owned()
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _wait_ready(child: processes.ManagedProcess, port: int, stop: threading.Event) -> None:
    deadline = time.monotonic() + 25
    while not stop.is_set() and time.monotonic() < deadline:
        if child.process.poll() is not None:
            raise RuntimeError("嵌入服务提前退出")
        if _healthy(child, port):
            return
        stop.wait(0.25)
    raise TimeoutError("嵌入服务启动超时")


class _HealthMonitor:
    """Watch an already indexed generation without issuing GPU work."""

    def __init__(self, child: processes.ManagedProcess, port: int, gate: IdleGate):
        self.child = child
        self.port = port
        self.gate = gate
        self._next = time.monotonic() + 5
        self._failures = 0

    def __call__(self) -> None:
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + 5
        # A saturated foreground service can legitimately reject or delay a
        # probe. Only count a failure after excluding recent user activity.
        if _healthy(self.child, self.port) or not self.gate.ready(1):
            self._failures = 0
            return
        self._failures += 1
        if self._failures >= 3:
            raise RuntimeError("嵌入服务连续三次健康检查失败")


class EmbeddingRuntime:
    def __init__(self, enabled: bool, log: logging.Logger):
        self.log = log
        self.enabled = enabled
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._report("waiting" if enabled else "disabled", 0, 0, "等待连续空闲" if enabled else "")

    def _report(self, status: str, done: int, total: int, reason: str) -> None:
        with self._lock:
            self.status = status
            self.progress = {"done": done, "total": total, "reason": reason}

    def snapshot(self) -> dict:
        with self._lock:
            return {"hybridStatus": self.status, "indexProgress": dict(self.progress)}

    def launch(self, manager: Supervisor) -> None:
        # Initial MCP startup must not touch the model files or compete with llama.
        self._manager = manager

    def arguments(self) -> list[str]:
        return ["--materials-hybrid"] if self.enabled and not self._stop.is_set() else []

    def start(self, scheduler: Scheduler, writes: Writes) -> None:
        if not self.enabled or self._worker is not None:
            return
        self._scheduler = scheduler
        self._writes = writes
        self._worker = threading.Thread(target=self._run, name="materials-embeddings", daemon=True)
        self._worker.start()

    def _allowed(self) -> bool:
        writes = self._writes
        return (not self._stop.is_set() and self._scheduler.available
                and not (writes.materials_busy or writes.draining or writes.closed)
                and not lifecycle_gate.maintenance_pending())

    def _idle(self, gate: IdleGate) -> bool:
        return (self._allowed() and gate.ready(self._scheduler.settings().get("idleSeconds", 30))
                and self._allowed())

    def command(self, payload: dict) -> processes.ManagedProcess | None:
        """Serialize all child ownership changes on the supervisor command queue."""
        manager = self._manager
        if not payload:
            manager.release_child("embedding")
            return None
        if not self._allowed() or time.monotonic() - payload["checked"] > 0.5:
            return None
        child = manager.spawn("embedding", payload["argv"], manager.config.executable.parent)
        child.record["port"] = payload["port"]
        manager.persist(force=True)
        return child

    def _run(self) -> None:
        from .activity import IdleGate

        gate = IdleGate(self._manager)
        delay = 2
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                try:
                    if not self._idle(gate):
                        self._stop.wait(0.5)
                        continue
                    self._generation(gate)
                except Exception as exc:
                    if self._stop.is_set():
                        return
                    if time.monotonic() - started >= 120:
                        delay = 2
                    if isinstance(exc, FileNotFoundError):
                        reason = "缺少嵌入模型或投影文件"
                    elif isinstance(exc, ValueError):
                        reason = "嵌入模型校验失败或数据无效"
                    elif isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError):
                        reason = "嵌入服务超时"
                    else:
                        reason = "嵌入服务不可用"
                    self.log.warning("使用常规检索，%s，%s 秒后重试：%s", reason, delay, exc)
                    self._report("unavailable", self.progress["done"], self.progress["total"],
                                 f"{reason}，空闲时自动重试")
                    self._stop.wait(delay)
                    delay = min(120, delay * 2)
        finally:
            gate.close()

    def _generation(self, gate: IdleGate) -> None:
        from ..supervisor import reserve_listener
        from .embeddings import model_args, run_index

        manager = self._manager
        self._report("starting", 0, 0, "正在校验并加载嵌入模型")
        with reserve_listener("127.0.0.1", 0, "嵌入服务") as sock:
            port = sock.getsockname()[1]
            argv, digest = model_args(manager.config, port, self._stop.is_set)
            if not self._idle(gate):
                self._report("waiting", 0, 0, "等待连续空闲")
                return
        descriptor = manager.directory / "materials-embedding.json"
        child = None
        try:
            child = manager.admin_command("_embedding", "", {
                "argv": argv, "port": port, "checked": time.monotonic(),
            })
            if child is None:
                self._report("waiting", 0, 0, "等待连续空闲")
                return
            self.log.debug("materials-index loading monotonic_ns=%d pid=%d", time.monotonic_ns(), child.record["pid"])
            _wait_ready(child, port, self._stop)
            self.log.debug("materials-index loaded monotonic_ns=%d pid=%d", time.monotonic_ns(), child.record["pid"])
            settings = EmbeddingSettings(port, digest, child.record["pid"], child.record["createTime"])
            state.write_json(descriptor, asdict(settings))

            def cancelled() -> bool:
                return self._stop.is_set() or child.process.poll() is not None

            run_index(self._scheduler.repository.path, settings, cancelled, self._writes,
                      self._report, lambda: self._idle(gate), log=self.log, monitor=_HealthMonitor(child, port, gate))
            if not self._stop.is_set():
                raise RuntimeError("嵌入服务已退出")
        finally:
            # A client timeout does not prove that GPU work stopped. Revoke first,
            # then require verified process-tree retirement before another spawn.
            if child is not None:
                self._report("unavailable", self.progress["done"], self.progress["total"],
                             "正在回收嵌入进程")
            try:
                if descriptor.exists():
                    state.write_json(descriptor, {})
            finally:
                self._retire(child)

    def _retire(self, child: processes.ManagedProcess | None) -> None:
        # Maintenance may temporarily reject commands. Keep this generation
        # fenced until retirement succeeds or shutdown assumes ownership.
        warned = False
        while not self._stop.is_set():
            try:
                self._manager.admin_command("_embedding", "", {})
                if child is not None:
                    self.log.debug("materials-index retired monotonic_ns=%d pid=%d",
                                   time.monotonic_ns(), child.record["pid"])
                return
            except Exception as exc:
                if not warned:
                    warned = True
                    self.log.warning("嵌入进程仍待回收：%s", exc)
                    self._report("unavailable", 0, 0, "等候确认嵌入进程已停止")
                self._stop.wait(2)

    def stop(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=15)
            if self._worker.is_alive():
                raise RuntimeError("资料索引线程未停止")
            self._report("unavailable", 0, 0, "嵌入服务已停止")
