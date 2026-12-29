"""Bounded recovery of MCP instances which exited after becoming ready."""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from . import lifecycle_gate, processes

if TYPE_CHECKING:
    from .supervisor import Supervisor


_WINDOW = 600
_DELAYS = (1, 5, 30)


class StartupUnavailable(RuntimeError):
    """Temporary startup failure. Unknown ownership, configuration and cleanup errors must not retry."""


class ReadinessTimeout(StartupUnavailable):
    """The verified MCP listener timed out on its health request."""


@dataclass(frozen=True)
class _Attempt:
    due: float
    service: dict
    # A cooldown probe stays bound to the revision of the failed startup.
    probe_revision: str | None = None


class McpRecovery:
    """Only the outer supervisor loop starts children. Checkpoints may enqueue other failures."""

    def __init__(self, manager: Supervisor):
        self.manager = manager
        self._attempts: dict[str, list[float]] = {}
        self._pending: dict[str, _Attempt] = {}
        self._stable_after: dict[str, float] = {}
        self.starting: str | None = None
        self._interrupted = False
        self._revision = ""

    def command_queued(self, name: str) -> None:
        # Called under commands_lock. A stop or edit can arrive while waiting for readiness.
        if name == self.starting:
            self._interrupted = True

    def operator_action(self, name: str, action: str) -> None:
        self._pending.pop(name, None)
        self._stable_after.pop(name, None)
        if action != "stop":
            self._attempts.pop(name, None)
            self.manager.instance_states[name]["restarts"] = 0

    def _pause(self, name: str, reason: str) -> None:
        self._pending.pop(name, None)
        message = f"{reason}，自动恢复已暂停，请检查设置后手动启动"
        if retirement := self.manager.retirements.get(name):
            retirement.error = message
        self.manager.instance_states[name].update(status="failed", error=message)
        self.manager.log("supervisor").warning("MCP run=%s instance=%s result=paused %s",
                                               self.manager.run_id, name, message)

    def schedule(self, name: str, reason: str, *, exited_at: float | None = None,
                 failure: StartupUnavailable | None = None) -> None:
        service = next(item for item in self.manager.config.raw["mcpServers"] if item["id"] == name)
        if not service["enabled"]:
            return
        now = time.monotonic()
        if failure is None:
            # Withdrawal acknowledgement and process cleanup may finish long after exit.
            when = now if exited_at is None else exited_at
            stable = self._stable_after.pop(name, None)
            if stable is not None and when < stable:
                self._pause(name, f"{reason}，冷却试探后未稳定运行 {_WINDOW} 秒")
                return
            # Only a ready instance can age out attempts. A single slow startup
            # can itself exceed the window and must not buy another retry budget.
            self._attempts[name] = [stamp for stamp in self._attempts.get(name, ()) if when - stamp < _WINDOW]
        used = len(self._attempts[name])
        revision = None
        if used < len(_DELAYS):
            delay = _DELAYS[used]
            message = f"{reason}，{delay} 秒后尝试自动恢复"
        elif isinstance(failure, ReadinessTimeout):
            delay = _WINDOW
            revision = self._revision
            message = f"{reason}，冷却 {delay} 秒后仅再试探一次"
        else:
            period = "10 分钟内" if now - self._attempts[name][0] < _WINDOW else "连续"
            self._pause(name, f"{reason}，{period}已尝试恢复 3 次")
            return
        self._pending[name] = _Attempt(now + delay, deepcopy(service), revision)
        self.manager.instance_states[name]["error"] = message
        self.manager.log("supervisor").info(
            "MCP run=%s instance=%s reason=%s attempt=%d delaySeconds=%d dueMonotonic=%.3f result=%s",
            self.manager.run_id, name, type(failure).__name__ if failure else "unexpectedExit",
            used + 1, delay, now + delay, "cooldown" if revision else "scheduled",
        )

    def _suspended(self) -> bool:
        manager = self.manager
        if (manager.runtime["status"] != "running" or manager.stop_event.is_set()
                or not manager.accepting_commands or lifecycle_gate.maintenance_pending()):
            return True
        prep = manager.preparation
        if not prep:
            return False
        from .materials_sync.import_idle import pending_import_stop

        try:
            return bool(prep.request or prep.writes.draining or prep.writes.closed or pending_import_stop(manager))
        except (OSError, ValueError, OverflowError):
            return True

    def check_wait(self) -> None:
        """Keep operator stops and maintenance responsive during readiness polling."""
        with self.manager.commands_lock:
            interrupted = self._interrupted
        if interrupted or self._suspended():
            raise RuntimeError("管理操作或维护已中断恢复")

    def verify_replacement(self, url: str, owner: dict | None = None) -> None:
        """Verify the exact listener before publishing it or classifying its timeout."""
        manager = self.manager
        name = self.starting
        if name is None:
            return
        if manager.store.launch_snapshot()[1] != self._revision:
            raise RuntimeError("启动期间配置已变化")
        manager.config.render_preset()
        if owner is None:
            owner = manager.mcp_owners.get(name)
        record = manager.runtime["processes"].get(name)
        if not owner or not record or type(owner.get("pid")) is not int:
            raise RuntimeError("缺少恢复后的监听进程归属记录")
        try:
            listener = processes.identity(owner["pid"])
        except (processes.psutil.Error, OSError) as exc:
            raise RuntimeError("无法确认恢复后的监听进程") from exc
        if (listener["createTime"] != owner.get("createTime") or not processes.is_alive(record)
                or processes.listener_ownership("127.0.0.1", urlsplit(url).port, record,
                                                expected_pid=owner["pid"]) != "owned"
                or record.get("identityUncertain") or record.get("unverifiedGroupPids")):
            raise RuntimeError("恢复后的监听进程已变化")
        manager.check_stop()
        self.check_wait()

    def _restart(self, name: str, attempt: _Attempt) -> None:
        from .config import validate_configuration_data

        manager = self.manager
        if (name in manager.retirements or name in manager.jobs or name in manager.runtime["processes"]
                or name in manager.mcp_owners or name in manager.database_readers
                or any(child.record["name"] == name for child in manager.children)):
            raise RuntimeError("上一个实例尚未完成退役")
        document, self._revision = manager.store.launch_snapshot()
        if attempt.probe_revision is not None and attempt.probe_revision != self._revision:
            raise RuntimeError("冷却期间配置已变化")
        config = validate_configuration_data(document)
        expected = attempt.service
        if (expected not in config["mcpServers"] or expected not in manager.config.raw["mcpServers"]
                or config["llamaServer"] != manager.config.raw["llamaServer"]):
            raise RuntimeError("实例已停用、移除或配置已变化")
        manager.config.mcp_config(expected, validate_files=True)
        manager.config.render_preset()
        manager.check_stop()
        self.check_wait()
        self._attempts[name].append(time.monotonic())
        manager.instance_states[name]["restarts"] += 1
        manager.start_instance(expected)

    def tick(self) -> None:
        if not self._pending or self.starting is not None:
            return
        manager = self.manager
        name = min(self._pending, key=lambda key: self._pending[key].due)
        attempt = self._pending[name]
        if time.monotonic() < attempt.due or self._suspended():
            return
        if name in manager.runtime["endpoints"] or manager.instance_states[name]["status"] != "failed":
            del self._pending[name]
            return
        with manager.commands_lock:
            if not manager.commands.empty():
                return
            self.starting = name
            self._interrupted = False
        del self._pending[name]
        probe = attempt.probe_revision is not None
        began = time.monotonic()
        result = "interrupted"
        try:
            self._restart(name, attempt)
        except StartupUnavailable as exc:
            result = type(exc).__name__
            if probe:
                self._pause(name, f"冷却试探失败，{exc}")
            else:
                self.schedule(name, str(exc), failure=exc)
        except (OSError, ValueError, RuntimeError) as exc:
            result = type(exc).__name__
            self._pause(name, str(exc))
        else:
            result = "ready"
            if probe:
                self._stable_after[name] = time.monotonic() + _WINDOW
        finally:
            with manager.commands_lock:
                self.starting = None
            manager.log("supervisor").info(
                "MCP run=%s instance=%s probe=%s restarts=%d result=%s elapsedMs=%.1f",
                manager.run_id, name, probe, manager.instance_states[name]["restarts"],
                result, (time.monotonic() - began) * 1000,
            )
        manager.persist(force=True)
