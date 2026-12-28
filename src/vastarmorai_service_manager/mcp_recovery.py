"""Bounded recovery of MCP instances which exited after becoming ready."""
from __future__ import annotations

import time
from copy import deepcopy
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from . import lifecycle_gate, processes

if TYPE_CHECKING:
    from .supervisor import Supervisor


_WINDOW = 600
_DELAYS = (1, 5, 30)


class StartupUnavailable(RuntimeError):
    """Temporary startup failure. Unknown ownership, configuration and cleanup errors must not retry."""


class McpRecovery:
    """Only the outer supervisor loop starts children. Checkpoints may enqueue other failures."""

    def __init__(self, manager: Supervisor):
        self.manager = manager
        self._attempts: dict[str, list[float]] = {}
        self._pending: dict[str, tuple[float, dict]] = {}
        self.starting: str | None = None
        self._interrupted = False
        self._revision = ""

    def command_queued(self, name: str) -> None:
        # Called under commands_lock. A stop or edit can arrive while waiting for readiness.
        if name == self.starting:
            self._interrupted = True

    def operator_action(self, name: str, action: str) -> None:
        self._pending.pop(name, None)
        if action != "stop":
            self._attempts.pop(name, None)
            self.manager.instance_states[name]["restarts"] = 0

    def _pause(self, name: str, reason: str) -> None:
        message = f"{reason}，自动恢复已暂停，请检查设置后手动启动"
        if retirement := self.manager.retirements.get(name):
            retirement.error = message
        self.manager.instance_states[name].update(status="failed", error=message)
        self.manager.log("supervisor").warning("%s %s", name, message)

    def schedule(self, name: str, reason: str) -> None:
        service = next(item for item in self.manager.config.raw["mcpServers"] if item["id"] == name)
        if not service["enabled"]:
            return
        now = time.monotonic()
        recent = [stamp for stamp in self._attempts.get(name, ()) if now - stamp < _WINDOW]
        self._attempts[name] = recent
        if len(recent) >= len(_DELAYS):
            self._pause(name, f"{reason}，10 分钟内已尝试恢复 3 次")
            return
        delay = _DELAYS[len(recent)]
        self._pending[name] = now + delay, deepcopy(service)
        self.manager.instance_states[name]["error"] = f"{reason}，{delay} 秒后尝试自动恢复"

    def _suspended(self) -> bool:
        manager = self.manager
        if (manager.runtime["status"] != "running" or manager.stop_event.is_set()
                or not manager.accepting_commands or lifecycle_gate.maintenance_pending()):
            return True
        prep = manager.preparation
        return bool(prep and (prep.request or prep.writes.draining or prep.writes.closed))

    def check_wait(self) -> None:
        """Keep operator stops and maintenance responsive during readiness polling."""
        with self.manager.commands_lock:
            interrupted = self._interrupted
        if interrupted or self._suspended():
            raise RuntimeError("管理操作或维护已中断恢复")

    def before_publish(self, url: str) -> None:
        """Revalidate the exact configuration and listener before advertising the replacement."""
        manager = self.manager
        name = self.starting
        if name is None:
            return
        if manager.store.launch_snapshot()[1] != self._revision:
            raise RuntimeError("启动期间配置已变化")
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

    def _restart(self, name: str, expected: dict) -> None:
        from .config import validate_configuration_data

        manager = self.manager
        if (name in manager.retirements or name in manager.jobs or name in manager.runtime["processes"]
                or name in manager.mcp_owners or name in manager.database_readers
                or any(child.record["name"] == name for child in manager.children)):
            raise RuntimeError("上一个实例尚未完成退役")
        document, self._revision = manager.store.launch_snapshot()
        services = validate_configuration_data(document)["mcpServers"]
        if expected not in services or expected not in manager.config.raw["mcpServers"]:
            raise RuntimeError("实例已停用、移除或配置已变化")
        manager.config.mcp_config(expected, validate_files=True)
        manager.check_stop()
        self.check_wait()
        self._attempts[name].append(time.monotonic())
        manager.instance_states[name]["restarts"] += 1
        manager.start_instance(expected)

    def tick(self) -> None:
        if not self._pending or self.starting is not None:
            return
        manager = self.manager
        name = min(self._pending, key=lambda key: self._pending[key][0])
        due, expected = self._pending[name]
        if time.monotonic() < due or self._suspended():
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
        try:
            self._restart(name, expected)
        except StartupUnavailable as exc:
            self.schedule(name, str(exc))
        except (OSError, ValueError, RuntimeError) as exc:
            self._pause(name, str(exc))
        else:
            manager.log("supervisor").info("%s 已自动恢复", name)
        finally:
            with manager.commands_lock:
                self.starting = None
        manager.persist(force=True)
