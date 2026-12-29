"""Drain admitted work together, then retire each owned process tree independently."""
from __future__ import annotations

from contextlib import contextmanager
import os
import time
from typing import TYPE_CHECKING

from . import processes, state

if TYPE_CHECKING:
    from .supervisor import Supervisor

_DRAIN_SECONDS = 20


def drain_deadline() -> float:
    return time.monotonic() + _DRAIN_SECONDS


def remaining(deadline: float | None, limit: float = _DRAIN_SECONDS) -> float:
    return limit if deadline is None else min(limit, max(0, deadline - time.monotonic()))


class Shutdown:
    """A failed stop is reported even when all the subsequent cleanup succeeds."""

    def __init__(self, manager: Supervisor, maintaining: bool):
        self.manager = manager
        self.maintaining = maintaining
        self.failures: list[str] = []

    @contextmanager
    def step(self, label: str):
        try:
            yield
        except Exception as exc:
            self.failures.append(f"{label}：{exc}")
            try:
                self.manager.log("supervisor").exception("%s，继续回收其他服务", label)
            except (OSError, ValueError, RuntimeError):
                self.failures.append("停机日志写入失败")

    def drain(self) -> None:
        manager = self.manager
        deadline = drain_deadline()
        quit_gateway = False
        if not self.maintaining:
            if manager.preparation:
                with self.step("管理服务停止接单失败"):
                    manager.preparation.writes.begin_stop()
            if any(child.record["name"] == "gateway" for child in manager.children):
                with self.step("无法通知网关停止接单"):
                    state.write_json(manager.directory / "gateway.quit", {"runId": manager.run_id})
                    quit_gateway = True
            with self.step("无法保存停机状态"):
                manager.persist(force=True)

        # Signal the materials workers before waiting on the resource writer.
        if manager.materials_sync is not None:
            with self.step("资料更新取消通知失败"):
                manager.materials_sync.begin_stop()
        if manager.resources is not None:
            with self.step("资源监控停止失败"):
                manager.resources.stop(deadline)
        if manager.materials_sync is not None:
            with self.step("资料更新服务停止失败"):
                manager.materials_sync.stop(deadline)
        if not self.maintaining and manager.preparation:
            with self.step("管理服务未能确认写入完成"):
                manager.preparation.writes.finish_stop(timeout=remaining(deadline))
        if manager.admin is not None:
            with self.step("管理服务停止失败"):
                manager.admin.stop(deadline)
        if manager.gateway_commit is not None or quit_gateway:
            with self.step("网关停止失败"):
                manager.drain_gateway(timeout=remaining(deadline))
        # Take the last accounting sample after the gateway has finished generation.
        if manager.sampler is not None:
            with self.step("统计采集器停止失败"):
                manager.sampler.stop(deadline)
        if manager.admin is not None:
            with self.step("管理服务停止失败"):
                # A cancelled download can still be waiting for a native resolver.
                thread = manager.admin.thread
                if not self.maintaining and thread.is_alive():
                    thread.join(timeout=remaining(deadline))
                if thread.is_alive():
                    raise RuntimeError("管理服务线程仍在运行")

    def release(self) -> None:
        manager = self.manager
        if manager.admin_reservation is not None:
            with self.step("释放管理服务预留端口失败"):
                manager.admin_reservation.close()
                manager.admin_reservation = None
        if manager.gateway_reservation is not None:
            with self.step("释放网关预留端口失败"):
                manager.gateway_reservation.close()
                manager.gateway_reservation = None
        with self.step("停止记录写入失败"):
            manager.persist(force=True)

        # CLI budgets termination, kill and output draining separately for each tree.
        for record in reversed(list(manager.runtime["processes"].values())):
            with self.step(f"回收 {record['name']} 失败"):
                processes.terminate_owned(record)
        if os.name == "nt":
            for role, job in manager.jobs.items():
                with self.step(f"回收 {role} 进程组失败"):
                    job.terminate()
                    deadline = time.monotonic() + 5
                    while job.pids() and time.monotonic() < deadline:
                        time.sleep(0.05)
        for child in manager.children:
            with self.step(f"{child.record['name']} 日志尚未完成写入"):
                child.join_output()
                if any(thread.is_alive() for thread in child.threads):
                    raise RuntimeError("输出线程仍在运行")
