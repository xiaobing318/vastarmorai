"""Publish only to the same live readers that acknowledged the candidate."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .. import processes

if TYPE_CHECKING:
    from vastarmorai_mcp_materials.database import Head

    from .knowledge_transfer import Review
    from .repository import Repository
    from .review_ledger import Cutover


type Activation = Callable[[], AbstractContextManager[str | Review | Cutover | None]]


@dataclass(frozen=True)
class Reader:
    name: str
    port: int
    pid: int
    created: float
    executable: str


@dataclass(frozen=True)
class Targets:
    run_id: str
    generation: int
    revision: bytes
    readers: tuple[Reader, ...]


def _ready(client: httpx.Client, reader: Reader, head: Head) -> bool:
    if not processes.is_alive({"pid": reader.pid, "createTime": reader.created,
                               "executablePath": reader.executable}):
        raise RuntimeError(f"{reader.name} 已退出，无法确认资料版本")
    try:
        response = client.get(f"http://127.0.0.1:{reader.port}/health")
        if response.status_code == 200:
            payload = response.json()
            # Retrying a switch to the same historical version must not reuse
            # an acknowledgement from an earlier, cancelled operation.
            integers = {"materialsVersion": head.active, "materialsPrepared": head.pending,
                        "materialsOperation": head.operation, "materialsEpoch": head.epoch}
            return (isinstance(payload, dict) and payload.get("materialsUuid") == head.uuid
                    and all(type(payload.get(k)) is int and payload[k] == v for k, v in integers.items()))
    except (httpx.HTTPError, json.JSONDecodeError, UnicodeError):
        pass
    return False


class Publisher:
    """The supervisor serializes the final target check with route changes."""

    def __init__(self, repository: Repository, command: Callable[[dict], Targets], timeout: float = 30):
        self.repository = repository
        self.command = command
        self.timeout = timeout

    def capture(self) -> Targets:
        return self.command({})

    def refresh(self, targets: Targets, parent: int, **data) -> None:
        self.command({"targets": targets, "parent": parent, "refresh": data})

    def _wait(self, targets: Targets, head: Head, cancelled: Callable[[], bool], *, final: bool) -> None:
        deadline = time.monotonic() + self.timeout
        waiting = set(targets.readers)
        if not waiting:
            raise RuntimeError("没有运行中的内置资料服务")
        with httpx.Client(trust_env=False, timeout=1.0) as client:
            while waiting:
                for reader in tuple(waiting):
                    if cancelled():
                        raise CancelledError
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"{reader.name} 未确认资料版本")
                    if _ready(client, reader, head):
                        waiting.remove(reader)
                    elif final:
                        raise RuntimeError(f"{reader.name} 未能再次确认资料版本")
                if waiting:
                    time.sleep(0.1)

    def publish(self, targets: Targets, parent: int, version: int, cancelled: Callable[[], bool],
                *, task: str | None, report: dict, activation: Activation | None = None) -> None:
        started = time.monotonic()
        head = self.repository.head()
        if (head.active, head.pending) != (parent, version):
            raise RuntimeError("候选版本已变化")
        request = {"targets": targets, "head": head}
        self._wait(targets, head, cancelled, final=False)
        if cancelled():
            raise CancelledError
        # Both rounds observe the old active pointer. Only the last command
        # commits the new pointer and the durable report in one transaction.
        self.command(request)
        self._wait(targets, head, cancelled, final=True)
        if cancelled():
            raise CancelledError
        if "collection" in report:
            # Activation persists this report in the same transaction as the pointer.
            report["collection"]["durationMs"]["preload"] = round((time.monotonic() - started) * 1000)
        if activation is not None:
            # Only the final supervisor command may arbitrate a cancellation.
            # Keep this process-local guard out of the persisted task report.
            request = {**request, "activation": activation}
        self.command({**request, "task": task, "report": report})
