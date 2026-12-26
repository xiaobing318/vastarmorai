"""Connect profile-specific materials storage with the supervisor's command queue."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import CancelledError
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from .. import lifecycle_gate, processes, state
from ..config import resolve_path, validate_configuration, validate_configuration_data
from ..installation import default_root
from .publisher import Publisher, Reader, Targets
from .scheduler import Scheduler, activation_slot

if TYPE_CHECKING:
    from ..supervisor import Supervisor


def is_builtin(path: Path, service: dict) -> bool:
    if service["type"] != "materials":
        return False
    root = ordinary_path(resolve_path(service["settings"]["root"], path.parent))
    return root in {ordinary_path(base / "src/vastarmorai-materials")
                    for base in (state.paths().data, default_root())}


def read_schedule(path: Path) -> dict:
    settings = validate_configuration(path)["materialsSync"]
    return {**settings, "skipThrough": activation_slot(path, settings)}


def create_scheduler(manager: Supervisor) -> Scheduler:
    from .knowledge_intake import Intake
    from .repository import Repository
    from .vision import VisionRuntime

    path = manager.config.path
    database = state.data_dir(path) / "materials.sqlite3"
    repository = Repository(database)
    repository.initialize(default_root() / "src/vastarmorai-materials",
                          state.paths().data / "src/vastarmorai-materials")
    publisher = Publisher(repository, lambda payload: manager.admin_command("_materials", "", payload))

    schedule_lock = Lock()
    last_stat = None
    schedule = None

    def settings() -> dict:
        nonlocal last_stat, schedule
        # Both the timer and the idle index worker consume hot settings.
        with schedule_lock:
            info = checked_path(path).stat()
            stamp = info.st_ino, info.st_mtime_ns, info.st_size
            if stamp != last_stat:
                schedule = read_schedule(path)
                last_stat = stamp
            return dict(schedule)

    scheduler = Scheduler(repository, publisher, settings, manager.log("supervisor"),
                          hybrid=manager.config.raw.get("materialsSync", {}).get("hybrid", True))
    scheduler.intake = Intake(repository)
    scheduler.embedding.launch(manager)
    scheduler.vision = VisionRuntime(manager, scheduler)
    return scheduler


def _readers(manager: Supervisor) -> tuple[Reader, ...]:
    readers = []
    for name in sorted(manager.database_readers):
        info = manager.instance_states[name]
        if info["status"] != "running" or name not in manager.runtime["endpoints"]:
            raise RuntimeError("内置资料服务正在切换")
        owner = manager.mcp_owners[name]
        record = manager.runtime["processes"][name]
        port, pid = info["port"], owner["pid"]
        if processes.listener_ownership("127.0.0.1", port, record, expected_pid=pid) != "owned":
            raise RuntimeError(f"资料服务 {name} 的监听进程已更改")
        live = processes.identity(pid)
        if live["createTime"] != owner["createTime"]:
            raise RuntimeError(f"资料服务 {name} 进程已更改")
        readers.append(Reader(name, port, pid, live["createTime"], live["executablePath"]))
    if not readers or not manager.materials_sync.available:
        raise RuntimeError("没有可用的内置资料服务")
    return tuple(readers)


def publication_command(manager: Supervisor, payload: dict) -> Targets:
    """Executed on the supervisor thread, along with all route mutations."""
    with manager.store._locked():
        raw = checked_path(manager.config.path).read_bytes()
        targets = Targets(manager.run_id, manager.route_generation, hashlib.sha256(raw).digest(), _readers(manager))
        if not payload:
            return targets
        # Disabling and re-enabling while this command was queued can restore
        # the exact config bytes. The worker waits for us before releasing its slot.
        if manager.materials_sync.scheduled_task_cancelled:
            raise CancelledError
        writes = manager.preparation.writes
        if (targets != payload["targets"] or writes.draining or writes.closed or lifecycle_gate.maintenance_pending()
                or manager.stop_event.is_set()):
            raise RuntimeError("资料服务或配置在更新期间已更改")
        repository = manager.materials_sync.repository
        if "refresh" in payload:
            repository.refresh(payload["parent"], **payload["refresh"])
            return targets
        head = payload["head"]
        if repository.head() != head:
            raise RuntimeError("待确认的资料版本或核验状态已更改")
        if "task" in payload:
            # Read the retention limit from the same bytes as the revision.
            settings = validate_configuration_data(json.loads(raw.decode("utf-8-sig")))["materialsSync"]
            with payload.get("activation", nullcontext)() as receipt:
                repository.activate(head.pending, head.active, generation=head.operation, expected_epoch=head.epoch,
                                    max_versions=settings["maxVersions"], task=payload["task"],
                                    report=payload["report"], receipt=receipt)
    return targets
