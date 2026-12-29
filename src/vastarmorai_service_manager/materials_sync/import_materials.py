"""Offline materials replacement shared by the desktop and CLI."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import shutil
import sqlite3
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import checked_path, home_lease

from .. import lifecycle_gate, state
from . import import_idle, ownership
from .migration import _check_header, _reject_legacy_files

if TYPE_CHECKING:
    from .portable import Transfer


@dataclass(frozen=True, slots=True)
class Plan:
    config: Path
    source: Path
    target: Path
    exists: bool
    run_id: str | None
    transfer: Transfer
    target_uuid: str | None
    previous_run: str | None
    identity: tuple
    source_identity: tuple


@dataclass(frozen=True, slots=True)
class Result:
    target: Path
    backup: Path | None
    uuid: str
    active: int
    versions: tuple[int, ...]
    cleanup_warning: str = ""


def recover_import_locked(config: Path) -> None:
    """The caller holds the profile launcher lock, before any reservation, database or reader."""
    path = state.data_dir(config) / "materials.import.json"
    if not checked_path(path).exists():
        return
    from . import import_backup

    try:
        _reject_legacy_files(path.with_name("materials.sqlite3"))
        import_idle.stopped(config)
        import_backup.recover(path)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        raise RuntimeError(f"无法恢复中断的资料导入，已阻止启动。请保留并核查 {path}") from exc


def _identity(target: Path, *, running: bool) -> tuple[str | None, tuple]:
    _reject_legacy_files(target)
    database.checked_file(target)
    if not running and target.with_name(target.name + "-journal").exists():
        raise ValueError("目标资料库仍有恢复日志，请先按原配置正常启动和停机")
    marker = ownership.registration(target)
    if not target.exists():
        from vastarmorai_mcp_materials import vector_store
        from . import VECTOR_FILES

        cache = vector_store.cache_path(target).parent
        if (marker is not None or any(target.parent.glob("knowledge-intake-*"))
                or any(checked_path(p / name).exists() for p in (cache, cache / "knowledge") for name in VECTOR_FILES)):
            raise ValueError("原登记、录入队列或向量缓存仍在但资料库缺失，请先恢复")
        return None, ()
    if not marker or not ownership.registered(target, marker):
        raise ValueError("目标资料库未登记或文件身份不符，请先检查")
    if not running:
        _check_header(target, target.lstat())
    with database.reader(target) as db:
        head = database.read_head(db)
        if marker["uuid"] != head.uuid:
            raise ValueError("目标资料库登记与内容不符")
    identity = (marker["device"], marker["inode"])
    return head.uuid, identity if running else (*identity, head.revision)


def _previous_run(config):
    return (state.read_json(state.state_dir(config) / "last-run.json") or {}).get("runId")


def inspect_import(config: Path, source: Path) -> Plan:
    """Read only. Even a previous incomplete import is recovered by startup, never by inspection."""
    from ..config import validate_configuration
    from .portable import _identity as source_identity, inspect_file

    config = state.require_managed_config(config)
    validate_configuration(config)
    target = state.data_dir(config) / "materials.sqlite3"
    if checked_path(target.with_suffix(".import.json")).exists():
        raise RuntimeError("前次资料导入中断，请先重新打开应用完成恢复")
    source = checked_path(state.io_directory(Path(source).expanduser().absolute()))
    if source == target or target.exists() and target.samefile(source):
        raise ValueError("导入文件与目标资料库相同")
    try:
        before = source_identity(source)
        transfer = inspect_file(source)
        current = import_idle.running(config)
        uid, identity = _identity(target, running=bool(current))
    except sqlite3.Error as exc:
        raise ValueError("无法读取资料库，请确认原件、导出文件和运行状态") from exc
    return Plan(config, source, target, uid is not None, current and current["runId"],
                transfer, uid, _previous_run(config), identity, before)


def _recheck(plan: Plan, *, running: bool) -> None:
    from ..config import validate_configuration
    from .portable import _identity as source_identity

    config = state.require_managed_config(plan.config)
    validate_configuration(config)
    if (plan.target != state.data_dir(config) / "materials.sqlite3"
            or plan.exists != bool(plan.target_uuid) or source_identity(plan.source) != plan.source_identity
            or not plan.run_id and _previous_run(config) != plan.previous_run):
        raise RuntimeError("预检后导入文件或目标库已变化，请重新检查")
    uid, identity = _identity(plan.target, running=running)
    # An admitted job may legitimately publish a new revision before normal shutdown.
    if uid != plan.target_uuid or (identity[:2] if plan.run_id else identity) != plan.identity:
        raise RuntimeError("预检后导入文件或目标库已变化，请重新检查")
    directory = plan.target.parent
    # The original files are renamed, never copied across devices. Reserve a full rollback journal.
    while not directory.exists():
        directory = directory.parent
    if shutil.disk_usage(directory).free < 2 * plan.transfer.size + 16 * 1024 * 1024:
        raise OSError("资料库暂存和事务恢复空间不足")


def import_materials(plan: Plan, *, replace: bool = False,
                     progress: Callable[[str], None] = lambda _: None,
                     cancelled: Callable[[], bool] = lambda: False) -> Result:
    from . import import_backup

    if plan.exists and replace is not True:
        raise FileExistsError("资料库已存在，需明确确认完整替换")

    def check_cancelled():
        if cancelled():
            raise InterruptedError("已取消资料库导入")

    check_cancelled()
    root = state.state_dir(plan.config)
    try:
        with lifecycle_gate.runtime_lease(), home_lease():
            progress("正在复核原件、目标及磁盘空间…")
            if lifecycle_gate.maintenance_pending():
                raise RuntimeError("正在维护，暂时无法导入")
            _recheck(plan, running=bool(plan.run_id))
            import_idle.wait(plan, progress, check_cancelled)
            with state.LauncherLock(root):
                recover_import_locked(plan.config)
                import_idle.stopped(plan.config, plan.run_id)
                lifecycle_gate.recover_retirement(plan.config, root)
                _recheck(plan, running=False)
                if import_idle.busy(plan.target, plan.target_uuid):
                    raise RuntimeError("资料任务尚未完成，请先在原实例处理")
                check_cancelled()
                backup, uid, warning = import_backup.install(plan, progress, check_cancelled)
    except sqlite3.Error as exc:
        raise ValueError("资料库或私有队列无法验证，未完成导入") from exc
    return Result(plan.target, backup, uid, plan.transfer.active, plan.transfer.versions, warning)
