"""Read the last portable release and import its data into an unused user profile."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import time
from contextlib import ExitStack, closing
from functools import cache, partial
from pathlib import Path

from vastarmorai_mcp_websearch.config import valid_provider_key

from . import installation, state
from .admin_auth import Credential
from .config import read_json, resolve_path, validate_configuration_data
from .installation import KEYS, Layout, Source, check_link, encoded, files_under

LEGACY_VERSION = "0.11.0"
CREDENTIAL = "admin-auth.json"
DATABASES = ("analytics.sqlite3", "sessions.sqlite3")
TASKS = {
    "webui_tasks": {"id", "token_hash", "started", "inference_started", "generated", "ended", "elapsed", "state"},
    "webui_task_maintenance": {"singleton", "last_cleanup"},
}


def _columns(db: sqlite3.Connection) -> dict[str, set[str]]:
    tables = db.execute("SELECT name FROM sqlite_schema WHERE type IN ('table','view') AND name NOT GLOB 'sqlite_*'")
    return {name: {row[0] for row in db.execute("SELECT name FROM pragma_table_info(?)", (name,))}
            for (name,) in tables}


@cache
def _baseline(session: bool) -> dict[str, set[str]]:
    from . import analytics, session_archive

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(session_archive.SCHEMA if session else analytics._SCHEMA)
        return _columns(db)


def _verify(db: sqlite3.Connection, name: str, *, full: bool) -> None:
    from .session_archive import is_current_archive

    db.execute("PRAGMA trusted_schema=OFF")
    columns = _columns(db)
    if name == "sessions.sqlite3":
        valid = is_current_archive(db) and columns == _baseline(True)
    else:
        # Either the sampler or the gateway can create the analytics file first.
        version, owner = db.execute("SELECT user_version,application_id FROM pragma_user_version,"
                                    "pragma_application_id").fetchone()
        usage = _baseline(False)
        valid = (version == owner == 0 and columns in (usage, TASKS, usage | TASKS))
    if not valid or db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger'").fetchone():
        raise ValueError(f"不支持的数据库版本或表结构：{name}")
    if full and (db.execute("PRAGMA quick_check").fetchone() != ("ok",)
                 or db.execute("PRAGMA foreign_key_check").fetchone()):
        raise ValueError(f"数据库完整性检查失败：{name}")


def _readonly(path: Path) -> sqlite3.Connection:
    from .session_archive import readonly_archive_uri

    return sqlite3.connect(readonly_archive_uri(path), uri=True, timeout=5)


def validate_data(directory: Path, *, full: bool = False) -> None:
    """Check identifiers and table shapes before opening existing data for writes."""
    check_link(directory)
    credential = directory / CREDENTIAL
    check_link(credential)
    if credential.exists():
        try:
            Credential.parse(read_json(credential))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"管理员凭据损坏或版本不兼容，请恢复备份：{credential}") from None
    for name in DATABASES:
        path = directory / name
        for suffix in ("", "-wal", "-shm", "-journal"):
            check_link(directory / (name + suffix))
        if not path.exists():
            if (directory / (name + "-wal")).exists() or (directory / (name + "-journal")).exists():
                raise ValueError(f"数据库缺失但仍存在日志：{path}")
            continue
        try:
            with closing(_readonly(path)) as db:
                _verify(db, name, full=full)
        except sqlite3.Error as exc:
            raise ValueError(f"数据库无法读取：{path}") from exc


def _backup(source: Path, staged: Path) -> None:
    """Use SQLite's snapshot API so committed WAL rows are included."""
    busy_since = time.monotonic()

    def progress(status: int, remaining: int, total: int) -> None:
        nonlocal busy_since
        if status not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            busy_since = time.monotonic()
        elif time.monotonic() - busy_since > 10:
            raise RuntimeError(f"数据库正在使用：{source}")

    try:
        with closing(_readonly(source)) as old, closing(sqlite3.connect(staged)) as new:
            old.backup(new, pages=1024, progress=progress)
            _verify(new, source.name, full=True)
    except sqlite3.Error as exc:
        raise ValueError(f"无法备份数据库：{source}") from exc


def _check_distribution(directory: Path) -> None:
    for name in ("manifest.json", "VERSION.txt", "vastarmorai-secrets.json"):
        check_link(directory / name)
    marker = read_json(directory / "manifest.json")
    expected = {
        "product": "vastarmorai", "version": LEGACY_VERSION,
        "platform": "windows" if os.name == "nt" else "linux", "architecture": "x86_64", "bundleFormat": "onedir",
    }
    if (any(marker.get(key) != value for key, value in expected.items())
            or (directory / "VERSION.txt").read_text(encoding="utf-8").strip() != LEGACY_VERSION):
        raise ValueError(f"请选择同平台的 vastarmorai {LEGACY_VERSION} 目录")


def _configuration(directory: Path, config_path: Path, layout: Layout) -> dict:
    """Rebase shipped files, retaining absolute references to user-owned external resources."""
    config = read_json(config_path)
    if isinstance(config.get("logging"), dict):
        config["logging"].pop("directory", None)
    config = validate_configuration_data(config)

    def relocate(value: str, *resources: tuple[str, Path]) -> str:
        absolute = resolve_path(value, config_path.parent)
        for folder, target in resources:
            root = directory / folder
            if absolute.is_relative_to(root):
                return str(target / absolute.relative_to(root))
        reference = Path(value).expanduser()
        return str(reference if reference.is_absolute() else absolute)

    config["$schema"] = str(layout.user.config / "vastarmorai.schema.json")
    llama = config["llamaServer"]
    for field in ("installDirectory", "modelsRoot"):
        llama[field] = relocate(llama[field])
    presets = ("configure", layout.user.config / "configure")
    llama["modelsPreset"] = relocate(llama["modelsPreset"], presets)
    for service in config["mcpServers"]:
        settings = service["settings"]
        if service["type"] == "materials":
            settings["root"] = relocate(
                settings["root"], ("src/vastarmorai-materials", layout.user.data / "src/vastarmorai-materials"),
                ("src/data", layout.user.data / "src/data"),
            )
        elif service["type"] == "websearch" and "referencesFile" in settings:
            settings["referencesFile"] = relocate(settings["referencesFile"], presets)
    return validate_configuration_data(config)


def validate_keys(path: Path, *, strict: bool = True) -> dict:
    check_link(path)
    if not path.exists():
        return {"keys": {}}
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("搜索密钥文件必须是独立的常规文件")
    raw = read_json(path)
    if (not isinstance(raw.get("keys"), dict)
            or (strict and any(value != "" and not valid_provider_key(value) for value in raw["keys"].values()))):
        raise ValueError("搜索密钥文件格式不兼容")
    return raw


def _resources(directory: Path, config: Path, old: Path, layout: Layout, origin: dict) -> dict[str, Source]:
    validate_data(old)
    files: dict[str, Source] = {
        layout.config_key: encoded(_configuration(directory, config, layout)),
        KEYS: encoded(validate_keys(directory / "vastarmorai-secrets.json")),
    }
    check_link(directory / "src")
    for folder, area in (("configure", "config"), ("src/vastarmorai-materials", "data"),
                         ("src/data", "data"), ("logs", "state")):
        for item in files_under(directory / folder):
            files[area + "/" + item.relative_to(directory).as_posix()] = item
    if (old / CREDENTIAL).exists():
        files["profile/" + CREDENTIAL] = encoded(read_json(old / CREDENTIAL))
    for name in DATABASES:
        if (old / name).exists():
            files["profile/" + name] = partial(_backup, old / name)

    # Account for WAL, transaction files and all roots that share a filesystem.
    required = {}
    devices = {}
    for key, source in files.items():
        root = layout.roots[key.partition("/")[0]]
        if root not in devices:
            parent = root
            while not parent.exists():
                parent = parent.parent
            devices[root] = (parent, parent.stat().st_dev, shutil.disk_usage(parent).free)
        parent, device, free = devices[root]
        if callable(source):
            database = old / Path(key).name
            wal = old / (database.name + "-wal")
            size = 2 * (database.stat().st_size + (wal.stat().st_size if wal.exists() else 0))
        else:
            size = source.stat().st_size if isinstance(source, Path) else len(source)
        required[device] = required.get(device, 64 * 1024**2) + size
        if required[device] > free:
            raise OSError(f"迁移空间不足：{parent}")
    log = f"state/migrations/{layout.identifier}.json" if layout.identifier else "state/migration.json"
    files[log] = encoded({
        "source": origin, "target": str(layout.config), "layoutVersion": installation.LAYOUT_VERSION,
        **installation.DATA_FORMATS, "files": sorted(files),
    })
    return files


def import_legacy(directory: Path, *, config_path: Path | None = None, state_root: Path | None = None) -> Path:
    """Import once. The original profile remains the recovery point."""
    directory = directory.expanduser().resolve(strict=True)
    _check_distribution(directory)
    check_link(directory / ".runtime")
    if config_path is None:
        check_link(directory / "vastarmorai.json")
    config = state.canonical_config(config_path or directory / "vastarmorai.json")
    base = (state_root or directory / ".runtime").expanduser().resolve()
    old = state.state_dir(config, base=base)

    def has_data(root: Path) -> bool:
        return any((root / name).exists() for name in (CREDENTIAL, *DATABASES, "runtime.json"))

    message = f"所选旧版状态根不含此配置的运行目录，请恢复旧版原始路径或选择正确的配置：{old}"
    if state_root is not None and not old.is_dir():
        raise ValueError(message)
    origin = {"directory": str(directory), "config": str(config), "state": str(base), "version": LEGACY_VERSION}
    layout = Layout(installation.paths())
    old_settings = state.state_dir(directory / "vastarmorai-secrets.json", base=directory / ".runtime") / "settings"
    check_link(old_settings.parent)
    with ExitStack() as stack:
        stack.enter_context(layout.locked())
        profiles = layout.previous.get("profiles", {})
        previous = profiles.get(old.name)
        if profiles and layout.previous["importedFrom"]["directory"] != str(directory):
            raise ValueError("已导入其他旧版目录，拒绝合并共享资源")
        if profiles and old.name != layout.previous["defaultProfile"]:
            layout.select(old.name)
        for target in (*layout.roots.values(), layout.runtime):
            target = state.io_directory(target.resolve())
            for source in (state.io_directory(directory), state.io_directory(config), old):
                if source.is_relative_to(target) or target.is_relative_to(source):
                    raise ValueError("旧版与安装版目录不能重叠")
        if previous:
            if (previous.get("source") != origin or previous.get("config") != str(layout.config)
                    or previous.get("data") != str(layout.roots["profile"])
                    or previous.get("runtime") != str(layout.runtime)):
                raise ValueError("旧版来源或目标状态根已更改，请恢复原有路径和环境变量")
            validate_configuration_data(read_json(layout.target(layout.config_key)))
            validate_keys(layout.target(KEYS))
            if any(not layout.target("profile/" + name).is_file() for name in previous["files"]):
                raise ValueError("上次导入的数据不完整，请检查原有状态根")
            validate_data(layout.roots["profile"], full=True)
            layout.register(layout.config)
            return layout.config
        # Moving a portable distribution changes the hash of its default configuration.
        # Never guess which sibling contains the intended account or silently import an empty one.
        if not old.is_dir() and base.is_dir() and any(
            re.fullmatch("[0-9a-f]{24}", item.name) and has_data(item) for item in base.iterdir()
        ):
            raise ValueError(message)
        layout.note_lock(layout.runtime)
        for root in (old, old_settings, layout.runtime):
            check_link(root)
            stack.enter_context(state.LauncherLock(root, timeout=0))
        if any((root / "runtime.json").exists() for root in (old, layout.runtime)):
            raise RuntimeError("请先正常停止旧版及安装版服务，再导入配置")
        for pending in (old_settings / "pending.json", layout.pending_settings):
            if pending.exists():
                raise ValueError(f"设置尚未写完，请先使用原版本完成恢复：{pending}")
        target = layout.roots["profile"]
        if any((target / name).exists() for name in (CREDENTIAL, *DATABASES)) or any(target.glob("*.sqlite3-*")):
            raise ValueError("安装版已有管理员凭据或数据库，拒绝覆盖")
        resources = _resources(directory, config, old, layout, origin)
        layout.prepare(imported=resources, origin=origin)
        layout.register(layout.config)
    return layout.config
