"""Prepare the installed user's editable resources without modifying program files."""

from __future__ import annotations

import hashlib
import json
import logging
import ntpath
import os
import re
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from vastarmorai_mcp_runtime.paths import UserPaths, checked_path, home_lease, ordinary_path, paths

from . import __version__, state
from .state import require_managed_config
from .config import read_json, validate_configuration_data
from .deployment_paths import (
    CONFIGURATION_VERSION, DATA_FORMATS, LAYOUT_VERSION, catalog_profiles, protected_paths, resolve_path,
)
from .materials_sync import DATABASE_FILES, VECTOR_FILES

CONFIG = "config/vastarmorai.json"
KEYS = "config/vastarmorai-secrets.json"
SCHEMA = "config/vastarmorai.schema.json"
LAYOUT = "config/layout.json"
CATALOG = "config/managed-configs.json"
RESOURCE_PREFIXES = ("config/configure/", "data/src/")
MATERIALS = "data/src/vastarmorai-materials/"
# Only the application can authorize retirements. Keep the list cumulative for skipped
# upgrades, remove reintroduced names and pin retirement_digest() when the list is nonempty.
RETIRED_MATERIALS: tuple[str, ...] = ()
RETIREMENT_SHA256 = ""
Source = Path | bytes


def valid_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def encoded(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def digest(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return None


def check_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"不支持链接或联接目录：{path}")


def files_under(directory: Path) -> Iterator[Path]:
    """Do not follow links, ignore unreadable subtrees or copy devices."""
    check_link(directory)
    if not directory.exists():
        return
    for entry in directory.iterdir():
        check_link(entry)
        if entry.is_dir():
            yield from files_under(entry)
        elif entry.is_file():
            yield entry
        else:
            raise ValueError(f"无法复制特殊文件：{entry}")


def default_root() -> Path:
    root = state.application_root()
    return root / "defaults" if getattr(sys, "frozen", False) else root


def templates(user: UserPaths) -> dict[str, bytes | Path]:
    root = default_root()
    config = validate_configuration_data(read_json(root / "vastarmorai.json"))
    if not getattr(sys, "frozen", False):
        llama = config["llamaServer"]
        for field in ("installDirectory", "modelsRoot"):
            llama[field] = str(resolve_path(llama[field], root))
    for service in config["mcpServers"]:
        if service["type"] == "materials":
            settings = service["settings"]
            relative = Path(settings["root"])
            if ".." not in relative.parts and relative.is_relative_to("src"):
                settings["root"] = str(user.data / relative)
    files = {
        CONFIG: encoded(config),
        KEYS: encoded({"keys": {}}),
        SCHEMA: root / "vastarmorai.schema.json",
    }
    for folder, area in (("configure", "config"), ("src/vastarmorai-materials", "data"), ("src/data", "data")):
        for path in files_under(root / folder):
            files[area + "/" + path.relative_to(root).as_posix()] = path
    return files


def retirement_digest(sources: dict[str, bytes | Path]) -> str:
    """Bind the retirement list to the complete replacement corpus on both platforms."""
    inventory = {}
    for key in sorted(sources):
        if not key.startswith(MATERIALS):
            continue
        file = sources[key]
        if not isinstance(file, Path):
            raise ValueError(f"内置资料来源无效：{key}")
        if file.suffix.lower() in {".md", ".json"}:
            checksum = hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        else:
            checksum = digest(file)
        if checksum is None:
            raise ValueError(f"缺少安装资源：{key}")
        inventory[key] = checksum
    if not inventory:
        raise ValueError("内置资料目录为空，无法核验退役清单")
    return hashlib.sha256(encoded({"retired": RETIRED_MATERIALS, "inventory": inventory})).hexdigest()


def _retirement_keys(sources: dict[str, bytes | Path]) -> list[str]:
    if RETIRED_MATERIALS == () and not RETIREMENT_SHA256:
        return []
    from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES

    if not isinstance(RETIRED_MATERIALS, tuple) or not RETIRED_MATERIALS:
        raise ValueError("内置资料退役清单无效")
    reserved = {key.casefold() for key in sources}
    keys = []
    for name in RETIRED_MATERIALS:
        if (not isinstance(name, str) or name.split("/")[0] not in CATEGORY_DIRECTORIES.values()
                or Path(name).suffix != ".md" or "\\" in name or ":" in name
                or any(part in {"", ".", ".."} or ntpath.isreserved(part) for part in name.split("/"))
                or (MATERIALS + name).casefold() in reserved):
            raise ValueError(f"内置资料退役路径无效或冲突：{name}")
        keys.append(MATERIALS + name)
        reserved.add(keys[-1].casefold())
    if retirement_digest(sources) != RETIREMENT_SHA256:
        raise ValueError("内置资料或退役清单不完整，请检查安装资源")
    return keys


def _can_enroll_vectors(cache: Path) -> bool:
    """Claim only an unused cache name. Unsafe caches must not block keyword search."""
    try:
        return not any(checked_path(cache / name).exists() for name in VECTOR_FILES)
    except (OSError, ValueError):
        return False


class Layout:
    """Serialize initialization and resource refresh with settings edits."""

    def __init__(self, user: UserPaths):
        state.check_home(user)
        self.user = user
        self.managed = {key: str(getattr(user, key)) for key in ("config", "data", "state", "cache")}
        self.roots = {key: state.io_directory(Path(value)) for key, value in self.managed.items()}
        self.config = user.config / "vastarmorai.json"
        self.journal = user.config / "layout-pending.json"
        self.marker = user.config / "layout.json"
        self.previous: dict = {}
        self.pending_settings = state.io_directory(user.config / ".settings/pending.json")
        self.created_locks: set[str] = set()

    def locations(self, path: Path) -> tuple[Path, Path]:
        return state.data_dir(path, base=self.user.data), state.state_dir(path, base=self.user.state)

    def relative(self, path: Path) -> str | None:
        for area in self.managed:
            if path.is_relative_to(self.roots[area]):
                return area + "/" + path.relative_to(self.roots[area]).as_posix()
        return None

    def note_lock(self, directory: Path) -> None:
        path = directory / "launcher.lock"
        key = self.relative(path)
        if key and not path.exists():
            self.created_locks.add(key)

    def target(self, key: str) -> Path:
        area, _, relative = key.partition("/")
        path = Path(relative)
        if (area not in self.roots or not path.name or path.anchor or ".." in path.parts
                or (os.name == "nt" and os.path.isreserved(relative))):
            raise ValueError("无效的迁移文件路径")
        current = self.roots[area]
        check_link(current)
        for part in path.parts:
            current /= part
            check_link(current)
        return current

    @contextmanager
    def locked(self) -> Iterator[None]:
        with home_lease(self.user.home), self._settings_lock():
            yield

    @contextmanager
    def _settings_lock(self) -> Iterator[None]:
        for area in self.managed:
            check_link(self.roots[area])
        for value in self.managed.values():
            Path(value).mkdir(parents=True, exist_ok=True, mode=0o700)
        checked_path(self.pending_settings)
        self.note_lock(self.pending_settings.parent)
        with state.LauncherLock(self.pending_settings.parent):
            check_link(self.user.config / "vastarmorai-secrets.json")
            checked_path(self.journal)
            checked_path(self.marker)
            self.previous = self._read_layout()
            if self.journal.exists():
                self.recover(resuming=True)
                self.previous = self._read_layout()
            yield

    def _read_layout(self) -> dict:
        document = state.read_json(self.marker)
        if document is None and self.target(CATALOG).exists():
            raise ValueError("用户配置登记已存在且缺少布局记录")
        if document is not None:
            version = document.get("applicationVersion")
            previous = document.get("templates")
            if (type(document.get("layoutVersion")) is not int or document["layoutVersion"] != LAYOUT_VERSION
                    or not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version)
                    or tuple(map(int, version.split("."))) > tuple(map(int, __version__.split(".")))
                    or document.get("formats") != DATA_FORMATS
                    or not isinstance(document.get("profiles"), dict)
                    or not isinstance(document.get("managedFiles"), list)
                    or not all(isinstance(name, str) for name in document["managedFiles"])
                    or not isinstance(previous, dict) or KEYS not in previous
                    or not all(valid_digest(value) for value in previous.values())):
                raise ValueError("数据布局或应用版本不兼容，未改写用户数据，请选择新的空目录初始化")
            if document.get("managedPaths") != self.managed:
                raise ValueError("应用目录与初始化记录不一致，请先恢复原有的用户目录设置")
            profiles = document["profiles"]
            for key, record in profiles.items():
                if (not re.fullmatch("[0-9a-f]{24}", key) or not isinstance(record, dict)
                        or not isinstance(record.get("source"), dict)
                        or not isinstance(record.get("files"), list)
                        or not all(isinstance(name, str) for name in record["files"])
                        or not all(isinstance(record.get(name), str) for name in ("config", "data", "runtime"))):
                    raise ValueError("迁移配置登记记录损坏")
            if profiles and (document.get("defaultProfile") not in profiles
                             or not isinstance(document.get("sharedFiles"), list)
                             or not all(isinstance(name, str) for name in document["sharedFiles"])
                             or not isinstance(document.get("importedFrom"), dict)
                             or not isinstance(document["importedFrom"].get("directory"), str)):
                raise ValueError("迁移来源登记记录损坏")
        return document or {}

    def recover(self, *, resuming: bool = False) -> None:
        """Replay only complete, verified staging sets. Never overwrite an intervening edit."""
        pending = state.read_json(self.journal)
        if pending is None:
            return
        if pending.get("configurationVersion") != CONFIGURATION_VERSION:
            raise ValueError("待恢复的布局版本不兼容，未改写用户数据，请选择新的空目录初始化")
        token = pending.get("id")
        if (not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token)
                or pending.get("roots") != {k: str(v) for k, v in self.roots.items()}):
            raise ValueError("迁移记录与当前目录不一致，请检查路径和环境变量")
        entries = pending.get("files")
        ready = pending.get("ready")
        if not isinstance(entries, list) or not entries or type(ready) is not bool:
            raise ValueError("迁移记录损坏")
        verified = []
        for index, entry in enumerate(entries):
            if (not isinstance(entry, dict) or not isinstance(entry.get("name"), str)
                    or (entry["name"] not in (CONFIG, KEYS, SCHEMA, LAYOUT)
                        and not entry["name"].startswith(RESOURCE_PREFIXES))
                    or type(entry.get("remove")) is not bool
                    or (entry.get("before") is not None and not valid_digest(entry["before"]))
                    or (ready and not entry.get("remove") and not valid_digest(entry.get("after")))):
                raise ValueError("迁移文件记录损坏")
            if entry.get("remove") and (not entry["name"].startswith(RESOURCE_PREFIXES)
                                        or not valid_digest(entry.get("before")) or "after" in entry):
                raise ValueError("迁移文件记录损坏")
            target = checked_path(self.target(entry["name"]))
            staged = checked_path(target.with_name(f".{token}-{index}.tmp"))
            replace = ready and digest(target) != entry.get("after")
            if replace and (digest(target) != entry.get("before") or digest(staged) != entry.get("after")):
                raise ValueError(f"迁移期间文件内容已改变，停止恢复：{target}")
            verified.append((entry, target, staged, replace))
        if entries[-1]["name"] != LAYOUT or len({item[1] for item in verified}) != len(verified):
            raise ValueError("迁移记录缺少完整的布局标记")
        if resuming and self.previous and any(replace for _, _, _, replace in verified):
            # A stopped profile may now use a formerly managed resource as its model directory.
            protected = self._protected_roots()
            for _, target, _, replace in verified:
                if replace and any(ordinary_path(target).is_relative_to(root) for root in protected):
                    raise ValueError(f"迁移期间配置已更改，停止覆盖受保护的资源：{target}")
        for entry, target, staged, replace in verified:
            if replace:
                if digest(target) != entry.get("before"):
                    raise ValueError(f"迁移期间文件内容已改变，停止恢复：{target}")
                if entry.get("remove"):
                    checked_path(target).unlink()
                else:
                    os.replace(staged, target)
            staged.unlink(missing_ok=True)
        self.journal.unlink()

    def publish(self, changes: dict[str, Source | None], marker: dict) -> None:
        """Stage on the destination volumes. Commit the layout marker last."""
        changes[LAYOUT] = encoded(marker)
        previous = self.previous.get("templates", {})
        pending = {
            "id": uuid.uuid4().hex, "ready": False, "configurationVersion": CONFIGURATION_VERSION,
            "roots": {k: str(v) for k, v in self.roots.items()},
            "files": [{"name": name, "before": previous.get(name) if name != LAYOUT else digest(self.marker),
                       "remove": changes[name] is None}
                      for name in changes],
        }
        state.write_json(self.journal, pending)
        try:
            for index, entry in enumerate(pending["files"]):
                target = self.target(entry["name"])
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                staged = target.with_name(f".{pending['id']}-{index}.tmp")
                source = changes[entry["name"]]
                if source is None:
                    continue
                with os.fdopen(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
                    if isinstance(source, bytes):
                        output.write(source)
                    elif isinstance(source, Path):
                        with source.open("rb") as stream:
                            shutil.copyfileobj(stream, output)
                    output.flush()
                    os.fsync(output.fileno())
                entry["after"] = digest(staged)
                if entry["name"] == CONFIG:
                    validate_configuration_data(read_json(staged))
            pending["ready"] = True
            state.write_json(self.journal, pending)
        except BaseException:
            self.recover()
            raise
        self.recover()

    def _protected_roots(self) -> set[Path]:
        """Include stopped profiles and paths edited since their last launch."""
        records = self._catalog()["profiles"]
        if not records:
            raise ValueError("缺少历史目录登记")
        protected = {ordinary_path(Path(p)) for row in records for p in row.get("protectedPaths", [])}
        configs = {self.config, *(Path(row["config"]) for row in records),
                   *(Path(row["config"]) for row in self.previous["profiles"].values())}
        managed = set(self.previous["managedFiles"])
        for config in configs:
            raw = read_json(require_managed_config(config, self.user))
            validate_configuration_data(raw)
            protected.update(protected_paths(self.user, config, raw, managed))
        return protected

    def _retire(self, keys: list[str], changes: dict[str, Source | None], hashes: dict[str, str],
                owned: set[str], protected: set[Path]) -> list[str]:
        if not keys or not self.previous:
            return []
        shared = {Path(p) for p in self.previous.get("sharedFiles", [])}
        conflicts = []
        for key in keys:
            try:
                target = checked_path(self.target(key))
                if key not in owned and not target.exists():
                    continue
                if (key not in owned or key not in hashes or Path(key) in shared
                        or any(ordinary_path(target).is_relative_to(root) for root in protected)):
                    conflicts.append(key)
                    continue
                current = digest(target)
            except (OSError, ValueError):
                conflicts.append(key)
                continue
            if current is not None and current != hashes[key]:
                conflicts.append(key)
                continue
            if current is not None:
                changes[key] = None
            owned.discard(key)
            del hashes[key]
        return conflicts

    def prepare(self, *, custom_only: bool = False) -> None:
        previous = self.previous.get("templates", {})
        owned = set(self.previous.get("managedFiles", []))
        protected = self._protected_roots() if self.previous else set()
        changes: dict[str, Source | None] = {}
        hashes = dict(previous)
        sources = templates(self.user)
        for key, source in sources.items():
            if custom_only and key == CONFIG:
                continue
            target = self.target(key)
            if any(ordinary_path(target).is_relative_to(root) for root in protected):
                continue
            current = digest(checked_path(target))
            if current is not None and key not in owned:
                # 卸载后保留的预设或资料即使与模板相同，也不能接管或覆盖。
                if key.startswith(RESOURCE_PREFIXES):
                    continue
                raise ValueError(f"用户文件已存在且缺少布局记录，请选择新的空目录初始化：{key}")
            new = digest(source) if isinstance(source, Path) else hashlib.sha256(source).hexdigest()
            if new is None:
                raise ValueError(f"缺少安装资源：{key}")
            hashes[key] = new
            if current == previous.get(key) and current != new and (key != CONFIG or key not in previous):
                changes[key] = source
        conflicts = self._retire(_retirement_keys(sources), changes, hashes, owned, protected)
        owned.update({LAYOUT, CATALOG, *self.created_locks})
        owned.update(key for key, source in changes.items() if source is not None)
        marker = {
            **self.previous, "layoutVersion": LAYOUT_VERSION, "applicationVersion": __version__,
            "managedPaths": self.managed, "templates": hashes, "formats": DATA_FORMATS,
            "profiles": dict(self.previous.get("profiles", {})), "managedFiles": sorted(owned),
        }
        marker.pop("retirementConflicts", None)
        if conflicts:
            marker["retirementConflicts"] = conflicts
            logging.getLogger(__name__).warning("已保留有冲突的退役资料，请人工核对：%s", "、".join(conflicts))
        self.publish(changes, marker)
        self.previous = marker

    def _catalog(self) -> dict:
        document = state.read_json(self.target(CATALOG))
        if document is None:
            document = {"version": 1, "profiles": []}
        catalog_profiles(document)
        return document

    def register(self, config: Path) -> None:
        """Remember all used profiles, including stopped ones, without claiming existing files."""
        path = self.target(CATALOG)
        document = self._catalog()
        records = document["profiles"]
        raw = read_json(require_managed_config(config, self.user))
        logs = checked_path(self.user.state / "logs")
        data, runtime = self.locations(config)
        cache = self.roots["cache"] / data.name
        locations = {"data": data, "runtime": runtime, "logs": state.io_directory(logs)}
        entry = {"config": str(config), **{name: str(directory) for name, directory in locations.items()}}
        owned = set(self.previous["managedFiles"])
        protected = {str(path) for path in protected_paths(self.user, config, raw, owned, strict=False)}
        for record in records:
            if all(record.get(k) == v for k, v in entry.items()):
                merged = sorted(protected.union(record.get("protectedPaths", [])))
                # Older catalogs did not reserve the materials filenames. Preserve
                # anything already there before the first database-aware launch.
                legacy = "materialsEnrolled" not in record
                if legacy:
                    names = record["preexisting"]["data"]
                    names.extend(sorted(name for name in DATABASE_FILES | {"materials.activation.json"} if name not in names
                                        and checked_path(data / name).exists()))
                    record["materialsEnrolled"] = True
                new_cache = "vectorCacheEnrolled" not in record
                if new_cache:
                    record["vectorCacheEnrolled"] = _can_enroll_vectors(cache)
                new_knowledge = "knowledgeCacheEnrolled" not in record
                if new_knowledge:
                    record["knowledgeCacheEnrolled"] = _can_enroll_vectors(cache / "knowledge")
                if legacy or new_cache or new_knowledge or merged != record.get("protectedPaths"):
                    record["protectedPaths"] = merged
                    state.write_json(path, document)
                return
        previous = {}
        for area, root in locations.items():
            prior = next((r for r in records if r.get(area) == str(root)), None)
            if prior:
                previous[area] = prior["preexisting"][area]
            elif self.relative(root) is not None and root.is_dir():
                previous[area] = sorted(p.relative_to(root).as_posix() for p in files_under(root)
                                        if self.relative(p) not in owned)
            else:
                previous[area] = []
        records.append({**entry, "preexisting": previous, "protectedPaths": sorted(protected),
                        "materialsEnrolled": True, "vectorCacheEnrolled": _can_enroll_vectors(cache),
                        "knowledgeCacheEnrolled": _can_enroll_vectors(cache / "knowledge")})
        state.write_json(path, document)


def _prepare(layout: Layout, config: Path, *, default: bool, allow_repair: bool = False) -> None:
    from .migration import validate_data, validate_keys

    with layout.locked():
        require_managed_config(config, layout.user)
        seeded = CONFIG in layout.previous.get("templates", {})
        pending_import = checked_path(layout.locations(config)[0] / "materials.import.json").exists()
        if seeded or not default or pending_import:
            raw = read_json(config)
            try:
                validate_configuration_data(raw)
            except ValueError:
                if allow_repair and raw.get("configurationVersion") == CONFIGURATION_VERSION:
                    # The desktop can display invalid fields in the current format. Defer enrollment
                    # and resource updates until it saves a valid configuration.
                    return
                raise
        # Import recovery may replace files. Establish format compatibility first.
        if pending_import:
            from .materials_sync.import_materials import recover_import_locked

            with state.LauncherLock(state.state_dir(config)):
                recover_import_locked(config)
        validate_keys(layout.target(KEYS))
        refresh = layout.previous.get("applicationVersion") != __version__
        validate_data(layout.locations(config)[0], full=refresh)
        if (seeded or not default) and layout.pending_settings.is_file():
            # Finish a same-format edit before recording the profile's protected paths.
            from .admin_settings import AdminSettings

            AdminSettings(config).recover_locked()
        if refresh or (default and not seeded):
            layout.prepare(custom_only=not default)
        layout.register(config)


def initialize() -> Path:
    """Initialize once and refresh unchanged distribution resources on an upgrade."""
    layout = Layout(paths())
    _prepare(layout, layout.config, default=True)
    return layout.config


def prepare_config(config_path: Path, *, allow_repair: bool = False) -> None:
    """Validate only the selected account and its shared resources before launch."""
    layout = Layout(paths())
    config = require_managed_config(config_path, layout.user)
    _prepare(layout, config, default=config == state.canonical_config(layout.config), allow_repair=allow_repair)
