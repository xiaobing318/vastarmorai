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
from typing import Callable, Iterator

from vastarmorai_mcp_runtime.paths import UserPaths, checked_path, home_lease, ordinary_path, paths

from . import __version__, state
from .state import require_managed_config
from .config import read_json, resolve_path, validate_configuration_data
from .materials_sync import DATABASE_FILES, VECTOR_FILES

LAYOUT_VERSION = 1
DATA_FORMATS = {
    "configurationVersion": 4,
    "sessionVersion": 3,
    "sessionApplicationId": "0x56415349",
    "analyticsVersion": "0.11.0",
    "credentialAlgorithm": "pbkdf2-sha256",
}
CONFIG = "config/vastarmorai.json"
KEYS = "config/vastarmorai-secrets.json"
LAYOUT = "config/layout.json"
CATALOG = "config/managed-configs.json"
RESOURCE_PREFIXES = ("config/configure/", "data/src/")
MATERIALS = "data/src/vastarmorai-materials/"
# Only the application can authorize retirements. Keep the list cumulative for skipped
# upgrades, remove reintroduced names and pin retirement_digest() when the list is nonempty.
RETIRED_MATERIALS: tuple[str, ...] = ()
RETIREMENT_SHA256 = ""
Source = Path | bytes | Callable[[Path], None]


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
        "config/vastarmorai.schema.json": root / "vastarmorai.schema.json",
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


def _protected_paths(user: UserPaths, config: Path, raw: dict, *, strict: bool = False) -> set[str]:
    """Retain physical paths even when an external configuration is later removed."""
    protected: set[str] = set()
    builtin = {ordinary_path(user.data) / "src/vastarmorai-materials", ordinary_path(user.data) / "src/data"}

    def remember(value: object, base: Path, *, materials: bool = False) -> Path | None:
        # A malformed path must remain editable on the desktop diagnostics page.
        if not isinstance(value, str) or not value:
            return None
        try:
            path = resolve_path(value, base)
        except (OSError, ValueError):
            if strict:
                raise
            return None
        if not materials or ordinary_path(path) not in builtin:
            protected.add(str(path))
        return path

    llama = raw.get("llamaServer")
    if isinstance(llama, dict):
        remember(llama.get("installDirectory"), config.parent)
        models = remember(llama.get("modelsRoot"), config.parent)
        if models is not None:
            remember(llama.get("modelsDirectory"), models)
    servers = raw.get("mcpServers")
    if isinstance(servers, list):
        for service in servers:
            if (isinstance(service, dict) and service.get("type") == "materials"
                    and isinstance(service.get("settings"), dict)):
                remember(service["settings"].get("root"), config.parent, materials=True)
    return protected


def _can_enroll_vectors(cache: Path) -> bool:
    """Claim only an unused cache name. Unsafe caches must not block keyword search."""
    try:
        return not any(checked_path(cache / name).exists() for name in VECTOR_FILES)
    except (OSError, ValueError):
        return False


class Layout:
    """Serialize initialization, resource refresh and legacy import with settings edits."""

    def __init__(self, user: UserPaths):
        state.check_home(user)
        self.user = user
        self.managed = {key: str(getattr(user, key)) for key in ("config", "data", "state", "cache")}
        self.roots = {key: state.io_directory(Path(value)) for key, value in self.managed.items()}
        self.select()
        self.journal = user.config / "layout-pending.json"
        self.marker = user.config / "layout.json"
        self.previous: dict = {}
        self.pending_settings = state.io_directory(user.config / ".settings/pending.json")
        self.created_locks: set[str] = set()

    def select(self, identifier: str = "") -> None:
        if not isinstance(identifier, str) or (identifier and not re.fullmatch("[0-9a-f]{24}", identifier)):
            raise ValueError("无效的用户配置标识")
        self.identifier = identifier
        self.config_key = f"config/profiles/{identifier}/vastarmorai.json" if identifier else CONFIG
        self.config = self.user.config / self.config_key.removeprefix("config/")
        self.roots["profile"], self.runtime = self.locations(self.config)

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
            self.recover()
            self.select()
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
                    raise ValueError("数据布局或应用版本不兼容，未改写用户数据")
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
                self.previous = document
            yield

    def recover(self) -> None:
        """Replay only complete, verified staging sets. Never overwrite an intervening edit."""
        pending = state.read_json(self.journal)
        if pending is None:
            return
        self.select(pending.get("profile", ""))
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
                    or (entry.get("before") is not None and not valid_digest(entry["before"]))
                    or (ready and not entry.get("remove") and not valid_digest(entry.get("after")))):
                raise ValueError("迁移文件记录损坏")
            if entry.get("remove") and (not entry["name"].startswith(RESOURCE_PREFIXES)
                                        or not valid_digest(entry.get("before")) or "after" in entry):
                raise ValueError("迁移文件记录损坏")
            target = self.target(entry["name"])
            if entry.get("remove"):
                checked_path(target)
            staged = target.with_name(f".{token}-{index}.tmp")
            check_link(staged)
            replace = ready and digest(target) != entry.get("after")
            if replace and (digest(target) != entry.get("before") or digest(staged) != entry.get("after")):
                raise ValueError(f"迁移期间文件内容已改变，停止恢复：{target}")
            verified.append((entry, target, staged, replace))
        if entries[-1]["name"] != LAYOUT:
            raise ValueError("迁移记录缺少完整的布局标记")
        for entry, target, staged, replace in verified:
            if replace:
                if digest(target) != entry.get("before"):
                    raise ValueError(f"迁移期间文件内容已改变，停止恢复：{target}")
                if entry.get("remove"):
                    checked_path(target).unlink()
                else:
                    os.replace(staged, target)
            staged.unlink(missing_ok=True)
            if not ready and target.suffix == ".sqlite3":
                for suffix in ("-wal", "-shm", "-journal"):
                    staged.with_name(staged.name + suffix).unlink(missing_ok=True)
        self.journal.unlink()

    def publish(self, changes: dict[str, Source | None], marker: dict) -> None:
        """Stage on the destination volumes. Commit the layout marker last."""
        changes[LAYOUT] = encoded(marker)
        previous = self.previous.get("templates", {})
        pending = {
            "id": uuid.uuid4().hex, "ready": False, "profile": self.identifier,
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
                if callable(source):
                    source(staged)
                entry["after"] = digest(staged)
                if entry["name"] == self.config_key:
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
        for config in configs:
            raw = validate_configuration_data(read_json(require_managed_config(config, self.user)))
            protected.update(ordinary_path(Path(p)) for p in _protected_paths(self.user, config, raw, strict=True))
        return protected

    def _retire(self, keys: list[str], changes: dict[str, Source | None], hashes: dict[str, str],
                owned: set[str]) -> list[str]:
        if not keys or not self.previous:
            return []
        try:
            protected = self._protected_roots()
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("无法确认受保护目录，跳过资料退役：%s", exc)
            return keys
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

    def prepare(self, *, imported: dict[str, Source] | None = None, origin: dict | None = None,
                custom_only: bool = False) -> None:
        previous = self.previous.get("templates", {})
        owned = set(self.previous.get("managedFiles", []))
        changes: dict[str, Source | None] = {}
        hashes = dict(previous)
        conflicts = []
        # An additional account only contributes its own configuration and database.
        if not self.identifier:
            sources = templates(self.user)
            for key, source in sources.items():
                if custom_only and key == CONFIG:
                    continue
                new = digest(source) if isinstance(source, Path) else hashlib.sha256(source).hexdigest()
                if new is None:
                    raise ValueError(f"缺少安装资源：{key}")
                hashes[key] = new
                current = digest(self.target(key))
                # A previous uninstall may have protected a model preset or material.
                # Unowned resources stay outside template refresh and future deletion,
                # even if they happen to match this release byte for byte.
                if (current is not None and key.startswith(RESOURCE_PREFIXES)
                        and key not in owned and imported is None):
                    continue
                if not self.previous and current is not None:
                    raise ValueError(f"用户文件已存在且缺少布局记录：{key}")
                if imported is not None and key.startswith(RESOURCE_PREFIXES) and key not in imported:
                    # Do not resurrect a resource removed from the old distribution.
                    if current is not None:
                        if key not in owned or current != previous.get(key):
                            raise ValueError(f"共享资源发生冲突，拒绝覆盖：{key}")
                        changes[key] = None
                    continue
                if current == previous.get(key) and current != new and (key != CONFIG or key not in previous):
                    changes[key] = source
            if imported is None:
                # Publish replacements before removing the old names in the same journal.
                conflicts = self._retire(_retirement_keys(sources), changes, hashes, owned)

        marker = {
            **self.previous, "layoutVersion": LAYOUT_VERSION, "applicationVersion": __version__,
            "managedPaths": self.managed, "templates": hashes, "formats": DATA_FORMATS,
            "profiles": dict(self.previous.get("profiles", {})),
        }
        if not self.identifier and imported is None:
            marker.pop("retirementConflicts", None)
            if conflicts:
                marker["retirementConflicts"] = conflicts
                logging.getLogger(__name__).warning("已保留有冲突的退役资料，请人工核对：%s", "、".join(conflicts))
        if imported is not None and origin is not None:
            shared = {key for key in imported if key == KEYS or key.startswith(RESOURCE_PREFIXES)}
            if self.identifier and set(marker["sharedFiles"]) != shared:
                raise ValueError("旧版共享资源清单已改变，拒绝覆盖")
            for key, source in imported.items():
                target = self.target(key)
                current = digest(target)
                if self.identifier and (key in shared or key.startswith("state/logs/")):
                    if key == KEYS:
                        identical = current is not None and read_json(target) == json.loads(source)
                    else:
                        identical = isinstance(source, Path) and current == digest(source)
                    if not identical and (key in shared or current is not None):
                        raise ValueError(f"共享资源发生冲突，拒绝覆盖：{key}")
                    if identical:
                        continue
                if current != previous.get(key) or (current is not None and key not in owned):
                    raise ValueError(f"安装版文件已更改，拒绝覆盖：{key}")
                changes[key] = source
            old_id = state.state_dir(origin["config"], base=Path(origin["state"])).name
            if not self.identifier:
                marker["defaultProfile"] = old_id
                marker["importedFrom"] = origin
                marker["sharedFiles"] = sorted(shared)
            else:
                marker["applicationVersion"] = self.previous["applicationVersion"]
            marker["profiles"][old_id] = {
                "source": origin, "config": str(self.config),
                "data": str(self.roots["profile"]), "runtime": str(self.runtime),
                "files": [key.removeprefix("profile/") for key in imported if key.startswith("profile/")],
            }
        owned.update({LAYOUT, CATALOG, *self.created_locks})
        for key, source in changes.items():
            name = self.relative(self.target(key)) if key.startswith("profile/") else key
            if name and source is not None:
                owned.add(name)
            elif name:
                owned.discard(name)
        marker["managedFiles"] = sorted(owned)
        self.publish(changes, marker)
        self.previous = marker

    def _catalog(self) -> dict:
        document = state.read_json(self.target(CATALOG))
        if document is None:
            document = {"version": 1, "profiles": []}
        records = document.get("profiles")
        if document.get("version") != 1 or not isinstance(records, list):
            raise ValueError("用户配置登记记录损坏")
        for record in records:
            if (not isinstance(record, dict) or not isinstance(record.get("preexisting"), dict)
                    or not all(isinstance(record.get(name), str) for name in ("config", "data", "runtime", "logs"))
                    or not isinstance(record.get("protectedPaths", []), list)
                    or not all(isinstance(p, str) and Path(p).is_absolute() for p in record.get("protectedPaths", []))
                    or not all(isinstance(record["preexisting"].get(name), list) for name in ("data", "runtime", "logs"))):
                raise ValueError("用户配置登记记录损坏")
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
        protected = _protected_paths(self.user, config, raw)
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
                if legacy or new_cache or merged != record.get("protectedPaths"):
                    record["protectedPaths"] = merged
                    state.write_json(path, document)
                return
        previous = {}
        owned = set(self.previous["managedFiles"])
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
                        "materialsEnrolled": True, "vectorCacheEnrolled": _can_enroll_vectors(cache)})
        state.write_json(path, document)


def _prepare(layout: Layout, config: Path, *, default: bool) -> None:
    from .migration import validate_data, validate_keys

    with layout.locked():
        require_managed_config(config, layout.user)
        seeded = CONFIG in layout.previous.get("templates", {})
        if default and seeded:
            if read_json(layout.target(CONFIG)).get("configurationVersion") != DATA_FORMATS["configurationVersion"]:
                raise ValueError("Unsupported configurationVersion (expected 4)")
        elif not default:
            validate_configuration_data(read_json(config))
        validate_keys(layout.target(KEYS), strict=False)
        refresh = layout.previous.get("applicationVersion") != __version__
        validate_data(layout.locations(config)[0], full=refresh)
        if refresh or (default and not seeded):
            layout.prepare(custom_only=not default)
        layout.register(config)


def initialize() -> Path:
    """Initialize once and refresh unchanged distribution resources on an upgrade."""
    layout = Layout(paths())
    _prepare(layout, layout.config, default=True)
    return layout.config


def prepare_config(config_path: Path) -> None:
    """Validate only the selected account and its shared resources before launch."""
    layout = Layout(paths())
    config = require_managed_config(config_path, layout.user)
    if config == state.canonical_config(layout.config):
        initialize()
    else:
        _prepare(layout, config, default=False)


def imported_configs() -> list[Path]:
    """Return only paths derived from the current user's enrolled profile identifiers."""
    layout = Layout(paths())
    if not layout.marker.exists() and not layout.journal.exists():
        return []
    with layout.locked():
        result = []
        for identifier in layout.previous.get("profiles", {}):
            layout.select("" if identifier == layout.previous["defaultProfile"] else identifier)
            result.append(layout.config)
        return result
