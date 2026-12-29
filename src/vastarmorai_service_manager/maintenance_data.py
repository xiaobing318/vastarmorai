"""Remove only enrolled files after a confirmed uninstall, preserving unclaimed content."""

from __future__ import annotations

import errno
import os
import re
import stat
from pathlib import Path

from vastarmorai_mcp_runtime.paths import UserPaths

from . import __version__, state
from .deployment_paths import DATA_FORMATS, LAYOUT_VERSION, catalog_profiles, protected_paths
from .materials_sync import DATABASE_FILES, VECTOR_DATABASE, VECTOR_FILES, VECTOR_REGISTRATION
from .materials_sync.ownership import is_owned, registration
from .update_package import UpdateError, cache_records, cached_record, version_key

_SIDECARS = ("", "-wal", "-shm", "-journal")
_RESOURCE_FILES = {"resources.sqlite3" + suffix for suffix in _SIDECARS}
_DATA_FILES = {"admin-auth.json", "resource-monitor.json"} | {
    db + suffix for db in ("analytics.sqlite3", "sessions.sqlite3") for suffix in _SIDECARS
}
_STATE_FILES = {"launcher.lock", "last-run.json", "stop-request.json"}
_LOG = re.compile(
    r"(?:launcher|supervisor|gateway|llama|embedding|(?=.{1,64}\.)vastarmorai-mcp-[a-z0-9]+(?:-[a-z0-9]+)*)"
    r"\.log(?:\.(?:[1-9][0-9]?|100))?"
)


def _ordinary(path: Path) -> Path:
    value = str(path)
    if os.name == "nt":
        if value.startswith("\\\\?\\UNC\\"):
            return Path("\\\\" + value[8:])
        return Path(value.removeprefix("\\\\?\\"))
    return path


def _safe(path: Path) -> None:
    if (not path.is_absolute() or ".." in path.parts
            or any(p.is_symlink() or p.is_junction() for p in (path, *path.parents))):
        raise RuntimeError(f"路径包含链接、联接或重定向，已保留：{path}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if ((os.name != "nt" and info.st_uid != os.getuid())
            or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
            or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise RuntimeError(f"无法核验文件归属，已保留：{path}")


def _relative(name: str) -> Path:
    path = Path(name)
    if (not path.name or path.anchor or ".." in path.parts or ":" in name or "\\" in name
            or os.name == "nt" and os.path.isreserved(path)):
        raise RuntimeError("清理清单含有无效的相对路径")
    return path


def _document(path: Path) -> dict | None:
    _safe(path)
    return state.read_json(path)


def _vector_cache_files(directory: Path) -> set[Path]:
    """A missing or replaced cache must never authorize removing another database."""
    _safe(directory)
    if not directory.is_dir():
        return set()
    for name in VECTOR_FILES:
        _safe(directory / name)
        if name not in (VECTOR_DATABASE, VECTOR_REGISTRATION) and (directory / name).exists():
            return set()
    from .materials_sync import vector_cache

    marker = directory / VECTOR_REGISTRATION
    database = directory / VECTOR_DATABASE
    if not database.exists() and vector_cache.registered_marker(marker):
        return {marker}
    return {marker, database} if vector_cache.is_owned(database) else set()


def _materials_caches(directory: Path, database: Path) -> set[Path]:
    """Only remove the two private caches bound to this enrolled database."""
    uid = (registration(database) or {}).get("uuid")
    known = set()
    if uid:
        for kind in ("materials-reviews", "materials-wechat"):
            path = directory / f"{kind}-{uid}.json"
            try:
                data = _document(path) or {}
            except (ValueError, RecursionError):
                continue
            if data.get("uuid") == uid and data.get("cache") == kind:
                known.add(path)
    return known


def _profile_files(entry: dict, user: UserPaths, keep: set[Path]) -> set[Path]:
    config = Path(entry["config"])
    known = set()
    for area, base in (("data", user.data), ("runtime", user.state), ("logs", user.state)):
        directory = _ordinary(Path(entry[area]))
        expected = user.state / "logs" if area == "logs" else state.state_dir(config, base=base)
        if directory != _ordinary(expected):
            raise RuntimeError("配置登记目录与数据目录不一致，已保留用户数据")
        # Keep the same path representation as the inventory, including long Windows roots.
        directory = base / expected.name
        _safe(directory)
        original = entry["preexisting"][area]
        keep.update(directory / _relative(name) for name in original)
        # Keep a preexisting monitoring database and its journals together.
        if area == "data" and _RESOURCE_FILES.isdisjoint(original):
            known.update(directory / name for name in _RESOURCE_FILES)
        if area == "data" and entry.get("vectorCacheEnrolled") is True:
            known.update(_vector_cache_files(user.cache / directory.name))
        if area == "data" and entry.get("knowledgeCacheEnrolled") is True:
            known.update(_vector_cache_files(user.cache / directory.name / "knowledge"))
        if area == "data" and entry.get("materialsEnrolled") is True and "materials.activation.json" not in original:
            activation = directory / "materials.activation.json"
            try:
                record = _document(activation) or {}
            except ValueError:
                record = {}
            if record.get("format") == "vastarmorai-materials-activation-v1":
                known.add(activation)
        if area == "data" and entry.get("materialsEnrolled") is True and DATABASE_FILES.isdisjoint(original):
            database = directory / "materials.sqlite3"
            # Preserve migration and rollback files together until recovery is complete.
            pending = DATABASE_FILES - {database.name, "materials.registration.json"}
            if not any(os.path.lexists(directory / name) for name in pending) and is_owned(database):
                from .materials_sync.knowledge_intake import owned_files

                known.update((database, directory / "materials.registration.json"))
                known.update(_materials_caches(user.cache / directory.name, database))
                known.update(owned_files(database))
        if area != "logs":
            known.update(directory / name for name in (_DATA_FILES if area == "data" else _STATE_FILES))
        elif directory.is_dir():
            for run in directory.iterdir():
                if not re.fullmatch("[a-f0-9]{32}", run.name):
                    continue
                _safe(run)
                marker = run / ".vastarmorai-log-run.json"
                content = _document(marker)
                if (content and content.get("application") == "vastarmorai"
                        and content.get("runId") == run.name and content.get("formatVersion") == 1):
                    known.add(marker)
                    known.update(path for path in run.iterdir() if _LOG.fullmatch(path.name))
    return known


def _cache_files(cache: Path, residuals: set[Path] | None = None, *,
                 deferred: dict[Path, dict] | None = None) -> set[Path]:
    known = set()
    directory = cache / "updates"
    marker = directory / "managed-packages.json"
    try:
        packages = _document(marker)
        records = cache_records(packages)
    except (UpdateError, OSError, ValueError, RecursionError):
        if residuals is not None:
            residuals.add(directory)
    else:
        if packages is not None:
            known.add(marker)
        for name, candidates in records.items():
            path = directory / name
            record = cached_record(path, candidates, verify=deferred is None)
            if record:
                known.add(path)
                if deferred is not None:
                    deferred[path] = record
            elif os.path.lexists(path) and residuals is not None:
                residuals.add(directory)
    web = cache / "webengine"
    _safe(web)
    if web.is_dir():
        for app in web.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", app.name):
                continue
            marker = app / ".vastarmorai-webengine.json"
            if _document(marker) != {"version": 1, "key": app.name}:
                continue
            known.add(marker)
            for name in ("storage", "cache"):
                area = app / name
                _safe(area)
                if area.is_dir():
                    for folder, _, files in area.walk():
                        for filename in files:
                            if re.fullmatch(
                                r"(?:Cookies|History|Web Data|Login Data|Network Persistent State|Visited Links|"
                                r"Preferences|TransportSecurity|QuotaManager|Session Storage|CURRENT|LOCK|LOG(?:\.old)?|"
                                r"MANIFEST-\d+|\d+\.(?:log|ldb)|data_\d+|index|the-real-index|"
                                r"[a-f0-9]{16}_[0-9s])(?:-journal|-wal|-shm)?", filename,
                            ):
                                known.add(folder / filename)
    return known


def managed_roots(
    configs: tuple[Path, ...] = (), *, user: UserPaths | None = None, residuals: set[Path] | None = None,
    _packages: dict[Path, dict] | None = None,
) -> tuple[set[Path], set[Path]]:
    """Derive a file list from this account's layout. Never recursively delete a root."""
    user = user or state.paths()
    _safe(user.home)
    roots = {name: getattr(user, name) for name in ("cache", "data", "state", "config")}
    areas = set(roots.values())
    for root in areas:
        _safe(root)
        if any(other in root.parents for other in areas):
            raise RuntimeError("应用目录相互嵌套，无法安全清理")
    if os.name != "nt":
        # Path.is_mount() cannot identify bind mounts on the same filesystem.
        for line in Path("/proc/self/mountinfo").read_text(errors="surrogateescape").splitlines():
            mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split(" ")[4]))
            if any(mount.is_relative_to(root) for root in areas):
                raise RuntimeError(f"检测到挂载目录，已保留：{mount}")
    marker = user.config / "layout.json"
    if (user.config / "layout-pending.json").exists() or (user.config / ".settings/pending.json").exists():
        raise RuntimeError("设置或数据迁移尚未完成，已保留用户数据")
    layout = _document(marker)
    # During repeated preflight only check file identity. Hash each package once, at deletion.
    known = _cache_files(user.cache, residuals, deferred=_packages if _packages is not None else {})
    catalog_path = user.config / "managed-configs.json"
    if layout is None and not (user.config / "vastarmorai.json").exists() and not catalog_path.exists():
        # Uninstall from the first-run screen, before any configuration was created.
        return _checked_inventory(areas, known)
    if (not layout or type(layout.get("layoutVersion")) is not int or layout["layoutVersion"] != LAYOUT_VERSION
            or layout.get("formats") != DATA_FORMATS or not isinstance(layout.get("profiles"), dict)
            or not isinstance(layout.get("managedFiles"), list)
            or not all(isinstance(name, str) for name in layout["managedFiles"])
            or layout.get("managedPaths") != {k: str(v) for k, v in roots.items()}
            or version_key(layout.get("applicationVersion")) > version_key(__version__)):
        raise RuntimeError("用户数据布局或目录与初始化记录不一致，无法安全清理")
    managed = set(layout["managedFiles"])
    for name in managed:
        area, _, relative = name.partition("/")
        if area not in roots:
            raise RuntimeError("清理清单区域无效")
        path = roots[area] / _relative(relative)
        # The general layout must not independently enroll a name in the updates cache.
        if not path.is_relative_to(user.cache / "updates"):
            known.add(path)

    sources = [layout.get("importedFrom", {})]
    default = user.config / "vastarmorai.json"
    documents = set(configs) - {default}
    if default in known or default.exists():
        documents.add(default)
    for profile in layout["profiles"].values():
        sources.append(profile["source"])
        documents.add(Path(profile["config"]))
    keep = set()
    profiles: dict[Path, list[dict]] = {}
    catalog = _document(catalog_path)
    if catalog is None and catalog_path in known:
        raise RuntimeError("缺少用户配置登记，已保留用户数据")
    if catalog is not None:
        try:
            records = catalog_profiles(catalog)
        except ValueError as exc:
            raise RuntimeError("用户配置登记损坏，已保留用户数据") from exc
        for item in records:
            config = Path(item["config"])
            documents.add(config)
            profiles.setdefault(config, []).append(item)
    for origin in sources:
        for key in ("directory", "config", "state"):
            if key in origin:
                keep.add(Path(origin[key]).resolve())
    for config in documents:
        try:
            if not config.is_absolute() or state.require_managed_config(config, user) != config:
                raise ValueError
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"用户配置登记无效，已保留用户数据：{config}") from exc
        _safe(config)
        entries = profiles.get(config, [])
        history = {Path(value) for item in entries for value in item.get("protectedPaths", [])}
        try:
            protected = protected_paths(user, config, state.read_json(config) or {}, managed)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError):
            raise RuntimeError(f"无法检查模型及外部资料目录：{config}") from None
        keep.update(history | protected)
        for entry in entries:
            known.update(_profile_files(entry, user, keep))
    keep = {_ordinary(path) for path in keep}
    if any(any(_ordinary(root).is_relative_to(path) for root in areas) for path in keep):
        raise RuntimeError("应用目录与受保护的资源重叠，无法安全清理")
    return _checked_inventory(areas, {item for item in known if not any(_ordinary(item).is_relative_to(p) for p in keep)})


def _checked_inventory(roots: set[Path], files: set[Path]) -> tuple[set[Path], set[Path]]:
    """Reject unsafe entries during preflight and again before the first deletion."""
    for file in files:
        if not any(root in file.parents for root in roots):
            raise RuntimeError("清理目标超出托管目录")
        _safe(file)
        if file.exists() and not file.is_file():
            raise RuntimeError(f"已登记文件被替换：{file}")
    return roots, files


def purge(configs: tuple[Path, ...] = (), *, user: UserPaths | None = None) -> tuple[Path, ...]:
    """Remove enrolled files while the maintenance caller holds the exclusive HOME lease."""
    residuals = set()
    packages = {}
    roots, files = managed_roots(configs, user=user, residuals=residuals, _packages=packages)
    # Leave the inventories until the end for interrupted cleanups.
    directories = set()
    markers = ("managed-packages.json", "managed-configs.json", "layout.json")
    for file in sorted(files, key=lambda item: markers.index(item.name) if item.name in markers else -1):
        _safe(file)
        if file.exists():
            if file in packages and not cached_record(file, [packages[file]]):
                residuals.add(file.parent)
                continue
            state.io_directory(file).unlink()
            for parent in file.parents:
                directories.add(parent)
                if parent in roots:
                    break
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        try:
            _safe(directory)
            directory.rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                raise
    return tuple(sorted(residuals))
