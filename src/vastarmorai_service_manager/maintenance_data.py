"""Remove only enrolled files after a confirmed uninstall, preserving unclaimed content."""

from __future__ import annotations

import errno
import os
import re
import stat
from pathlib import Path

from . import __version__, state
from .maintenance_runtime import window_key
from .update_package import UpdateError, filename as package_filename, native_platform, pending_package, version_key

_DATA_FILES = {"admin-auth.json"} | {
    db + suffix for db in ("analytics.sqlite3", "sessions.sqlite3") for suffix in ("", "-wal", "-shm", "-journal")
}
_STATE_FILES = {"launcher.lock", "last-run.json", "stop-request.json"}
_PACKAGE = re.compile(r"vastarmorai-\d+\.\d+\.\d+-(?:linux-x86_64\.deb|windows-x86_64\.msi)")
_LOG = re.compile(r"[A-Za-z0-9_-]+\.log(?:\.\d{1,3})?")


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
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise RuntimeError(f"无法核验文件归属，已保留：{path}")


def _relative(name: str) -> Path:
    path = Path(name)
    if not path.name or path.anchor or ".." in path.parts or ":" in name or "\\" in name:
        raise RuntimeError("清理清单含有无效的相对路径")
    return path


def _document(path: Path) -> dict | None:
    _safe(path)
    return state.read_json(path)


def _profile_files(entry: dict, user, keep: set[Path]) -> set[Path]:
    config = Path(entry["config"])
    known = set()
    for area, base in (("data", user.data), ("runtime", user.state), ("logs", user.state)):
        directory = _ordinary(Path(entry[area]))
        if area == "logs":
            if not directory.is_relative_to(base) or directory == base:
                continue
        elif directory != _ordinary(state.state_dir(config, base=base)):
            continue  # Explicit VASTARMORAI_STATE_DIR remains user-managed.
        _safe(directory)
        original = entry["preexisting"][area]
        if not isinstance(original, list):
            raise ValueError("无法核验预存文件")
        keep.update(directory / _relative(name) for name in original)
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


def _cache_files(cache: Path, residuals: set[Path] | None = None) -> set[Path]:
    known = set()
    directory = cache / "updates"
    marker = directory / "managed-packages.json"
    packages = _document(marker)
    if packages and packages.get("version") == 1:
        known.add(marker)
        known.update(directory / name for name in packages["files"] if _PACKAGE.fullmatch(name))
        if "pending" in packages:
            pending = packages["pending"]
            try:
                # An interrupted download may not have published anything yet.
                version = pending.get("version") if isinstance(pending, dict) else None
                target = directory / package_filename(version, native_platform())
                target.lstat()
                recovered = pending_package(directory, pending)
            except FileNotFoundError:
                pass
            except (UpdateError, OSError):
                if residuals is not None:
                    residuals.add(directory)
            else:
                if recovered:
                    known.add(recovered)
                elif residuals is not None:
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


def _configured_paths(config: Path, user) -> set[Path]:
    current = state.read_json(config)
    if not current or current.get("configurationVersion") != 4:
        raise ValueError("无效的配置版本")

    def resolve(base: Path, value: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("无效的配置目录")
        return (base / Path(value).expanduser()).resolve()

    llama = current["llamaServer"]
    models = resolve(config.parent, llama["modelsRoot"])
    result = {models, resolve(config.parent, llama["installDirectory"]), resolve(models, llama["modelsDirectory"])}
    for item in current["mcpServers"]:
        if item["type"] == "materials":
            path = resolve(config.parent, item["settings"]["root"])
            if path not in (user.data / "src/vastarmorai-materials", user.data / "src/data"):
                result.add(path)
    return result


def managed_roots(
    configs: tuple[Path, ...] = (), *, residuals: set[Path] | None = None,
) -> tuple[set[Path], set[Path]]:
    """Derive a file list from this account's layout. Never recursively delete a root."""
    user = state.paths()
    if os.name == "nt":
        from .lifecycle_gate import local_app_data

        if user.config.parent != local_app_data() / "vastarmorai":
            raise RuntimeError("用户目录与 Windows 本地应用目录不一致")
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
    known = _cache_files(user.cache, residuals)
    if layout is None and not (user.config / "vastarmorai.json").exists():
        # Uninstall from the first-run screen, before any configuration was created.
        return areas, known
    if (not layout or layout.get("layoutVersion") != 1 or not isinstance(layout.get("managedFiles"), list)
            or layout.get("managedPaths") != {k: str(v) for k, v in roots.items()}
            or version_key(layout.get("applicationVersion")) > version_key(__version__)):
        raise RuntimeError("用户数据布局或目录与初始化记录不一致，无法安全清理")
    for name in layout["managedFiles"]:
        area, _, relative = name.partition("/")
        if area not in roots:
            raise RuntimeError("清理清单区域无效")
        known.add(roots[area] / _relative(relative))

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
    catalog = _document(user.config / "managed-configs.json")
    if catalog is None and user.config / "managed-configs.json" in known:
        raise RuntimeError("缺少用户配置登记，已保留用户数据")
    if catalog is not None:
        if catalog.get("version") != 1 or not isinstance(catalog.get("profiles"), list):
            raise RuntimeError("用户配置登记损坏，已保留用户数据")
        for item in catalog["profiles"]:
            config = Path(item["config"])
            documents.add(config)
            profiles.setdefault(config, []).append(item)
    for origin in sources:
        for key in ("directory", "config", "state"):
            if key in origin:
                keep.add(Path(origin[key]).resolve())
    unresolved = set()
    for config in documents:
        if not config.is_absolute():
            raise RuntimeError("用户配置登记无效")
        entries = profiles.get(config, [])
        history = {Path(value) for item in entries for value in item.get("protectedPaths", [])}
        if any(not path.is_absolute() for path in history):
            raise RuntimeError("用户资源登记无效")
        try:
            protected = _configured_paths(config, user)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError):
            if config in known or not entries:
                raise RuntimeError(f"无法检查模型及外部资料目录：{config}") from None
            # A retired external config may no longer exist. Isolate its data,
            # including shared logs and any resources from its last known settings.
            paths = set(history)
            for item in entries:
                paths.update(_ordinary(Path(item[k])) for k in ("data", "runtime", "logs"))
                paths.add(user.cache / "webengine" / window_key(Path(item["runtime"])))
                if "protectedPaths" not in item:
                    paths.update((user.data / "src", user.config / "configure"))
            unresolved.update(paths)
            if residuals is not None:
                residuals.add(config)
                residuals.update(path for path in paths if any(path.is_relative_to(r) for r in areas)
                                 and path.exists())
            continue
        keep.update(history | protected)
        for entry in entries:
            known.update(_profile_files(entry, user, keep))
    if any(any(root.is_relative_to(path) for root in areas) for path in keep):
        raise RuntimeError("应用目录与受保护的资源重叠，无法安全清理")
    keep.update(unresolved)
    return areas, {item for item in known if not keep.intersection((item, *item.parents))}


def purge(configs: tuple[Path, ...] = ()) -> tuple[Path, ...]:
    residuals = set()
    roots, files = managed_roots(configs, residuals=residuals)
    # Check the entire manifest before the first removal. Keep the catalog and
    # layout marker until the end so an interrupted cleanup remains diagnosable.
    for file in files:
        if not any(root in file.parents for root in roots):
            raise RuntimeError("清理目标超出托管目录")
        _safe(file)
        if file.exists() and not file.is_file():
            raise RuntimeError(f"已登记文件被替换：{file}")
    directories = set()
    for file in sorted(files, key=lambda item: (item.name == "layout.json", item.name == "managed-configs.json")):
        _safe(file)
        if file.exists():
            state.io_directory(file).unlink()
            for parent in file.parents:
                directories.add(parent)
                if parent in roots:
                    break
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                raise
    return tuple(sorted(residuals))
