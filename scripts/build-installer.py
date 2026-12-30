"""Build the native, self-contained vastarmorai distribution inside this project."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import tomllib
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # Isolated mode excludes the script directory and the caller's working tree.
    sys.path.insert(0, str(ROOT))

from scripts.private_files import PRIVATE_DIRECTORIES, PRIVATE_FILENAMES, PRIVATE_SUFFIX, PUBLIC_MANUALS

PRODUCT = "vastarmorai"
MODEL_SERVERS = ("llamaServer", "embeddingServer")
EMBEDDING_SCHEMA = Path("configure/embedding.schema.json")
BUILD_LOG: Path | None = None
BUILD_TEMP: Path | None = None


def native_platform(system: str | None = None, machine: str | None = None) -> str:
    system = platform.system() if system is None else system
    machine = platform.machine() if machine is None else machine
    if machine.lower() not in {"amd64", "x86_64"}:
        raise ValueError(f"Only native x86_64 builds are supported, received {machine!r}")
    if system not in {"Windows", "Linux"}:
        raise ValueError(f"Only native Windows and Linux builds are supported, received {system!r}")
    return "windows" if system == "Windows" else "linux"


def virtualenv_python(root: Path, platform_name: str) -> Path:
    relative = "Scripts/python.exe" if platform_name == "windows" else "bin/python"
    return root / ".venv" / relative


def project_version(root: Path) -> str:
    with (root / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    if not isinstance(version, str) or not re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", version):
        raise ValueError(f"Expected an X.Y.Z product version in pyproject.toml, got {version!r}")
    major, minor, patch = map(int, version.split("."))
    if major > 255 or minor > 255 or patch > 65535:
        raise ValueError(f"Version exceeds Windows Installer limits: {version}")
    return version


def bundle_name(version: str, platform_name: str) -> str:
    return f"{PRODUCT}-{version}-{platform_name}-x86_64"


def package_name(version: str, platform_name: str) -> str:
    return bundle_name(version, platform_name) + (".msi" if platform_name == "windows" else ".deb")


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_object(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def configured_path(config_file: Path, value: str) -> Path:
    from vastarmorai_service_manager.config import resolve_path

    return resolve_path(value, config_file.parent)


def deployment_config(
    source: dict[str, Any], platform_name: str, selected_config: Path | None = None,
    *, source_file: Path | None = None, preset_targets: dict[str, Path] | None = None,
    reference_targets: dict[str, Path] | None = None, material_targets: dict[str, Path] | None = None,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Keep tuning settings while making the default distribution relocatable."""
    from vastarmorai_service_manager.config import validate_configuration_data

    result = validate_configuration_data(copy.deepcopy(source))
    llama = result["llamaServer"]
    source_config = selected_config or source_file or ROOT / "vastarmorai.json"
    if preset_targets is not None:
        for name in MODEL_SERVERS:
            result[name]["modelsPreset"] = "./" + preset_targets[name].as_posix()
    if selected_config is None:
        llama["installDirectory"] = "../llama.cpp-bin"
        llama["modelsRoot"] = "../ModelsData/TransformerModels"
    else:
        for field in ("installDirectory", "modelsRoot"):
            llama[field] = str(configured_path(selected_config, llama[field]))
    for ordinal, service in enumerate(result["mcpServers"], 1):
        if service["type"] == "materials":
            # A custom corpus can use the default service ID. Only the project
            # seed may occupy the shared, automatically synchronized location.
            origin = (material_targets[service["id"]] if material_targets is not None
                      else configured_path(source_config, service["settings"]["root"]))
            service["settings"]["root"] = (
                "./src/vastarmorai-materials" if origin == project_root.resolve() / "src/vastarmorai-materials"
                else f"./src/data/{ordinal}"
            )
        elif service["type"] == "websearch" and "referencesFile" in service["settings"]:
            settings = service["settings"]
            references = (reference_targets[service["id"]] if reference_targets is not None
                          else configured_path(source_config, settings["referencesFile"]))
            if selected_config is not None:
                settings["referencesFile"] = str(references)
            elif references == (source_config.parent / REFERENCES_TEMPLATE).resolve():
                settings["referencesFile"] = "./" + REFERENCES_TEMPLATE.as_posix()
            else:
                raise ValueError(f"The installer ships {REFERENCES_TEMPLATE.as_posix()}. "
                                 "Configure a private list after installation.")
    result["$schema"] = "./vastarmorai.schema.json"
    return validate_configuration_data(result)


def assert_portable_preset(path: Path) -> None:
    """Reject machine-specific model paths without changing performance settings."""
    from vastarmorai_service_manager.preset import portable_preset

    portable_preset(path)


def validate_material_tree(materials: Path, excluded: frozenset[Path] = frozenset()) -> None:
    """Do not let directory links or external file links expand a distribution."""
    from vastarmorai_service_manager.state import io_directory

    root = io_directory(materials).resolve()
    ignored = {".git", ".codex", "__pycache__", "node_modules", *PRIVATE_DIRECTORIES}
    private = {io_directory(path).resolve() for path in excluded}
    for directory, directories, files in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories if name.casefold() not in ignored]
        for name in directories + files:
            if name == "AGENTS.md" or name.endswith(".pyc"):
                continue
            item = Path(directory) / name
            if not item.is_symlink() and not item.is_junction():
                continue
            target = item.resolve()
            if target in private:
                continue
            if not target.is_relative_to(root):
                raise ValueError(f"Materials link escapes the selected materials directory: {item}")
            if item.is_dir():
                raise ValueError(f"Linked materials directories are not supported in installation templates: {item}")


@dataclass(frozen=True)
class PresetResource:
    source: Path
    relative: Path
    content: bytes


@dataclass(frozen=True)
class DeploymentSources:
    config_file: Path
    preset_files: dict[str, Path]
    source: dict[str, Any]
    materials: dict[str, Path]
    reference_targets: dict[str, Path]
    private_files: frozenset[Path]
    private_file_ids: frozenset[tuple[int, int]]
    reference_template: bytes
    presets: tuple[PresetResource, ...]
    preset_targets: dict[str, Path]


def file_identity(path: Path) -> tuple[int, int] | None:
    """Identify hard links without reading the file, including long Windows paths."""
    from vastarmorai_service_manager.state import io_directory

    try:
        info = io_directory(path).stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISREG(info.st_mode) and info.st_ino:
        return info.st_dev, info.st_ino
    return None


def preset_resources(
    root: Path, selected_files: dict[str, Path], reference_files: set[Path], reference_ids: set[tuple[int, int]],
    *, portable: bool,
) -> tuple[tuple[PresetResource, ...], dict[str, Path]]:
    """Map model presets separately from web search lists, retaining their portable names."""
    from vastarmorai_service_manager.materials_sync.embedding_profile import validate_profile
    from vastarmorai_service_manager.preset import portable_preset

    configure = root / "configure"
    paths: list[tuple[Path, Path]] = []
    occupied = {
        name.casefold(): (name, False)
        for name in (REFERENCES_TEMPLATE.as_posix(), "configure/README.md")
    }

    def entries(relative: Path) -> list[tuple[str, bool]]:
        return [(parent.as_posix(), True) for parent in reversed(relative.parents) if parent != Path(".")] + [
            (relative.as_posix(), False)
        ]

    def conflicts(relative: Path) -> bool:
        for name, directory in entries(relative):
            existing = occupied.get(name.casefold())
            if existing is not None and (not directory or existing != (name, directory)):
                return True
        return False

    def reserve(source: Path, relative: Path) -> None:
        if conflicts(relative):
            raise ValueError(f"Preset paths conflict on case-insensitive filesystems: {relative}")
        occupied.update((name.casefold(), (name, directory)) for name, directory in entries(relative))
        paths.append((source, relative))

    for directory, directories, files in os.walk(configure, followlinks=False):
        directories[:] = sorted(
            name for name in directories if name not in {".git", ".codex", "__pycache__"}
            and not (Path(directory) / name).is_junction()
        )
        for name in sorted(files):
            if Path(name).suffix.casefold() == ".ini" and name.casefold() not in LEGACY_REFERENCE_NAMES:
                source = Path(directory) / name
                target = source.resolve()
                if (target.is_relative_to(configure) and target not in reference_files
                        and target.name.casefold() not in LEGACY_REFERENCE_NAMES
                        and file_identity(target) not in reference_ids):
                    reserve(source, Path("configure") / source.relative_to(configure))

    def select(selected: Path) -> Path:
        for source, relative in paths:
            if source.resolve() == selected:
                return relative
        if selected.is_relative_to(configure.resolve()):
            target = Path("configure") / selected.relative_to(configure.resolve())
        else:
            reserved_directories = {path.name.casefold() for path in configure.iterdir()} if configure.is_dir() else set()
            number = 1
            while True:
                directory = "_external" if number == 1 else f"_external-{number}"
                target = Path("configure") / directory / selected.name
                if directory.casefold() not in reserved_directories and not conflicts(target):
                    break
                number += 1
        reserve(selected, target)
        return target

    targets = {name: select(path) for name, path in selected_files.items()}
    presets = tuple(
        PresetResource(source, relative, portable_preset(source).encode("utf-8") if portable else source.read_bytes())
        for source, relative in paths
    )

    def companion(path: Path, relative: Path) -> PresetResource:
        if (path.is_symlink() or path.is_junction() or path.resolve() in reference_files
                or file_identity(path) in reference_ids):
            raise ValueError(f"Linked or private embedding resource: {path}")
        reserve(path, relative)
        return PresetResource(path, relative, path.read_bytes())

    schema = companion(root / EMBEDDING_SCHEMA, EMBEDDING_SCHEMA)
    if not isinstance(json.loads(schema.content.decode("utf-8-sig")), dict):
        raise ValueError(f"Invalid embedding schema: {schema.source}")
    resources = [*presets, schema]
    for preset in presets:
        # Inspect the pinned INI without opening model weights. Include only
        # validated companions, never arbitrary JSON next to a selected preset.
        ini = preset.content.decode("utf-8-sig")
        path = preset.source.with_suffix(".embedding.json")
        if (preset.relative != targets["embeddingServer"] and not path.exists()
                and not re.search(r"(?m)^embedding[ \t]*=[ \t]*true\b", ini)):
            continue
        profile = companion(path, preset.relative.with_suffix(".embedding.json"))
        sections = re.findall(r"(?m)^\[([^\]\r\n]+)\][ \t\r]*(?:[#;].*)?$", ini)
        if len(sections) != 1:
            raise ValueError(f"Expected a single embedding model section: {preset.source}")
        try:
            validate_profile(json.loads(profile.content.decode("utf-8-sig")), sections[0])
        except ValueError as exc:
            raise ValueError(f"Invalid embedding profile {path}: {exc}") from exc
        resources.append(profile)
    return tuple(resources), targets


def preflight_materials(root: Path, settings: dict[str, Any], excluded: frozenset[Path]) -> None:
    from vastarmorai_mcp_materials.config import MaterialSettings
    from vastarmorai_mcp_materials.materials import MaterialIndex
    from vastarmorai_service_manager.state import io_directory

    root = io_directory(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Materials directory does not exist: {root}")
    validate_material_tree(root, excluded)
    index = MaterialIndex(MaterialSettings(
        root=root, default_limit=settings["defaultLimit"], max_limit=settings["maxLimit"],
        per_result_character_limit=settings["perResultCharacterLimit"],
        total_character_limit=settings["totalCharacterLimit"],
    ))
    count, diagnostics = index.diagnostic_snapshot()
    if not count:
        raise ValueError(f"Packaging requires at least one valid MCP material document in {root}")
    if diagnostics:
        print(f"Materials preflight: {count} valid documents, {len(diagnostics)} parse warnings", flush=True)


MCP_PACKAGES = ("vastarmorai-mcp-materials", "vastarmorai-mcp-websearch")
REFERENCES_TEMPLATE = Path("configure/websearch-references.json")


def frozen_folders(root: Path) -> tuple[Path, ...]:
    """Project trees collected recursively by PyInstaller and the native installer."""
    return (
        root / "ui/admin/dist", root / "ui/chat/dist", root / "packaging/licenses",
        *(root / "src" / name / "src" / name.replace("-", "_") for name in MCP_PACKAGES),
    )


def runtime_files(
    root: Path, config_file: Path, materials: dict[str, Path], preset_files: dict[str, Path],
) -> set[Path]:
    """Identify private files, including originals of renamed hard links inside the corpus."""
    from vastarmorai_mcp_runtime.paths import configured_home, default_home, environment_home, linux_home_file, paths
    from vastarmorai_service_manager.state import io_directory

    private_dirs: set[Path] = set()
    protected = {
        (parent / name).resolve()
        for parent in (root, root / "scripts", config_file.parent)
        for name in PRIVATE_FILENAMES | {"buildConfig.local.json"}
    }

    def protect_home(home: Path) -> None:
        user = paths(home)
        protected.add(io_directory(user.home / ".home.lock"))
        private_dirs.update(io_directory(path) for path in (user.config, user.data, user.state, user.cache))

    def marked(home: Path) -> bool:
        return any((home / marker).is_file() for marker in (
            ".home.lock", "config/layout.json", "config/managed-configs.json",
        ))

    # A persistent choice can shadow a different, previously used data directory.
    protect_home(environment_home())
    if sys.platform == "linux":
        protect_home(default_home())
        setting = linux_home_file()
        protected.update((setting, setting.with_suffix(".conf.bak")))
        if (configured := configured_home()) is not None:
            protect_home(configured)
    for parent in (root, config_file.parent):
        for name in (".runtime", "logs"):
            directory = io_directory(parent / name)
            if directory.is_symlink() or directory.is_junction():
                raise ValueError(f"Linked runtime directory: {directory}")
            private_dirs.add(directory.resolve())
    corpora = {io_directory(path) for path in materials.values()}
    configure = io_directory(root / "configure")
    trees = corpora | {configure, *(io_directory(path) for path in frozen_folders(root))}
    for tree in trees:
        if tree.resolve() != tree:
            raise ValueError(f"Linked deployment directory: {tree}")
    # Only inspect the selected inputs and their ancestors. A different HOME may
    # have been active when a corpus or preset was created.
    inputs = trees | {io_directory(path).resolve() for path in (config_file, *preset_files.values(), root / REFERENCES_TEMPLATE)}
    candidates = {part.parent for path in inputs for part in (path, *path.parents)
                  if part.name.casefold() in {"config", "data", "state", "cache"}}
    for home in candidates:
        if marked(home):
            protect_home(home)
    if any(tree.is_relative_to(private) for tree in corpora for private in private_dirs):
        raise ValueError("Materials directory is inside a private runtime directory")

    def onerror(error: OSError) -> None:
        # Refuse to publish if an unreadable subtree could hide private hard links.
        if not isinstance(error, FileNotFoundError):
            raise error

    # Discover nested homes first, then enumerate their managed trees for renamed hard links.
    for tree in chain(trees, private_dirs):
        if not tree.is_dir():
            continue
        ignored = {".git", ".codex", "__pycache__"} if tree in corpora or tree == configure else set()
        if tree in corpora:
            ignored.add("node_modules")
        for directory, children, filenames in os.walk(tree, onerror=onerror, followlinks=False):
            folder = Path(directory)
            if tree not in private_dirs and (
                any(name.casefold() == ".home.lock" for name in filenames)
                or any(name.casefold() == "config" for name in children) and marked(folder)
            ):
                private_dirs.add(folder)
                children.clear()
                continue
            private_folder = (tree in private_dirs
                              or any(part.casefold() in PRIVATE_DIRECTORIES for part in folder.relative_to(tree).parts))
            children[:] = [
                name for name in children
                if (private_folder or name.casefold() not in ignored)
                and folder / name not in private_dirs
                and not (folder / name).is_junction() and not (folder / name).is_symlink()
            ]
            for name in filenames:
                if private_folder or name.casefold() in PRIVATE_FILENAMES or PRIVATE_SUFFIX.search(name):
                    protected.add(folder / name)
    protected.update(private_dirs)
    return protected


LEGACY_REFERENCE_NAMES = {"websearch-references.ini", "websearch-references.txt"}


def deployment_sources(root: Path, selected_config: Path | None) -> DeploymentSources:
    """Fail before freezing when editable deployment resources cannot be used."""
    from vastarmorai_mcp_websearch.references import load_reference_template
    from vastarmorai_service_manager.config import validate_configuration
    config_file = selected_config or root / "vastarmorai.json"
    source = validate_configuration(config_file)
    preset_files = {}
    for name in MODEL_SERVERS:
        setting = source[name]["modelsPreset"]
        preset = configured_path(config_file, setting)
        if Path(setting).name.casefold() in LEGACY_REFERENCE_NAMES or preset.name.casefold() in LEGACY_REFERENCE_NAMES:
            raise ValueError(f"{name}.modelsPreset uses a filename reserved for legacy web search references: {setting}")
        preset_files[name] = preset
    materials = {
        service["id"]: configured_path(config_file, service["settings"]["root"])
        for service in source["mcpServers"] if service["type"] == "materials"
    }
    template = (root / REFERENCES_TEMPLATE).resolve()
    reference_targets = {
        service["id"]: configured_path(config_file, service["settings"]["referencesFile"])
        for service in source["mcpServers"]
        if service["type"] == "websearch" and "referencesFile" in service["settings"]
    }
    reference_files = {template, *reference_targets.values()}
    for preset in preset_files.values():
        if not preset.is_file():
            raise FileNotFoundError(f"Model preset does not exist: {preset}")
    private_lists = {path for path in reference_files - {template} if not path.is_dir()}
    private_files = frozenset(private_lists | runtime_files(root, config_file, materials, preset_files))
    private_ids = {identity for path in private_files if (identity := file_identity(path)) is not None}
    for path in (config_file, template):
        if file_identity(path) in private_ids:
            raise ValueError(f"Deployment template shares a private file identity: {path}")
    reference_ids = private_ids.copy()
    if (identity := file_identity(template)) is not None:
        reference_ids.add(identity)
    for name, preset in preset_files.items():
        if preset in reference_files or file_identity(preset) in reference_ids:
            raise ValueError(
                f"{name}.modelsPreset and a private or references file share the same path or file identity: {preset}"
            )
    presets, preset_targets = preset_resources(
        root, preset_files, reference_files, reference_ids, portable=selected_config is None,
    )
    for service in source["mcpServers"]:
        if service["type"] == "materials":
            preflight_materials(materials[service["id"]], service["settings"], private_files)
    read_object(root / "vastarmorai.schema.json")
    for name in MCP_PACKAGES:
        read_object(root / "src" / name / f"{name}.schema.json")
    # Every build stages the public template. Instance-specific lists stay on their host.
    try:
        template_bytes, _ = load_reference_template(template)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid release template {REFERENCES_TEMPLATE}: {exc}") from exc
    return DeploymentSources(config_file, preset_files, source, materials, reference_targets, private_files,
                             frozenset(private_ids), template_bytes, presets, preset_targets)


def validate_frozen_resources(root: Path, sources: DeploymentSources) -> None:
    """Cover assets collected directly by PyInstaller or the native installer."""
    private_ids = sources.private_file_ids | {
        identity for path in runtime_files(root, sources.config_file, sources.materials, sources.preset_files)
        if (identity := file_identity(path)) is not None
    }

    def check(path: Path) -> None:
        if path.is_symlink() or path.is_junction() or file_identity(path) in private_ids:
            raise ValueError(f"Linked or private installer resource: {path}")

    check(root / "assets/vastarmorai.ico")
    check(root / "scripts/update.schema.json")
    check(root / "vastarmorai.schema.json")
    check(root / EMBEDDING_SCHEMA)
    for name in MCP_PACKAGES:
        check(root / "src" / name / f"{name}.schema.json")
    for folder in frozen_folders(root):
        check(folder)
        for path in folder.rglob("*"):
            check(path)


def stage_deployment(
    root: Path, bundle: Path, platform_name: str, selected_config: Path | None,
    *, sources: DeploymentSources | None = None,
) -> None:
    from vastarmorai_service_manager.config import validate_configuration
    from vastarmorai_service_manager.state import io_directory

    bundle = io_directory(bundle)
    sources = sources or deployment_sources(root, selected_config)
    config = deployment_config(
        sources.source, platform_name, selected_config,
        source_file=sources.config_file, preset_targets=sources.preset_targets, reference_targets=sources.reference_targets,
        material_targets=sources.materials, project_root=root,
    )
    for preset in sources.presets:
        destination = bundle / preset.relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(preset.content)
    (bundle / REFERENCES_TEMPLATE).parent.mkdir(parents=True, exist_ok=True)
    (bundle / REFERENCES_TEMPLATE).write_bytes(sources.reference_template)
    # Preflight pins resolved roots. Never rescan a replacement junction after freezing.
    for original in sources.materials.values():
        if io_directory(original).resolve() != io_directory(original):
            raise ValueError(f"Linked materials directory replaced the preflight root: {original}")
    # copytree uses extended paths on Windows, so compare both sides in the same form.
    protected = sources.private_files | runtime_files(root, sources.config_file, sources.materials, sources.preset_files)
    private_lists = {io_directory(path).resolve() for path in protected if not io_directory(path).is_dir()}
    # A private list may have been atomically replaced while freezing the executable.
    private_ids = sources.private_file_ids | {
        identity for path in private_lists if (identity := file_identity(path)) is not None
    }
    ignored_materials = shutil.ignore_patterns(".git", ".codex", "AGENTS.md", "__pycache__", "*.pyc", "node_modules")

    def ignore_material_files(directory: str, names: list[str]) -> set[str]:
        folder = Path(directory)
        if folder.resolve() != folder or not folder.is_relative_to(material_root):
            raise ValueError(f"Linked materials directories are not supported in installation templates: {folder}")
        ignored = ignored_materials(directory, names)
        for name in names:
            if name in ignored:
                continue
            path = folder / name
            if (name.casefold() in PRIVATE_DIRECTORIES | PRIVATE_FILENAMES or PRIVATE_SUFFIX.search(name)
                    or path in protected
                    or (name.casefold() in LEGACY_REFERENCE_NAMES and path.is_file())):
                ignored.add(name)
            elif path.is_junction() or (path.is_symlink() and path.is_dir()):
                raise ValueError(f"Linked materials directories are not supported in installation templates: {path}")
            elif private_lists or private_ids or path.is_symlink():
                target = path.resolve()
                if (target in private_lists or (private_ids and file_identity(target) in private_ids)
                        or (target.name.casefold() in LEGACY_REFERENCE_NAMES and target.is_file())):
                    ignored.add(name)
        return ignored

    def copy_material_file(source: str, destination: str) -> None:
        # Recheck each file at copy time, including links created after directory enumeration.
        target = Path(source).resolve(strict=True)
        if not target.is_relative_to(material_root):
            raise ValueError(f"Materials link escapes the selected materials directory: {source}")
        if target in private_lists or file_identity(target) in private_ids:
            raise ValueError(f"Materials file changed to a private file during staging: {source}")
        shutil.copy2(target, destination, follow_symlinks=False)
        if Path(destination).is_symlink():
            raise ValueError(f"Materials link changed during staging: {source}")

    copied = set()
    for service in config["mcpServers"]:
        if service["type"] != "materials":
            continue
        destination = bundle / service["settings"]["root"]
        if destination in copied:
            continue
        material_root = io_directory(sources.materials[service["id"]])
        if bundle.resolve().is_relative_to(material_root):
            raise ValueError("The generated installer cannot be placed inside a materials source directory")
        shutil.copytree(
            material_root, destination,
            symlinks=False, ignore=ignore_material_files, copy_function=copy_material_file,
        )
        copied.add(destination)

    def copy_resource(relative: Path) -> None:
        source = root / relative
        if file_identity(source) in private_ids:
            raise ValueError(f"Deployment resource shares a private file identity: {source}")
        destination = bundle / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    write_object(bundle / "vastarmorai.json", config)
    copy_resource(Path("vastarmorai.schema.json"))
    # Generate a clean deployment template even if the build host has real keys.
    write_object(bundle / "vastarmorai-secrets.json", {"keys": {}})
    for name in MCP_PACKAGES:
        for suffix in (".schema.json", ".md"):
            copy_resource(Path("src") / name / (name + suffix))
    for relative in PUBLIC_MANUALS:
        copy_resource(Path(relative))
    validate_configuration(bundle / "vastarmorai.json")


def run(
    command: list[str], root: Path, *, capture: bool = False,
    extra_environment: dict[str, str] | None = None,
) -> str:
    from scripts.process_lock import stop_build_group, writer_options

    child_environment = dict(os.environ)
    if extra_environment is not None:
        child_environment = dict(extra_environment)
    child_environment.update({
        "UV_PROJECT_ENVIRONMENT": str(root / ".venv"),
        "UV_CACHE_DIR": str(root / "build/cache/uv"),
        "PYINSTALLER_CONFIG_DIR": str(root / "build/cache/pyinstaller"),
        "UV_PYTHON_DOWNLOADS": "never",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    })
    if BUILD_TEMP is not None:
        child_environment.update({key: str(BUILD_TEMP) for key in ("TEMP", "TMP", "TMPDIR")})
    if BUILD_LOG is not None:
        with BUILD_LOG.open("a", encoding="utf-8", newline="\n") as log:
            log.write("\nCommand: " + json.dumps(command, ensure_ascii=False) + "\n")
            log.flush()
            child = subprocess.Popen(
                command, cwd=root, env=child_environment, stdout=subprocess.PIPE, start_new_session=os.name == "posix",
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **writer_options(),
            )
            chunks = []
            try:
                assert child.stdout is not None
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    if capture:
                        chunks.append(line)
                    else:
                        print(line, end="", flush=True)
                return_code = child.wait()
            except BaseException:
                stop_build_group(child)
                raise
            finally:
                if child.stdout is not None:
                    child.stdout.close()
            if return_code:
                raise subprocess.CalledProcessError(return_code, command)
            return "".join(chunks)
    result = subprocess.run(
        command, cwd=root, env=child_environment, check=True, text=True,
        encoding="utf-8", capture_output=capture, **writer_options(),
    )
    return result.stdout if capture else ""


def other_environment_users(root: Path) -> list[int]:
    """Ignore only this invocation, including the Windows venv redirectors."""
    from scripts.toolchain import _active_venv_processes

    try:
        active = set(_active_venv_processes(root / ".venv")) - {os.getpid()}
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not determine whether .venv is in use: {exc}") from exc
    if not active:
        return []

    import psutil

    dispatcher = root / "scripts/dev-commands.py"
    current = str(root / "scripts/build-portable-package.py")
    # Windows may interpose a redirector for each of the two Python scripts.
    parent = psutil.Process()
    try:
        for _ in range(3 if os.name == "nt" else 1):
            parent = parent.parent()
            if parent is None:
                break
            argv = parent.cmdline()
            if any(op == "--Build" and Path(script) == dispatcher for script, op in zip(argv, argv[1:])):
                active.discard(parent.pid)
            elif os.name == "nt" and current in argv and argv[1:] == sys.orig_argv[1:]:
                active.discard(parent.pid)
            else:
                break
            if not active:
                break
    except psutil.Error as exc:
        raise RuntimeError("Failed to identify the build parent process") from exc
    return sorted(active)


def synchronize_build_environment(root: Path, config_file: Path | None = None) -> None:
    """Use the project-local bootstrap toolchain without depending on PATH."""
    from scripts.toolchain import UV_VERSION, environment, load_config, sync_command, validate_venv
    from vastarmorai_service_manager.ui_assets import ui_write_lock

    config = load_config(config_file or root / "scripts/build-config.json", root=root)
    if "build" not in config.dependency_groups:
        raise ValueError(
            "Enable the 'build' dependency group in scripts/build-config.json and run --Setup again. "
            "Use --BuildConfig when selecting a separate bootstrap configuration."
        )
    uv = root / ".build-tools/uv" / UV_VERSION / ("uv.exe" if os.name == "nt" else "uv")
    if not uv.is_file():
        raise FileNotFoundError("Run vastarmorai-dev.ps1 or vastarmorai-dev.sh with --Setup before building.")
    with ui_write_lock(root):
        validate_venv(config)
        if users := other_environment_users(root):
            raise ValueError(f"Virtual environment is in use by processes {users}. Stop them before --Build.")
        run(sync_command(config, uv), root, extra_environment=environment(config))


def build_manifest(python: Path, root: Path, platform_name: str, version: str) -> dict[str, Any]:
    probe = (
        "import importlib.metadata,json,platform;"
        "print(json.dumps({'pythonVersion':platform.python_version(),"
        "'dependencies':dict(sorted((d.metadata['Name'],d.version) "
        "for d in importlib.metadata.distributions() if d.metadata['Name']))}))"
    )
    versions = json.loads(run([str(python), "-I", "-B", "-c", probe], root, capture=True))
    installed = versions["dependencies"].get(PRODUCT)
    if installed != version:
        raise ValueError(
            f"Installed {PRODUCT} version {installed!r} differs from {version}. Synchronize the build environment."
        )
    return {
        "product": PRODUCT,
        "version": version,
        "platform": platform_name,
        "architecture": "x86_64",
        "bundleFormat": "installer",
        "builtAtUtc": datetime.now(timezone.utc).isoformat(),
        "buildSystem": platform.platform(),
        "libc": list(platform.libc_ver()) if platform_name == "linux" else None,
        "configuration": "default",
        **versions,
    }


def record_package_digest(package: Path) -> None:
    """Pin the installer bytes in the local build log and the CI output before publication."""
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"Package SHA-256: {digest}  {package.name}", flush=True)
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8", newline="\n") as output:
        output.write(f"package_sha256={digest}\n")


def validate_output(output: Path, root: Path, replace: bool, platform_name: str, version: str) -> None:
    dist = root / "dist"
    if dist.is_symlink() or dist.is_junction():
        raise ValueError(f"Refusing to use a linked dist directory: {dist}")
    if output != dist / package_name(version, platform_name) or output.resolve().parent != dist.resolve():
        raise ValueError(f"Refusing to replace output outside this project's dist directory: {output}")
    if not output.exists(follow_symlinks=False):
        return
    if output.is_symlink() or output.is_junction() or not output.is_file():
        raise ValueError(f"Refusing to overwrite a linked or non-file package: {output}")
    if not replace:
        raise FileExistsError(f"Build output already exists in {dist}. Use --Replace.")
    from vastarmorai_service_manager.update_package import inspect_package

    if platform_name != native_platform() or inspect_package(output).version != version:
        raise ValueError(f"Refusing to replace a package for another platform or version: {output}")


def publish_output(staged: Path, root: Path, replace: bool, platform_name: str, version: str) -> None:
    """Switch the validated package without ever overwriting a competing writer."""
    from scripts.package_validation import rename_no_replace

    output = root / "dist" / package_name(version, platform_name)
    original = output.lstat() if output.exists(follow_symlinks=False) else None
    validate_output(output, root, replace, platform_name, version)
    output.parent.mkdir(exist_ok=True)
    if not staged.is_file() or staged.is_symlink() or staged.name != output.name:
        raise ValueError("Expected a staged native package")
    backup = output.parent / f".backup-{uuid.uuid4().hex}"
    # Record intent before each move. A signal can arrive immediately after the syscall.
    moves: list[tuple[Path, Path, os.stat_result]] = []

    def move(source: Path, target: Path, identity: os.stat_result) -> None:
        moves.append((source, target, identity))
        rename_no_replace(source, target)
        if not os.path.samestat(identity, target.lstat()):
            raise FileExistsError(f"Output changed during validation: {source}")

    try:
        if original is not None:
            move(output, backup, original)
        move(staged, output, staged.lstat())
    except BaseException:
        # Only undo completed moves, never a competing writer's directory or file.
        try:
            for source, target, identity in reversed(moves):
                if source.exists(follow_symlinks=False) and os.path.samestat(identity, source.lstat()):
                    continue
                if not os.path.samestat(identity, target.lstat()):
                    raise FileExistsError(f"Published output changed: {target}")
                rename_no_replace(target, source)
        except OSError as rollback:
            raise RuntimeError(f"Could not restore previous build, inspect {backup}") from rollback
        raise
    if original is not None:
        backup.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the native vastarmorai installer", allow_abbrev=False)
    sync = parser.add_mutually_exclusive_group()
    sync.add_argument("--build-config", type=Path, help="Use this build configuration JSON for dependency synchronization")
    sync.add_argument("--skip-sync", action="store_true", help="Use an already synchronized project .venv")
    parser.add_argument("--replace", action="store_true", help="Replace this project's previous generated installer")
    parser.add_argument("--skip-browser", action="store_true", help="Skip browser checks for local builds")
    parser.add_argument("--_prepared", action="store_true", help=argparse.SUPPRESS)
    return parser


def prepared_build(args: argparse.Namespace, platform_name: str, version: str) -> int:
    """Run dependency-aware work only inside the project's synchronized venv."""
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise ValueError("Prepared builds must run inside this project's .venv")
    from scripts.ui_build import build_frontends
    from vastarmorai_service_manager.state import io_directory
    from vastarmorai_service_manager.ui_assets import ui_read_lock

    output_name = bundle_name(version, platform_name)
    output = ROOT / "dist" / package_name(version, platform_name)
    sources = deployment_sources(ROOT, None)
    deployment_config(
        sources.source, platform_name,
        source_file=sources.config_file, preset_targets=sources.preset_targets, reference_targets=sources.reference_targets,
        material_targets=sources.materials,
    )
    python = virtualenv_python(ROOT, platform_name)
    manifest = build_manifest(python, ROOT, platform_name, version)
    build_frontends(ROOT, skip_browser=args.skip_browser)

    build_root = ROOT / "build"
    with tempfile.TemporaryDirectory(prefix="pyinstaller-", dir=io_directory(build_root)) as temporary:
        # Keep ordinary paths in PyInstaller's arguments and extended paths for cleanup.
        staging = build_root / Path(temporary).name

        def freeze(spec: str) -> None:
            run(
                [str(python), "-I", "-B", "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath",
                 str(staging / "dist"), "--workpath", str(staging / "work"), str(ROOT / "scripts" / spec)], ROOT,
            )

        with ui_read_lock(ROOT):
            validate_frozen_resources(ROOT, sources)
            freeze("vastarmorai-cli.spec")
        freeze("maintenance.spec")
        from scripts.converter_bundle import stage_converters
        from scripts.installer_tools import stage_tools
        from scripts.package_validation import verify_materials_seed
        from vastarmorai_service_manager.update_package import inspect_package

        if platform_name == "windows":
            from scripts.windows_package import build_package
        else:
            from scripts.linux_package import build_package
        bundle = staging / "dist" / output_name
        helper = "vastarmorai-maintenance" + (".exe" if platform_name == "windows" else "")
        (bundle.parent / helper).rename(bundle / helper)
        stage_tools(ROOT, bundle, platform_name)
        offline = all(os.environ.get(key, "").lower() in ("1", "true")
                      for key in ("UV_OFFLINE", "npm_config_offline"))
        stage_converters(bundle / "converters", platform=platform_name, offline=offline)
        stage_deployment(ROOT, bundle / "defaults", platform_name, None, sources=sources)
        if ROOT / "src/vastarmorai-materials" in sources.materials.values():
            verify_materials_seed(bundle / "defaults")
        (bundle / "VERSION.txt").write_text(version + "\n", encoding="utf-8", newline="\n")
        write_object(bundle / "manifest.json", manifest)
        run([str(python), "-B", str(ROOT / "tests/frozen_smoke.py"), str(bundle), "--approved-references"], ROOT)
        package = staging / output.name
        build_package(bundle, package, version)
        if inspect_package(package).version != version:
            raise ValueError("Native installer version differs from pyproject.toml")
        record_package_digest(package)
        publish_output(package, ROOT, args.replace, platform_name, version)
    print(f"Installer: {output}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    global BUILD_LOG, BUILD_TEMP
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args(argv)
    try:
        platform_name = native_platform()
        version = project_version(ROOT)
        if args._prepared:
            return prepared_build(args, platform_name, version)
        output = ROOT / "dist" / package_name(version, platform_name)
        validate_output(output, ROOT, args.replace, platform_name, version)
        print(
            f"Build writes {ROOT / '.venv'}, {ROOT / 'build'} and {ROOT / 'dist'}. "
            "Build logs persist under build/logs. Temporary build and smoke-test files are removed on exit.",
            flush=True,
        )
        log_directory = ROOT / "build/logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        BUILD_LOG = log_directory / f"build-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}.log"
        BUILD_LOG.write_text("vastarmorai native build\n", encoding="utf-8")
        print(f"Build log: {BUILD_LOG}", flush=True)
        with tempfile.TemporaryDirectory(prefix="build-session-", dir=ROOT / "build") as temporary:
            BUILD_TEMP = Path(temporary)
            if not args.skip_sync:
                synchronize_build_environment(ROOT, args.build_config)
            python = virtualenv_python(ROOT, platform_name)
            if not python.is_file():
                raise FileNotFoundError(f"Project virtual environment is missing: {python}")
            run(
                [str(python), "-I", "-B", "-c", "import sys; assert sys.version_info[:2] == (3, 14); "
                 "assert sys.maxsize > 2**32, 'The build interpreter must be 64-bit'; import PyInstaller, PySide6.QtWebEngineWidgets"], ROOT,
            )
            command = [str(python), "-I", "-B", str(Path(__file__).resolve()), "--_prepared", "--skip-sync"]
            if args.skip_browser:
                command.append("--skip-browser")
            if args.replace:
                command.append("--replace")
            run(command, ROOT)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-2, 130):
            return 130
        print(f"Build failed: {exc}", file=sys.stderr)
        if BUILD_LOG is not None:
            with BUILD_LOG.open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            print(f"Diagnostics retained: {BUILD_LOG}", file=sys.stderr)
        return 1
    finally:
        BUILD_LOG = None
        BUILD_TEMP = None


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
