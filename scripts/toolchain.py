"""Shared, standard-library-only environment setup for the native bootstrappers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import ntpath
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shutil
import subprocess
import sys
import time
import tomllib
import traceback
import uuid

from scripts.process_lock import writer_options


ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "0.13.7"
WINDOWS = os.name == "nt"


class ConfigError(ValueError):
    """A setup input or an existing environment violates the setup contract."""


@dataclass(frozen=True)
class BuildConfig:
    root: Path
    config_path: Path
    python_version: str
    python_directory: Path
    dependency_groups: tuple[str, ...]
    raw: dict


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate JSON property: {key}")
        result[key] = value
    return result


def _fields(value: object, required: set[str], optional: set[str], label: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a JSON object")
    if missing := required - value.keys():
        raise ConfigError(f"{label} is missing: {', '.join(sorted(missing))}")
    if unknown := value.keys() - required - optional:
        raise ConfigError(f"Unknown {label} properties: {', '.join(sorted(unknown))}")
    return value


def _no_redirects(path: Path, root: Path) -> None:
    """Reject links/junctions in managed locations before writing or removing."""
    root = root.resolve()
    try:
        relative = path.absolute().relative_to(root)
    except ValueError as exc:
        raise ConfigError(f"Managed path is outside the project: {path}") from exc
    current = root
    for component in relative.parts:
        current /= component
        if current.is_symlink() or current.is_junction():
            raise ConfigError(f"Managed path contains a symbolic link or junction: {current}")
    if not path.resolve().is_relative_to(root):
        raise ConfigError(f"Managed path escapes the project: {path}")


def python_directory(value: object, root: Path) -> Path:
    if not isinstance(value, str) or not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ConfigError("python.installDirectory must be a nonempty path without control characters")
    if "\\" in value:
        raise ConfigError("python.installDirectory must use '/' separators")
    normalized = value[2:] if value.startswith("./") else value
    if any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise ConfigError("python.installDirectory cannot contain empty, '.' or '..' path components")
    posix, windows = PurePosixPath(normalized), PureWindowsPath(value)
    if posix.is_absolute() or windows.drive or windows.root or ".." in posix.parts:
        raise ConfigError("python.installDirectory must be project-relative and cannot contain '..' or a drive")
    if len(posix.parts) < 2 or posix.parts[0] != ".build-tools":
        raise ConfigError("python.installDirectory must be below .build-tools")
    if posix.parts[1].casefold() in {"uv", "jq", "tmp", "locks", "ui", "chat-ui", "setup.lock"}:
        raise ConfigError("python.installDirectory cannot use the reserved uv, jq, tmp, locks, ui, chat-ui or setup.lock path")
    # These spellings are ambiguous on Windows and would break cross-platform configuration.
    for component in posix.parts:
        # isreserved strips an initial drive prefix, even on a nested component.
        if ":" in component or ntpath.isreserved(component):
            raise ConfigError(f"python.installDirectory contains a reserved Windows name: {component!r}")
    result = root.resolve().joinpath(*posix.parts)
    _no_redirects(result, root)
    return result


def load_config(config_path: Path | str, root: Path = ROOT) -> BuildConfig:
    root = Path(root).resolve()
    path = Path(config_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_object)
    raw = _fields(raw, {"configurationVersion", "python", "dependencyGroups"}, {"$schema"}, "configuration")
    references = ["./build-config.schema.json"]
    if path != root / "scripts/build-config.json":
        references.extend(["./buildConfig.schema.json", "./buildconfig.schema.json"])
    if "$schema" in raw and raw["$schema"] not in references:
        raise ConfigError("Use './build-config.schema.json' for $schema")
    if type(raw["configurationVersion"]) is not int or raw["configurationVersion"] != 1:
        raise ConfigError("configurationVersion must be the integer 1")
    python = _fields(raw["python"], {"version", "installDirectory"}, set(), "python")
    version = python["version"]
    if not isinstance(version, str) or re.fullmatch(r"3\.14\.(0|[1-9][0-9]*)", version) is None:
        raise ConfigError("python.version must be an exact stable Python 3.14 patch version, such as 3.14.6")
    groups = raw["dependencyGroups"]
    if not isinstance(groups, list) or any(not isinstance(group, str) or group not in {"dev", "build"} for group in groups):
        raise ConfigError("dependencyGroups must be an array containing only 'dev' and/or 'build'")
    if len(set(groups)) != len(groups):
        raise ConfigError("dependencyGroups cannot contain duplicates")
    return BuildConfig(root, path, version, python_directory(python["installDirectory"], root), tuple(groups), raw)


def environment(config: BuildConfig, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    # User settings must not redirect project installations or select another interpreter.
    offline = env.get("UV_OFFLINE", "").lower() in ("1", "true")
    for key in list(env):
        if key.startswith("UV_") or key in {"VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"}:
            del env[key]
    if offline:
        env["UV_OFFLINE"] = "1"
    env.update({
        "UV_PROJECT_ENVIRONMENT": str(config.root / ".venv"),
        "UV_CACHE_DIR": str(config.root / "build/cache/uv"),
        "UV_PYTHON_INSTALL_DIR": str(config.python_directory),
        "UV_PYTHON_CACHE_DIR": str(config.root / "build/cache/python"),
        "UV_PYTHON_DOWNLOADS": "never",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    })
    if WINDOWS:
        env.update({
            "UV_CONCURRENT_DOWNLOADS": "4",
            "UV_CONCURRENT_BUILDS": "1",
            "UV_CONCURRENT_INSTALLS": "1",
        })
    return env


def sync_command(config: BuildConfig, uv_path: Path | str) -> list[str]:
    # An exact version request avoids uv's automatically upgraded minor-version installation link.
    command = [str(uv_path), "sync", "--locked", "--no-default-groups", "--python", config.python_version,
               "--managed-python", "--no-python-downloads", "--no-config", "--project", str(config.root)]
    for group in config.dependency_groups:
        command += ["--group", group]
    return command


PROBE = """import json, platform, struct, sys
print(json.dumps({"version": ".".join(map(str, sys.version_info[:3])),
    "executable": sys.executable, "base_prefix": sys.base_prefix,
    "base_executable": getattr(sys, "_base_executable", sys.executable),
    "prefix": sys.prefix, "bits": struct.calcsize("P") * 8, "machine": platform.machine()}))
"""


def probe_python(python: Path, config: BuildConfig) -> dict:
    result = subprocess.run([str(python), "-I", "-B", "-c", PROBE], cwd=config.root,
                            env=environment(config), capture_output=True, text=True, encoding="utf-8",
                            errors="replace", check=True, timeout=30)
    return json.loads(result.stdout)


def validate_interpreter(info: dict, config: BuildConfig) -> None:
    if info["version"] != config.python_version or info["bits"] != 64 or info["machine"].casefold() not in {"amd64", "x86_64"}:
        raise ConfigError(f"Expected x86_64 Python {config.python_version}, found {info}")
    for key in ("base_prefix", "base_executable"):
        if not Path(info[key]).resolve().is_relative_to(config.python_directory):
            raise ConfigError(f"Python {key} is outside configured managed directory: {info[key]}")


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def validate_venv(config: BuildConfig, venv_path: Path | None = None) -> dict:
    venv = config.root / ".venv" if venv_path is None else Path(venv_path)
    _no_redirects(venv, config.root)
    if not (venv / "pyvenv.cfg").is_file():
        raise ConfigError(f"No managed virtual environment at {venv}. Run vastarmorai-dev --Setup first.")
    info = probe_python(venv_python(venv), config)
    validate_interpreter(info, config)
    if Path(info["prefix"]).resolve() != venv.resolve():
        raise ConfigError(f"Interpreter does not belong to the project virtual environment: {info['prefix']}")
    return info


def validate_project(config: BuildConfig) -> None:
    project = tomllib.loads((config.root / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((config.root / "uv.lock").read_text(encoding="utf-8"))
    if project["project"]["requires-python"] != ">=3.14,<3.15" or lock.get("requires-python") != "==3.14.*":
        raise ConfigError("Project/lock Python requirements changed. Update toolchain support before continuing.")
    for group in config.dependency_groups:
        if group not in project.get("dependency-groups", {}):
            raise ConfigError(f"Dependency group {group!r} is missing from pyproject.toml")
    for relative in ("build", ".venv", ".build-tools"):
        _no_redirects(config.root / relative, config.root)


DEPENDENCY_CHECK = """import importlib, importlib.metadata, json, pathlib, sys, tomllib
import jsonschema
root = pathlib.Path(sys.argv[1])
config = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
schema = json.loads((root / "scripts/build-config.schema.json").read_text(encoding="utf-8"))
jsonschema.Draft202012Validator.check_schema(schema)
jsonschema.Draft202012Validator(schema).validate(config)
modules = [
    "vastarmorai_service_manager", "vastarmorai_mcp_materials", "vastarmorai_mcp_websearch",
    "vastarmorai_mcp_runtime", "psutil", "httpx", "httpcore", "lxml.etree", "jsonschema", "mcp", "uvicorn", "starlette",
]
from zoneinfo import ZoneInfo
ZoneInfo("Asia/Singapore")
ZoneInfo("Asia/Shanghai")
if "dev" in config["dependencyGroups"]:
    modules += ["pytest", "pytest_asyncio", "xdist", "execnet"]
if "build" in config["dependencyGroups"]:
    modules += ["PyInstaller", "PySide6.QtWebEngineWidgets", "playwright.sync_api"]
for name in modules:
    importlib.import_module(name)
lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
normalize = lambda name: name.lower().replace("_", "-").replace(".", "-")
versions = {}
for package in lock["package"]:
    versions.setdefault(normalize(package["name"]), set()).add(package["version"])
for distribution in importlib.metadata.distributions():
    name = normalize(distribution.metadata["Name"])
    if name in versions and distribution.version not in versions[name]:
        raise RuntimeError(f"Installed {name} {distribution.version} differs from uv.lock {sorted(versions[name])}")
print("Schema, selected dependency imports and installed locked package versions: OK", flush=True)
"""


def check_dependencies(config: BuildConfig) -> None:
    subprocess.run([str(venv_python(config.root / ".venv")), "-I", "-B", "-c", DEPENDENCY_CHECK,
                    str(config.root), str(config.config_path)], cwd=config.root, env=environment(config),
                   check=True, timeout=120)


def _active_venv_processes(venv: Path) -> list[int]:
    if os.name == "nt":
        shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        command = ("[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
                   "Get-CimInstance Win32_Process -ErrorAction Stop | Select-Object ProcessId,ExecutablePath | ConvertTo-Json -Compress")
        result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", command],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=30)
        entries = json.loads(result.stdout or "[]")
        entries = [entries] if isinstance(entries, dict) else entries
        return [int(entry["ProcessId"]) for entry in entries
                if entry.get("ExecutablePath") and Path(entry["ExecutablePath"]).resolve().is_relative_to(venv.resolve())]
    return _linux_active_venv_processes(venv)


def _linux_active_venv_processes(venv: Path, proc: Path | None = None) -> list[int]:
    processes = []
    proc = Path("/proc") if proc is None else proc
    # Do not resolve the interpreter path: venv/bin/python is normally a symlink to the base Python.
    venv = Path(os.path.abspath(venv))
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                argv0 = (entry / "cmdline").read_bytes().split(b"\0", 1)[0].decode(errors="surrogateescape")
                candidate = Path(argv0)
                if argv0 and not candidate.is_absolute() and "/" in argv0:
                    candidate = (entry / "cwd").readlink() / candidate
                if argv0 and candidate.is_absolute() and Path(os.path.abspath(candidate)).is_relative_to(venv):
                    processes.append(int(entry.name))
                    continue
                # Activation may preserve only "python" in argv[0]. Restrict this fallback to Python
                # processes so an activated shell alone does not prevent environment maintenance.
                if re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?", Path(argv0).name):
                    entries = (entry / "environ").read_bytes().split(b"\0")
                    virtualenv = next((item.removeprefix(b"VIRTUAL_ENV=") for item in entries
                                       if item.startswith(b"VIRTUAL_ENV=")), b"")
                    if virtualenv and Path(os.fsdecode(virtualenv)).is_absolute():
                        if Path(os.path.abspath(os.fsdecode(virtualenv))) == venv:
                            processes.append(int(entry.name))
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
    return processes


def _retry_windows_file_operation(operation, description: str, timeout: float = 10.0):
    """Retry transient Windows file locks without masking other filesystem failures."""
    started = time.monotonic()
    delay = 0.2
    attempts = 0
    while True:
        try:
            result = operation()
        except OSError as exc:
            if not WINDOWS or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                exc.add_note(f"Filesystem operation failed after {timeout:.1f}s of bounded retries: {description}")
                raise
            if attempts == 0:
                print(f"Windows file lock, retrying for up to {timeout:.1f}s: {description}: {exc}", flush=True)
            attempts += 1
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 1.0)
        else:
            if attempts:
                print(f"Filesystem operation completed after {attempts} retries: {description}", flush=True)
            return result


def _remove_owned_venv(path: Path, config: BuildConfig) -> None:
    def remove():
        _no_redirects(path, config.root)
        if path.exists():
            shutil.rmtree(path)

    _retry_windows_file_operation(remove, f"remove owned virtual environment {path}")


def _move_venv(source: Path, destination: Path, config: BuildConfig) -> None:
    def move():
        _no_redirects(source, config.root)
        _no_redirects(destination, config.root)
        return source.rename(destination)

    _retry_windows_file_operation(move, f"move virtual environment {source} to {destination}")


def prepare_environment(config: BuildConfig, uv_path: Path, *, check: bool = False, recreate: bool = False) -> None:
    """Prepare the environment while the native entry point holds the build lock."""
    validate_project(config)
    if platform.system() not in {"Windows", "Linux"}:
        raise ConfigError("Only x86_64 Windows and Linux are supported")
    expected_uv = config.root / ".build-tools/uv" / UV_VERSION / ("uv.exe" if os.name == "nt" else "uv")
    if uv_path.resolve() != expected_uv.resolve() or not uv_path.is_file():
        raise ConfigError(f"Expected the pinned project-local uv at {expected_uv}")
    if check:
        validate_venv(config)
        check_dependencies(config)
        print(f"Environment check passed: Python {config.python_version}, groups={list(config.dependency_groups)}", flush=True)
        return
    current = probe_python(Path(sys.executable), config)
    validate_interpreter(current, config)
    if Path(current["prefix"]).resolve() != Path(current["base_prefix"]).resolve():
        raise ConfigError("Run this helper with the managed base Python, not a virtual environment interpreter")
    venv = config.root / ".venv"
    if venv.exists() and not (venv / "pyvenv.cfg").is_file():
        raise ConfigError(f"Refusing to replace unrecognized directory {venv}: pyvenv.cfg is missing")
    if venv.exists() and (processes := _active_venv_processes(venv)):
        raise ConfigError(f"Virtual environment is in use by processes {processes}. Stop them before synchronizing or recreating it.")
    if venv.exists() and not recreate:
        try:
            validate_venv(config)
        except (ConfigError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise ConfigError(
                f"Existing .venv does not match the build configuration. Use --Setup --RecreateVenv. {exc}"
            ) from exc
    backup = None
    was_missing = not venv.exists()
    if recreate and venv.exists():
        backup = config.root / "build" / f"build-config-venv-backup-{uuid.uuid4().hex}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        _no_redirects(backup, config.root)
        _move_venv(venv, backup, config)
        print(f"Previous virtual environment moved to {backup}", flush=True)
    try:
        command = sync_command(config, uv_path)
        print("Synchronizing locked dependencies: " + subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=config.root, env=environment(config), check=True, **writer_options())
        validate_venv(config)
        check_dependencies(config)
    except BaseException:
        if backup is not None or was_missing:
            try:
                _remove_owned_venv(venv, config)
                if backup is not None:
                    _move_venv(backup, venv, config)
                    print("Previous virtual environment restored after setup failure", flush=True)
            except BaseException:
                print(f"Rollback failed. Preserve backup {backup} and inspect .venv before retrying.", file=sys.stderr)
                traceback.print_exc()
        raise
    if backup is not None:
        try:
            _remove_owned_venv(backup, config)
        except OSError as exc:
            print(f"Environment is ready, but old backup cleanup failed: {backup}: {exc}", file=sys.stderr)
    print(f"Environment ready: {venv_python(venv)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/build-config.json")
    parser.add_argument("--uv", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate existing files without downloads or writes")
    parser.add_argument("--recreate-venv", action="store_true", help="Recreate .venv, restoring its backup if setup fails")
    args = parser.parse_args(argv)
    if args.check and args.recreate_venv:
        parser.error("--check cannot be combined with --recreate-venv")
    try:
        config = load_config(args.config)
        prepare_environment(config, args.uv, check=args.check, recreate=args.recreate_venv)
        return 0
    except Exception:
        print("Environment setup failed:", file=sys.stderr)
        traceback.print_exc()
        return 1
