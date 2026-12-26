"""Keep the original Linux upgrade profile and launcher pinned through interrupted starts."""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import re

import psutil

from scripts.temporary_workspace import _directory_id, _local
from tests import materials_watch
from vastarmorai_mcp_runtime.paths import checked_path, home_lease
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.update_package import version_key


PROFILE = "升级 演练"
_RECORD = ".upgrade-run.json"
_PROGRAMS = Path("payload/usr/lib/vastarmorai")


def _directory(root: Path) -> Path:
    return state.state_dir(root / "home/config/vastarmorai.json", base=root / "home/state")


def _file_id(path: Path) -> list[int]:
    info = checked_path(path).lstat()
    if not path.is_file() or info.st_uid != os.geteuid():
        raise ValueError(f"Unverified upgrade file: {path}")
    return [info.st_dev, info.st_ino]


def _identity(root: Path, binary: Path) -> dict:
    relative = binary.relative_to(root.parent)
    if (not relative.parts or relative.parts[0] not in {"old", "new"} or relative.name != "vastarmorai-cli"
            or relative.parent.parent != Path(relative.parts[0]) / _PROGRAMS):
        raise ValueError("Unexpected upgrade launcher path")
    version_key(binary.parent.name)
    home = root / "home"
    directory = _directory(root)
    if (not checked_path(home / "config/vastarmorai.json").is_file()
            or checked_path(root / "profile/.config/vastarmorai/vastarmorai.conf").exists()):
        raise ValueError("Unexpected upgrade configuration or profile")
    folders = (root, root / "profile", home, home / "config", home / "state", home / "cache", home / "data",
               directory, binary.parent)
    files = (binary, binary.parent / ".vastarmorai-test-gate/runtime.lock", home / ".home.lock",
             directory / "launcher.lock")
    return {"directories": [_directory_id(checked_path(p)) for p in folders], "files": [_file_id(p) for p in files]}


def arm(root: Path, cli: Path) -> None:
    """Write before --Start. The runner can die before --Status supplies the run ID."""
    binary = cli.parent.parent / cli.name
    folder = root.parent
    owner = state.read_json(folder / ".vastarmorai-test")
    directory = _directory(root)
    with home_lease(root / "home", exclusive=True), state.LauncherLock(directory, timeout=0):
        if state.read_state(directory):
            raise RuntimeError("Unexpected service before upgrade start")
        state.write_json(folder / _RECORD, {
            "owner": owner["id"], "binary": str(binary.relative_to(folder)), "identity": _identity(root, binary),
        })


def _verified(folder: Path, owner: dict) -> dict | None:
    root = folder / PROFILE
    record = state.read_json(folder / _RECORD)
    if record is None:
        if state.read_state(_directory(root)):
            raise RuntimeError("No verified upgrade launcher for this runtime")
        return None
    if (record["owner"] != owner["id"] or record["identity"] != _identity(root, folder / record["binary"])):
        raise RuntimeError("Upgrade profile, executable or original lock was replaced")
    return record


def _binding(runtime: dict) -> dict:
    supervisor = runtime["supervisor"]
    return {"runId": runtime["runId"], **{k: supervisor[k] for k in ("pid", "createTime", "executablePath")}}


def _verify_run(root: Path, record: dict, runtime: dict) -> None:
    binary = root.parent / record["binary"]
    supervisor = runtime["supervisor"]
    if (runtime.get("configPath") != str(root / "home/config/vastarmorai.json")
            or not re.fullmatch(r"[a-f0-9]{32}", runtime["runId"])
            or supervisor["executablePath"] != str(binary)
            or "run" in record and record["run"] != _binding(runtime)
            or not processes.is_alive(supervisor)):
        raise RuntimeError("Cannot verify upgrade supervisor or run ID")
    process = psutil.Process(supervisor["pid"])
    if (process.environ().get("VASTARMORAI_HOME") != str(root / "home")
            or not os.path.samefile(f"/proc/{process.pid}/exe", binary)):
        raise RuntimeError("Upgrade process belongs to another profile or executable")


def capture(root: Path, runtime: dict | None) -> None:
    """Bind a verified start or recheck the original run before the normal CLI stop."""
    folder = root.parent
    marker = folder / ".vastarmorai-test"
    directory = _directory(root)
    if runtime is None and state.read_state(directory) is None:
        return
    with state.LauncherLock(directory):
        record = _verified(folder, state.read_json(marker))
        current = state.read_state(directory)
        if current is None and runtime is None:
            return
        if (not record or not current or runtime is not None and _binding(runtime) != _binding(current)
                or not materials_watch._owned(current, root / "home/config/vastarmorai.json", _local(marker).st_mtime)):
            raise RuntimeError("Unexpected upgrade runtime after --Start")
        _verify_run(root, record, current)
        if "run" not in record:
            state.write_json(folder / _RECORD, dict(record, run=_binding(current)))


def _locks(folder: Path):
    home = folder / PROFILE / "home"
    yield home / ".home.lock"
    yield from checked_path(home / "state").glob("*/launcher.lock")
    for phase in ("old", "new"):
        yield from checked_path(folder / phase / _PROGRAMS).glob("*/.vastarmorai-test-gate/runtime.lock")
    for downloads in (folder / "downloads", folder / "downloads/small"):
        yield downloads / "client/cache/updates/launcher.lock"


def guard(cleanup: ExitStack, folder: Path, owner: dict, *, recover: bool) -> None:
    import fcntl

    original = folder == Path(owner["path"])
    record = None
    if original:
        record = _verified(folder, owner)
        if recover and record:
            def verify(runtime: dict) -> None:
                if _verified(folder, owner) != record:
                    raise RuntimeError("Upgrade evidence changed before stop")
                _verify_run(folder / PROFILE, record, runtime)

            materials_watch.recover(folder, owner, profile_name=PROFILE, verify=verify)
    # Keep the actual lock inodes through the rename and removal, including a partial claim.
    for path in _locks(folder):
        if not checked_path(path).exists():
            continue
        info = _local(path)
        stream = cleanup.enter_context(path.open("rb"))
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(info, os.fstat(stream.fileno())) or not os.path.samestat(info, _local(path)):
            raise RuntimeError("Upgrade cleanup lock was replaced")
    if original and _verified(folder, owner) != record:
        raise RuntimeError("Upgrade evidence changed during stop")
