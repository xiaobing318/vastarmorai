"""Recover abandoned local test directories without touching active or unrelated work."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import psutil

from vastarmorai_service_manager.processes import identity, identity_state
from vastarmorai_service_manager.ui_assets import _lock_file


log = logging.getLogger(__name__)
_RECOVERY_ERRORS = (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError, psutil.Error)
_Recover = Callable[[Path, dict], None]


@contextmanager
def _verified(folder: Path, strict: bool) -> Iterator[None]:
    """Separate a verified cleanup failure from an unrelated, unverified directory."""
    try:
        yield
    except _RECOVERY_ERRORS as exc:
        if strict:
            raise RuntimeError(f"Test workspace cleanup failed for {folder}: {exc}") from exc
        raise


def _occupied(folder: Path, strict: bool) -> None:
    if strict:
        raise RuntimeError(f"Test workspace still in use: {folder}")
    log.warning("Test workspace still in use: %s", folder)


def profile_environment(home: Path) -> dict[str, str]:
    """Keep both POSIX and Windows profile lookups inside the test directory."""
    profile = home / "profile"
    return {
        "VASTARMORAI_HOME": str(home),
        "HOME": str(profile),
        "USERPROFILE": str(profile),
        "LOCALAPPDATA": str(profile / "AppData/Local"),
        "APPDATA": str(profile / "AppData/Roaming"),
        **{f"XDG_{area}_HOME": str(profile / area.lower()) for area in ("CONFIG", "DATA", "STATE", "CACHE")},
    }


def prepare_test_profile(home: Path) -> dict[str, str]:
    """Initialize only the temporary profile owned by this pytest invocation."""
    env = profile_environment(home)
    if os.name == "nt":
        # Before the first native lookup, Windows expects these known folders
        # below USERPROFILE even when VASTARMORAI_HOME points elsewhere.
        for key in ("LOCALAPPDATA", "APPDATA"):
            Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def _in_use(folder: Path, created: float, *, creator_pid: int | None = None) -> bool:
    # Detached smoke stacks can outlive both test runners. Never signal a PID from disk.
    key = os.path.normcase(str(folder.resolve()))
    user = psutil.Process().username()
    # Process metadata may briefly be unreadable during exec or exit. Recheck
    # the entire inventory in that case, but never retry a known owner away.
    for delay in (0, .04, .12, .24):
        if delay:
            time.sleep(delay)
        result = _scan_usage(key, created, creator_pid, user)
        if result is not None:
            return result
    return True


def _scan_usage(key: str, created: float, creator_pid: int | None, user: str) -> bool | None:
    uncertain = False
    for process in psutil.process_iter(["username"]):
        if process.pid == creator_pid or process.info["username"] != user:
            continue
        try:
            # A service already running before this private directory was created
            # cannot be one of the test descendants. Allow for clock granularity.
            if process.create_time() < created - 1:
                continue
            values = [process.cwd(), *process.cmdline()]
            env = process.environ()
            values.extend(env.get(name, "") for name in ("TMPDIR", "TEMP", "TMP", "VASTARMORAI_HOME", "HOME"))
            if any(key in os.path.normcase(value) for value in values):
                return True
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except (OSError, psutil.Error):
            # /proc may disappear between collecting the process and reading
            # its environment. Only disregard a positively confirmed exit.
            try:
                if not process.is_running() or process.status() in {psutil.STATUS_DEAD, psutil.STATUS_ZOMBIE}:
                    continue
            except psutil.NoSuchProcess:
                continue
            except (OSError, psutil.Error):
                pass
            uncertain = True
    return None if uncertain else False


def _local(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    if (path.is_symlink() or path.is_junction()
            or os.name == "posix" and info.st_uid != os.geteuid()
            or directory and not stat.S_ISDIR(info.st_mode)
            or not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 32768)):
        raise ValueError(f"Unexpected workspace path or owner: {path}")
    return info


def _directory_id(folder: Path) -> list[int]:
    info = _local(folder, directory=True)
    return [info.st_dev, info.st_ino]


def _process_state(process: dict) -> str:
    if (not isinstance(process, dict) or type(process.get("pid")) is not int or process["pid"] <= 0
            or type(process.get("createTime")) not in (float, int)
            or not math.isfinite(process["createTime"]) or process["createTime"] <= 0
            or not isinstance(process.get("executablePath"), str)
            or not Path(process["executablePath"]).is_absolute()):
        raise ValueError("Incomplete workspace process identity")
    state = identity_state(process)
    if state == "unknown":
        raise ValueError("Cannot verify test process identity")
    return state


def _reclaim(proof: Path, prefix: str, owner: dict | None = None, *, first_exit: bool = False,
             strict: bool = False, recover: _Recover | None = None) -> None:
    """Keep independent evidence until the entire claimed directory has gone."""
    claimed = proof.with_suffix("")
    current = identity(os.getpid())
    # Only the originating context can release its own live process lease.
    # Reading an existing proof from disk always requires a dead owner.
    if first_exit and (owner is None or owner["process"] != current):
        raise ValueError("Workspace creator changed")
    if owner is None and not _local(proof).st_size:
        raise ValueError("Incomplete workspace claim")
    with proof.open("x+b" if owner is not None else "r+b") as stream:
        # The handle holds the lease even if the inner marker has already been deleted.
        _lock_file(stream, exclusive=True)
        info = os.fstat(stream.fileno())
        if not os.path.samestat(info, _local(proof)):
            raise ValueError("Workspace claim was replaced")
        if owner is not None:
            record = dict(owner, claim=str(claimed), claimant=current)
            stream.write(json.dumps(record).encode())
            stream.flush()
            os.fsync(stream.fileno())
        else:
            record = json.load(stream)
        if not isinstance(record, dict) or record.get("claim") != str(claimed):
            raise ValueError("Workspace claim path mismatch")
        original = Path(record["path"])
        if (original.parent != proof.parent or not re.fullmatch(re.escape(prefix) + r"[a-z0-9_]{8,}", original.name)
                or original.is_symlink() or original.is_junction()
                or type(record["created"]) not in (int, float) or not math.isfinite(record["created"])
                or record["created"] <= 0
                or (strict or recover is not None) and not re.fullmatch(r"[a-f0-9]{32}", record["id"])):
            raise ValueError("Cannot verify original workspace")
        if not first_exit and _process_state(record["process"]) != "dead":
            return
        if record["claimant"] != current and _process_state(record["claimant"]) != "dead":
            return
        if owner is not None:
            try:
                if _directory_id(original) != record["directory"]:
                    raise ValueError("Original workspace was replaced")
                original.rename(claimed)
            except FileNotFoundError:
                if strict:
                    raise
                pass  # Another runner claimed this directory first.
        try:
            directory = _directory_id(claimed)
        except FileNotFoundError:
            if strict and owner is not None:
                raise
            pass  # Interruption before the rename or after the last removal.
        else:
            if directory != record["directory"]:
                raise ValueError("Claimed workspace was replaced")
            with _verified(claimed, strict):
                if owner is None and recover is not None:
                    recover(claimed, deepcopy(record))
                if strict or not first_exit:
                    creator_pid = current["pid"] if first_exit else None
                    for location in (original, claimed):
                        if _in_use(location, record["created"], creator_pid=creator_pid):
                            _occupied(location, strict)
                            return
                if _directory_id(claimed) != directory or not os.path.samestat(info, _local(proof)):
                    raise ValueError("Workspace changed during ownership checks")
                if strict:
                    stream.seek(0)
                    if json.load(stream) != record:
                        raise ValueError("Workspace claim changed during ownership checks")
                shutil.rmtree(claimed)
                if strict and (os.path.lexists(claimed) or first_exit and os.path.lexists(original)):
                    raise OSError("Test workspace was not removed")
    with _verified(proof, strict):
        if not os.path.samestat(info, _local(proof)):
            raise ValueError("Workspace claim was replaced")
        proof.unlink()
        if strict and os.path.lexists(proof):
            raise OSError("Workspace claim was not removed")


def _claim(path: Path, prefix: str, *, creator: dict | None = None, strict: bool = False,
           recover: _Recover | None = None) -> None:
    directory = _directory_id(path)
    marker = path / ".vastarmorai-test"
    info = _local(marker)
    if info.st_size > 4096:
        raise ValueError("Oversized workspace marker")
    owner = json.loads(marker.read_bytes())
    if (not isinstance(owner, dict) or owner.get("path") != str(path)
            or (strict or recover is not None) and not re.fullmatch(r"[a-f0-9]{32}", owner["id"])
            or owner.get("directory") != directory or creator is not None and owner != creator):
        raise ValueError("Workspace owner mismatch")
    if creator is None and _process_state(owner["process"]) != "dead":
        return
    record = dict(owner, created=info.st_mtime)
    with _verified(path, strict):
        if recover is not None:
            with marker.open("r+b") as stream:
                _lock_file(stream, exclusive=True)
                if (not os.path.samestat(info, os.fstat(stream.fileno())) or _directory_id(path) != directory
                        or not os.path.samestat(info, _local(marker)) or json.load(stream) != owner):
                    raise ValueError("Workspace changed before recovery")
                recover(path, deepcopy(record))
        if _in_use(path, info.st_mtime, creator_pid=creator["process"]["pid"] if creator else None):
            _occupied(path, strict)
            return
        if (not os.path.samestat(info, _local(marker)) or _directory_id(path) != directory
                or strict and json.loads(marker.read_bytes()) != owner):
            raise ValueError("Workspace changed during ownership checks")
        proof = path.parent / (".reclaim-" + prefix + uuid.uuid4().hex + ".json")
        _reclaim(proof, prefix, record, first_exit=creator is not None, strict=strict)


def _recover(parent: Path, prefix: str, *, strict: bool = False, recover: _Recover | None = None) -> None:
    parent = parent.resolve()
    claims = ".reclaim-" + prefix
    for path in parent.iterdir():
        try:
            if re.fullmatch(re.escape(claims) + r"[a-f0-9]{32}\.json", path.name):
                _reclaim(path, prefix, strict=strict, recover=recover)
            elif re.fullmatch(re.escape(claims) + r"[a-f0-9]{32}", path.name):
                if path.exists() and not path.with_suffix(".json").exists():
                    log.warning("Preserving workspace without claim evidence: %s", path)
            elif re.fullmatch(re.escape(prefix) + r"[a-z0-9_]{8,}", path.name):
                _claim(path, prefix, strict=strict, recover=recover)
        except FileNotFoundError as exc:
            if path.exists() or path.is_symlink():
                log.warning("Unverified test workspace %s: %s", path, exc)
        except _RECOVERY_ERRORS as exc:
            log.warning("Test workspace cleanup deferred for %s: %s", path, exc)


@contextmanager
def temporary_workspace(parent: Path, prefix: str, *, strict: bool = False,
                        recover: _Recover | None = None, before_cleanup: _Recover | None = None) -> Iterator[str]:
    """In strict mode a verified workspace must disappear before the caller can succeed.

    On startup, recover(folder, owner) may stop surviving services of a verified dead
    creator. The folder can be a partially deleted claim. owner["path"] is its original path.
    On first exit, before_cleanup(folder, owner) can veto removal under the verified marker lock.
    """
    if parent.is_symlink() or parent.is_junction():
        raise ValueError(f"Refusing linked test root: {parent}")
    parent.mkdir(exist_ok=True)
    _recover(parent, prefix, strict=strict, recover=recover)
    # TemporaryDirectory would later delete whatever happens to occupy the
    # original path. This context alone owns cleanup, always via a durable claim.
    process = identity(os.getpid())
    directory = tempfile.mkdtemp(prefix=prefix, dir=parent)
    folder = Path(directory).resolve()
    owner = {"path": str(folder), "process": process, "directory": _directory_id(folder), "id": uuid.uuid4().hex}
    with (folder / ".vastarmorai-test").open("x", encoding="utf-8") as marker:
        json.dump(owner, marker)
    try:
        yield directory
    finally:
        try:
            _claim(folder, prefix, creator=owner, strict=strict, recover=before_cleanup)
        except _RECOVERY_ERRORS as exc:
            if strict:
                raise RuntimeError(f"Test workspace cleanup failed for {folder}: {exc}") from exc
            log.warning("Test workspace cleanup deferred for %s: %s", folder, exc)
