"""Recover abandoned local test directories without touching active or unrelated work."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil

from vastarmorai_service_manager.processes import identity, identity_state


def _in_use(folder: Path, created: float) -> bool:
    # Detached smoke stacks can outlive both test runners. Never signal a PID from disk.
    key = os.path.normcase(str(folder.resolve()))
    user = psutil.Process().username()
    for process in psutil.process_iter(["username"]):
        if process.info["username"] != user:
            continue
        try:
            # A service already running before this private directory was created
            # cannot be one of the test descendants. Allow for clock granularity.
            if process.create_time() < created - 1:
                continue
            values = [process.cwd(), *process.cmdline()]
            env = process.environ()
            values.extend(env.get(name, "") for name in ("TMPDIR", "TEMP", "TMP"))
            if any(key in os.path.normcase(value) for value in values):
                return True
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except (OSError, psutil.Error):
            return True
    return False


def _recover(parent: Path, prefix: str) -> None:
    for folder in parent.glob(prefix + "*"):
        if not re.fullmatch(re.escape(prefix) + r"[a-z0-9_]{8,}", folder.name):
            continue
        marker = folder / ".vastarmorai-test"
        try:
            if (folder.is_symlink() or folder.is_junction() or not folder.is_dir()
                    or marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 4096):
                continue
            owner = json.loads(marker.read_bytes())
            if not isinstance(owner, dict) or owner.get("path") != str(folder.resolve()):
                continue
            if not isinstance(owner.get("process"), dict) or not owner["process"]:
                continue
            if identity_state(owner["process"]) != "dead":
                continue
            if _in_use(folder, marker.stat().st_mtime):
                continue
            # Claim a stale directory atomically if another test runner is also starting.
            claimed = parent / (".reclaim-" + uuid.uuid4().hex)
            folder.rename(claimed)
        except (OSError, ValueError, TypeError, OverflowError, psutil.Error):
            continue
        shutil.rmtree(claimed)


@contextmanager
def temporary_workspace(parent: Path, prefix: str) -> Iterator[str]:
    if parent.is_symlink() or parent.is_junction():
        raise ValueError(f"Refusing linked test root: {parent}")
    parent.mkdir(exist_ok=True)
    _recover(parent, prefix)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=parent) as directory:
        folder = Path(directory)
        owner = {"path": str(folder.resolve()), "process": identity(os.getpid())}
        (folder / ".vastarmorai-test").write_text(json.dumps(owner), encoding="utf-8")
        yield directory
