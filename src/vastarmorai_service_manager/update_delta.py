"""Zstandard patch format shared by the trusted release script and the client."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


LIMIT = 512 * 1024**2
ALGORITHM = "zstd-1.5.7"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def fits(base: int, target: int, patch: int) -> bool:
    return 0 < base <= LIMIT and 0 < target <= LIMIT and 0 < patch * 5 < target * 4


def has_space(directory: Path, size: int) -> bool:
    return shutil.disk_usage(directory).free >= size + 16 * 1024**2


def zstd(tool: Path, base: Path, source: Path, *, compress: bool = False) -> list[str]:
    version = subprocess.check_output(
        [str(tool), "--version"], timeout=5, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
    )
    if not re.search(rb"\bv1\.5\.7(?:\s|,|$)", version):
        raise ValueError("增量更新需要 Zstandard 1.5.7")
    return [
        os.fspath(tool), "-q", "--single-thread", "-M512MiB",
        "--patch-from=" + str(base.absolute()), "-c" if compress else "-dc", str(source.absolute()),
    ]
