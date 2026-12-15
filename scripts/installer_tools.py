"""Stage the same Zstandard CLI used to build and reconstruct native package deltas."""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# Ubuntu 26.04 amd64 zstd executables, extracted from the authenticated APT packages.
LINUX_SHA256 = frozenset({
    "bfced8f9e4fdc1e44e7b213b616bb4c74b74c57c62792fc0ecabba266d16993c",  # 1.5.7+dfsg-3ubuntu0.1
    "fe50fd600cad89b775dc5b4b10bc8ff95e2d33ddb4f7632966464b1fbdab8598",  # 1.5.7+dfsg-3
})
WINDOWS_URL = "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-v1.5.7-win64.zip"
WINDOWS_SHA256 = "acb4e8111511749dc7a3ebedca9b04190e37a17afeb73f55d4425dbf0b90fad9"


def stage_tools(root: Path, bundle: Path, platform: str) -> None:
    tools = bundle / "tools"
    tools.mkdir()
    shutil.copytree(root / "packaging/licenses", tools / "licenses")
    if platform == "windows":
        binary = tools / "zstd.exe"
        with urllib.request.urlopen(WINDOWS_URL, timeout=90) as response:
            payload = response.read(8 * 1024 * 1024)
        if hashlib.sha256(payload).hexdigest() != WINDOWS_SHA256:
            raise ValueError("Windows zstd download failed SHA-256 verification")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            binary.write_bytes(archive.read("zstd-v1.5.7-win64/zstd.exe"))
    else:
        binary = tools / "zstd"
        shutil.copy2("/usr/bin/zstd", binary)
        if hashlib.sha256(binary.read_bytes()).hexdigest() not in LINUX_SHA256:
            raise ValueError("Unexpected Ubuntu zstd digest. Verify the APT package before updating the build pin.")
    result = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, timeout=10)
    if not re.search(rb"\bv1\.5\.7\b", result):
        raise ValueError("Installer builds require Zstandard 1.5.7")


if __name__ == "__main__":
    # Stage the same verified Linux tool for CI tests and the release job.
    stage_tools(Path(__file__).resolve().parents[1], Path(sys.argv[1]), "linux")
