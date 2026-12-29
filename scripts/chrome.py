"""Resolve Google Chrome for project tests. Only --install downloads a pinned build."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "159.0.8154.112"
PLATFORM = {"linux": "linux64", "win32": "win64"}.get(sys.platform)
if platform.machine().casefold() not in {"x86_64", "amd64"}:
    PLATFORM = None

# Stable Chrome for Testing. Verify the ZIP before extraction and the executable on every reuse.
ARCHIVES = {
    "linux64": "6b10f4a9d82f26bff4c2ad4884f3ff955245de7cd8c9ec0745eee485fdd2f4eb",
    "win64": "15213afbf51b58d415731ad42d53fac7e2151b534c4325c2b14c5899e9ca9f31",
}
EXECUTABLES = {
    "linux64": "24768d3628534b47574b567b2c08b74ccf8ee00a13c60bc1ad5937a47e609467",
    "win64": "4b1329067f1aff5e187ddee67383f26281951f6435569cd5129659b7b429d521",
}


@dataclass(frozen=True)
class Chrome:
    path: Path
    product: str

    def describe(self) -> str:
        return f"{self.product} ({self.path})"


def pinned_path() -> Path:
    if not PLATFORM:
        raise ValueError("The pinned build supports Linux and Windows x86_64. Set CHROME_BIN to Google Chrome.")
    binary = "chrome.exe" if PLATFORM == "win64" else "chrome"
    return ROOT / ".build-tools/chrome-for-testing" / VERSION / f"chrome-{PLATFORM}" / binary


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _product(path: Path) -> str:
    if sys.platform == "win32":
        # chrome.exe --version would start the GUI on Windows. Read the file metadata instead.
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        command = [shell, "-NoProfile", "-NonInteractive", "-Command",
                   "$v = (Get-Item -LiteralPath $env:CHROME_BIN).VersionInfo\n"
                   "$parts = $v.ProductMajorPart,$v.ProductMinorPart,$v.ProductBuildPart,$v.ProductPrivatePart\n"
                   "Write-Output ($v.ProductName + ' ' + ($parts -join '.'))"]
    else:
        command = [path, "--version"]
    return subprocess.run(command, check=True, capture_output=True, encoding="utf-8", timeout=15,
                          env=dict(os.environ, CHROME_BIN=str(path))).stdout.strip()


def _verify(path: Path, *, pinned: bool = False) -> Chrome:
    if (not path.is_absolute() or any(ord(c) < 32 for c in str(path))
            or not path.is_file() or not os.access(path, os.X_OK)
            or sys.platform == "win32" and path.name.lower() != "chrome.exe"
            or sys.platform != "win32" and path.name not in {
                "chrome", "google-chrome", "google-chrome-stable", "Google Chrome", "Google Chrome for Testing",
            }):
        raise ValueError(f"CHROME_BIN must be an absolute path to an executable Google Chrome: {path}")
    if pinned:
        if _sha256(path) != EXECUTABLES[PLATFORM]:
            raise ValueError(f"Pinned Chrome for Testing executable failed SHA-256 verification: {path}")
        return Chrome(path, f"Google Chrome for Testing {VERSION}")
    product = _product(path)
    if re.fullmatch(r"Google Chrome \d+\.\d+\.\d+\.\d+", product):
        return Chrome(path, product)
    if product == f"Google Chrome for Testing {VERSION}" and PLATFORM:
        if _sha256(path) == EXECUTABLES[PLATFORM]:
            return Chrome(path, product)
    raise ValueError(f"Expected Google Chrome or verified Chrome for Testing {VERSION}, got {product!r} at {path}")


def find_chrome() -> Chrome:
    if path := os.environ.get("CHROME_BIN"):
        candidate = Path(path)
        return _verify(candidate, pinned=bool(PLATFORM and candidate == pinned_path()))
    if PLATFORM and pinned_path().exists():
        return _verify(pinned_path(), pinned=True)
    if sys.platform == "win32":
        candidates = [Path(root) / "Google/Chrome/Application/chrome.exe"
                      for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA") if (root := os.getenv(key))]
    elif sys.platform == "darwin":
        candidates = [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    else:
        candidates = [Path("/usr/bin/google-chrome"), Path("/usr/bin/google-chrome-stable")]
    for candidate in candidates:
        if candidate.is_file():
            return _verify(candidate)
    raise FileNotFoundError("Google Chrome is required. Set CHROME_BIN or run scripts/chrome.py --install.")


def install() -> Chrome:
    from scripts.temporary_workspace import temporary_workspace

    binary = pinned_path()
    for directory in (binary.parents[3], binary.parents[2], binary.parents[1], binary.parent, binary):
        if directory.is_symlink() or directory.is_junction():
            raise ValueError(f"Unexpected link in Chrome installation path: {directory}")
    if binary.exists():
        return _verify(binary, pinned=True)
    destination = binary.parents[1]
    if destination.exists():
        raise ValueError(f"Incomplete installation. Inspect {destination} before retrying.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://storage.googleapis.com/chrome-for-testing-public/{VERSION}/{PLATFORM}/chrome-{PLATFORM}.zip"
    with temporary_workspace(destination.parent, ".install-") as temporary:
        archive = Path(temporary) / "chrome.zip"
        with urlopen(url, timeout=120) as response, archive.open("xb") as output:
            if response.url != url:
                raise ValueError("Unexpected Chrome for Testing download redirect")
            shutil.copyfileobj(response, output)
        expected = ARCHIVES[PLATFORM]
        if _sha256(archive) != expected:
            raise ValueError(f"Chrome for Testing ZIP failed SHA-256 verification: {url}")
        stage = Path(temporary) / VERSION
        with ZipFile(archive) as package:
            for member in package.infolist():
                path = Path(package.extract(member, stage))
                if os.name != "nt" and (member.external_attr >> 16) & 0o111:
                    path.chmod(0o755)
        (stage / "sha256.txt").write_text(f"{expected}  {url}\n", encoding="ascii")
        _verify(stage / binary.relative_to(destination), pinned=True)
        stage.rename(destination)
    return _verify(binary, pinned=True)


@contextmanager
def chrome_workspace() -> Iterator[dict[str, str]]:
    """Own the browser profile, download directory and the Playwright driver's temporary files."""
    from scripts.temporary_workspace import temporary_workspace

    parent = os.environ.get("VASTARMORAI_BROWSER_TMPDIR")
    if not parent and sys.platform == "linux":
        # Even the socket paths created by Chrome must fit the Linux UNIX-domain limit.
        roots = (tempfile.gettempdir(), os.environ.get("XDG_RUNTIME_DIR"), "/tmp")
        parent = next((p for p in roots if p and len(os.fsencode(os.path.abspath(p))) <= 24
                       and os.path.isdir(p) and os.access(p, os.W_OK | os.X_OK)), None)
        if not parent:
            raise ValueError("Set VASTARMORAI_BROWSER_TMPDIR to a short, writable temporary directory.")
    with temporary_workspace(Path(parent or tempfile.gettempdir()), "vai-chrome-") as work:
        yield dict(os.environ, VASTARMORAI_BROWSER_TMPDIR=work, TMPDIR=work, TMP=work, TEMP=work)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--install", action="store_true", help="Install Chrome for Testing under .build-tools")
    parser.add_argument("--github-env", action="store_true", help="Publish CHROME_BIN for later workflow steps")
    parser.add_argument("--json", action="store_true", help="Return the validated browser to a Node test")
    args = parser.parse_args()
    chrome = install() if args.install else find_chrome()
    if args.github_env:
        with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as target:
            print(f"CHROME_BIN={chrome.path}", file=target)
    if args.json:
        print(json.dumps({"path": str(chrome.path), "product": chrome.product}))
    else:
        print(chrome.describe())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from None
