"""Browser resolution and installation contracts. These tests do not launch a browser."""

from __future__ import annotations

import hashlib
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

import pytest

from scripts import chrome


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "测试 checkout"
    root.mkdir()
    monkeypatch.setattr(chrome, "ROOT", root)
    monkeypatch.delenv("CHROME_BIN", raising=False)
    monkeypatch.setattr(chrome, "urlopen", lambda *args, **kwargs: pytest.fail("Unexpected browser download"))
    monkeypatch.setattr(chrome, "_product", lambda path: pytest.fail("Unexpected executable probe"))
    return root


def program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    path.chmod(0o755)
    return path


def test_chrome_override_preserves_unicode_and_never_falls_back(project, monkeypatch):
    path = program(project / ("chrome.exe" if os.name == "nt" else "google-chrome"))
    monkeypatch.setattr(chrome, "_product", lambda file: "Google Chrome 159.0.0.0")
    monkeypatch.setenv("CHROME_BIN", str(path))
    assert chrome.find_chrome() == chrome.Chrome(path, "Google Chrome 159.0.0.0")
    for invalid in (project, Path("relative/chrome"), project / "missing", Path(sys.executable)):
        monkeypatch.setenv("CHROME_BIN", str(invalid))
        with pytest.raises(ValueError, match="CHROME_BIN"):
            chrome.find_chrome()


@pytest.mark.parametrize("product", [
    "Chromium 159.0.8154.112", "Microsoft Edge 159.0.8154.112", "Google Chrome for Testing 159.0.0.0",
    "Google Chrome for Testing " + chrome.VERSION, "Google Chrome 159.0.8154.112 (unverified)",
])
def test_wrong_product_or_unverified_testing_binary_is_rejected(project, product, monkeypatch):
    path = program(project / ("chrome.exe" if os.name == "nt" else "chrome"))
    monkeypatch.setenv("CHROME_BIN", str(path))
    monkeypatch.setattr(chrome, "_product", lambda file: product)
    with pytest.raises(ValueError, match="Expected Google Chrome"):
        chrome.find_chrome()


def test_absent_chrome_does_not_scan_driver_cache_or_other_browsers(project, monkeypatch):
    attempted = []

    def missing(path):
        attempted.append(path.as_posix())
        return False

    monkeypatch.setenv("ProgramFiles", str(project))
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(project / "cache"))
    monkeypatch.setattr(Path, "is_file", missing)
    with pytest.raises(FileNotFoundError, match="Google Chrome is required"):
        chrome.find_chrome()
    assert attempted and all("google-chrome" in path or "Google/Chrome" in path or "Google Chrome.app" in path
                             for path in attempted)


def test_pinned_install_verifies_archive_and_binary_before_reuse(project, monkeypatch):
    path = chrome.pinned_path()
    archive = BytesIO()
    with ZipFile(archive, "w") as package:
        entry = ZipInfo(path.relative_to(path.parents[1]).as_posix())
        entry.external_attr = 0o755 << 16
        package.writestr(entry, b"fixture")

    def fetch(url, *, timeout):
        assert url == (f"https://storage.googleapis.com/chrome-for-testing-public/{chrome.VERSION}/"
                       f"{chrome.PLATFORM}/chrome-{chrome.PLATFORM}.zip")
        response = BytesIO(archive.getvalue())
        response.url = url
        return response

    monkeypatch.setattr(chrome, "urlopen", fetch)
    with pytest.raises(ValueError, match="ZIP failed SHA-256"):
        chrome.install()
    assert not path.exists() and not list(path.parents[2].iterdir())
    monkeypatch.setitem(chrome.ARCHIVES, chrome.PLATFORM, hashlib.sha256(archive.getvalue()).hexdigest())
    with pytest.raises(ValueError, match="executable failed SHA-256"):
        chrome.install()
    assert not path.exists() and not list(path.parents[2].iterdir())
    monkeypatch.setitem(chrome.EXECUTABLES, chrome.PLATFORM, hashlib.sha256(b"fixture").hexdigest())
    monkeypatch.setattr(chrome, "_product", lambda file: f"Google Chrome for Testing {chrome.VERSION}")
    assert chrome.install().path == path
    monkeypatch.setattr(chrome, "urlopen", lambda *args, **kwargs: pytest.fail("Redownloaded browser"))
    assert chrome.find_chrome() == chrome.install()
    output = project / "workflow.env"
    monkeypatch.setenv("GITHUB_ENV", str(output))
    monkeypatch.setattr(sys, "argv", ["chrome.py", "--install", "--github-env"])
    chrome.main()
    assert output.read_text(encoding="utf-8") == f"CHROME_BIN={path}\n"
    path.write_bytes(b"changed")
    for operation in (chrome.find_chrome, chrome.install):
        with pytest.raises(ValueError, match="SHA-256"):
            operation()
    assert path.read_bytes() == b"changed"


def test_chrome_workspace_only_reclaims_its_owned_directory(project, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_BROWSER_TMPDIR", str(project))
    sentinel = project / "unrelated"
    sentinel.mkdir()
    with chrome.chrome_workspace() as env:
        work = Path(env["TMPDIR"])
        assert work.parent == project and (work / ".vastarmorai-test").is_file()
        assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == env["VASTARMORAI_BROWSER_TMPDIR"]
        (work / "downloads").mkdir()
    assert list(project.iterdir()) == [sentinel]
