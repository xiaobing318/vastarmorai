import hashlib
import importlib.util
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest


SPEC = importlib.util.spec_from_file_location(
    "build_chat_ui", Path(__file__).resolve().parents[1] / "scripts/build-chat-ui.py"
)
assert SPEC and SPEC.loader
chat_build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chat_build)


def test_chat_source_is_pinned_and_cache_verifies_every_file(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(chat_build, "CACHE", cache)
    (upstream / "tools/ui").mkdir(parents=True)
    files = {"LICENSE": b"license\n", "tools/ui/index.html": b"hello\n"}
    expected = hashlib.sha256()
    for name, content in files.items():
        (upstream / name).write_bytes(content)
        expected.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    subprocess.run(["git", "init", "--quiet"], cwd=upstream, check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "."], cwd=upstream, check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@localhost",
                    "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture"],
                   cwd=upstream, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    lock = {"commit": commit, "sourceSha256": expected.hexdigest()}
    (upstream / "tools/ui/index.html").write_bytes(b"local edits")
    archive = chat_build.source_archive(lock, upstream)
    with ZipFile(archive) as saved:
        assert saved.read("tools/ui/index.html") == b"hello\n"
    # Once cached, a checkout and a network connection are both unnecessary.
    assert chat_build.source_archive(lock, tmp_path / "missing") == archive
    archive.write_bytes(b"interrupted copy")
    assert chat_build.source_archive(lock, upstream) == archive
    with pytest.raises(ValueError, match="SHA-256"):
        chat_build.source_archive({**lock, "sourceSha256": "0" * 64}, upstream)
    assert (upstream / "tools/ui/index.html").read_bytes() == b"local edits"


def test_cached_chat_assets_detect_renamed_or_corrupted_chunks(tmp_path):
    from vastarmorai_service_manager.ui_assets import directory_digest

    (tmp_path / "index.html").write_bytes(b"index")
    chunk = tmp_path / "app.js"
    chunk.write_bytes(b"adapter")
    expected = directory_digest(tmp_path)
    chunk.write_bytes(b"truncated")
    assert directory_digest(tmp_path) != expected
    chunk.write_bytes(b"adapter")
    chunk.rename(tmp_path / "another.js")
    assert directory_digest(tmp_path) != expected


@pytest.mark.parametrize("skip", [True, False])
def test_chat_browser_flag_selects_exact_suites_even_with_chrome(skip, tmp_path, monkeypatch):
    # Supply an existing placeholder to emulate discovery. No browser or real build is invoked.
    for key in ("GITHUB_ACTIONS", "CI"):
        monkeypatch.delenv(key, raising=False)
    browser = tmp_path / "browser"
    browser.touch()
    monkeypatch.setenv("CHROME_BIN", str(browser))
    source = tmp_path / "source.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("LICENSE", "license")
        archive.writestr("tools/ui/tests/unit/", "")
        archive.writestr("tools/ui/src/lib/services/", "")
    commands = []

    def simulate(command, **kwargs):
        commands.append(command)
        if command[1:] == ["run", "check"]:
            unit = kwargs["cwd"] / "tests/unit"
            helper = chat_build.ROOT / "ui/admin/tests/browser-path.ts"
            assert (unit / "browser-path.ts").read_bytes() == helper.read_bytes()
            for name in chat_build.BROWSER_TESTS:
                suite = unit / chat_build.UNIT_TESTS[name]
                assert "from './browser-path'" in suite.read_text(encoding="utf-8")
        if command[1:] == ["run", "build"]:
            dist = kwargs["cwd"] / "dist"
            dist.mkdir()
            (dist / "index.html").touch()

    monkeypatch.setattr(chat_build.shutil, "which", lambda name: name)
    monkeypatch.setattr(chat_build, "source_archive", lambda *args, **kwargs: source)
    monkeypatch.setattr(chat_build, "_run", simulate)
    chat_build.build(tmp_path / "out", "a" * 64, None, skip_browser=skip)
    assert any(command[1:] == ["run", "check"] for command in commands)
    vitest, = [command for command in commands if "vitest" in command]
    ran = {Path(arg).name for arg in vitest if arg.startswith("tests/unit/")}
    assert "browser-path.ts" not in ran
    browsers = {name for name in chat_build.UNIT_TESTS
                if "chromium.launch(" in (chat_build.WEBUI / name).read_text(encoding="utf-8")}
    assert browsers == {"session-archive.test.ts", "session-archive-db.test.ts", "session-live-delete.test.ts"}
    assert ran == {target for name, target in chat_build.UNIT_TESTS.items() if not skip or name not in browsers}
    for name in browsers:
        code = (chat_build.WEBUI / name).read_text(encoding="utf-8")
        assert "const executable = testBrowser();" in code
        assert "executablePath: executable" in code and "chromium.executablePath()" not in code


def test_chat_worker_rejects_browser_skip_in_ci(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(ValueError, match="CI"):
        chat_build.build(tmp_path / "out", "a" * 64, None, skip_browser=True)
    assert not list(tmp_path.iterdir())
