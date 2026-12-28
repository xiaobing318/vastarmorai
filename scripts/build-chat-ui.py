"""Build the pinned, branded llama WebUI used by the public chat gateway."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.process_lock import writer_options

WEBUI = ROOT / "ui/chat"
LOCK = WEBUI / "source-lock.json"
PATCHES = (
    "task-activity.patch", "build-version.patch", "session-hooks.patch", "archive-stream.patch",
    "live-hooks.patch", "material-previews.patch", "task-recovery.patch", "mobile-navigation.patch",
    "material-connection.patch",
)
SERVICE_SOURCES = {
    "task-activity.ts": "vastarmor-task.ts",
    "session-archive.ts": "session-archive.ts",
    "session-archive-db.ts": "session-archive-db.ts",
    "session-archive-wire.ts": "session-archive-wire.ts",
    "archive-hooks.ts": "archive-hooks.ts",
    "archive-stream.ts": "session-archive-stream.ts",
    "session-live.ts": "session-live.ts",
    "session-live-binding.ts": "session-live-binding.ts",
    "material-previews.ts": "material-previews.ts",
    "material-history.ts": "material-history.ts",
    "mobile-navigation.ts": "mobile-navigation.ts",
    "material-cards.ts": "material-cards.ts",
    "MaterialAnswer.svelte": "MaterialAnswer.svelte",
    "MaterialCards.svelte": "MaterialCards.svelte",
    "MaterialViewer.svelte": "MaterialViewer.svelte",
}
UNIT_TESTS = {
    "edited-intent.test.ts": "vastarmor-edited-intent.test.ts",
    "task-recovery.test.ts": "vastarmor-task-recovery.test.ts",
    "session-archive.test.ts": "session-archive.test.ts",
    "session-archive-wire.test.ts": "session-archive-wire.test.ts",
    "session-archive-db.test.ts": "session-archive-db.test.ts",
    "archive-hooks.test.ts": "vastarmor-archive-hooks.test.ts",
    "archive-stream.test.ts": "vastarmor-archive-stream.test.ts",
    "session-live.test.ts": "session-live.test.ts",
    "session-live-binding.test.ts": "session-live-binding.test.ts",
    "session-live-stop.test.ts": "session-live-stop.test.ts",
    "session-live-delete.test.ts": "session-live-delete.test.ts",
    "material-previews.test.ts": "material-previews.test.ts",
    "material-cards.test.ts": "material-cards.test.ts",
    "mobile-navigation.test.ts": "mobile-navigation.test.ts",
    "material-connection.test.ts": "material-connection.test.ts",
}
BROWSER_TESTS = frozenset({
    "session-archive.test.ts",
    "session-archive-db.test.ts",
    "session-live-delete.test.ts",
})
CACHE = ROOT / ".build-tools" / "chat-ui"


def _run(command, **kwargs) -> None:
    subprocess.run(command, **kwargs, **writer_options())


def _digest_files(entries) -> str:
    digest = hashlib.sha256()
    for name, content_hash in entries:
        digest.update(name.encode("utf-8") + b"\0" + content_hash)
    return digest.hexdigest()


def archive_digest(path: Path) -> str:
    """Hash sorted paths and uncompressed contents, independent of Git's ZIP encoder."""
    with ZipFile(path) as archive:
        entries = sorted((item for item in archive.infolist() if not item.is_dir()),
                         key=lambda item: item.filename)
        hashes = []
        for entry in entries:
            with archive.open(entry) as stream:
                hashes.append((entry.filename, hashlib.file_digest(stream, "sha256").digest()))
        return _digest_files(hashes)


def source_archive(lock: dict, source: Path | None, *, scratch: Path | None = None) -> Path:
    if not re.fullmatch("[0-9a-f]{40}", lock["commit"]) or not re.fullmatch("[0-9a-f]{64}", lock["sourceSha256"]):
        raise ValueError("Invalid chat source lock, expected a commit hash and SHA-256.")
    if CACHE.is_symlink() or CACHE.is_junction():
        raise ValueError("Unexpected link in chat cache")
    CACHE.mkdir(exist_ok=True)
    destination = CACHE / (lock["commit"] + ".zip")
    if destination.is_symlink():
        raise ValueError("Unexpected link in chat source")
    if destination.is_file():
        try:
            if archive_digest(destination) == lock["sourceSha256"]:
                return destination
        except (BadZipFile, EOFError):
            pass
    with tempfile.TemporaryDirectory(dir=scratch or CACHE, prefix="fetch-") as temp:
        workspace = Path(temp)
        if source is None:
            source = workspace / "upstream.git"
            _run(["git", "init", "--bare", "--quiet", source], check=True)
            _run(["git", "-C", source, "remote", "add", "origin", lock["repository"]], check=True)
            _run(["git", "-C", source, "config", "remote.origin.promisor", "true"], check=True)
            _run(["git", "-C", source, "fetch", "--depth=1", "--filter=blob:none",
                  "origin", lock["commit"]], check=True)
        local_archive = workspace / "source.zip"
        _run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", source,
              "archive", "-o", local_archive, lock["commit"], "--", "LICENSE", "tools/ui"], check=True)
        if archive_digest(local_archive) != lock["sourceSha256"]:
            raise ValueError("The pinned llama WebUI source failed its SHA-256 check.")
        os.replace(local_archive, destination)
    return destination


def build(output: Path, version: str, source: Path | None, *, skip_browser: bool = False) -> None:
    """Prepare assets in the caller's private staging tree. Only ui_build can publish them."""
    if skip_browser and (os.environ.get("GITHUB_ACTIONS") == "true" or os.environ.get("CI", "").lower() in {"1", "true"}):
        raise ValueError("CI must run the browser tests.")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    node = shutil.which("node")
    if not node or not npm:
        raise RuntimeError("Building the chat UI requires Node.js and npm.")
    _run([node, "--test", str(WEBUI / "task-activity.test.mjs")], check=True)
    source_zip = source_archive(lock, source, scratch=output.parent)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="compile-") as temp:
        stage = Path(temp)
        with ZipFile(source_zip) as archive:
            archive.extractall(stage)
        # Isolate git apply from the enclosing application's repository.
        _run(["git", "init", "--quiet"], cwd=stage, check=True)
        for name in PATCHES:
            _run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", "-"],
                  cwd=stage, input=(WEBUI / name).read_bytes().replace(b"\r\n", b"\n"), check=True)
        ui = stage / "tools" / "ui"
        for source_name, target_name in SERVICE_SOURCES.items():
            shutil.copyfile(WEBUI / source_name, ui / "src/lib/services" / target_name)
        shutil.copyfile(ROOT / "ui/admin/tests/browser-path.ts", ui / "tests/unit/browser-path.ts")
        test_paths = []
        for source_name, target_name in UNIT_TESTS.items():
            target = Path("tests/unit") / target_name
            shutil.copyfile(WEBUI / source_name, ui / target)
            # Keep all sources in type checking. Only the three Playwright suites need Chrome.
            if not (skip_browser and source_name in BROWSER_TESTS):
                test_paths.append(target.as_posix())
        env = {**os.environ, "LLAMA_BUILD_NUMBER": "b" + str(lock["buildNumber"]),
               "LLAMA_UI_OUT_DIR": "./dist", "VASTARMOR_WEBUI_VERSION": version,
               "VASTARMORAI_BROWSER_PROJECT": str(ROOT), "STORYBOOK_DISABLE_TELEMETRY": "1"}
        _run([npm, "ci", "--prefer-offline", "--no-audit", "--no-fund"],
              cwd=ui, env=env, check=True)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            _run([node, str(ROOT / "scripts/check-doc-diagrams.mjs"), str(ui)], cwd=ui, env=env, check=True)
        # check runs svelte-kit sync, including Vitest's generated base tsconfig.
        _run([npm, "run", "check"], cwd=ui, env=env, check=True)
        _run([npm, "exec", "--offline", "--", "vitest", "run", "--project=unit",
              *test_paths], cwd=ui, env=env, check=True)
        _run([npm, "run", "build"], cwd=ui, env=env, check=True)
        built = ui / "dist"
        if not (built / "index.html").is_file():
            raise RuntimeError("The chat build did not produce an index page.")
        shutil.copyfile(stage / "LICENSE", built / "llama.cpp-LICENSE.txt")
        os.replace(built, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--Stage", type=Path, required=True)
    parser.add_argument("--Inputs", required=True)
    parser.add_argument("--SkipBrowser", action="store_true")
    args = parser.parse_args()
    source = os.environ.get("VASTARMORAI_LLAMA_SOURCE")
    build(args.Stage, args.Inputs, Path(source).resolve() if source else None, skip_browser=args.SkipBrowser)
