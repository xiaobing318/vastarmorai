"""Build a higher Linux test version in the rehearsal's disposable source tree."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

from scripts.process_lock import stop_build_group
from tests import frozen_smoke as smoke
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager.update_package import filename, version_key


def _sources(project: Path, destination: Path) -> None:
    # Include uncommitted sources, excluding ignored builds, local profiles and dependency directories.
    paths = subprocess.check_output([
        "git", "--no-optional-locks", "-C", project, "ls-files", "--cached", "--others",
        "--exclude-standard", "-z", "--", "assets", "configure", "docs", "packaging", "scripts", "src",
        "tests", "ui", "README.md", "pyproject.toml", "uv.lock", "vastarmorai-dev.sh", "vastarmorai.json",
        "vastarmorai.schema.json",
    ], timeout=30)
    destination.mkdir()
    for name in paths.rstrip(b"\0").split(b"\0"):
        relative = Path(os.fsdecode(name))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unexpected source path")
        source = checked_path(project / relative)
        if not source.exists():
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _change_version(root: Path, base: str, version: str) -> None:
    if version_key(version) <= version_key(base):
        raise ValueError("Test version must be higher than the base version")
    for name in ("pyproject.toml", "uv.lock"):
        file = root / name
        text = file.read_text(encoding="utf-8")
        marker = f'name = "vastarmorai"\nversion = "{base}"'
        if text.count(marker) != 1:
            raise ValueError(f"Unexpected base version in {name}")
        updated = text.replace(marker, marker.replace(base, version))
        tomllib.loads(updated)
        file.write_text(updated, encoding="utf-8")
    for name in ("package.json", "package-lock.json"):
        file = root / "ui/admin" / name
        data = json.loads(file.read_bytes())
        records = [data] if name == "package.json" else [data, data["packages"][""]]
        for record in records:
            if record["version"] != base:
                raise ValueError(f"Unexpected admin version in {name}")
            record["version"] = version
        file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _copy_tree(source: Path, target: Path) -> None:
    shutil.copytree(checked_path(source), target, symlinks=True)
    for link in target.rglob("*"):
        if link.is_symlink() and not link.resolve().is_relative_to(target):
            raise ValueError(f"Tool cache links outside the temporary copy: {link}")


def _copy_tools(project: Path, destination: Path, profile: Path) -> None:
    python = Path(sys.base_prefix).relative_to(project / ".build-tools")
    for relative in (".build-tools/uv", ".build-tools/jq", f".build-tools/{python}",
                     ".build-tools/ui/node", "build/cache/uv"):
        _copy_tree(project / relative, destination / relative)
    commit = json.loads((destination / "ui/chat/source-lock.json").read_bytes())["commit"]
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("Invalid chat UI commit")
    archive = Path(".build-tools/chat-ui") / f"{commit}.zip"
    (destination / archive.parent).mkdir()
    shutil.copyfile(checked_path(project / archive), destination / archive)
    npm = Path.home() / ".npm/_cacache"
    if npm.is_dir():
        _copy_tree(npm, profile / ".npm/_cacache")


def _run(source: Path, environment: dict[str, str], *args: str) -> None:
    child = subprocess.Popen([source / "vastarmorai-dev.sh", *args], cwd=source, env=environment,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        if child.wait(timeout=3600):
            raise subprocess.CalledProcessError(child.returncode, child.args)
    except BaseException:
        stop_build_group(child)
        raise


def build(root: Path, base: str, version: str) -> tuple[Path, str]:
    source = root / "source"
    _sources(smoke.PROJECT, source)
    _change_version(source, base, version)
    profile = root / "build-user"
    env = smoke.profile_environment(profile)
    env.update({key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ", "CI", "GITHUB_ACTIONS")
                if key in os.environ})
    env.update(VASTARMORAI_HOME=str(root / "build-home"), TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    _copy_tools(smoke.PROJECT, source, profile)
    _run(source, env, "--Setup")
    _run(source, env, "--Check")
    _run(source, env, "--Build", "--SkipBrowser")
    package = source / "dist" / filename(version, "linux")
    pattern = rf"^Package SHA-256: ([a-f0-9]{{64}})  {re.escape(package.name)}$"
    hashes = [sha for log in (source / "build/logs").glob("build-*.log")
              for sha in re.findall(pattern, log.read_text(encoding="utf-8"), re.MULTILINE)]
    if len(hashes) != 1:
        raise ValueError("Expected exactly one trusted build digest for the test package")
    return package, hashes[0]
