"""Create the native update index, optionally including verified adjacent-release patches."""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


# Only import standard-library modules from the trusted checkout. Never import an artifact.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "vastarmorai_service_manager"))
from update_delta import ALGORITHM, LIMIT, fits, has_space, zstd
from update_package import FIRST_NATIVE, MAX_SIZE, STABLE, SUFFIX, UpdateError, digest, filename, version_key


def _github_previous(version: str, directory: Path) -> str | None:
    repository = os.environ["GITHUB_REPOSITORY"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("无效的发布仓库")
    api = f"repos/{repository}/releases"
    pages = json.loads(subprocess.check_output(
        ["gh", "api", "--paginate", "--slurp", api + "?per_page=100"], timeout=60,
    ))
    releases = {}
    for page in pages:
        for release in page:
            tag = release["tag_name"]
            if release["draft"] or release["prerelease"] or not tag.startswith("vastarmorai-v"):
                continue
            base = tag.removeprefix("vastarmorai-v")
            if STABLE.fullmatch(base) and FIRST_NATIVE <= version_key(base) < version_key(version):
                releases[base] = release["assets"]
    if not releases:
        return None
    base = max(releases, key=version_key)
    assets = {asset["name"]: asset for asset in releases[base]}
    for system in SUFFIX:
        name = filename(base, system)
        asset = assets.get(name)
        if (not asset or asset["state"] != "uploaded" or not 0 < asset["size"] <= LIMIT
                or not has_space(directory, asset["size"]) or type(asset["id"]) is not int):
            continue
        package = directory / name
        with package.open("xb") as target:
            subprocess.run([
                "gh", "api", "-H", "Accept: application/octet-stream", api + f"/assets/{asset['id']}",
            ], stdout=target, check=True, timeout=180)
        if package.stat().st_size != asset["size"] or "sha256:" + digest(package) != asset["digest"]:
            raise ValueError("上次发布的安装包校验失败")
    return base


def _local_previous(version: str, directory: Path) -> str | None:
    versions = set()
    for path in directory.iterdir():
        if not path.name.startswith("vastarmorai-"):
            continue
        base = path.name.split("-")[1]
        if STABLE.fullmatch(base) and any(path.name == filename(base, system) for system in SUFFIX):
            versions.add(base)
    if len(versions) != 1:
        raise ValueError("请提供一个相邻的原生版本")
    base = versions.pop()
    if not FIRST_NATIVE <= version_key(base) < version_key(version):
        raise ValueError("基包版本必须早于目标版本")
    return base


def _resources(directory: Path, size: int) -> bool:
    # The trusted publishing job runs on Linux. Reserve space for both output files.
    if sys.platform == "linux":
        info = Path("/proc/meminfo").read_text(encoding="ascii")
        available = re.search(r"^MemAvailable:\s+(\d+) kB$", info, re.MULTILINE)
        if not available or int(available[1]) * 1024 < LIMIT * 4:
            return False
    return has_space(directory, size * 2)


def _delta(system: str, version: str, base: str, previous: Path, target: Path, work: Path) -> dict | None:
    old = previous / filename(base, system)
    if not old.is_file() or old.is_symlink():
        return None
    size, base_size = target.stat().st_size, old.stat().st_size
    if not 0 < base_size <= LIMIT or size > LIMIT or not _resources(work, size):
        return None
    tool = shutil.which("zstd")
    if not tool:
        raise ValueError("找不到 zstd")
    patch = work / filename(version, system, base=base)
    restored = work / f"{system}.rebuilt"
    for source, result in ((target, patch), (patch, restored)):
        with result.open("xb") as output:
            subprocess.run(zstd(Path(tool), old, source, compress=(result == patch)),
                           stdin=subprocess.DEVNULL, stdout=output, check=True, timeout=180)
        if not fits(base_size, size, patch.stat().st_size):
            return None
    if not filecmp.cmp(restored, target, shallow=False):
        raise ValueError("差异重建的结果与完整安装包不同")
    record = {
        "algorithm": ALGORITHM, "baseVersion": base, "baseSize": base_size,
        "baseSha256": digest(old), "filename": patch.name, "size": patch.stat().st_size,
        "sha256": digest(patch),
    }
    patch.replace(target.parent / patch.name)
    return record


def build(directory: Path, version: str, previous: Path | None, github: bool) -> None:
    if version_key(version) < FIRST_NATIVE:
        raise ValueError("只支持原生安装版本")
    if any(directory.glob("*.delta.zst")):
        raise ValueError("请在没有旧差异包的发布目录中运行")
    packages = {}
    for system in SUFFIX:
        package = directory / filename(version, system)
        if not package.is_file() or not 0 < package.stat().st_size <= MAX_SIZE:
            raise ValueError(f"无效的安装包 {package}")
        packages[system] = {
            "architecture": "x86_64", "filename": package.name,
            "size": package.stat().st_size, "sha256": digest(package),
        }
    manifest = {"formatVersion": 1, "product": "vastarmorai", "version": version, "packages": packages}
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        base = None
        if previous:
            base = _local_previous(version, previous)
        elif github and version_key(version) > FIRST_NATIVE:
            previous = work
            try:
                base = _github_previous(version, previous)
            except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError, UpdateError) as exc:
                print(f"未取得可靠的基包，仅发布全量更新。{exc}", file=sys.stderr)
        if base:
            for system, entry in packages.items():
                try:
                    target = directory / entry["filename"]
                    delta = _delta(system, version, base, previous, target, work)
                    if delta:
                        entry["delta"] = delta
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(f"{system} 仅发布全量更新。{exc}", file=sys.stderr)
        output = work / "update.json"
        output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        output.replace(directory / output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--directory", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--previous-directory", type=Path)
    source.add_argument("--github-previous", action="store_true")
    args = parser.parse_args()
    build(args.directory, args.version, args.previous_directory, args.github_previous)
