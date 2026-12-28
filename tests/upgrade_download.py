"""Exercise the Linux release delta and native updater against private package copies."""

from __future__ import annotations

from dataclasses import replace
import filecmp
import hashlib
from operator import itemgetter
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from threading import Event
from unittest.mock import patch

import httpx

from scripts.temporary_workspace import profile_environment
from tests.frozen_smoke import PROJECT
from vastarmorai_service_manager import state, update_delta, update_package, updater
from vastarmorai_service_manager.update_package import (
    CHUNK, MAX_SIZE, Package, UpdateCancelled, UpdateError, digest, filename, inspect_package, version_key,
)


def snapshot(directory: Path, source: Path, sha256: str) -> Package:
    if (source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= MAX_SIZE
            or not updater.HEX.fullmatch(sha256.lower())):
        raise ValueError("Expected a regular DEB and a trusted SHA-256")
    directory.mkdir()
    target = directory / source.name
    shutil.copyfile(source, target)
    package = inspect_package(target, expected_sha256=sha256.lower())
    if target.name != filename(package.version, "linux"):
        raise ValueError("DEB filename differs from its native metadata")
    return package


def _delta(previous: Package, current: Package, work: Path) -> updater.Delta | None:
    work.mkdir()
    name = filename(current.version, "linux", base=previous.version)
    payload = current.path.with_name(name)
    if payload.exists(follow_symlinks=False):
        raise ValueError("Refusing to replace an existing patch")
    # The release entry point normally runs in an isolated interpreter.
    with (patch.object(sys, "path", sys.path.copy()),
          patch.dict(sys.modules, update_delta=update_delta, update_package=update_package)):
        build = runpy.run_path(str(PROJECT / "scripts/build-delta.py"))
    record = build["_delta"]("linux", current.version, previous.version, previous.path.parent, current.path, work)
    if record is None:
        discarded = work / name
        if max(previous.size, current.size) > update_delta.LIMIT:
            print("DEB exceeds the delta size limit. Testing full download and a small delta fixture.", flush=True)
        elif (discarded.is_file() and discarded.stat().st_size > 0
              and not update_delta.fits(previous.size, current.size, discarded.stat().st_size)):
            print("DEB patch below savings threshold. Testing full download and a small delta fixture.", flush=True)
        else:
            raise ValueError("Release delta skipped for lack of resources")
        return None
    assert record == {
        "algorithm": update_delta.ALGORITHM, "baseVersion": previous.version, "baseSize": previous.size,
        "baseSha256": previous.sha256, "filename": name, "size": payload.stat().st_size, "sha256": digest(payload),
    }
    assert update_delta.fits(previous.size, current.size, record["size"])
    return updater.Delta(record["size"], record["sha256"], record["baseSize"], record["baseSha256"])


def _download(previous: Package, current: Package, delta: updater.Delta | None, cache: Path,
              case: str) -> Package | None:
    asset = previous if case == "wrong-version" else current
    corrupt = case in {"corrupt", "bad-frame"}
    full = current.path.name
    name = filename(current.version, "linux", base=updater.__version__) if delta else full
    requested = []
    stop = Event()

    def chunks(source: Path):
        with source.open("rb") as stream:
            block = stream.read(CHUNK)
            if corrupt and source.name == name:
                block = bytes([block[0] ^ 1]) + block[1:]
            yield block
            while block := stream.read(CHUNK):
                yield block

    if case == "bad-frame":
        # Pass transport checks so the actual client decoder sees the broken frame.
        damaged = hashlib.sha256()
        for block in chunks(current.path.with_name(name)):
            damaged.update(block)
        delta = replace(delta, sha256=damaged.hexdigest())
    update = updater.Update(current.version, "", asset.size, asset.sha256, delta)

    def respond(request: httpx.Request) -> httpx.Response:
        key = request.url.path.split("/")[-1]
        assert request.method == "GET" and str(request.url) == updater.DOWNLOADS + current.version + "/" + key
        assert key in {name, full}
        requested.append(key)
        if key == full:
            assert not list(cache.rglob("*.delta.zst")), "Patch survived until full download"
        source = asset.path if key == full else current.path.with_name(name)
        return httpx.Response(200, content=chunks(source), headers={"Content-Length": str(source.stat().st_size)})

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(respond), trust_env=False)

    result = None
    with patch.object(updater, "_client", client):
        try:
            progress = (lambda *_: stop.set()) if case == "cancel" else None
            result = updater.download_update(update, cancel=stop, progress=progress)
        except UpdateCancelled:
            assert case == "cancel" and stop.is_set()
        except UpdateError as exc:
            if case == "wrong-version":
                assert "版本或内容" in str(exc)
            elif corrupt and not delta:
                assert "SHA-256" in str(exc)
            else:
                raise
    assert requested == ([name, full] if delta and corrupt else [name]), requested
    failed = case in {"cancel", "wrong-version"} or corrupt and not delta
    assert (result is None) == failed, requested
    if result:
        assert result == replace(current, path=cache / full)
        assert digest(result.path) == current.sha256 and filecmp.cmp(result.path, current.path, shallow=False)
    print(f"Updater {case} requested {requested}", flush=True)
    return result


def _check_cache(cache: Path, *packages: Package) -> None:
    expected = {p.path.name for p in packages}
    if packages:
        records = []
        for item in packages:
            info = (cache / item.path.name).stat()
            records.append({"version": item.version, "sha256": item.sha256,
                            "size": info.st_size, "device": info.st_dev, "inode": info.st_ino})
        inventory = state.read_json(cache / "managed-packages.json")
        assert set(inventory) == {"version", "files"} and inventory["version"] == 2
        by_version = itemgetter("version")
        assert sorted(inventory["files"], key=by_version) == sorted(records, key=by_version)
        expected.add("managed-packages.json")
    assert {p.name for p in cache.iterdir()} == expected | {"launcher.lock"}
    for package in packages:
        assert digest(cache / package.path.name) == package.sha256


def _fixture(root: Path, version: str) -> Package:
    """Only used when a full-size release has no worthwhile patch."""
    tree = root / version
    control = tree / "DEBIAN"
    control.mkdir(parents=True)
    control.chmod(0o755)
    (control / "control").write_text(
        f"Package: vastarmorai\nArchitecture: amd64\nVersion: {version}\n"
        "Maintainer: Test <test@example.org>\nDescription: private patch fixture\n", encoding="ascii",
    )
    (tree / "sample").write_bytes(bytes(range(256)) * 1024 + version.encode("ascii"))
    path = root / filename(version, "linux")
    subprocess.run(["/usr/bin/dpkg-deb", "--build", "--root-owner-group", "-Znone", tree, path],
                   stdin=subprocess.DEVNULL, check=True, timeout=30,
                   env={"PATH": "/usr/bin:/bin", "TMPDIR": str(root), "LC_ALL": "C.UTF-8"})
    return inspect_package(path)


def exercise(root: Path, previous: Package, current: Package, tools: Path, *, fixture: bool = False) -> Package:
    if previous.version != updater.__version__ or version_key(current.version) <= version_key(previous.version):
        raise ValueError("Use the synced checkout's DEB as base and a higher test release as target")
    root.mkdir()
    home = root / "client"
    env = profile_environment(home)
    env.update(PATH=str(tools) + os.pathsep + os.environ["PATH"], TMPDIR=str(root), TEMP=str(root), TMP=str(root))
    with patch.dict(os.environ, env, clear=True):
        if updater.installation.paths().home != home or updater._zstd() != tools / "zstd":
            raise ValueError("Expected private updater cache and the verified base package's zstd")
        delta = _delta(previous, current, root / "delta")
        cache = updater._cache()
        for case in ("cancel", "corrupt", "wrong-version"):
            _download(previous, current, None, cache, case)
            _check_cache(cache)
        if delta:
            base = updater.cache_base(previous.path)
            assert base == replace(previous, path=cache / previous.path.name)
            _download(previous, current, delta, cache, "cancel")
            _check_cache(cache, previous)
        result = _download(previous, current, None, cache, "full")
        expected = (previous, current) if delta else (current,)
        _check_cache(cache, *expected)
        if delta:
            for case in ("corrupt", "bad-frame", "delta"):
                result = _download(previous, current, delta, cache, case)
                _check_cache(cache, previous, current)
            print(f"{'Fixture' if fixture else 'DEB'} patch {delta.size}/{current.size} bytes, "
                  f"verified SHA-256 {current.sha256}", flush=True)
    if not delta:
        if fixture:
            raise ValueError("Small DEB fixture could not produce a patch")
        samples = root / "samples"
        exercise(root / "small", _fixture(samples, previous.version), _fixture(samples, current.version),
                 tools, fixture=True)
    assert result
    return result
