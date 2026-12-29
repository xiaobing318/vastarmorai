"""Explicit GitHub release checks and verified, cancellable native package staging."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Thread
from typing import BinaryIO

import httpx
import jsonschema
import psutil

from vastarmorai_mcp_runtime.paths import home_lease

from . import __version__, installation, state
from .update_delta import LIMIT, NO_WINDOW, fits, has_space, zstd
from .update_package import (
    CHUNK, FIRST_NATIVE, MAX_SIZE, STABLE, SUFFIX, Package, UpdateCancelled, UpdateError,
    cache_records, cached_record, check_cancelled, digest, filename, inspect_package, native_platform,
    staged_record, version_key,
)


REPOSITORY = "xiaobing318/vastarmorai"
RELEASES = f"https://api.github.com/repos/{REPOSITORY}/releases"
DOWNLOADS = f"https://github.com/{REPOSITORY}/releases/download/vastarmorai-v"
CDN = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}
TAG = "vastarmorai-v"
HEX = re.compile("[a-f0-9]{64}")
Progress = Callable[[int, int], None]
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Delta:
    size: int
    sha256: str
    base_size: int
    base_sha256: str


@dataclass(frozen=True)
class Update:
    version: str
    notes: str
    size: int
    sha256: str
    delta: Delta | None = None

    @property
    def delta_size(self) -> int:
        return self.delta.size if self.delta else 0


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except UpdateError:
        raise
    except (httpx.HTTPError, httpx.InvalidURL):
        # Do not include a CDN URL with temporary credentials in the dialog or logs.
        raise UpdateError("无法连接 GitHub Releases，请检查网络后重试") from None
    except (KeyError, TypeError, ValueError, RecursionError, jsonschema.ValidationError) as exc:
        raise UpdateError("更新信息格式错误，请检查发布清单") from exc
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise UpdateError(f"更新操作失败，{exc}") from exc


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(15, connect=8), follow_redirects=False,
        headers={"User-Agent": f"vastarmorai/{__version__}", "Accept-Encoding": "identity"},
    )


def _transfer(client: httpx.Client, url: str, output: BinaryIO, limit: int, cancel: Event | None,
              *, sha256: str | None = None, progress: Progress | None = None) -> None:
    """Fetch only caller-constructed URLs. GitHub redirects assets to its signed CDN."""
    started = time.monotonic()
    actual = hashlib.sha256()
    received = 0
    metadata = url.startswith(RELEASES + "?")
    for _ in range(4):
        check_cancelled(cancel)
        with client.stream("GET", url) as response:
            if response.is_redirect and not metadata:
                target = response.url.join(response.headers.get("location", ""))
                if (target.scheme != "https" or target.host not in CDN
                        or target.port is not None or target.userinfo or target.fragment):
                    raise UpdateError("GitHub 下载重定向到未授权地址")
                url = str(target)
                continue
            if response.status_code != 200:
                raise UpdateError(f"GitHub Releases 请求失败，HTTP {response.status_code}")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise UpdateError("更新源返回了意外的内容编码")
            length = response.headers.get("content-length")
            if length and (int(length) > limit or (sha256 and int(length) != limit)):
                raise UpdateError("更新文件长度与预期不符")
            for block in response.iter_bytes():
                check_cancelled(cancel)
                if time.monotonic() - started > (1800 if limit > 8 * CHUNK else 90):
                    raise UpdateError("更新下载超时，请稍后重试")
                received += len(block)
                if received > limit:
                    raise UpdateError("更新文件超出大小限制")
                actual.update(block)
                output.write(block)
                if progress:
                    progress(received, limit)
            check_cancelled(cancel)
            if sha256 and (received != limit or actual.hexdigest() != sha256):
                raise UpdateError("更新文件的长度或 SHA-256 校验失败")
            return
    raise UpdateError("更新下载重定向次数过多")


def _json(data: bytes) -> dict | list:
    def unique(items: list[tuple]) -> dict:
        obj = dict(items)
        if len(items) != len(obj):
            raise UpdateError("更新信息存在重复字段")
        return obj

    def invalid(value):
        raise ValueError(value)

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                      parse_constant=invalid, parse_float=invalid)


def _releases(client: httpx.Client, cancel: Event | None) -> dict[str, dict]:
    releases = {}
    for page in range(1, 21):
        output = io.BytesIO()
        _transfer(client, f"{RELEASES}?per_page=100&page={page}", output, 8 * CHUNK, cancel)
        body = _json(output.getvalue())
        if not isinstance(body, list) or len(body) > 100:
            raise UpdateError("无法读取 GitHub Releases 版本列表")
        for item in body:
            tag = item["tag_name"]
            if (item["draft"] is not False or item["prerelease"] is not False
                    or not isinstance(tag, str) or not tag.startswith(TAG)):
                continue
            version = tag.removeprefix(TAG)
            if STABLE.fullmatch(version) and version_key(version) >= FIRST_NATIVE:
                releases[version] = item
        if len(body) < 100:
            return releases
    raise UpdateError("GitHub Releases 页数超过检查上限")


def _asset(assets: dict, name: str, limit: int) -> tuple[int, str]:
    asset = assets.get(name)
    if (not isinstance(asset, dict) or asset.get("state") != "uploaded"
            or type(asset.get("size")) is not int or not 0 < asset["size"] <= limit
            or not isinstance(asset.get("digest"), str)
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", asset["digest"])):
        raise UpdateError(f"发布文件 {name} 缺失或元数据无效")
    return asset["size"], asset["digest"][7:]


def _metadata(client: httpx.Client, release: dict, version: str, cancel: Event | None) -> tuple[dict, dict, dict]:
    assets = {asset["name"]: asset for asset in release["assets"]}
    if len(assets) != len(release["assets"]):
        raise UpdateError("发现同名发布文件")

    def read(name: str) -> bytes:
        size, expected = _asset(assets, name, 64 * 1024)
        output = io.BytesIO()
        _transfer(client, DOWNLOADS + version + "/" + name, output, size, cancel, sha256=expected)
        return output.getvalue()

    sums = _checksums(read("SHA256SUMS"))
    manifest = read("update.json")
    if sums.get("update.json") != hashlib.sha256(manifest).hexdigest():
        raise UpdateError("更新清单 SHA-256 校验失败")
    data = _json(manifest)
    if getattr(sys, "frozen", False):
        schema = Path(sys._MEIPASS) / "update.schema.json"
    else:
        schema = Path(__file__).with_name("update.schema.json")
        if not schema.exists():
            schema = state.application_root() / "scripts" / schema.name
    jsonschema.Draft202012Validator(json.loads(schema.read_bytes())).validate(data)
    if data["version"] != version:
        raise UpdateError("发布标签与更新清单的版本不同")
    for system, entry in data["packages"].items():
        name = filename(version, system)
        if (entry["filename"] != name or sums.get(name) != entry["sha256"]
                or _asset(assets, name, MAX_SIZE) != (entry["size"], entry["sha256"])):
            raise UpdateError(f"{name} 与发布清单不符")
    return data["packages"][native_platform()], sums, assets


def _checksums(data: bytes) -> dict[str, str]:
    sums = {}
    for line in data.decode("ascii").splitlines():
        value, _, name = line.partition("  ")
        if not HEX.fullmatch(value) or name in sums or not re.fullmatch(r"[a-zA-Z0-9._-]+", name):
            raise UpdateError("SHA256SUMS 格式错误")
        sums[name] = value
    return sums


def _cache() -> Path:
    cache = state.io_directory(installation.paths().cache)
    directory = cache / "updates"
    for folder in (cache, directory):
        installation.check_link(folder)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    installation.check_link(directory / "launcher.lock")
    return directory


def _base(directory: Path, delta: Delta, size: int, cancel: Event | None) -> Path | None:
    base = directory / filename(__version__, native_platform())
    try:
        if (fits(delta.base_size, size, delta.size) and not base.is_symlink() and base.is_file()
                and base.stat().st_size == delta.base_size
                and has_space(directory, size + delta.size)
                and psutil.virtual_memory().available > LIMIT + delta.base_size + 128 * CHUNK
                and digest(base, cancel) == delta.base_sha256):
            return base
    except (OSError, psutil.Error):
        pass
    return None


def check_for_updates(*, cancel: Event | None = None) -> Update | None:
    """Choose the highest stable numeric tag, including releases marked latest=false."""
    with _errors(), _client() as client:
        native_platform()
        releases = _releases(client, cancel)
        ordered = sorted(releases, key=version_key, reverse=True)
        if not ordered or version_key(ordered[0]) <= version_key(__version__):
            return None
        version = ordered[0]
        release = releases[version]
        notes = release.get("body") or ""
        if not isinstance(notes, str):
            raise UpdateError("发布说明格式错误")
        entry, sums, assets = _metadata(client, release, version, cancel)
        update = Update(version, notes[:65536], entry["size"], entry["sha256"])
        patch = entry.get("delta")
        if (not patch or len(ordered) < 2 or ordered[1] != __version__
                or patch["baseVersion"] != __version__):
            return update
        name = filename(version, native_platform(), base=__version__)
        delta = Delta(patch["size"], patch["sha256"], patch["baseSize"], patch["baseSha256"])
        if not fits(delta.base_size, update.size, delta.size):
            return update
        try:
            if (name == patch["filename"] and sums.get(name) == delta.sha256
                    and _asset(assets, name, LIMIT) == (delta.size, delta.sha256)
                    and _base(_cache(), delta, update.size, cancel)):
                return replace(update, delta=delta)
        except UpdateCancelled:
            raise
        except (OSError, UpdateError):
            pass
        return update


@contextmanager
def _staging(cancel: Event | None) -> Iterator[Path]:
    check_cancelled(cancel)
    with home_lease():
        cache = _cache()
        with state.LauncherLock(cache, timeout=0), tempfile.TemporaryDirectory(dir=cache) as tmp:
            yield Path(tmp)


def _commit(package: Package, cancel: Event | None) -> Package:
    directory = package.path.parent.parent
    target = directory / filename(package.version, native_platform())
    inventory = directory / "managed-packages.json"
    installation.check_link(inventory)
    managed = state.read_json(inventory)
    records = {}
    for name, candidates in cache_records(managed).items():
        path = directory / name
        # Revalidate an interrupted publish before enrolling it. Other entries
        # need a full read only when we are about to overwrite or remove them.
        pending = managed.get("pending") in candidates
        record = cached_record(path, candidates, cancel, verify=pending)
        if record:
            records[name] = record
        elif os.path.lexists(path):
            _LOG.warning("更新缓存无法核验，已保留：%s", path)
    installation.check_link(target)
    if os.path.lexists(target) and target.name not in records:
        raise UpdateError("缓存目录中存在未经登记或无法核验的同名安装包，已保留该文件")
    check_cancelled(cancel)
    new = staged_record(package)
    state.write_json(inventory, {"version": 2, "files": list(records.values()), "pending": new})
    if os.path.lexists(target) and (target.name not in records
                                   or not cached_record(target, [records[target.name]], cancel)):
        raise UpdateError("同名缓存安装包已变化，无法核验，已保留该文件")
    check_cancelled(cancel)
    staged_record(package)
    package.path.replace(target)
    records[target.name] = new
    # Only remove files previously enrolled by a successful, verified import.
    for name, record in records.copy().items():
        if version_key(record["version"]) >= version_key(__version__):
            continue
        path = directory / name
        try:
            if cached_record(path, [record], cancel):
                path.unlink(missing_ok=True)
            elif os.path.lexists(path):
                _LOG.warning("旧版安装包无法核验，已保留：%s", path)
            del records[name]
        except OSError:
            _LOG.warning("无法清理旧版安装包，已保留：%s", path)
    state.write_json(inventory, {"version": 2, "files": list(records.values())})
    return replace(package, path=target)


def _local(path: Path, cache_current: bool, cancel: Event | None) -> Package:
    with _errors(), _staging(cancel) as tmp:
        path = Path(path)
        suffix = "." + SUFFIX[native_platform()]
        if path.suffix.lower() != suffix or path.is_symlink() or not path.is_file():
            raise UpdateError(f"请选择本机的 {suffix} 普通安装包文件")
        size = path.stat().st_size
        if not 0 < size <= (LIMIT if cache_current else MAX_SIZE):
            raise UpdateError("本地安装包为空或超过大小限制")
        if not has_space(tmp, size):
            raise UpdateError("磁盘空间不足，无法缓存本地安装包")
        # Inspect only the private copy. The source may be on a removable or shared disk.
        staged = tmp / ("local" + suffix)
        received = 0
        with path.open("rb") as source, staged.open("xb") as target:
            while block := source.read(CHUNK):
                check_cancelled(cancel)
                received += len(block)
                if received > size:
                    raise UpdateError("安装包在复制过程中发生了变化")
                target.write(block)
        if received != size:
            raise UpdateError("安装包在复制过程中发生了变化")
        # The release's checksum file is optional for an explicitly selected local installer.
        # Never treat a checksum from the same directory as proof of publisher identity.
        expected = None
        sidecar = path.with_name("SHA256SUMS")
        if sidecar.is_file() and not sidecar.is_symlink() and path.name.startswith("vastarmorai-"):
            with sidecar.open("rb") as stream:
                checksums = stream.read(64 * 1024 + 1)
            if len(checksums) > 64 * 1024:
                raise UpdateError("本地 SHA256SUMS 文件过大")
            expected = _checksums(checksums).get(path.name)
        package = inspect_package(staged, cancel=cancel, expected_sha256=expected)
        if cache_current:
            if package.version != __version__:
                raise UpdateError("作为增量基包的版本必须与当前版本一致")
        elif version_key(package.version) <= version_key(__version__):
            raise UpdateError("仅允许安装比当前版本更新的安装包")
        return _commit(package, cancel)


def prepare_local_package(path: Path, *, cancel: Event | None = None) -> Package:
    return _local(path, False, cancel)


def cache_base(path: Path, *, cancel: Event | None = None) -> Package:
    return _local(path, True, cancel)


def _zstd() -> Path:
    if getattr(sys, "frozen", False):
        return state.application_root() / "tools" / ("zstd.exe" if os.name == "nt" else "zstd")
    tool = shutil.which("zstd")
    if not tool:
        raise UpdateError("找不到 Zstandard")
    return Path(tool)


def _rebuild(base: Path, patch: Path, target: Path, size: int, cancel: Event | None) -> None:
    # Never let the decoder write directly to disk. Stop even a valid but oversized frame.
    command = zstd(_zstd(), base, patch)
    with target.open("xb") as output, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
    ) as child:
        finished = Event()

        def watchdog() -> None:
            deadline = time.monotonic() + 180
            while not finished.wait(0.25):
                if time.monotonic() > deadline or (cancel is not None and cancel.is_set()):
                    child.kill()
                    return

        timer = Thread(target=watchdog, daemon=True)
        timer.start()
        try:
            count = 0
            while block := child.stdout.read(CHUNK):
                check_cancelled(cancel)
                count += len(block)
                if count > size:
                    raise UpdateError("增量重建超出目标安装包的大小")
                output.write(block)
            status = child.wait()
            check_cancelled(cancel)
            if status or count != size:
                raise UpdateError("增量重建失败")
        finally:
            finished.set()
            timer.join()
            if child.poll() is None:
                child.kill()


def _verify(target: Path, update: Update, cancel: Event | None) -> Package:
    if target.stat().st_size != update.size:
        raise UpdateError("目标安装包长度校验失败")
    package = inspect_package(target, cancel=cancel, expected_sha256=update.sha256)
    if package != Package(target, update.version, update.sha256, update.size):
        raise UpdateError("安装包版本或内容与更新清单不同")
    return package


def _try_delta(client: httpx.Client, update: Update, target: Path,
               progress: Progress | None, cancel: Event | None) -> Package | None:
    delta = update.delta
    if delta is None or not fits(delta.base_size, update.size, delta.size):
        return None
    base = _base(target.parent.parent, delta, update.size, cancel)
    if base is None:
        return None
    name = filename(update.version, native_platform(), base=__version__)
    patch = target.with_name(name)
    try:
        with patch.open("xb") as output:
            _transfer(client, DOWNLOADS + update.version + "/" + name, output,
                      delta.size, cancel, sha256=delta.sha256, progress=progress)
        _rebuild(base, patch, target, update.size, cancel)
        return _verify(target, update, cancel)
    except UpdateCancelled:
        raise
    except (UpdateError, OSError, ValueError, httpx.HTTPError, httpx.InvalidURL, subprocess.SubprocessError):
        target.unlink(missing_ok=True)
        return None
    finally:
        patch.unlink(missing_ok=True)


def download_update(update: Update, *, progress: Progress | None = None,
                    cancel: Event | None = None) -> Package:
    """Stage the verified full installer. Any optional delta failure retries the full asset once."""
    with _errors(), _staging(cancel) as tmp, _client() as client:
        if (version_key(update.version) <= version_key(__version__) or not 0 < update.size <= MAX_SIZE
                or not HEX.fullmatch(update.sha256)):
            raise UpdateError("目标安装版本、大小或摘要无效")
        target = tmp / filename(update.version, native_platform())
        package = _try_delta(client, update, target, progress, cancel)
        if package is None:
            check_cancelled(cancel)
            if not has_space(tmp, update.size):
                raise UpdateError("磁盘空间不足，无法下载完整安装包")
            with target.open("xb") as output:
                _transfer(client, DOWNLOADS + update.version + "/" + target.name, output,
                          update.size, cancel, sha256=update.sha256, progress=progress)
            package = _verify(target, update, cancel)
        return _commit(package, cancel)
