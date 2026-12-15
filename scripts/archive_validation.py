"""Validate a trusted native release, then smoke-test it or install it without executing it."""
from __future__ import annotations

import ctypes
import hashlib
import json
import ntpath
import os
import platform
import re
import shutil
import stat
import tarfile
import tempfile
import tomllib
import zipfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path
from typing import BinaryIO, Iterator

from vastarmorai_service_manager.state import io_directory

PROJECT = Path(__file__).resolve().parents[1]
MATERIALS = Path("src/vastarmorai-materials")
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
PRIVATE_NAMES = {
    ".runtime", ".run", ".venv", ".build-tools", ".git", "node_modules", "logs", "admin-auth.json",
    "vastarmorai-secrets.json", "vastarmorai.local.json", "buildconfig.local.json", "build-config.local.json",
    "build-config.json", "build-config.schema.json", "buildconfig.json", "buildconfig.schema.json",
}
PRIVATE_SUFFIX = re.compile(r"(?:^(?:analytics|sessions)\.sqlite3(?:-(?:wal|shm|journal))?|\.log(?:\.\d+)?)$")


class _Members:
    """Track implicit directories too, including names that alias each other on Windows."""

    def __init__(self, bundle_name: str):
        self.bundle_name = bundle_name
        self.entries: dict[str, tuple[str, bool]] = {}
        self.explicit: set[str] = set()

    def check(self, name: str, directory: bool) -> None:
        parts = name.split("/")
        if (parts[0] != self.bundle_name or len(parts) == 1 and not directory
                or "\\" in name or ":" in name
                or any(part in {"", ".", ".."} or ntpath.isreserved(part) for part in parts)):
            raise ValueError(f"Invalid release member: {name!r}")
        if name in self.explicit:
            raise ValueError(f"Duplicate release member: {name!r}")
        self.explicit.add(name)
        for index in range(1, len(parts) + 1):
            path = "/".join(parts[:index])
            entry = (path, directory or index < len(parts))
            if self.entries.setdefault(path.casefold(), entry) != entry:
                raise ValueError(f"Conflicting release member: {name!r}")


def _extract(stream: BinaryIO, destination: Path, system: str, name: str) -> Path:
    """Extract into a private, empty directory. Never write through an archive link."""
    bundle = destination / name
    members = _Members(name)
    if system == "windows":
        with zipfile.ZipFile(stream) as zipped:
            for item in zipped.infolist():
                directory = item.is_dir()
                path = item.orig_filename.removesuffix("/") if directory else item.orig_filename
                members.check(path, directory)
                kind = stat.S_IFMT(item.external_attr >> 16)
                if (kind not in {0, stat.S_IFDIR if directory else stat.S_IFREG}
                        or item.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    raise ValueError(f"Unexpected ZIP link or special file: {path!r}")
                target = destination / path
                if directory:
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(item) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
    else:
        links = []
        with tarfile.open(fileobj=stream, mode="r:gz") as tarred:
            for item in tarred:
                members.check(item.name, item.isdir())
                if item.issym() or item.islnk():
                    # PyInstaller may alias a bundled library. No link may become a parent of another entry.
                    links.append(item)
                elif item.isdir() or item.isfile():
                    tarred.extract(item, destination, filter="data")
                else:
                    raise ValueError(f"Unexpected special file: {item.name!r}")
        for item in links:
            target = destination / item.name
            link = Path(item.linkname)
            base = target.parent if item.issym() else destination
            if (link.is_absolute() or "\\" in item.linkname or ":" in item.linkname
                    or not Path(os.path.normpath(base / link)).is_relative_to(bundle)):
                raise ValueError(f"Invalid release link: {item.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.issym():
                target.symlink_to(link)
            else:
                origin = (base / link).resolve(strict=True)
                if not origin.is_relative_to(bundle) or not origin.is_file():
                    raise ValueError(f"Invalid release hard link: {item.name!r}")
                target.hardlink_to(origin)
        for item in links:
            target = destination / item.name
            origin = target.resolve(strict=True)
            if not origin.is_relative_to(bundle) or origin in target.parents:
                raise ValueError(f"Invalid release link target: {item.name!r}")
    if not (bundle / "_internal").is_dir():
        raise ValueError(f"Expected one portable bundle under {name}/")
    return bundle


def _verify_admin_icons(bundle: Path) -> None:
    assets = bundle / "_internal/admin-ui/assets"
    for stem in ("vastarmorai-monogram", "vastarmorai-wordmark"):
        source = PROJECT / "ui/admin/assets" / f"{stem}.svg"
        packaged = list(assets.glob(f"{stem}-*.svg"))
        if len(packaged) != 1 or packaged[0].read_bytes() != source.read_bytes():
            raise ValueError(f"Expected one packaged {stem} SVG matching the source artwork")


def _verify_attachments(bundle: Path) -> None:
    manifest = MATERIALS / "_maintenance/source-manifest.json"
    expected = json.loads((PROJECT / manifest).read_text(encoding="utf-8"))
    if json.loads((bundle / manifest).read_text(encoding="utf-8")) != expected:
        raise ValueError("Packaged materials manifest differs from this checkout")
    root = (bundle / MATERIALS).resolve()
    for group in ("parameter_attachments", "image_evidence"):
        for item in expected[group]["items"]:
            relative = item.get("document_path")
            if not relative:  # Some large images have only a remote source.
                continue
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Invalid packaged attachment: {relative}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Packaged attachment SHA-256 differs: {relative}")


def _verify_bundle(bundle: Path, system: str, version: str) -> None:
    from tests.frozen_smoke import verify_bundle_resources, verify_default_model, verify_default_references
    from vastarmorai_service_manager.preset import portable_preset

    executable = bundle / ("vastarmorai-cli.exe" if system == "windows" else "vastarmorai-cli")
    allowed = {
        executable.name, "_internal", "configure", "src", "VERSION.txt", "manifest.json", "README.md", "docs",
        "vastarmorai.json", "vastarmorai.schema.json", "vastarmorai-secrets.json",
    }
    if {item.name for item in bundle.iterdir()} != allowed:
        raise ValueError("Unexpected top-level files or missing components in the release")
    for path in bundle.rglob("*"):
        if path == bundle / "vastarmorai-secrets.json":
            continue
        if path.name.casefold() in PRIVATE_NAMES or PRIVATE_SUFFIX.search(path.name.casefold()):
            raise ValueError(f"Unexpected runtime or development data in archive: {path.relative_to(bundle)}")
    if json.loads((bundle / "vastarmorai-secrets.json").read_text(encoding="utf-8")) != {"keys": {}}:
        raise ValueError("Expected an empty web search credentials template")
    if system == "windows":
        from tests.windows_icon import verify_windows_icon

        verify_windows_icon(executable, PROJECT / "assets/vastarmorai.ico")
    else:
        with executable.open("rb") as stream:
            header = stream.read(20)
        if (header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00"
                or not os.access(executable, os.X_OK)):
            raise ValueError("Expected an executable x86_64 Linux launcher")
    if (bundle / "VERSION.txt").read_bytes() != f"{version}\n".encode("utf-8"):
        raise ValueError(f"Expected VERSION.txt to contain {version!r} followed by a single LF")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in {
        "product": "vastarmorai", "version": version, "platform": system, "architecture": "x86_64",
        "bundleFormat": "onedir", "configuration": "portable-template",
    }.items():
        if not isinstance(manifest, dict) or manifest.get(key) != expected:
            raise ValueError(f"Expected packaged {key} to be {expected!r}")
    raw = verify_bundle_resources(bundle)
    services = raw["mcpServers"]
    if [(item["id"], item["type"]) for item in services] != [
        ("vastarmorai-mcp-materials", "materials"), ("vastarmorai-mcp-websearch", "websearch"),
    ]:
        raise ValueError("The default release must register both bundled MCP services")
    llama = raw["llamaServer"]
    ports = [raw["gateway"]["port"], raw["admin"]["port"], llama["preferredPort"],
             *(service["preferredPort"] for service in services)]
    if ports != [31810, 31811, 31812, 31813, 31814]:
        raise ValueError(f"Unexpected default release ports: {ports}")
    verify_default_model(bundle, llama)
    if services[0]["settings"]["root"] != "./src/vastarmorai-materials" or raw["logging"]["directory"] != "./logs":
        raise ValueError("Expected the standard portable materials and log paths")
    verify_default_references(bundle, services[1]["settings"].get("referencesFile", ""))
    for source in (PROJECT / "configure").glob("*.ini"):
        if source.name.casefold() == "websearch-references.ini":
            continue
        preset = bundle / "configure" / source.name
        if preset.read_text(encoding="utf-8") != portable_preset(source).replace("\r\n", "\n"):
            raise ValueError(f"Packaged preset differs from the standard template: {source.name}")
    for path in ("admin-ui/index.html", "chat-ui/index.html", "chat-ui/llama.cpp-LICENSE.txt",
                 "tzdata/zoneinfo/Asia/Singapore"):
        if not (bundle / "_internal" / path).is_file():
            raise ValueError(f"Missing runtime asset in archive: {path}")
    package = Path("vastarmorai_mcp_websearch/licenses")
    for source in (PROJECT / "src/vastarmorai-mcp-websearch/src" / package).glob("*.txt"):
        if (bundle / "_internal" / package / source.name).read_text(encoding="utf-8") != source.read_text(encoding="utf-8"):
            raise ValueError(f"Packaged license differs from source: {source.name}")
    _verify_admin_icons(bundle)
    _verify_attachments(bundle)


def _release(archive: Path, sha256: str, tag: str | None = None) -> tuple[str, str, str]:
    system = platform.system().lower()
    if system not in {"windows", "linux"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError(f"Expected native x64 Windows or Linux: {platform.platform()}")
    with (PROJECT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise ValueError("Expected an X.Y.Z product version in pyproject.toml")
    if tag is not None and tag != f"vastarmorai-v{version}":
        raise ValueError(f"Release tag must match the project's stable version {version!r}")
    name = f"vastarmorai-{version}-{system}-x86_64"
    suffix = ".zip" if system == "windows" else ".tar.gz"
    if archive.name != name + suffix or archive.is_symlink() or not archive.is_file():
        raise ValueError(f"Expected native asset {name}{suffix} as a regular file")
    if not re.fullmatch("[0-9a-fA-F]{64}", sha256):
        raise ValueError("Expected a trusted SHA-256 digest of 64 hexadecimal digits")
    try:
        installed_version("pyinstaller")
        if system == "windows":
            installed_version("pefile")
    except PackageNotFoundError as error:
        raise ValueError("Prepare the build dependency group with --Setup before verifying or deploying") from error
    return name, system, version


@contextmanager
def _verified_copy(archive: Path, sha256: str, release: tuple[str, str, str], parent: Path) -> Iterator[Path]:
    name, system, version = release
    with tempfile.TemporaryDirectory(prefix="vastarmorai-release-", dir=io_directory(parent)) as directory:
        stage = Path(directory)
        # Hash the private copy, then extract from that same open file even if the caller replaces the original.
        with tempfile.TemporaryFile(dir=stage) as snapshot:
            with archive.open("rb") as source:
                shutil.copyfileobj(source, snapshot)
            snapshot.seek(0)
            if hashlib.file_digest(snapshot, "sha256").hexdigest() != sha256.lower():
                raise ValueError("Release SHA-256 does not match the trusted digest")
            snapshot.seek(0)
            try:
                bundle = _extract(snapshot, stage, system, name)
            except (tarfile.TarError, zipfile.BadZipFile, EOFError) as error:
                raise ValueError("Invalid release archive") from error
        _verify_bundle(bundle, system, version)
        yield bundle


def verify_archive(archive: Path, sha256: str, tag: str | None = None) -> None:
    from tests.frozen_smoke import smoke_bundle

    release = _release(archive, sha256, tag)
    with _verified_copy(archive, sha256, release, Path(tempfile.gettempdir())) as bundle:
        reported = smoke_bundle(bundle, packaged_materials=True, approved_references=True)
        if reported != f"vastarmorai-cli {release[2]}":
            raise ValueError("Extracted launcher version does not match the release")
    print(f"Verified {archive.name} on {platform.platform()} ({platform.machine()})", flush=True)


@contextmanager
def _deployment_lock(target: Path) -> Iterator[None]:
    """Reject competing writers before staging. Process exit releases the operating system lock."""
    busy = f"Another deployment is in progress under {target.parent}"
    if os.name == "nt":
        # CREATE_NEW plus delete-on-close needs no persistent sentinel or stale-lock cleanup.
        lock = io_directory(target.with_name(f".{target.name}.lock"))
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY, 0o600)
        except FileExistsError:
            raise BlockingIOError(busy) from None
    else:
        # The parent inode stays stable during both staging and publication.
        descriptor = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.name != "nt":
            import fcntl

            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BlockingIOError(busy) from None
        yield
    finally:
        os.close(descriptor)


def rename_no_replace(source: Path, target: Path) -> None:
    """Move one file or directory atomically without overwriting concurrent creations."""
    if os.name == "nt":
        source.rename(target)  # Windows fails if target exists.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError("Linux renameat2 is required for a no-overwrite move")
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD, RENAME_NOREPLACE. Never fall back to a replacement-capable rename.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def deploy(archive: Path, sha256: str, destination: Path) -> Path:
    release = _release(archive, sha256)
    destination = destination.absolute()
    if (any(path.is_symlink() or path.is_junction() for path in (destination, *destination.parents))
            or not destination.is_dir() or io_directory(destination.resolve()).is_relative_to(io_directory(PROJECT))):
        raise ValueError("Use an existing, unlinked destination parent outside the checkout")
    target = destination / release[0]
    with _deployment_lock(target):
        if target.exists(follow_symlinks=False):
            raise FileExistsError(f"Refusing to overwrite {target}")
        with _verified_copy(archive, sha256, release, destination) as bundle:
            rename_no_replace(bundle, io_directory(target))
    print(f"Deployed {target}", flush=True)
    return target
