"""Native releases are verified from an isolated snapshot and installed without execution."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import archive_validation as release
from tests import frozen_smoke


def _tar(stream, *entries) -> None:
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, kind, target in entries:
            item = tarfile.TarInfo(name)
            item.type = kind
            item.linkname = target
            item.mode = 0o755
            archive.addfile(item)
    stream.seek(0)


@pytest.mark.parametrize("bad", [
    "../x", "/x", "other/x", "app/../x", "app/./x", "app//x", "app/D:x", "app/foo:stream",
    "app/AUX.txt", "app/file ", "app/dir./x", r"app/dir\file", "app/file\x00extra", "app",
])
def test_release_rejects_ambiguous_or_escaping_paths(bad):
    with pytest.raises(ValueError, match="Invalid release member"):
        release._Members("app").check(bad, False)


@pytest.mark.parametrize("first,second", [
    ("app/a", "app/a"), ("app/a", "app/A"), ("app/a/test", "app/A/b"),
    ("app/a/b", "app/a"), ("app/a", "app/a/b"),
])
def test_release_rejects_duplicate_and_conflicting_members(first, second):
    entries = release._Members("app")
    entries.check(first, False)
    with pytest.raises(ValueError, match="release member"):
        entries.check(second, False)


@pytest.mark.parametrize("entry", [
    ("app/special", tarfile.FIFOTYPE, ""),
    ("app/link", tarfile.SYMTYPE, "/absolute"),
    ("app/_internal/escape", tarfile.SYMTYPE, "../../file"),
    ("app/link", tarfile.LNKTYPE, "../other"),
    ("app/link", tarfile.LNKTYPE, "/absolute"),
])
def test_reject_special_members_and_external_links(tmp_path, entry):
    stream = io.BytesIO()
    _tar(stream, entry)
    with pytest.raises(ValueError):
        release._extract(stream, tmp_path, "linux", "app")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Native Linux release links")
def test_legal_tar_links_and_modes(tmp_path):
    stream = io.BytesIO()
    _tar(stream,
         ("app/_internal/lib.so", tarfile.REGTYPE, ""),
         ("app/_internal/pkg/lib.so", tarfile.SYMTYPE, "../lib.so"),
         ("app/_internal/another.so", tarfile.LNKTYPE, "app/_internal/lib.so"))
    root = release._extract(stream, tmp_path, "linux", "app") / "_internal"
    assert (root / "pkg/lib.so").is_symlink()
    assert (root / "pkg/lib.so").samefile(root / "lib.so")
    assert (root / "another.so").samefile(root / "lib.so")
    assert (root / "lib.so").stat().st_mode & 0o100


@pytest.mark.parametrize("mode", [stat.S_IFLNK << 16, stat.FILE_ATTRIBUTE_REPARSE_POINT])
def test_no_zip_links_or_reparse_entries(tmp_path, mode):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        item = zipfile.ZipInfo("app/link")
        item.external_attr = mode
        archive.writestr(item, "../x")
    with pytest.raises(ValueError, match="ZIP link"):
        release._extract(stream, tmp_path, "windows", "app")
    assert not list(tmp_path.iterdir())


def test_windows_zip_without_explicit_root(tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("app/_internal/index.html", "fixture")
    root = release._extract(stream, tmp_path, "windows", "app")
    assert (root / "_internal/index.html").read_text() == "fixture"


@pytest.fixture
def sample(tmp_path, monkeypatch):
    project = tmp_path / "checkout"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    monkeypatch.setattr(release, "PROJECT", project)
    parent = tmp_path / "临时测试 parent"
    parent.mkdir()
    system = platform.system().lower()
    name = f"vastarmorai-1.2.3-{system}-x86_64"
    if system == "windows":
        archive = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr(f"{name}/_internal/marker", "verified")
    else:
        archive = tmp_path / f"{name}.tar.gz"
        with archive.open("w+b") as stream:
            _tar(stream, (f"{name}/_internal/marker", tarfile.REGTYPE, ""))

    def validate(bundle, detected, version):
        assert (bundle / "_internal/marker").is_file()
        assert (detected, version) == (system, "1.2.3")

    monkeypatch.setattr(release, "_verify_bundle", validate)
    monkeypatch.setattr(frozen_smoke, "smoke_bundle", lambda *a, **kw: pytest.fail("Unexpected execution"))
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest(), parent, parent / name


def test_deploy_is_static_and_never_replaces_output(sample):
    archive, digest, parent, target = sample
    assert release.deploy(archive, digest.upper(), parent) == target
    assert list(parent.iterdir()) == [target]
    marker = target / "_internal/marker"
    marker.write_bytes(b"installed")
    with pytest.raises(FileExistsError):
        release.deploy(archive, digest, parent)
    assert marker.read_bytes() == b"installed"


def _deployment_child(code, *arguments):
    setup = """
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from scripts import archive_validation as release
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", setup + code, *map(str, arguments)],
        cwd=Path(__file__).resolve().parents[1], timeout=20, check=True,
    )


def test_concurrent_deployment_fails_before_staging(sample, monkeypatch):
    archive, digest, parent, target = sample
    validate = release._verify_bundle

    def check_contention(*args):
        validate(*args)
        _deployment_child("""
release.PROJECT = Path(sys.argv[1])
def reject_staging(*args):
    raise AssertionError("Competing deployment began staging")
release._verified_copy = reject_staging
try:
    release.deploy(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
except BlockingIOError as error:
    assert "deployment is in progress" in str(error)
else:
    raise AssertionError("Second deployment was accepted")
""", release.PROJECT, archive, digest, parent)

    monkeypatch.setattr(release, "_verify_bundle", check_contention)
    assert release.deploy(archive, digest, parent) == target
    assert list(parent.iterdir()) == [target]


def test_deployment_lock_recovers_after_abrupt_process_exit(sample):
    archive, digest, parent, target = sample
    _deployment_child("""
with release._deployment_lock(Path(sys.argv[1])):
    os._exit(0)
""", target)
    assert not list(parent.iterdir())
    assert release.deploy(archive, digest, parent) == target
    assert list(parent.iterdir()) == [target]


def test_deploy_refuses_existing_empty_target_created_during_validation(sample, monkeypatch):
    archive, digest, parent, target = sample
    monkeypatch.setattr(release, "_verify_bundle", lambda *a: target.mkdir())
    with pytest.raises(FileExistsError):
        release.deploy(archive, digest, parent)
    assert list(parent.iterdir()) == [target] and not list(target.iterdir())


def test_deploy_refuses_invalid_parent(sample):
    archive, digest, parent, target = sample
    for path in (release.PROJECT, target, archive):
        with pytest.raises(ValueError, match="destination parent"):
            release.deploy(archive, digest, path)
    if os.name != "nt":
        link = parent / "alias"
        link.symlink_to(parent)
        with pytest.raises(ValueError, match="destination parent"):
            release.deploy(archive, digest, link)


def test_invalid_digest_or_tag_never_extracts(sample, monkeypatch):
    archive, digest, parent, _ = sample
    monkeypatch.setattr(release, "_extract", lambda *a: pytest.fail("Premature extraction"))
    for wrong in ("", "x" * 64, "0" * 64):
        with pytest.raises(ValueError, match="SHA-256"):
            release.deploy(archive, wrong, parent)
    for tag in ("vastarmorai-v1.2.4", "vastarmorai-v01.2.3", "1.2.3"):
        with pytest.raises(ValueError, match="tag"):
            release.verify_archive(archive, digest, tag)
    assert not list(parent.iterdir())


def test_verify_uses_verified_copy_and_cleans_after_smoke_failure(sample, monkeypatch):
    archive, digest, _, _ = sample
    seen = []
    original = release._extract

    def extract(stream, directory, system, name):
        archive.write_bytes(b"replaced after copy")
        return original(stream, directory, system, name)

    def fail(bundle, *, approved_references, packaged_materials):
        seen.append(bundle.parent)
        assert approved_references and packaged_materials
        raise RuntimeError("simulated smoke failure")

    monkeypatch.setattr(release, "_extract", extract)
    monkeypatch.setattr(frozen_smoke, "smoke_bundle", fail)
    with pytest.raises(RuntimeError, match="simulated smoke failure"):
        release.verify_archive(archive, digest, "vastarmorai-v1.2.3")
    assert len(seen) == 1 and not seen[0].exists()


def test_deployment_cleans_up_failed_validation(sample, monkeypatch):
    archive, digest, parent, target = sample

    def fail(*args):
        raise ValueError("simulated validation failure")

    with monkeypatch.context() as patch:
        patch.setattr(release, "_verify_bundle", fail)
        with pytest.raises(ValueError, match="simulated validation failure"):
            release.deploy(archive, digest, parent)
    assert not list(parent.iterdir())
    assert release.deploy(archive, digest, parent) == target
    assert list(parent.iterdir()) == [target]


def test_build_group_and_stable_version_required(sample, monkeypatch):
    archive, digest, _, _ = sample

    def missing(name):
        raise release.PackageNotFoundError(name)

    monkeypatch.setattr(release, "installed_version", missing)
    with pytest.raises(ValueError, match="build dependency group"):
        release.verify_archive(archive, digest)
    (release.PROJECT / "pyproject.toml").write_text('[project]\nversion = "1.02.3"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="X.Y.Z"):
        release.verify_archive(archive, digest)


def test_static_release_checks_reject_local_packages_and_private_data(tmp_path, monkeypatch):
    # A synthetic launcher header is sufficient to reach the static manifest checks.
    for folder in ("_internal", "configure", "src", "docs"):
        (tmp_path / folder).mkdir()
    for name in ("README.md", "vastarmorai.json", "vastarmorai.schema.json"):
        (tmp_path / name).touch()
    executable = tmp_path / "vastarmorai-cli"
    executable.write_bytes(b"\x7fELF\x02\x01" + b"\0" * 12 + b"\x3e\x00")
    executable.chmod(0o755)
    if os.name == "nt":
        monkeypatch.setattr(os, "access", lambda *a: True)
    (tmp_path / "VERSION.txt").write_bytes(b"1.2.3\n")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "product": "vastarmorai", "version": "1.2.3", "platform": "linux", "architecture": "x86_64",
        "bundleFormat": "onedir", "configuration": "local",
    }))
    (tmp_path / "vastarmorai-secrets.json").write_text('{"keys":{}}')
    with pytest.raises(ValueError, match="portable-template"):
        release._verify_bundle(tmp_path, "linux", "1.2.3")
    for name in ("buildconfig.local.json", "build-config.local.json", "sessions.sqlite3-wal"):
        private = tmp_path / "src" / name
        private.touch()
        with pytest.raises(ValueError, match="Unexpected runtime"):
            release._verify_bundle(tmp_path, "linux", "1.2.3")
        private.unlink()
