"""Static native installer checks and isolated smoke-test setup. Never install a package."""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts import package_validation as release
from tests import frozen_smoke


def _tar(stream, *entries) -> None:
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, kind, target in entries:
            item = tarfile.TarInfo(name)
            item.type = kind
            item.linkname = target
            item.mode = 0o777 if kind == tarfile.SYMTYPE else 0o755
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
        release._read_tar(stream, tmp_path, tmp_path / "app")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Native Linux release links")
def test_deb_links_and_modes(tmp_path):
    stream = io.BytesIO()
    _tar(stream,
         ("./app/_internal/lib.so", tarfile.REGTYPE, ""),
         ("./app/_internal/pkg/lib.so", tarfile.SYMTYPE, "../lib.so"))
    release._read_tar(stream, tmp_path, tmp_path / "app")
    root = tmp_path / "app/_internal"
    assert (root / "pkg/lib.so").is_symlink()
    assert (root / "pkg/lib.so").samefile(root / "lib.so")
    assert (root / "lib.so").stat().st_mode & 0o100


@pytest.mark.parametrize("uid,mode", [(1, 0o644), (0, 0o4755), (0, 0o666), (0, 0o777)])
def test_deb_rejects_non_root_or_writable_members(tmp_path, uid, mode):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        item = tarfile.TarInfo("./usr/bin/vastarmorai-cli")
        item.uid = uid
        item.mode = mode
        tar.addfile(item)
    stream.seek(0)
    with pytest.raises(ValueError, match="ownership|permissions|special"):
        release._read_tar(stream, tmp_path, tmp_path / "program")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Native Linux release packaging")
@pytest.mark.parametrize("relative,reason", [
    ("DEBIAN/preinst", "maintainer script"),
    ("usr/bin/vastarmorai-gui", "launcher"),
])
def test_deb_rejects_stale_generation_checks(tmp_path, relative, reason):
    from scripts import linux_package as deb

    version = "0.12.0"
    bundle = tmp_path / "bundle"
    for name in [*deb.PROGRAMS, "VERSION.txt", "manifest.json", *("defaults/" + p for p in deb.MANUALS)]:
        file = bundle / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(version + "\n", encoding="utf-8")
        if name in deb.PROGRAMS:
            file.chmod(0o755)
    tree = tmp_path / "root"
    deb._stage(bundle, tree, version)
    target = tree / relative
    assert b"generation" in target.read_bytes()
    target.write_bytes(target.read_bytes().replace(b"generation", b"old-generation"))
    package = tmp_path / "altered.deb"
    subprocess.run(["/usr/bin/dpkg-deb", "--root-owner-group", "--build", tree, package], check=True)
    with pytest.raises(ValueError, match=reason):
        release._deb_payload(package, tmp_path / "extract", version)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    project = tmp_path / "临时测试 checkout"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    monkeypatch.setattr(release, "PROJECT", project)
    system = release.update_package.native_platform()
    package = tmp_path / release.update_package.filename("1.2.3", system)
    package.write_bytes(b"trusted fixture")
    digest = hashlib.sha256(package.read_bytes()).hexdigest()

    def read_version(snapshot):
        assert snapshot != package and snapshot.read_bytes() == b"trusted fixture"
        return "1.2.3"

    def extract(snapshot, stage, version):
        assert stage == snapshot.parent and version == "1.2.3"
        package.write_bytes(b"replaced after copy")
        assert snapshot.read_bytes() == b"trusted fixture"
        bundle = stage / "program"
        bundle.mkdir()
        (bundle / "VERSION.txt").write_bytes(b"1.2.3\n")
        return bundle

    def validate(bundle, detected, version):
        assert (bundle / "VERSION.txt").read_bytes() == b"1.2.3\n"
        assert (detected, version) == (system, "1.2.3")

    monkeypatch.setattr(release.update_package, "_msi_version" if os.name == "nt" else "_deb_version", read_version)
    monkeypatch.setattr(release, "_msi_payload" if os.name == "nt" else "_deb_payload", extract)
    monkeypatch.setattr(release, "_verify_bundle", validate)
    monkeypatch.setattr(frozen_smoke, "smoke_bundle", lambda *a, **kw: pytest.fail("Unexpected execution"))
    return package, digest


def test_verification_uses_private_snapshot_and_cleans_up(sample):
    package, digest = sample
    with release.verified_bundle(package, digest.upper(), "vastarmorai-v1.2.3") as bundle:
        assert bundle.is_dir() and package.read_bytes() == b"replaced after copy"
    assert not bundle.parent.exists()


def test_verification_uses_requested_workspace_without_touching_checkout(sample, tmp_path):
    package, digest = sample
    isolated = tmp_path / "scratch"
    isolated.mkdir()
    with release.verified_bundle(package, digest, work_root=isolated) as bundle:
        assert bundle.is_relative_to(isolated)
    assert not list(isolated.iterdir()) and not (release.PROJECT / "build").exists()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_failed_or_interrupted_smoke_is_cleaned_up(sample, monkeypatch, error):
    package, digest = sample
    seen = []

    def fail(bundle, *, approved_references, packaged_materials):
        seen.append(bundle.parent)
        assert approved_references and packaged_materials
        raise error("simulated smoke failure")

    monkeypatch.setattr(frozen_smoke, "smoke_bundle", fail)
    with pytest.raises(error, match="simulated smoke failure"):
        release.verify_package(package, digest)
    assert len(seen) == 1 and not seen[0].exists()


def test_failed_static_checks_clean_up_and_skip_smoke(sample, monkeypatch):
    package, digest = sample

    def fail(*args):
        raise ValueError("simulated validation failure")

    monkeypatch.setattr(release, "_verify_bundle", fail)
    with pytest.raises(ValueError, match="simulated validation failure"):
        release.verify_package(package, digest)
    assert not list((release.PROJECT / "build").iterdir())


def test_invalid_digest_or_tag_never_parses_input(sample, monkeypatch):
    package, digest = sample
    parser = "_msi_version" if os.name == "nt" else "_deb_version"
    monkeypatch.setattr(release.update_package, parser, lambda *a: pytest.fail("Premature metadata inspection"))
    for wrong in ("", "x" * 64, "0" * 64):
        with pytest.raises((ValueError, release.update_package.UpdateError), match="SHA-256"):
            release.verify_package(package, wrong)
    for tag in ("vastarmorai-v1.2.4", "vastarmorai-v01.2.3", "1.2.3"):
        with pytest.raises(ValueError, match="tag"):
            release.verify_package(package, digest, tag)
    for name in ("unrelated.msi", package.name + ".zip", package.name.replace("x86_64", "arm64")):
        bad = package.with_name(name)
        bad.write_bytes(package.read_bytes())
        with pytest.raises(ValueError, match="native asset"):
            release.verify_package(bad, digest)


def test_build_group_and_stable_version_required(sample, monkeypatch):
    package, digest = sample

    def missing(name):
        raise release.PackageNotFoundError(name)

    monkeypatch.setattr(release, "installed_version", missing)
    with pytest.raises(ValueError, match="build dependency group"):
        release.verify_package(package, digest)
    (release.PROJECT / "pyproject.toml").write_text('[project]\nversion = "1.02.3"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="X.Y.Z"):
        release.verify_package(package, digest)


def test_static_release_checks_reject_local_packages_and_private_data(tmp_path):
    for folder in ("_internal", "defaults", "tools", "converters"):
        (tmp_path / folder).mkdir()
    for role in ("gui", "cli", "maintenance"):
        (tmp_path / f"vastarmorai-{role}").touch()
    (tmp_path / "VERSION.txt").write_bytes(b"1.2.3\n")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "product": "vastarmorai", "version": "1.2.3", "platform": "linux", "architecture": "x86_64",
        "bundleFormat": "installer", "configuration": "local",
    }))
    (tmp_path / "defaults/vastarmorai-secrets.json").write_text('{"keys":{}}')
    with pytest.raises(ValueError, match="default"):
        release._verify_bundle(tmp_path, "linux", "1.2.3")
    for name in ("buildconfig.local.json", "build-config.local.json", "sessions.sqlite3-wal",
                 "materials.registration.json", "materials.sqlite3", "materials.sqlite3-journal",
                 "materials.activation.json", "materials.migration.json", "materials-embedding.json",
                 "materials-vectors.registration.json", "materials-vectors.sqlite3", "materials-vectors.sqlite3-wal",
                 "materials-vectors.sqlite3.corrupt-123", ".materials.v2-123.sqlite3", "materials.v1-123.sqlite3",
                 "materials-2026-12-18-03-00-00-v3.sqlite3", "exported.SQLITE3",
                 "MATERIALS.SQLITE3-WAL", "materials.sqlite3-shm",
                 "vastarmorai.conf", "vastarmorai.conf.bak",
                 ".home.lock", "layout.json", "managed-configs.json", "runtime.json", "last-run.json",
                 "config", "data", "state", "cache"):
        private = tmp_path / "defaults" / name
        private.touch()
        with pytest.raises(ValueError, match="Unexpected runtime"):
            release._verify_bundle(tmp_path, "linux", "1.2.3")
        private.unlink()

    marker = tmp_path / "manifest.json"
    marker.write_text(marker.read_text().replace('"local"', '"default"'))
    (tmp_path / "tools/zstd").write_bytes(b"substitute")
    with pytest.raises(ValueError, match="Zstandard"):
        release._verify_bundle(tmp_path, "linux", "1.2.3")


class _Database:
    def __init__(self):
        self.tables = {
            "Directory": [
                ("dPrograms", "LocalAppDataFolder", "Programs"),
                ("dProduct", "dPrograms", "VASTAR~1|vastarmorai"),
                ("dInstall", "dProduct", "1.2.3"),
                ("dDoc", "dInstall", "docs"),
            ],
            "Registry": [("1", r"Software\vastarmorai", "[dInstall]")],
            "Component": [("cRoot", "dInstall"), ("cDoc", "dDoc")],
            "File": [
                ("DesktopExecutable", "cRoot", "VA~1.EXE|vastarmorai-gui.exe", "1024"),
                ("fDoc", "cDoc", "guide.md", "0"),
            ],
        }

    def rows(self, sql, count):
        for row in self.tables[sql.split(" FROM ")[-1].split(" WHERE ")[0].strip("`")]:
            assert len(row) == count
            yield row


def test_msi_target_names_and_containment():
    db = _Database()
    assert release._msi_files(db, "1.2.3") == {
        "DesktopExecutable": (Path("vastarmorai-gui.exe"), 1024), "fDoc": (Path("docs/guide.md"), 0),
    }
    for parent, name in [("dDoc", "docs"), ("dPrograms", "docs"), ("dInstall", "..")]:
        db.tables["Directory"][-1] = ("dDoc", parent, name)
        with pytest.raises(ValueError, match="MSI"):
            release._msi_files(db, "1.2.3")


def test_msi_rejects_overridable_paths_and_mismatched_registration():
    db = _Database()
    db.tables["Directory"][2] = ("PUBLICROOT", "dProduct", "1.2.3")
    db.tables["Component"][0] = ("cRoot", "PUBLICROOT")
    with pytest.raises(ValueError, match="per-user installation directory"):
        release._msi_files(db, "1.2.3")

    db = _Database()
    db.tables["Directory"][-1] = ("PUBLICDOC", "dInstall", "docs")
    db.tables["Component"][-1] = ("cDoc", "PUBLICDOC")
    with pytest.raises(ValueError, match="directory chain"):
        release._msi_files(db, "1.2.3")

    db = _Database()
    db.tables["Registry"] = [("1", r"Software\vastarmorai", "[PUBLICROOT]")]
    with pytest.raises(ValueError, match="registered installation directory"):
        release._msi_files(db, "1.2.3")


@pytest.mark.parametrize("name", [b"fDoc", b"../unsafe", b"wrongName", b"fDoc\\other"])
def test_msi_cabinet_matches_flat_database_ids(tmp_path, name):
    cabinet = tmp_path / "test.cab"
    files = release._msi_files(_Database(), "1.2.3")
    data = bytearray(36)
    data[:4] = b"MSCF"
    struct.pack_into("<I", data, 16, 36)
    struct.pack_into("<H", data, 28, 2)
    data += struct.pack("<I12x", 1024) + b"DesktopExecutable\0" + bytes(16) + name + b"\0"
    cabinet.write_bytes(data)
    if name == b"fDoc":
        release._validate_cabinet(cabinet, files)
    else:
        with pytest.raises(ValueError, match="CAB member"):
            release._validate_cabinet(cabinet, files)


def test_msi_transaction_matches_compiled_uninstall_and_recovery_contract():
    source = ET.parse(release.PROJECT / "packaging/windows/Product.wxs")
    actions = {node.get("Action"): node.get("Condition") for node in source.findall(".//{*}Custom")}
    actions.update({"Set" + node.get("Id"): node.get("Condition") for node in source.findall(".//{*}SetProperty")})
    sequence = [
        "InstallInitialize", "SetTransactionMode", "MaintenanceBegin", "RemoveExistingProducts",
        "MaintenanceRollback", "InstallFiles", "InstallExecute", "SetRebootState",
        "MaintenanceCommit", "MaintenancePurge", "InstallFinalize",
    ]
    db = _Database()
    db.tables["Control"] = [("CheckBox", "DeleteUserData")]
    db.tables["InstallExecuteSequence"] = [
        (name, actions.get(name, ""), str(index)) for index, name in enumerate(sequence, start=1)
    ] + [("MaintenanceError", "GateEntered", "-3"), ("MaintenanceCancel", "GateEntered", "-2")]
    db.tables["CustomAction"] = [
        (node.get("Id"), node.get("ExeCommand")) for node in source.findall(".//{*}CustomAction")
        if node.get("BinaryRef") == "Maintenance"
    ]
    release._verify_msi_transaction(db)
    for table, index, replacement in (
        ("Control", 0, ("CheckBox", "WrongProperty")),
        ("InstallExecuteSequence", 9, ("MaintenancePurge", 'REMOVE ~= "ALL"', "10")),
        ("InstallExecuteSequence", 4, ("MaintenanceRollback", "", "10")),
        ("InstallExecuteSequence", 7, ("SetRebootState", "", "8")),
        ("InstallExecuteSequence", -1, ("MaintenanceCancel", "GateEntered", "-3")),
        ("CustomAction", 0, ("MaintenanceBegin", "--msi-begin [ProductCode]")),
    ):
        original = db.tables[table][index]
        db.tables[table][index] = replacement
        with pytest.raises(ValueError, match="MSI"):
            release._verify_msi_transaction(db)
        db.tables[table][index] = original
