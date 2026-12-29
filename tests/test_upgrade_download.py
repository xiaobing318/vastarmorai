"""Offline rehearsal tests. Use synthetic bytes for the package metadata, real zstd for the client."""

from __future__ import annotations

import json
import os
from pathlib import Path
from random import Random
import shutil
import sys
import tomllib

import pytest

from tests import upgrade_build, upgrade_download as download
from tests.fixtures.releases import CURRENT, NEW, NEW_BYTES, OLD_BYTES, PATCH_NAME, github, sha
from vastarmorai_service_manager.update_package import UpdateError, filename, inspect_package


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Native Linux Zstandard rehearsal")


def _sample(root, version, data):
    root.mkdir(exist_ok=True)
    package = root / filename(version, "linux")
    package.write_bytes(data)
    return package


@pytest.mark.parametrize("benefit", [True, False])
def test_real_delta_and_cached_update_round_trip(tmp_path, github, monkeypatch, benefit, capsys):
    data = NEW_BYTES if benefit else NEW.encode() + b"\n" + Random(731).randbytes(len(NEW_BYTES))
    source = tmp_path / "release"
    old = _sample(source, CURRENT, OLD_BYTES)
    new = _sample(source, NEW, data)
    (source / "SHA256SUMS").write_bytes(b"unrelated")
    previous = download.snapshot(tmp_path / "base", old, sha(OLD_BYTES))
    current = download.snapshot(tmp_path / "target", new, sha(data))
    home = os.environ["VASTARMORAI_HOME"]
    samples = []

    def fixture(root, version):
        samples.append(version)
        return inspect_package(_sample(root, version, OLD_BYTES if version == CURRENT else NEW_BYTES))

    monkeypatch.setattr(download, "_fixture", fixture)
    root = tmp_path / "更新 目录"
    result = download.exercise(root, previous, current, Path(shutil.which("zstd")).parent)
    assert result.path == root / "client/cache/updates" / new.name
    assert result.path.read_bytes() == new.read_bytes() == data
    assert old.read_bytes() == OLD_BYTES and (source / "SHA256SUMS").read_bytes() == b"unrelated"
    assert {p.name for p in source.iterdir()} == {old.name, new.name, "SHA256SUMS"}
    assert os.environ["VASTARMORAI_HOME"] == home
    assert samples == ([] if benefit else [CURRENT, NEW])
    log = capsys.readouterr().out
    assert f"cancel requested ['{PATCH_NAME}']" in log
    for case in ("corrupt", "bad-frame"):
        assert f"{case} requested ['{PATCH_NAME}', '{new.name}']" in log
    assert f"delta requested ['{PATCH_NAME}']" in log
    assert ("DEB patch " if benefit else "Fixture patch ") in log


@pytest.mark.parametrize("kind", ["link", "digest", "name", "format"])
def test_package_snapshot_rejects_untrusted_input(tmp_path, github, kind):
    package = _sample(tmp_path / "release", NEW, NEW_BYTES)
    expected = sha(NEW_BYTES)
    if kind == "link":
        original = package.rename(tmp_path / "other.deb")
        package.symlink_to(original)
    elif kind == "digest":
        expected = sha(OLD_BYTES)
    elif kind == "name":
        package = package.rename(package.with_name(filename(CURRENT, "linux")))
    else:
        expected = ""
    with pytest.raises((UpdateError, ValueError)):
        download.snapshot(tmp_path / "out", package, expected)
    assert package.read_bytes() == NEW_BYTES


def test_update_requires_synced_base_and_higher_target(tmp_path, github):
    current = inspect_package(_sample(tmp_path, CURRENT, OLD_BYTES))
    future = inspect_package(_sample(tmp_path, NEW, NEW_BYTES))
    for base, target in ((future, current), (current, current)):
        with pytest.raises(ValueError, match="higher"):
            download.exercise(tmp_path / "unused", base, target, tmp_path)
    assert not (tmp_path / "unused").exists()


def test_delta_cannot_replace_an_existing_patch(tmp_path, github):
    base = inspect_package(_sample(tmp_path, CURRENT, OLD_BYTES))
    target = inspect_package(_sample(tmp_path, NEW, NEW_BYTES))
    existing = tmp_path / PATCH_NAME
    existing.write_bytes(b"saved")
    with pytest.raises(ValueError, match="replace"):
        download._delta(base, target, tmp_path / "work")
    assert existing.read_bytes() == b"saved"


def test_copy_includes_untracked_sources_and_only_changes_version_in_private_tree(tmp_path, monkeypatch):
    original = tmp_path / "checkout"
    (original / "ui/admin").mkdir(parents=True)
    record = {"name": "vastarmorai-admin", "version": CURRENT}
    entries = {"": record, "node_modules/dependency": {"version": CURRENT}}
    files = {
        "pyproject.toml": f'[project]\nname = "vastarmorai"\nversion = "{CURRENT}"\n',
        "uv.lock": f'[[package]]\nname = "vastarmorai"\nversion = "{CURRENT}"\n',
        "ui/admin/package.json": json.dumps(record),
        "ui/admin/package-lock.json": json.dumps(dict(record, packages=entries)),
        "new.py": "untracked\n",
    }
    for name, text in files.items():
        (original / name).write_text(text, encoding="utf-8")
    (original / "vastarmorai-secrets.json").write_text("private", encoding="utf-8")

    def inventory(command, **kwargs):
        assert {"--cached", "--others", "--exclude-standard", "-z"} <= set(command)
        return b"\0".join(os.fsencode(p) for p in files)

    monkeypatch.setattr(upgrade_build.subprocess, "check_output", inventory)
    source = tmp_path / "source"
    upgrade_build._sources(original, source)
    assert not (source / "vastarmorai-secrets.json").exists()
    assert (source / "new.py").read_text(encoding="utf-8") == "untracked\n"
    with pytest.raises(ValueError, match="higher"):
        upgrade_build._change_version(source, CURRENT, CURRENT)
    upgrade_build._change_version(source, CURRENT, NEW)
    assert tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"] == NEW
    assert tomllib.loads((source / "uv.lock").read_text())["package"][0]["version"] == NEW
    assert json.loads((source / "ui/admin/package.json").read_bytes())["version"] == NEW
    lock = json.loads((source / "ui/admin/package-lock.json").read_bytes())
    assert lock["version"] == lock["packages"][""]["version"] == NEW
    assert lock["packages"]["node_modules/dependency"]["version"] == CURRENT
    for name, text in files.items():
        assert (original / name).read_text(encoding="utf-8") == text


def test_tool_cache_cannot_write_through_original_links(tmp_path):
    original = tmp_path / "managed"
    original.mkdir()
    file = original / "uv"
    file.write_bytes(b"source")
    (original / "active").symlink_to("uv")
    copy = tmp_path / "private"
    upgrade_build._copy_tree(original, copy)
    (copy / "active").write_bytes(b"changed")
    assert file.read_bytes() == b"source"
    (original / "external").symlink_to(file)
    with pytest.raises(ValueError, match="outside"):
        upgrade_build._copy_tree(original, tmp_path / "invalid")


@pytest.mark.parametrize("records", [0, 1, 2])
def test_build_reads_only_the_private_build_digest(tmp_path, monkeypatch, records):
    root = tmp_path / "rehearsal"
    root.mkdir()
    package = root / "source/dist" / filename(NEW, "linux")
    operations = []
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "outside"))
    monkeypatch.setenv("_VASTARMORAI_HOME_HANDOFF", str(tmp_path / "outside"))
    monkeypatch.setattr(upgrade_build, "_sources", lambda project, directory: directory.mkdir())
    monkeypatch.setattr(upgrade_build, "_copy_tools", lambda *args: None)
    monkeypatch.setattr(upgrade_build, "_change_version", lambda *args: None)

    def run(source, env, *args):
        assert source == root / "source"
        assert "_VASTARMORAI_HOME_HANDOFF" not in env
        assert all(Path(env[key]).is_relative_to(root) for key in ("VASTARMORAI_HOME", "HOME", "TMPDIR"))
        operations.append(args)
        if "--Build" in args:
            logs = source / "build/logs"
            logs.mkdir(parents=True)
            for n in range(records):
                (logs / f"build-{n}.log").write_text(
                    f"Package SHA-256: {sha(NEW_BYTES)}  {package.name}\n", encoding="utf-8",
                )

    monkeypatch.setattr(upgrade_build, "_run", run)
    if records == 1:
        assert upgrade_build.build(root, CURRENT, NEW) == (package, sha(NEW_BYTES))
    else:
        with pytest.raises(ValueError, match="exactly one"):
            upgrade_build.build(root, CURRENT, NEW)
    assert operations == [("--Setup",), ("--Check",), ("--Build", "--SkipBrowser")]
