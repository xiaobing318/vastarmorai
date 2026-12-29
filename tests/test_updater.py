"""Exercise the desktop's actual update protocol without network or system installation."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import httpx
import jsonschema
import pytest

from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import update_delta, update_package, updater
from vastarmorai_service_manager.update_package import UpdateCancelled, UpdateError, filename, native_platform


ROOT = Path(__file__).resolve().parents[1]
SYSTEM = native_platform()
CURRENT, NEW = "0.12.0", "0.12.1"
OLD_NAME, NEW_NAME = filename(CURRENT, SYSTEM), filename(NEW, SYSTEM)
PATCH_NAME = filename(NEW, SYSTEM, base=CURRENT)
OLD_BYTES = b"0.12.0\n" + bytes(range(256)) * 1024
NEW_BYTES = b"0.12.1\n" + OLD_BYTES[7:] + b"v2"
PATCH_BYTES = b"simulated patch"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def release(version: str, **kwargs) -> dict:
    return {"tag_name": updater.TAG + version, "draft": False, "prerelease": False, **kwargs}


class Releases:
    """GitHub asset bytes, metadata and their digest sources may fail independently."""

    def __init__(self):
        self.files = {filename(NEW, platform): NEW_BYTES for platform in ("windows", "linux")}
        self.files[PATCH_NAME] = PATCH_BYTES
        self.manifest = {
            "formatVersion": 1, "product": "vastarmorai", "version": NEW,
            "packages": {
                system: {"filename": filename(NEW, system), "architecture": "x86_64",
                         "size": len(NEW_BYTES), "sha256": sha(NEW_BYTES)}
                for system in ("windows", "linux")
            },
        }
        self.manifest["packages"][SYSTEM]["delta"] = {
            "algorithm": update_delta.ALGORITHM,
            "filename": PATCH_NAME, "size": len(PATCH_BYTES), "sha256": sha(PATCH_BYTES),
            "baseVersion": CURRENT, "baseSize": len(OLD_BYTES), "baseSha256": sha(OLD_BYTES),
        }
        self.latest = release(NEW, body="新功能与修复")
        self.pages = [[release("0.11.0"), self.latest, release(CURRENT)]]
        self.redirect = None
        self.requests = []
        self.publish()

    def publish(self):
        self.files["update.json"] = json.dumps(self.manifest).encode()
        self.files["SHA256SUMS"] = "".join(
            f"{sha(data)}  {name}\n" for name, data in self.files.items() if name != "SHA256SUMS"
        ).encode()
        self.latest["assets"] = [
            {"name": name, "state": "uploaded", "size": len(data), "digest": "sha256:" + sha(data)}
            for name, data in self.files.items()
        ]

    def respond(self, request: httpx.Request):
        url = request.url
        if url.host == "api.github.com":
            assert str(url).startswith(updater.RELEASES + "?per_page=100&page=")
            return httpx.Response(200, json=self.pages[int(url.params["page"]) - 1])
        if url.host == "release-assets.githubusercontent.com":
            return httpx.Response(200, content=NEW_BYTES)
        assert str(url).startswith(updater.DOWNLOADS + NEW + "/")
        name = url.path.split("/")[-1]
        self.requests.append(name)
        if self.redirect and name == NEW_NAME:
            return httpx.Response(302, headers={"location": self.redirect})
        return httpx.Response(200, content=self.files[name])


@pytest.fixture
def github(tmp_path, monkeypatch):
    github = Releases()
    monkeypatch.setattr(updater, "__version__", CURRENT)
    monkeypatch.setattr(updater, "_client", lambda: httpx.Client(transport=httpx.MockTransport(github.respond)))
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "缓存 目录"))
    monkeypatch.setattr(updater.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 1024**3))

    def metadata(path: Path):
        with path.open("rb") as source:
            return source.readline().strip().decode()

    monkeypatch.setattr(update_package, "_deb_version", metadata)
    monkeypatch.setattr(update_package, "_msi_version", metadata)
    return github


def test_update_cache_follows_selected_home(github, tmp_path, monkeypatch):
    first = updater._cache()
    assert first == updater.state.io_directory(tmp_path / "缓存 目录/cache/updates")
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "另一个目录"))
    assert updater._cache() == updater.state.io_directory(tmp_path / "另一个目录/cache/updates")
    assert first.is_dir()


def remember_current(tmp_path: Path):
    source = tmp_path / OLD_NAME
    source.write_bytes(OLD_BYTES)
    package = updater.cache_base(source)
    assert package.path.name == OLD_NAME and package.path != source
    assert package.sha256 == sha(OLD_BYTES)
    return package.path


def assert_inventory(path: Path):
    info = path.stat()
    assert json.loads((path.parent / "managed-packages.json").read_bytes()) == {
        "version": 2, "files": [{"version": path.name.split("-")[1], "sha256": sha(path.read_bytes()),
                                "device": info.st_dev, "inode": info.st_ino, "size": info.st_size}],
    }


def test_manual_check_paginates_sorts_numeric_and_excludes_legacy_and_previews(github):
    github.pages = [[release("3.0.0", draft=True), release("4.0.0", prerelease=True),
                     release("0.012.2"), release("1.0.0-rc1"), release("0.11.9")]
                    + [release("0.9.0")] * 95, [github.latest, release(CURRENT)]]
    result = updater.check_for_updates()
    assert result.version == NEW and result.notes == "新功能与修复"
    assert result.size == len(NEW_BYTES) and result.delta_size == 0
    assert github.requests == ["SHA256SUMS", "update.json"]
    github.pages = [[release(CURRENT), release("0.11.99")]]
    assert updater.check_for_updates() is None
    assert updater.version_key("0.12.10") > updater.version_key("0.12.9")


@pytest.mark.parametrize("bad", ["0.0.01", "-1.2.3", "1.0.0\n", "2.4.0-rc", "3.4.5.6", "1.0.65536"])
def test_stable_format_matches_native_package_versions(bad):
    with pytest.raises(UpdateError):
        updater.version_key(bad)


@pytest.mark.parametrize("case", ["manifest", "sums", "asset", "duplicate", "version", "platform",
                                   "size", "digest", "filename", "extension", "product"])
def test_untrusted_metadata_blocks_download(github, case):
    if case in {"manifest", "sums"}:
        github.files["update.json" if case == "manifest" else "SHA256SUMS"] += b" "
    elif case == "asset":
        github.latest["assets"][0]["digest"] = "sha256:" + "0" * 64
    elif case == "duplicate":
        github.latest["assets"].append(github.latest["assets"][0])
    else:
        entry = github.manifest["packages"][SYSTEM]
        changes = {"version": "0.12.3", "product": "other"}
        if case in changes:
            github.manifest[case] = changes[case]
        else:
            entry.update({
                "platform": {"architecture": "aarch64"}, "size": {"size": True},
                "digest": {"sha256": "0" * 64}, "filename": {"filename": "../" + NEW_NAME},
                "extension": {"url": "https://example.org"},
            }[case])
        github.publish()
    with pytest.raises(UpdateError):
        updater.check_for_updates()
    assert NEW_NAME not in github.requests


@pytest.mark.parametrize("target", ["http://release-assets.githubusercontent.com/path", "https://example.org",
                                     "https://release-assets.githubusercontent.com:8080/file",
                                     "https://user@release-assets.githubusercontent.com/file",
                                     "https://release-assets.githubusercontent.com.evil.example/file"])
def test_rejects_unknown_redirect_before_contact(github, target):
    github.redirect = target
    with pytest.raises(UpdateError, match="重定向"):
        updater.download_update(updater.check_for_updates())
    assert [path.name for path in updater._cache().iterdir()] == ["launcher.lock"]


def test_verified_full_download_follows_github_cdn_and_reports_progress(github):
    github.redirect = "https://release-assets.githubusercontent.com/path?download=1"
    progress = []
    result = updater.download_update(updater.check_for_updates(), progress=lambda *values: progress.append(values))
    assert progress[-1] == (len(NEW_BYTES), len(NEW_BYTES))
    assert result.sha256 == sha(NEW_BYTES)
    assert result.path.name == NEW_NAME and result.path.read_bytes() == NEW_BYTES
    assert result.version == NEW and result.size == len(NEW_BYTES)


@pytest.mark.parametrize("case", ["tamper", "overrun", "truncate", "metadata", "cancel", "no_disk"])
def test_full_package_fails_closed_and_cleans_staging(github, monkeypatch, case):
    update = updater.check_for_updates()
    if case == "tamper":
        github.files[NEW_NAME] = b"9" + NEW_BYTES[1:]
    elif case == "overrun":
        github.files[NEW_NAME] += b"extra"
    elif case == "truncate":
        github.files[NEW_NAME] = NEW_BYTES[:-4]
    elif case == "metadata":
        monkeypatch.setattr(update_package, "_deb_version", lambda _: "0.12.2")
        monkeypatch.setattr(update_package, "_msi_version", lambda _: "0.12.2")
    elif case == "no_disk":
        monkeypatch.setattr(updater, "has_space", lambda *_: False)
    cancel = Event()
    with pytest.raises(UpdateCancelled if case == "cancel" else UpdateError):
        updater.download_update(update, cancel=cancel, progress=lambda *_: cancel.set() if case == "cancel" else None)
    assert [path.name for path in updater._cache().iterdir()] == ["launcher.lock"]


@pytest.mark.parametrize("case", ["changed", "bad_patch", "rebuild", "corrupt_result", "no_memory", "no_space"])
def test_bad_delta_retries_exactly_one_verified_full_package(github, tmp_path, monkeypatch, case):
    base = remember_current(tmp_path)
    update = updater.check_for_updates()
    assert update.delta_size == len(PATCH_BYTES)
    if case == "changed":
        base.write_bytes(OLD_BYTES[:-1] + b"!")
    elif case == "no_memory":
        monkeypatch.setattr(updater.psutil, "virtual_memory", lambda: SimpleNamespace(available=1))
    elif case == "no_space":
        monkeypatch.setattr(updater, "has_space", lambda _, size: size <= len(NEW_BYTES))
    elif case == "bad_patch":
        github.files[PATCH_NAME] = b"!" + PATCH_BYTES[1:]
    elif case == "rebuild":
        monkeypatch.setattr(updater, "_zstd", lambda: tmp_path / "missing")
    else:
        monkeypatch.setattr(updater, "_rebuild", lambda _, p, target, *args: target.write_bytes(b"!" + NEW_BYTES[1:]))
    result = updater.download_update(update)
    assert result.path.read_bytes() == NEW_BYTES
    assert github.requests.count(NEW_NAME) == 1
    assert github.requests.count(PATCH_NAME) == int(case not in ("changed", "no_memory", "no_space"))
    assert sorted(p.name for p in updater._cache().iterdir()) == ["launcher.lock", "managed-packages.json", OLD_NAME, NEW_NAME]


def test_delta_cancel_does_not_retry_or_discard_the_base(github, tmp_path):
    base = remember_current(tmp_path)
    cancel = Event()
    with pytest.raises(UpdateCancelled):
        updater.download_update(updater.check_for_updates(), cancel=cancel, progress=lambda *_: cancel.set())
    assert github.requests[-1] == PATCH_NAME and base.read_bytes() == OLD_BYTES
    assert sorted(p.name for p in updater._cache().iterdir()) == ["launcher.lock", "managed-packages.json", OLD_NAME]


def test_local_upgrade_and_current_cache_are_separate(github, tmp_path):
    source = tmp_path / ("自定义 名称" + Path(NEW_NAME).suffix)
    source.write_bytes(NEW_BYTES)
    result = updater.prepare_local_package(source)
    assert result.path.name == NEW_NAME
    source.write_bytes(OLD_BYTES)
    assert result.path.read_bytes() == NEW_BYTES
    with pytest.raises(UpdateError, match="更新的安装包"):
        updater.prepare_local_package(source)
    with pytest.raises(UpdateError, match="当前版本"):
        updater.cache_base(result.path)
    with updater.state.LauncherLock(updater._cache()), pytest.raises(UpdateError):
        updater.cache_base(source)


def test_linked_cache_cannot_replace_external_files(github, tmp_path):
    if os.name == "nt":
        pytest.skip("Creating Windows file symlinks requires privileges")
    external = tmp_path / "external"
    external.write_bytes(b"saved")
    (updater._cache() / NEW_NAME).symlink_to(external)
    with pytest.raises(UpdateError):
        updater.download_update(updater.check_for_updates())
    assert external.read_bytes() == b"saved"


@pytest.mark.parametrize("case", ["missing_asset", "digest", "base", "other_release"])
def test_delta_only_for_matching_adjacent_release(github, tmp_path, case):
    remember_current(tmp_path)
    if case == "missing_asset":
        github.latest["assets"] = [asset for asset in github.latest["assets"] if asset["name"] != PATCH_NAME]
    elif case == "digest":
        github.manifest["packages"][SYSTEM]["delta"]["sha256"] = "0" * 64
        github.publish()
    elif case == "base":
        github.manifest["packages"][SYSTEM]["delta"]["baseSha256"] = "0" * 64
        github.publish()
    else:
        github.pages = [[github.latest, release("0.11.9")]]
    assert updater.check_for_updates().delta_size == 0


@pytest.mark.skipif(os.name == "nt", reason="Requires native Linux Zstandard 1.5.7")
def test_real_patch_round_trip_from_release_script_to_client(github, tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    directory = tmp_path / "artifacts"
    for root, version, data in ((previous, CURRENT, OLD_BYTES), (directory, NEW, NEW_BYTES)):
        root.mkdir()
        for system in ("windows", "linux"):
            (root / filename(version, system)).write_bytes(data)
    subprocess.run([
        sys.executable, "-I", "-B", ROOT / "scripts" / "build-delta.py",
        "--directory", directory, "--previous-directory", previous, "--version", NEW,
    ], check=True)
    github.files = {p.name: p.read_bytes() for p in directory.iterdir()}
    github.manifest = json.loads(github.files["update.json"])
    jsonschema.validate(github.manifest, json.loads((ROOT / "scripts" / "update.schema.json").read_bytes()))
    github.publish()
    base = remember_current(tmp_path)
    update = updater.check_for_updates()
    assert 0 < update.delta_size * 5 < update.size * 4
    package = updater.download_update(update)
    assert package.path.read_bytes() == NEW_BYTES
    assert github.requests[-1] == PATCH_NAME and NEW_NAME not in github.requests
    with pytest.raises(UpdateError, match="超出"):
        updater._rebuild(base, directory / PATCH_NAME, tmp_path / "bounded", len(NEW_BYTES) - 1, None)


@pytest.mark.skipif(os.name == "nt", reason="Requires native Linux dpkg-deb")
@pytest.mark.parametrize("product,architecture", [("vastarmorai", "amd64"), ("other", "amd64"), ("vastarmorai", "arm64")])
def test_native_deb_control_read_only(tmp_path, product, architecture, monkeypatch):
    control = tmp_path / "source" / "DEBIAN"
    control.mkdir(parents=True)
    control.chmod(0o755)
    (control / "control").write_text(
        f"Package: {product}\nArchitecture: {architecture}\nVersion: {NEW}\n"
        "Maintainer: Test <test@example.org>\nDescription: fixture\n", encoding="ascii",
    )
    package = tmp_path / "本地 包.deb"
    subprocess.run(["/usr/bin/dpkg-deb", "--build", "--root-owner-group", control.parent, package], check=True)
    monkeypatch.setenv("PATH", "")
    if product == "vastarmorai" and architecture == "amd64":
        assert updater.inspect_package(package).version == NEW
    else:
        with pytest.raises(UpdateError):
            updater.inspect_package(package)


def test_patch_size_and_savings_bounds_are_strict():
    assert update_delta.fits(update_delta.LIMIT, 100, 79)
    assert not update_delta.fits(100, 100, 80)
    assert not update_delta.fits(update_delta.LIMIT + 1, 100, 1)
    assert not update_delta.fits(100, update_delta.LIMIT + 1, 1)


@pytest.mark.parametrize("oversized", ["base", "target"])
def test_large_release_uses_full_download_without_reading_the_base(github, monkeypatch, oversized):
    entry = github.manifest["packages"][SYSTEM]
    above = update_delta.LIMIT + 1
    if oversized == "base":
        entry["delta"]["baseSize"] = above
    else:
        entry["size"] = above
    github.publish()
    if oversized == "target":
        next(asset for asset in github.latest["assets"] if asset["name"] == NEW_NAME)["size"] = above
    monkeypatch.setattr(updater, "_base", lambda *_: pytest.fail("must not probe a base over the delta limit"))
    update = updater.check_for_updates()
    assert update.delta is None
    monkeypatch.setattr(updater, "has_space", lambda *_: True)
    if oversized == "base":
        assert updater.download_update(update).path.read_bytes() == NEW_BYTES
    else:
        # The fake service sends only a few KiB. Check that a full transfer was required and bounded.
        with pytest.raises(UpdateError, match="长度"):
            updater.download_update(update)
    assert github.requests == ["SHA256SUMS", "update.json", NEW_NAME]


def test_local_sidecar_hash_precedes_native_metadata_parsing(github, tmp_path, monkeypatch):
    package = tmp_path / NEW_NAME
    package.write_bytes(NEW_BYTES)
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  {NEW_NAME}\n", encoding="ascii")
    monkeypatch.setattr(update_package, "_msi_version", lambda _: pytest.fail("unexpected MSI parsing"))
    monkeypatch.setattr(update_package, "_deb_version", lambda _: pytest.fail("unexpected DEB parsing"))
    with pytest.raises(UpdateError, match="SHA-256"):
        updater.prepare_local_package(package)
    assert not (updater._cache() / NEW_NAME).exists()


@pytest.mark.parametrize("platform,product,upgrade", [
    ("x64", "vastarmorai", update_package.UPGRADE_CODE),
    ("Intel", "vastarmorai", update_package.UPGRADE_CODE),
    ("x64", "other", update_package.UPGRADE_CODE),
    ("x64", "vastarmorai", "{00000000-0000-0000-0000-000000000000}"),
])
def test_msi_product_upgrade_family_and_architecture(tmp_path, monkeypatch, platform, product, upgrade):
    from contextlib import nullcontext

    values = {"ProductName": product, "ProductVersion": NEW, "UpgradeCode": upgrade}

    def rows(sql: str, count: int):
        assert count == 1
        yield (values[sql.split("'")[1]],)

    db = SimpleNamespace(template=lambda: platform + ";1033", rows=rows)
    monkeypatch.setattr(update_package, "msi_database", lambda _: nullcontext(db))
    monkeypatch.setattr(update_package, "native_platform", lambda: "windows")
    path = tmp_path / "本地安装包.msi"
    path.write_bytes(b"fake MSI")
    if platform == "x64" and product == "vastarmorai" and upgrade == update_package.UPGRADE_CODE:
        assert updater.inspect_package(path).version == NEW
    else:
        with pytest.raises(UpdateError, match="MSI"):
            updater.inspect_package(path)


def test_initial_release_never_requires_a_portable_base(tmp_path):
    for system in ("windows", "linux"):
        (tmp_path / filename(CURRENT, system)).write_bytes(OLD_BYTES)
    subprocess.run([
        sys.executable, "-I", "-B", ROOT / "scripts" / "build-delta.py",
        "--directory", tmp_path, "--version", CURRENT, "--github-previous",
    ], check=True, env={**os.environ, "PATH": ""})
    manifest = json.loads((tmp_path / "update.json").read_bytes())
    jsonschema.validate(manifest, json.loads((ROOT / "scripts" / "update.schema.json").read_bytes()))
    assert all("delta" not in package for package in manifest["packages"].values())
    assert not list(tmp_path.glob("*.delta.zst"))


def test_replacing_cached_version_only_prunes_old_managed_bytes(github, tmp_path, monkeypatch):
    old = remember_current(tmp_path)
    third = "0.12.2"
    source = tmp_path / filename(third, SYSTEM)
    source.write_bytes(b"0.12.2\n" + NEW_BYTES)
    unrelated = old.with_name("vastarmorai-notes.txt")
    unrelated.write_text("keep", encoding="ascii")
    monkeypatch.setattr(updater, "__version__", NEW)
    updater.prepare_local_package(source)
    assert not old.exists()
    assert_inventory(old.parent / source.name)
    assert unrelated.read_text(encoding="ascii") == "keep"


def test_frozen_client_resolves_its_own_schema_and_zstd_even_with_empty_path(github, tmp_path, monkeypatch):
    bundle = tmp_path / "应用"
    internal = bundle / "_internal"
    internal.mkdir(parents=True)
    (internal / "update.schema.json").write_bytes((ROOT / "scripts/update.schema.json").read_bytes())
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(updater.state, "application_root", lambda: bundle)
    monkeypatch.setenv("PATH", "")
    assert updater.check_for_updates().version == NEW
    assert updater._zstd() == bundle / "tools" / ("zstd.exe" if os.name == "nt" else "zstd")


@pytest.mark.parametrize("preexisting", [False, True])
@pytest.mark.parametrize("interruption", ["before_rename", "after_rename", "modified", "replaced"])
def test_interrupted_cache_registration_only_recovers_its_verified_file(
        github, tmp_path, monkeypatch, interruption, preexisting):
    directory = updater._cache()
    target = directory / NEW_NAME
    inventory = directory / "managed-packages.json"
    original = updater.state.write_json
    if preexisting:
        source = tmp_path / NEW_NAME
        source.write_bytes(NEW_BYTES + b"previous")
        updater.prepare_local_package(source)

    def interrupted(path, data):
        if "pending" in data:
            original(path, data)
            if interruption != "before_rename":
                return
        raise OSError("disk full")

    update = updater.check_for_updates()
    with monkeypatch.context() as patcher, pytest.raises(UpdateError, match="disk full"):
        patcher.setattr(updater.state, "write_json", interrupted)
        updater.download_update(update)
    assert json.loads(inventory.read_bytes())["pending"]["sha256"] == sha(NEW_BYTES)
    assert target.exists() == (preexisting or interruption != "before_rename")
    if preexisting and interruption == "before_rename":
        assert target.read_bytes() == NEW_BYTES + b"previous"
    if interruption in {"modified", "replaced"}:
        if interruption == "modified":
            target.write_bytes(NEW_BYTES[:-1] + b"!")
        else:
            other = directory / "other"
            other.write_bytes(NEW_BYTES)
            other.replace(target)
        before = target.read_bytes(), target.stat().st_ino
        with pytest.raises(UpdateError):
            updater.download_update(update)
        assert (target.read_bytes(), target.stat().st_ino) == before
        assert_inventory(remember_current(tmp_path))
        return
    assert updater.download_update(update).path == target
    assert target.read_bytes() == NEW_BYTES
    assert_inventory(target)


def test_unclaimed_cache_file_never_adopted_by_name_or_matching_digest(github):
    target = updater._cache() / NEW_NAME
    target.write_bytes(NEW_BYTES)
    with pytest.raises(UpdateError, match="未经登记"):
        updater.download_update(updater.check_for_updates())
    assert target.read_bytes() == NEW_BYTES


@pytest.mark.parametrize("damage", ["in-place", "same-bytes", "linked", "during-registration", "legacy"])
def test_completed_cache_never_authorizes_a_different_file(github, monkeypatch, damage):
    update = updater.check_for_updates()
    target = updater.download_update(update).path
    assert_inventory(target)
    original = updater.state.write_json
    other = target.with_name("other")
    if damage == "in-place":
        target.write_bytes(NEW_BYTES[:-1] + b"!")
    elif damage == "same-bytes":
        other.write_bytes(NEW_BYTES)
        other.replace(target)
    elif damage == "linked":
        other.hardlink_to(target)
    elif damage == "legacy":
        original(target.with_name("managed-packages.json"), {"version": 1, "files": [target.name]})
    else:
        def replace_during_commit(path, data):
            original(path, data)
            if "pending" in data:
                other.write_bytes(NEW_BYTES)
                other.replace(target)

        monkeypatch.setattr(updater.state, "write_json", replace_during_commit)
    before = target.read_bytes(), target.stat().st_ino
    with pytest.raises(UpdateError, match="已保留"):
        updater.download_update(update)
    assert target.read_bytes() == before[0]
    assert (target.stat().st_ino != before[1]) == (damage == "during-registration")


@pytest.mark.parametrize("same_bytes", [False, True])
def test_older_replaced_cache_survives_prune_and_reports_warning(github, tmp_path, monkeypatch, caplog, same_bytes):
    old = remember_current(tmp_path)
    if same_bytes:
        candidate = old.with_name("other")
        candidate.write_bytes(OLD_BYTES)
        candidate.replace(old)
    else:
        old.write_bytes(OLD_BYTES[:-1] + b"!")
    before = old.read_bytes(), old.stat().st_ino
    monkeypatch.setattr(updater, "__version__", NEW)
    source = tmp_path / filename("0.12.2", SYSTEM)
    source.write_bytes(b"0.12.2\nnew")
    assert_inventory(updater.prepare_local_package(source).path)
    assert (old.read_bytes(), old.stat().st_ino) == before
    assert "已保留" in caplog.text and OLD_NAME in caplog.text


@pytest.mark.parametrize("damage", ["intact", "modified", "replaced", "after-preflight", "malformed"])
def test_uninstall_checks_completed_cache_once_at_deletion(github, tmp_path, monkeypatch, damage):
    from vastarmorai_service_manager import maintenance_data

    target = remember_current(tmp_path)
    updates = updater.installation.paths().cache / "updates"
    if damage == "modified":
        target.write_bytes(OLD_BYTES[:-1] + b"!")
    elif damage == "replaced":
        other = target.with_name("other")
        other.write_bytes(OLD_BYTES)
        other.replace(target)
    elif damage == "malformed":
        marker = target.with_name("managed-packages.json")
        data = json.loads(marker.read_bytes())
        data["files"][0]["size"] = True
        updater.state.write_json(marker, data)
    original = update_package.digest
    reads = []

    def digest(path, cancel):
        reads.append(path)
        return original(path, cancel)

    monkeypatch.setattr(update_package, "digest", digest)
    with home_lease(exclusive=True):
        maintenance_data.managed_roots()
        assert not reads
        if damage == "after-preflight":
            inventory = maintenance_data.managed_roots

            def replace(*args, **kwargs):
                result = inventory(*args, **kwargs)
                target.write_bytes(OLD_BYTES[:-1] + b"!")
                return result

            monkeypatch.setattr(maintenance_data, "managed_roots", replace)
        warnings = maintenance_data.purge()
    assert (updates in warnings) == target.exists() == (damage != "intact")
    assert len(reads) == int(damage in ("intact", "modified", "after-preflight"))


def test_staging_excludes_purge_and_does_not_rehash_unrelated_packages(github, tmp_path, monkeypatch):
    update = updater.check_for_updates()
    assert update.delta is None
    old = remember_current(tmp_path)
    original = update_package.digest
    reads = []

    def digest(path, cancel):
        reads.append(path.name)
        return original(path, cancel)

    with home_lease(exclusive=True), pytest.raises(UpdateError):
        updater.download_update(update)
    monkeypatch.setattr(update_package, "digest", digest)
    monkeypatch.setattr(updater, "digest", digest)
    assert updater.download_update(update).path.read_bytes() == NEW_BYTES
    assert reads == [NEW_NAME]
    assert old.read_bytes() == OLD_BYTES


@pytest.mark.parametrize("preexisting", [False, True])
@pytest.mark.parametrize("stage", ["unpublished", "published", "modified"])
def test_uninstall_during_cache_registration(github, monkeypatch, stage, preexisting, tmp_path):
    from vastarmorai_service_manager import maintenance_data

    cache = updater.installation.paths().cache
    directory = updater._cache()
    target = directory / NEW_NAME
    original = updater.state.write_json
    if preexisting:
        previous = tmp_path / NEW_NAME
        previous.write_bytes(NEW_BYTES + b"previous")
        updater.prepare_local_package(previous)

    def interrupted(path, data):
        if "pending" in data:
            original(path, data)
            if stage != "unpublished":
                return
        raise OSError("disk full")

    with monkeypatch.context() as patcher, pytest.raises(UpdateError, match="disk full"):
        patcher.setattr(updater.state, "write_json", interrupted)
        updater.download_update(updater.check_for_updates())
    if stage == "modified":
        target.write_bytes(NEW_BYTES[:-1] + b"!")
    warnings = set()
    enrolled = maintenance_data._cache_files(cache, warnings)
    # Uninstall reports paths relative to the ordinary cache root passed above.
    updates = cache / "updates"
    assert ((updates / NEW_NAME) in enrolled) == (stage == "published" or stage == "unpublished" and preexisting)
    assert (updates in warnings) == (stage == "modified")
    for path in enrolled:
        path.unlink()
    if stage == "modified":
        assert target.read_bytes() == NEW_BYTES[:-1] + b"!"
    else:
        assert not target.exists()
        assert updater.download_update(updater.check_for_updates()).path == target
