"""在临时目录演练当前 Linux 候选包的全量更新、差异更新、启动失败与原位恢复。

.venv/bin/python -B -m tests.preview_upgrade BASE_DEB BASE_SHA256 --build HIGHER_VERSION
.venv/bin/python -B -m tests.preview_upgrade BASE_DEB BASE_SHA256 NEW_DEB NEW_SHA256

基包对应已同步的当前源码。摘要均取自可信构建记录。只运行解包后的冻结 CLI，不执行 DEB 维护脚本。
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
from time import time_ns
from unittest.mock import patch

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import _deb_payload, _release, _verify_bundle
from scripts.temporary_workspace import temporary_workspace
from tests import frozen_smoke as smoke
from tests import materials_installed, materials_watch, upgrade_build, upgrade_download, upgrade_recovery
from tests.check_deb_upgrade import prepare
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import state, update_package, updater
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.config import validate_configuration_data
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION
from vastarmorai_service_manager.materials_sync import knowledge_intake, knowledge_store, knowledge_worker, ownership
from vastarmorai_service_manager.materials_sync.repository import Repository


MATERIALS = API_PATH + "/materials-sync/"
KNOWLEDGE = MATERIALS + "knowledge/"
DATA = b"Synthetic measurement, standard mode: 126.4 units/s"
TABLES = {"preview_reviews", "preview_refs", "preview_rejections", "preview_disabled",
          "preview_rejection_sync", "preview_revocations"}


def _inventory(root: Path) -> dict[Path, tuple[int, str]]:
    result = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            digest = ""
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            digest = update_package.digest(path)
        else:
            raise ValueError(f"Unexpected link or special file in test home: {path}")
        result[path.relative_to(root)] = info.st_mode, digest
    return result


@dataclass(frozen=True)
class Snapshot:
    backup: Path
    inventory: dict[Path, tuple[int, str]]
    identities: dict[Path, tuple[int, int]]

    def verify(self) -> None:
        if _inventory(self.backup) != self.inventory:
            raise ValueError("Offline snapshot failed verification")

    def verify_identity(self) -> None:
        for path, expected in self.identities.items():
            info = path.lstat()
            if (info.st_dev, info.st_ino) != expected:
                raise ValueError(f"Registered file or directory was replaced: {path}")


def _backup(home: Path, backup: Path, protected: tuple[Path, ...]) -> Snapshot:
    listing = _inventory(home)
    identities = {}
    for path in (home, home / ".home.lock", *protected):
        info = path.lstat()
        identities[path] = info.st_dev, info.st_ino
    shutil.copytree(home, backup)
    snapshot = Snapshot(backup, listing, identities)
    snapshot.verify()
    return snapshot


def _restore(home: Path, original: Snapshot, upgraded: Snapshot) -> None:
    """Called inside the exclusive lease on the script's private test home."""
    original.verify()
    upgraded.verify()
    original.verify_identity()
    upgraded.verify_identity()
    if home not in original.identities or home not in upgraded.identities or _inventory(home) != upgraded.inventory:
        raise ValueError("Data changed after the last offline backup")
    # Both revisions are safely backed up. Keep the directory and existing file inodes.
    for relative in sorted(upgraded.inventory.keys() - original.inventory.keys(), reverse=True):
        target = home / relative
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
    shutil.copytree(original.backup, home, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".home.lock"))
    original.verify_identity()
    if _inventory(home) != original.inventory:
        raise ValueError("Restored data does not match the pre-upgrade snapshot")


@dataclass(frozen=True)
class Fixture:
    job: str
    revision: str
    archive: str
    digest: str


def _sample_image(repo: Repository, data: bytes, owner: str | None = None) -> dict:
    from tests.fixtures.manual_store import _ID, _request

    item = _request(repo, identifier=owner or _ID, data=data)
    item.update(name=f"chart-{item['id'][0]}.png", related={})
    item["fragments"][0].update(location="图片 总览", visual=True, facts=["事实甲"], approved=["事实甲"], pending=[])
    return item


def _legacy_rollback(repo: Repository) -> tuple[str, str]:
    """Leave a v0.19.2 fact-only registration for the old frozen CLI to replay at startup."""
    from tests.fixtures.manual_inputs import _picture
    from tests.fixtures.manual_store import _OTHER, _publish

    data = _picture()
    _publish(repo, _sample_image(repo, data), _sample_image(repo, data, _OTHER))
    first = repo.head().active
    updated = _sample_image(repo, data)
    part = updated["fragments"][0]
    part["facts"].append("事实乙")
    part["approved"].append("事实乙")
    _publish(repo, updated)
    repo.rollback(first)
    key = knowledge_store._claim(updated, part["location"], "事实乙")
    marker = ownership.registration(repo.path)
    assert marker and not marker.get("knowledgeHolds")
    marker["knowledgeHolds"] = {key: time_ns()}
    state.write_json(repo.path.with_suffix(".registration.json"), marker)
    return key, updated["digest"]


def _rejected_image(repo: Repository) -> tuple[str, str]:
    from tests.fixtures.manual_inputs import _picture
    from tests.fixtures.manual_store import _OTHER, _publish

    data = _picture()
    _publish(repo, _sample_image(repo, data), _sample_image(repo, data, _OTHER))
    first = repo.head().active
    updated = _sample_image(repo, data)
    updated["fragments"][0]["pending"] = ["事实乙"]
    knowledge_worker.review(updated, {"action": "reject", "fragment": 0, "fact": 0})
    _publish(repo, updated)
    repo.rollback(first)
    return knowledge_store._claim(updated, "图片 总览", "事实乙"), updated["digest"]


def _check_rejection(repo: Repository, key: str, digest: str) -> None:
    holds = knowledge_store.preview_holds(repo.path, repo.head().uuid)
    assert key in holds and knowledge_store.preview_blocked(holds, digest, "图片 总览")
    assert not knowledge_store.preview_blocked(holds, "0" * 64, "图片 总览")
    entries = repo.snapshot().knowledge
    assert len(entries) == 2 and all(item["fragments"][0]["facts"] == ["事实甲"] for item in entries.values())
    latest = max(repo.confirmed_versions())
    assert any(source["knowledge"]["fragments"][0].get("rejected") == ["事实乙"]
               for source in repo.sources(latest).values() if source.get("sourceKind") == "manual")
    assert "事实乙" not in str(repo.snapshot(latest).knowledge)


def _check_integrity(conn: sqlite3.Connection, name: str) -> None:
    if (conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or conn.execute("PRAGMA foreign_key_check").fetchone()):
        raise ValueError(f"{name} is corrupt")


def _check_queue(db: Path, fixture: Fixture, *, seed: bool = False, preview_ready: bool = True) -> Path:
    if not ownership.is_owned(db) or database.head(db).revision != fixture.revision:
        raise ValueError("The active materials database or its registration changed")
    owned = knowledge_intake.owned_files(db)
    queue, = (p for p in owned if p.suffix == ".sqlite3")
    if (queue.with_suffix(".preview.json") in owned) != preview_ready:
        raise ValueError("Unexpected private preview schema or proof")
    with closing(sqlite3.connect(queue.as_uri() + ("?mode=rw" if seed else "?mode=ro"), uri=True)) as conn, conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if (tables & TABLES) != (TABLES if preview_ready else set()):
            raise ValueError("Unexpected private preview schema")
        if seed:
            # Pause the old CLI's uploaded draft offline to avoid racing its worker after commit.
            changed = conn.execute(
                "UPDATE jobs SET status='paused',owner='',args='{}' WHERE id=? AND status='draft' AND total=1",
                (fixture.job,),
            )
            if changed.rowcount != 1:
                raise ValueError("Missing synthetic upload")
        rows = conn.execute(
            "SELECT action,status,baseRevision,total,done,data FROM jobs JOIN pieces ON job=id WHERE id=?",
            (fixture.job,),
        ).fetchall()
        if rows != [("import", "paused", fixture.revision, 1, 0, DATA)]:
            raise ValueError("Pending import or uploaded data was lost")
        _check_integrity(conn, "Private queue")
    with database.reader(db) as conn:
        _check_integrity(conn, "Materials database")
    return queue


def _exercise(root: Path, cli: Path, env: dict, raw: dict, password: str,
              expected: Fixture | None = None) -> Fixture:
    config = smoke.profile_config(env)
    tracked = {}
    runtime = {}
    initialized = smoke.command(cli, ["--Initialize"], root, env)
    assert initialized.strip() == str(config) and json.loads(config.read_bytes()) == raw
    smoke.command(cli, ["--Doctor"], root, env)
    materials_installed._loopback_ports([
        raw["gateway"]["port"], raw["admin"]["port"], raw["llamaServer"]["preferredPort"],
        *(service["preferredPort"] for service in raw["mcpServers"]),
    ])
    upgrade_recovery.arm(root, cli)
    try:
        smoke.command(cli, ["--Start", "--Detach"], root, env, timeout=120)
        runtime = json.loads(smoke.command(cli, ["--Status", "--Json"], root, env))
        upgrade_recovery.capture(root, runtime)
        smoke.remember_runtime(runtime, tracked)
        gateway = raw["publicUrl"].rstrip("/")
        admin = f'http://127.0.0.1:{raw["admin"]["port"]}'
        assert Path(runtime["configPath"]) == config and runtime["status"] == "running"
        assert runtime["endpoints"]["gateway"] == gateway and runtime["endpoints"]["admin"] == admin
        assert set(runtime["endpoints"]) == {"gateway", "admin", "public", "llama", *(s["id"] for s in raw["mcpServers"])}
        for service in raw["mcpServers"]:
            endpoint = httpx.URL(runtime["endpoints"][service["id"]])
            assert endpoint.host == "127.0.0.1" and endpoint.port == service["preferredPort"]
        assert runtime["endpoints"]["public"] == raw["publicUrl"]
        with (materials_watch.watching(root, env, runtime),
              httpx.Client(base_url=admin, trust_env=False, timeout=30) as client):
            llama = runtime["endpoints"]["llama"]
            assert llama == f'http://127.0.0.1:{raw["llamaServer"]["preferredPort"]}'
            assert "fake llama" in client.get(llama + "/").raise_for_status().text
            health = client.get(gateway + raw["gateway"]["healthPath"]).raise_for_status().json()
            assert health["status"] == health["materialsStatus"] == "ok"
            headers = {"Origin": admin}
            credentials = {"password": password}
            if expected is None:
                setup = state.state_dir(config, base=root / "home/state") / runtime["runId"] / "admin-setup.code"
                assert Path(runtime["adminSetupCodePath"]) == setup
                client.post(API_PATH + "/setup", headers=headers, json={
                    **credentials, "code": setup.read_text().strip(),
                }).raise_for_status()
            login = client.post(API_PATH + "/login", headers=headers, json=credentials).raise_for_status().json()
            csrf = login["csrfToken"]
            if expected:
                sessions = client.get(API_PATH + "/sessions").raise_for_status().json()["sessions"]
                assert any(row["id"] == expected.archive for row in sessions)
                branch = client.get(API_PATH + "/sessions/" + expected.archive + "/tree").raise_for_status().json()
                assert branch["revision"] == 1 and branch["currNode"] == "v2"
            _, digest = smoke.verify_session_reader(client, gateway, admin, csrf)
            sessions = client.get(API_PATH + "/sessions").raise_for_status().json()["sessions"]
            archive, = [row["id"] for row in sessions if row["title"] == "frozen-session-reader"]
            overview = client.get(MATERIALS + "status").raise_for_status().json()
            assert {"pending", "allowed", "denied", "retry"} <= overview["publicPreview"].keys()
            assert overview["publicPreview"]["denied"] >= 2
            status = client.get(KNOWLEDGE + "status").raise_for_status().json()
            if expected:
                row, = [row for row in status["jobs"] if row["id"] == expected.job]
                assert row["status"] == "paused" and row["total"] == 1 and not row["done"]
                assert Fixture(row["id"], status["revision"], archive, digest) == expected
                return expected
            client.headers.update({**headers, "X-CSRF-Token": csrf})
            body = {"dataset": "隔离升级演练", "revision": status["revision"]}
            job = client.post(KNOWLEDGE + "create", json=body).raise_for_status().json()["id"]
            client.post(KNOWLEDGE + "upload", params={"id": job, "name": "sample.txt"}, content=DATA,
                        headers={"Content-Type": "application/octet-stream"}).raise_for_status()
            return Fixture(job, status["revision"], archive, digest)
    finally:
        upgrade_recovery.capture(root, None)
        smoke.cleanup_stack(config, tracked, lambda run: smoke.command(
            cli, ["--Stop", "--RunId", run], root, env, timeout=60,
        ))
        if runtime:
            db = state.data_dir(config, base=root / "home/data") / "materials.sqlite3"
            materials_installed._check_cleanup(root / "home", db, runtime, password)


def _failed_start(root: Path, cli: Path, env: dict) -> None:
    upgrade_recovery.arm(root, cli)
    executable = root / "llama.cpp-bin/bin/llama-server"
    hidden = executable.rename(executable.with_name("unavailable"))
    try:
        result = subprocess.run([cli, "--Start", "--Detach"], cwd=root, env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert result.returncode == 1 and f"Missing llama-server file: {executable}" in result.stderr
    finally:
        hidden.rename(executable)
        upgrade_recovery.capture(root, None)
        smoke.cleanup_stack(smoke.profile_config(env), {}, lambda run: smoke.command(
            cli, ["--Stop", "--RunId", run], root, env, timeout=60,
        ))


def _rehearse(root: Path, previous: Path, current: Path, base: str, version: str) -> None:
    identity = materials_installed._prepare_profile(root, restart=False)
    env = smoke.profile_environment(root / "profile")
    env.update({key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ") if key in os.environ})
    env.update(VASTARMORAI_HOME=str(root / "home"), TMPDIR=str(root), TMP=str(root), TEMP=str(root),
               PYTHONDONTWRITEBYTECODE="1", PYINSTALLER_RESET_ENVIRONMENT="1",
               VASTARMORAI_FAKE_RECORD_FILE=str(root / "fake-records.jsonl"))
    with patch.dict(os.environ, env, clear=True):
        _round_trip(root, previous, current, base, version, env, identity)


def _round_trip(root: Path, previous: Path, current: Path, base: str, version: str, env: dict, identity: tuple) -> None:
    def profile() -> Path:
        return materials_installed._check_profile(root, env, identity, probe=True)

    home = root / "home"
    config = profile()
    old, new = (bundle / "bin/vastarmorai-cli" for bundle in (previous, current))
    for bundle, expected, cli in ((previous, base, old), (current, version, new)):
        stage_test_launchers(bundle, expected)
        assert smoke.command(cli, ["--Version"], root, env).strip() == "vastarmorai-cli " + expected
        template = validate_configuration_data(json.loads((bundle / "defaults/vastarmorai.json").read_bytes()))
        assert template["configurationVersion"] == CONFIGURATION_VERSION
    profile()
    raw = prepare(root, old, env, current=True)
    profile()
    materials_installed._offline_services(raw, home, restart=False, dual=False)
    raw["gateway"].update(host="127.0.0.1", enableCorsProxy=False)
    raw["admin"]["host"] = "127.0.0.1"
    raw["materialsSync"].update(enabled=False, hybrid=False)
    raw["startup"]["llamaPortSearchLimit"] = 1
    for service in raw["mcpServers"]:
        service.update(enabled=True, portSearchLimit=1)
    smoke.write_json(config, raw)
    smoke.write_json(config.parent / "vastarmorai-secrets.json", {"keys": {"deepseek": secrets.token_urlsafe(24)}})
    db = state.data_dir(config, base=home / "data") / "materials.sqlite3"
    files = {path: path.read_bytes() for path in (
        config, config.parent / "configure/websearch-references.json", config.parent / "vastarmorai-secrets.json",
    )}
    password = secrets.token_urlsafe(24)
    with home_lease(home, exclusive=True):
        repo = Repository(db)
        repo.initialize(previous / "defaults/src/vastarmorai-materials")
        rejected, digest = _rejected_image(repo)
    profile()
    fixture = _exercise(root, old, env, raw, password)
    with home_lease(home, exclusive=True):
        original_holds = ownership.registration(db)["knowledgeHolds"]
        assert rejected in original_holds
        _check_rejection(repo, rejected, digest)
        queue = _check_queue(db, fixture, seed=True)
        protected = (db.parent, db, queue)
        original = _backup(home, root / "before", protected)
    print(f"{base} stopped, pending upload and session backed up", flush=True)
    profile()
    _exercise(root, new, env, raw, password, fixture)
    profile()
    with home_lease(home, exclusive=True):
        original.verify_identity()
        assert all(path.read_bytes() == data for path, data in files.items())
        assert _check_queue(db, fixture) == queue
        _check_rejection(repo, rejected, digest)
    _failed_start(root, new, env)
    profile()
    with home_lease(home, exclusive=True):
        original.verify_identity()
        assert _check_queue(db, fixture) == queue
        upgraded = _backup(home, root / "after", protected)
        _restore(home, original, upgraded)
        assert ownership.registration(db)["knowledgeHolds"] == original_holds
        assert _check_queue(db, fixture) == queue
    print(f"{version} read the same profile, failed the restart probe and restored the original inodes", flush=True)
    profile()
    _exercise(root, old, env, raw, password, fixture)
    profile()
    with home_lease(home, exclusive=True):
        original.verify_identity()
        assert all(path.read_bytes() == data for path, data in files.items())
        assert _check_queue(db, fixture) == queue
        _check_rejection(repo, rejected, digest)
    print(f"{base} reopened the original queue, credentials and archived conversation", flush=True)


@contextmanager
def _workspace(parent: Path):
    with ExitStack() as cleanup:
        with temporary_workspace(parent, "preview-upgrade-", strict=True,
                                 recover=partial(upgrade_recovery.guard, cleanup, recover=True),
                                 before_cleanup=partial(upgrade_recovery.guard, cleanup, recover=False)) as tmp:
            yield Path(tmp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("previous", type=Path)
    parser.add_argument("previous_sha256")
    parser.add_argument("current", type=Path, nargs="?")
    parser.add_argument("current_sha256", nargs="?")
    parser.add_argument("--build", metavar="VERSION", help="Build the higher test version in a temporary copy")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() == 0 or not __debug__:
        parser.error("Run with assertions enabled as a regular Linux user")
    if (args.build is None and (args.current is None or args.current_sha256 is None)
            or args.build is not None and (args.current is not None or args.current_sha256 is not None)):
        parser.error("Use either --build VERSION or NEW_DEB NEW_SHA256")
    base = smoke.source_version(smoke.PROJECT)
    if updater.__version__ != base:
        parser.error("Run --Setup for the current base version before the rehearsal")
    with _workspace(smoke.PROJECT / "build") as root:
        previous = upgrade_download.snapshot(root / "base", args.previous, args.previous_sha256)
        _release(previous.path, previous.sha256, updater.TAG + base)
        before = _deb_payload(previous.path, root / "old", base)
        _verify_bundle(before, "linux", base)
        print(f"Verified base {previous.path.name} SHA-256 {previous.sha256}", flush=True)
        if args.build is not None:
            args.current, args.current_sha256 = upgrade_build.build(root, base, args.build)
        current = upgrade_download.snapshot(root / "target", args.current, args.current_sha256)
        if args.build is not None and current.version != args.build:
            raise ValueError("Test package differs from requested version")
        staged = upgrade_download.exercise(root / "downloads", previous, current, before / "tools")
        print(f"Verified target {staged.path.name} SHA-256 {staged.sha256}", flush=True)
        after = _deb_payload(staged.path, root / "new", current.version)
        _verify_bundle(after, "linux", current.version)
        _rehearse(root / upgrade_recovery.PROFILE, before, after, base, current.version)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    main()
