"""在同一临时数据根目录演练 0.19.2 → 0.20.0 → 0.19.2，无需系统安装或真实模型。

.venv/bin/python -B -m tests.preview_upgrade OLD_DEB OLD_SHA256 NEW_DEB NEW_SHA256

两份摘要均应取自可信构建记录。只运行解包后的冻结 CLI，不执行 DEB 维护脚本。
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import sqlite3
import stat
import sys
from time import time_ns

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import _deb_payload, verified_bundle
from scripts.temporary_workspace import temporary_workspace
from tests import frozen_smoke as smoke
from tests.check_deb_upgrade import prepare
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import state, update_package
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.config import validate_configuration_data
from vastarmorai_service_manager.materials_sync import knowledge_intake, knowledge_store, ownership
from vastarmorai_service_manager.materials_sync.repository import Repository


OLD, NEW = "0.19.2", "0.20.0"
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
    from tests.test_knowledge_store import _ID, _request

    item = _request(repo, identifier=owner or _ID, data=data)
    item.update(name=f"chart-{item['id'][0]}.png", related={})
    item["fragments"][0].update(location="图片 总览", visual=True, facts=["事实甲"], approved=["事实甲"], pending=[])
    return item


def _legacy_rollback(repo: Repository) -> tuple[str, str]:
    """Leave a v0.19.2 fact-only registration for the old frozen CLI to replay at startup."""
    from tests.test_knowledge_files import _picture
    from tests.test_knowledge_store import _OTHER, _publish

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


def _check_queue(db: Path, fixture: Fixture, version: str, *, seed: bool = False) -> Path:
    if not ownership.is_owned(db) or database.head(db).revision != fixture.revision:
        raise ValueError("The active materials database or its registration changed")
    owned = knowledge_intake.owned_files(db)
    queue, = (p for p in owned if p.suffix == ".sqlite3")
    if (queue.with_suffix(".preview.json") in owned) != (version == NEW):
        raise ValueError("Unexpected private preview schema or proof")
    with closing(sqlite3.connect(queue.as_uri() + ("?mode=rw" if seed else "?mode=ro"), uri=True)) as conn, conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if (tables & TABLES) != (TABLES if version == NEW else set()):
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
        if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Private queue is corrupt")
    return queue


def _exercise(root: Path, cli: Path, env: dict, raw: dict, password: str, version: str,
              expected: Fixture | None = None) -> Fixture:
    config = smoke.profile_config(env)
    tracked = {}
    try:
        smoke.command(cli, ["--Initialize"], root, env)
        smoke.command(cli, ["--Doctor"], root, env)
        smoke.command(cli, ["--Start", "--Detach"], root, env, timeout=120)
        runtime = json.loads(smoke.command(cli, ["--Status", "--Json"], root, env))
        smoke.remember_runtime(runtime, tracked)
        gateway = raw["publicUrl"].rstrip("/")
        admin = f'http://127.0.0.1:{raw["admin"]["port"]}'
        assert Path(runtime["configPath"]) == config and runtime["status"] == "running"
        assert runtime["endpoints"]["gateway"] == gateway and runtime["endpoints"]["admin"] == admin
        assert all(service["id"] in runtime["endpoints"] for service in raw["mcpServers"])
        with httpx.Client(base_url=admin, trust_env=False, timeout=30) as client:
            llama = runtime["endpoints"]["llama"]
            assert httpx.URL(llama).host == "127.0.0.1"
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
            if version == NEW:
                # A fake model has no visual fingerprint. Check the migration, not model readiness.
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
        smoke.cleanup_stack(config, tracked, lambda run: smoke.command(
            cli, ["--Stop", "--RunId", run], root, env, timeout=60,
        ))


def _rehearse(root: Path, previous: Path, current: Path) -> None:
    home = root / "home"
    env = smoke.isolated_environment(root / "user")
    env.update(VASTARMORAI_HOME=str(home), TMPDIR=str(root), TMP=str(root), TEMP=str(root), PYTHONDONTWRITEBYTECODE="1",
               VASTARMORAI_FAKE_RECORD_FILE=str(root / "fake-records.jsonl"), PYINSTALLER_RESET_ENVIRONMENT="1")
    old, new = (bundle / "bin/vastarmorai-cli" for bundle in (previous, current))
    for bundle, version, cli in ((previous, OLD, old), (current, NEW, new)):
        stage_test_launchers(bundle, version)
        assert smoke.command(cli, ["--Version"], root, env).strip() == "vastarmorai-cli " + version
        template = validate_configuration_data(json.loads((bundle / "defaults/vastarmorai.json").read_bytes()))
        assert template["configurationVersion"] == 5
    raw = prepare(root, old, env, current=True)
    config = smoke.profile_config(env)
    db = state.data_dir(config, base=home / "data") / "materials.sqlite3"
    files = {path: path.read_bytes() for path in (
        config, config.parent / "configure/websearch-references.json", config.parent / "vastarmorai-secrets.json",
    )}
    password = secrets.token_urlsafe(24)
    with home_lease(home, exclusive=True):
        repo = Repository(db)
        repo.initialize(previous / "defaults/src/vastarmorai-materials")
        legacy, digest = _legacy_rollback(repo)
    fixture = _exercise(root, old, env, raw, password, OLD)
    with home_lease(home, exclusive=True):
        assert set(ownership.registration(db)["knowledgeHolds"]) == {legacy}
        entries = repo.snapshot().knowledge
        assert len(entries) == 2 and all(item["fragments"][0]["facts"] == ["事实甲"] for item in entries.values())
        later = repo.snapshot(max(repo.confirmed_versions())).knowledge
        assert any(item["fragments"][0].get("rejected") == ["事实乙"] for item in later.values())
        queue = _check_queue(db, fixture, OLD, seed=True)
        protected = (db.parent, db, queue)
        original = _backup(home, root / "before", protected)
    print("0.19.2 stopped, pending upload and session backed up", flush=True)
    _exercise(root, new, env, raw, password, NEW, fixture)
    with home_lease(home, exclusive=True):
        original.verify_identity()
        assert all(path.read_bytes() == data for path, data in files.items())
        assert _check_queue(db, fixture, NEW) == queue
        holds = knowledge_store.preview_holds(db, repo.head().uuid)
        assert legacy in holds and knowledge_store.preview_blocked(holds, digest, "图片 总览")
        assert not knowledge_store.preview_blocked(holds, "0" * 64, "图片 总览")
        upgraded = _backup(home, root / "after", protected)
        _restore(home, original, upgraded)
        assert set(ownership.registration(db)["knowledgeHolds"]) == {legacy}
        assert _check_queue(db, fixture, OLD) == queue
    print("0.20.0 read the same profile, saved its changes and restored the original inodes", flush=True)
    _exercise(root, old, env, raw, password, OLD, fixture)
    with home_lease(home, exclusive=True):
        original.verify_identity()
        assert all(path.read_bytes() == data for path, data in files.items())
        assert _check_queue(db, fixture, OLD) == queue
    print("0.19.2 reopened the original queue, credentials and archived conversation", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("previous_sha256")
    parser.add_argument("current", type=Path)
    parser.add_argument("current_sha256")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() == 0 or not __debug__:
        parser.error("Run with assertions enabled as a regular Linux user")
    if (args.previous.name != update_package.filename(OLD, "linux") or args.previous.is_symlink()
            or not args.previous.is_file() or not 0 < args.previous.stat().st_size <= update_package.MAX_SIZE):
        parser.error("Expected the original 0.19.2 Linux DEB")
    with (temporary_workspace(smoke.PROJECT / "build", "preview-upgrade-") as tmp,
          verified_bundle(args.current.absolute(), args.current_sha256, "vastarmorai-v" + NEW) as current):
        root = Path(tmp)
        snapshot = root / args.previous.name
        shutil.copyfile(args.previous, snapshot)
        if update_package.inspect_package(snapshot, expected_sha256=args.previous_sha256.lower()).version != OLD:
            raise ValueError("Unexpected previous DEB")
        previous = _deb_payload(snapshot, root / "old", OLD)
        _rehearse(root, previous, current)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    main()
