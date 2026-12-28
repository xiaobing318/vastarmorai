"""Portable seed, reader visibility, restart and export invariants."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import pytest

from tests.portable_materials import localize
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import backup, catalog
from vastarmorai_service_manager.materials_sync.repository import Repository, is_owned


SEED = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
KEY = "Products/test.md"
OTHER = "Products/other.md"
DOC = """+++
title = "产品甲"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 产品甲

- 型号：AH-TEST
"""


@pytest.fixture
def root():
    with TemporaryDirectory() as path:
        yield Path(path)


@pytest.fixture
def store(root):
    seed = root / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(DOC, encoding="utf-8")
    (seed / OTHER).write_text(DOC, encoding="utf-8")
    repo = Repository(root / "user/materials.sqlite3")
    repo.initialize(seed)
    shutil.rmtree(seed)
    return repo


def test_real_seed_and_preserve_local_edits(root):
    local = root / "local"
    local.mkdir()
    changed = local / "product.md"
    changed.write_text("manual edit", encoding="utf-8")
    repo = Repository(root / "materials.sqlite3")
    repo.initialize(SEED, local)
    overview = repo.overview()
    assert is_owned(repo.path)
    assert overview["assetCount"] == 58 and overview["documentCount"] == 275
    assert overview["sections"] == {
        "Products": 74, "ServiceSupport": 97, "AboutVASTARMOR": 5, "SocialMedia": 96, "SalesNetwork": 3,
    }
    assert "product.md" in overview["localChanges"] and changed.read_text(encoding="utf-8") == "manual edit"
    for key, raw in repo.snapshot().documents.items():
        assert raw == (SEED / key).read_text(encoding="utf-8-sig")
    for path in (SEED / "_maintenance").glob("*.json"):
        assert repo.maintenance(path.name) == json.loads(path.read_text(encoding="utf-8"))
    assert {url for urls in repo.links().values() for url in urls} == set(repo.assets())
    for path, data in repo.assets().items():
        assert data["sha256"] == sha256((SEED / path).read_bytes()).hexdigest()
    result = repo.documents("ServiceSupport", "说明书", 1, 3)
    assert result["total"] >= 1 and len(result["items"]) <= 3
    assert repo.document("missing") is None
    assert repo.document(next(iter(repo.links())))["assets"]


def test_pending_publication_and_rollback_restrictions(store):
    store.restrict({KEY: "官方内容已变化"})
    initial = store.snapshot()
    candidate = store.stage(1, {KEY: DOC.replace("产品甲", "产品乙")})
    assert store.head().active == 1 and store.head().pending == candidate
    assert store.snapshot().documents == initial.documents and KEY in initial.restrictions
    pending = database.snapshot(store.path, candidate)
    assert "产品乙" in pending.documents[KEY] and not pending.restrictions
    with pytest.raises(RuntimeError):
        store.activate(candidate, parent=99)
    store.activate(candidate, parent=1)
    assert store.snapshot().documents == pending.documents
    assert store.prepare_rollback() == 1
    store.discard(1)
    assert store.head().previous == 1
    store.activate(store.prepare_rollback(), candidate)
    assert KEY in store.snapshot().restrictions
    assert store.rollback() == candidate
    assert not store.snapshot().restrictions
    assert json.loads(json.dumps(store.document(KEY)))["verifiedAt"] == "2026-12-17"
    store.refresh(candidate, sources={KEY: {"warning": "检测超时"}}, assets={})
    assert store.snapshot().warnings == {KEY: "检测超时"}
    assert store.head().epoch > initial.head.epoch
    store.refresh(candidate, sources={KEY: {}}, assets={})
    assert not store.snapshot().warnings


def test_candidate_validation_and_readonly_connection(store):
    with database.reader(store.path) as db, pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM documents")
    for bad in ("/Products/test.md", "../Products/test.md", "Products/../secret.md", "Products/test.exe"):
        with pytest.raises(ValueError):
            store.stage(1, {bad: DOC})
    with pytest.raises(ValueError):
        store.stage(1, {KEY: None, OTHER: None})
    with pytest.raises(sqlite3.IntegrityError):
        store.stage(1, {}, links={KEY: ["missing"]})
    assert store.head().pending is None
    candidate = store.stage(1, {KEY: None})
    store.discard(candidate)
    assert store.stage(1, {}) > candidate


def test_one_task_and_restart_without_seed(store):
    now = "2026-12-16T03:00:00+08:00"
    store.start("id", "update", now)
    store.progress("id", {"step": 4})
    assert store.overview()["running"]["progress"]["step"] == 4
    with pytest.raises(RuntimeError):
        store.start("again", "update")
    candidate = store.stage(1, {})
    store.initialize(Path("removed"))
    assert store.report("id")["status"] == "interrupted"
    assert store.head().pending is None and store.head().active == 1
    with pytest.raises(ValueError):
        database.snapshot(store.path, candidate)
    for i in range(35):
        store.start(str(i), "check")
        store.finish(str(i), "success", {"counts": {"changed": 0}, "changes": []})
    assert store.last_slot() == now
    assert store.report("id") is None and len(store.history()["items"]) == 30
    assert "changes" not in store.history()["items"][0]["report"]
    assert "changes" in store.report("34")["report"]
    with pytest.raises(RuntimeError):
        store.start("again", "update", now)


def test_portable_backup_and_restore_without_original_root(store, root):
    url = "https://www.vastarmor.com.cn/test.jpg"
    digest = store.put_blob(b"original")
    assert store.put_blob(b"original") == digest
    entry = {"sha256": digest, "mime": "image/jpeg"}
    candidate = store.stage(1, {}, links={KEY: [url], OTHER: [url]}, assets={url: entry})
    store.activate(candidate, 1)
    store.refresh(candidate, sources={}, assets={url: {**entry, "etag": "v1"}})
    with pytest.raises(ValueError):
        store.refresh(candidate, sources={}, assets={url: {"sha256": "bad"}})
    store.start("abc", "update")
    store.stage(candidate, {KEY: None})
    destination = root / "other"
    destination.mkdir()
    copy = Repository(destination / store.path.name)
    name = store.overview()["latestVersionName"]
    assert backup.export_database(store.path, copy.path) == f"materials-all-{name}.sqlite3"
    assert list(destination.iterdir()) == [copy.path]
    sealed = copy.path.read_bytes()
    with pytest.raises(ValueError, match="导出文件"):
        copy.initialize(Path("missing"))
    assert copy.path.read_bytes() == sealed and list(destination.iterdir()) == [copy.path]
    uid = localize(copy.path)
    copy.initialize(Path("missing"))
    assert copy.head().uuid == uid != store.head().uuid
    assert not is_owned(copy.path)
    assert copy.head().active == candidate and copy.head().pending is None
    assert copy.report("abc") is None
    assert store.report("abc")["status"] == "running" and store.head().pending is not None
    assert copy.snapshot().documents == store.snapshot().documents
    assert copy.assets()[url]["etag"] == "v1"
    assert copy.document(KEY)["assets"] == [{"url": url, "sha256": digest, "mime": "image/jpeg", "size": 8}]
    assert copy.overview()["assetCount"] == 1
    assert backup.export_asset(copy.path, digest, root / "image") == digest + ".jpg"
    assert (root / "image").read_bytes() == b"original"
    for i in range(3):
        copy.start(str(i), "update")
        version = copy.stage(copy.head().active, {}, links={KEY: [], OTHER: []})
        copy.activate(version, copy.head().active)
        copy.finish(str(i), "success", {})
        assert copy.has_blob(digest) is (i < 2)


def test_no_overwrite_cancel_and_copy_errors(store, root):
    destination = root / "existing"
    destination.write_bytes(b"private")
    with pytest.raises(FileExistsError):
        backup.export_database(store.path, destination)
    with pytest.raises(FileExistsError):
        backup.export_database(store.path, store.path)
    assert destination.read_bytes() == b"private"
    cancelled = iter([False, True])
    with pytest.raises(InterruptedError):
        backup.export_database(store.path, root / "cancelled", lambda: next(cancelled))
    assert not (root / "cancelled").exists()
    with pytest.raises(ValueError):
        backup.export_asset(store.path, "0" * 64, root / "missing")
    assert not (root / "missing").exists()


@pytest.mark.parametrize("damage", [
    "PRAGMA user_version=999",
    "PRAGMA application_id=0",
    "CREATE TRIGGER unexpected AFTER INSERT ON tasks BEGIN SELECT 1; END",
    "UPDATE blobs SET data=X'01'",
    "UPDATE documents SET path='../escape.md' WHERE path='Products/test.md'",
])
def test_invalid_import_remains_untouched(store, root, damage):
    store.put_blob(b"original")
    copy = Repository(root / "foreign.sqlite3")
    shutil.copyfile(store.path, copy.path)
    with closing(sqlite3.connect(copy.path)) as db, db:
        db.execute(damage)
    old = copy.path.read_bytes()
    with pytest.raises(ValueError):
        copy.initialize(SEED)
    assert copy.path.read_bytes() == old
    assert not copy.path.with_suffix(".registration.json").exists()


def test_missing_or_linked_database_is_never_reseeded(store, root):
    other = root / "other"
    store.path.rename(other)
    with pytest.raises(ValueError):
        store.initialize(SEED)
    assert not store.path.exists() and not is_owned(store.path)
    store.path.hardlink_to(other)
    with pytest.raises(ValueError):
        store.initialize(SEED)
    assert not is_owned(store.path)


def test_unregistered_journal_preserved(store, root):
    copy = Repository(root / "copy.sqlite3")
    shutil.copyfile(store.path, copy.path)
    journal = copy.path.with_name(copy.path.name + "-journal")
    journal.write_bytes(b"unclaimed")
    with pytest.raises(ValueError):
        copy.initialize(SEED)
    assert journal.read_bytes() == b"unclaimed"


def test_registered_journal_recovers_after_interrupted_write(store):
    subprocess.run([sys.executable, "-c", """
import sqlite3, sys, os
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE documents SET raw='broken'")
db.execute("INSERT INTO blobs VALUES('invalid',zeroblob(100000))")
os._exit(0)
""", str(store.path)], check=True)
    assert store.path.with_name(store.path.name + "-journal").exists()
    store.initialize(Path("missing"))
    assert store.snapshot().documents[KEY] == DOC
    assert not store.has_blob("invalid") and is_owned(store.path)


def test_short_lived_readers_never_mix_versions(store):
    errors = []

    def publish():
        try:
            for i in range(20):
                parent = store.head().active
                new = DOC.replace("产品甲", f"产品{i}")
                store.activate(store.stage(parent, {KEY: new, OTHER: new}), parent)
        except BaseException as exc:
            errors.append(exc)

    worker = Thread(target=publish)
    worker.start()
    try:
        while worker.is_alive():
            view = store.snapshot()
            assert view.documents[KEY] == view.documents[OTHER]
            assert view.version == view.head.active
    finally:
        worker.join()
    assert not errors


def test_derived_vectors_are_absent_from_portable_store(store):
    with database.reader(store.path) as db:
        assert database.FORMAT == 3
        assert db.execute("PRAGMA user_version").fetchone() == (database.FORMAT,)
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='vectors'").fetchone()


@pytest.mark.parametrize("action", ["confirm", "abort", "crash"])
def test_preparation_keeps_confirmed_head_and_archive(store, action, root):
    store.activate(store.stage(1, {KEY: DOC + "v2"}), 1)
    store.start("abc", "update")
    store.restrict({KEY: "待重新核验"})
    candidate = store.stage(2, {KEY: DOC + "v3"})
    assert store.head().active == 2 and store.head().pending == 3
    assert store.confirmed_versions() == (2, 1)
    assert "v3" not in store.snapshot().documents[KEY]
    archived = Repository(root / "copy.sqlite3")
    backup.export_database(store.path, archived.path)
    assert (archived.head().active, archived.head().previous) == (2, 1)
    if action == "confirm":
        with pytest.raises(RuntimeError):
            store.activate(2, 2)
        store.activate(candidate, 2, task="abc", report={"complete": True})
        store.finish("abc", "success", {})
    elif action == "abort":
        store.discard(candidate)
        store.finish("abc", "failed", {})
    store.initialize(Path("absent"))
    pair = store.head().active, store.head().previous
    if action == "confirm":
        assert pair == (3, 2)
        assert not store.snapshot().restrictions
    else:
        assert pair == (2, 1)
        assert store.snapshot().restrictions[KEY] == "待重新核验"


def test_wrong_local_content_requires_refetch(store):
    digest = store.put_blob(b"original")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE blobs SET data=X'02'")
    assert not store.has_blob(digest)
    assert store.put_blob(b"original") == digest
    assert store.has_blob(digest)


def test_unrelated_registration_is_preserved(store):
    marker = store.path.with_suffix(".registration.json")
    marker.write_bytes(b'{"other": true}')
    with pytest.raises(ValueError, match="登记"):
        store.initialize(SEED)
    assert not is_owned(store.path) and marker.read_bytes() == b'{"other": true}'


def test_unsafe_derived_status_is_visible_in_admin(store):
    candidate = store.stage(1, {KEY: DOC.replace("body_verified", "changed_unverified")})
    store.activate(candidate, 1)
    assert store.overview()["restrictedCount"] == 1
    assert store.document(KEY)["restricted"]


def test_wal_import_does_not_create_sidecars(root):
    target = Repository(root / "materials.sqlite3")
    with closing(sqlite3.connect(target.path)) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE foreign_data(id INTEGER)")
    with pytest.raises(ValueError, match="DELETE"):
        target.initialize(SEED)
    assert list(root.iterdir()) == [target.path]


def test_hot_schedule_advance_is_monotonic_and_durable(store):
    first = "2026-12-17T03:00:00+08:00"
    later = "2026-12-17T07:00:00+08:00"
    store.advance_slot(later)
    store.advance_slot(first)
    store.initialize(Path("absent"))
    assert store.last_slot() == later
    assert store.history()["items"] == []
    with pytest.raises(RuntimeError):
        store.start("duplicate", "update", later)
    store.start("new", "update", "2026-12-18T03:00:00+08:00")


def test_refresh_changes_verification_date_once_and_retains_on_network_failure(store):
    previous = store.head()
    store.refresh(1, sources={KEY: {"checkedAt": "2026-12-18T02:00:00+08:00"}}, assets={})
    refreshed = store.head()
    assert refreshed.active == previous.active and refreshed.epoch > previous.epoch
    assert store.snapshot().checked_at == {KEY: "2026-12-18"}
    assert store.document(KEY)["verifiedAt"] == "2026-12-18"
    store.refresh(1, sources={KEY: {"checkedAt": "2026-12-18T04:00:00+08:00"}}, assets={})
    assert store.head() == refreshed
    store.refresh(1, sources={KEY: {"warning": "网络异常", "checkedAt": "2026-12-19T02:00:00+08:00"}}, assets={})
    assert store.document(KEY)["metadata"]["verified_at"] == "2026-12-18"
    assert store.snapshot().checked_at == {KEY: "2026-12-18"}


@pytest.mark.parametrize("damage", [
    "UPDATE documents SET raw=replace(raw,'AH-TEST','AH-TEST9')",
    """UPDATE documents SET source='{"warning":"changed"}'""",
    "UPDATE documents SET restriction='unexpected'",
    "UPDATE identities SET alias='unrelated'",
    "UPDATE versions SET created='2026-12-17T03:00:00+00:00'",
    "DELETE FROM documents WHERE path='Products/test.md'",
    "UPDATE maintenance SET content='{}' WHERE name='reviewed'",
])
def test_evidence_checksum_covers_text_sources_restrictions_and_manual_references(store, root, damage):
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute(damage)
    original = store.path.read_bytes()
    with pytest.raises(ValueError, match="摘要"):
        store.initialize(SEED)
    assert original == store.path.read_bytes()
    with pytest.raises(ValueError, match="摘要"):
        backup.export_database(store.path, root / "export.sqlite3")
    assert not (root / "export.sqlite3").exists()


def test_registered_database_rechecks_originals_on_restart(store):
    digest = store.put_blob(b"original")
    store.refresh(1, sources={}, assets={"image": {"sha256": digest}}, links={KEY: ["image"]})
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE blobs SET data=X'02'")
    with pytest.raises(ValueError, match="附件校验"):
        store.initialize(SEED)


def test_supplement_only_retains_both_versions_and_resource_order(store):
    store.activate(store.stage(1, {KEY: DOC + "v2"}), 1)
    first = {"sha256": store.put_blob(b"first")}
    second = {"sha256": store.put_blob(b"second")}
    head = store.head()
    store.refresh(2, sources={}, assets={"b": second}, links={KEY: ["b"]})
    store.refresh(2, sources={}, assets={"a": first}, links={KEY: ["a", "b"]})
    for urls in (["b", "a"], ["a"], []):
        with pytest.raises(ValueError, match="顺序"):
            store.refresh(2, sources={}, assets={}, links={KEY: urls})
    with pytest.raises(ValueError, match="内容变化"):
        store.refresh(2, sources={}, assets={"b": first})
    store.initialize(SEED)
    assert store.head() == head and store.links()[KEY] == ["a", "b"]
    store.rollback()
    assert store.head().active == 1 and not store.links()


@pytest.mark.parametrize("online", [False, True])
def test_daily_slot_belongs_to_destination_profile(store, root, online):
    source_slot = "2026-12-17T03:00:00+08:00"
    local_slot = "2026-12-16T03:00:00+08:00"
    store.start("scheduled", "update", source_slot)
    assert store.last_slot() == source_slot
    store.finish("scheduled", "success", {})
    copy = Repository(root / "other/materials.sqlite3")
    copy.path.parent.mkdir()
    transfer = backup.export_database if online else shutil.copyfile
    transfer(store.path, copy.path)
    assert source_slot.encode() not in copy.path.read_bytes()
    if online:
        localize(copy.path)
    copy.initialize(Path("absent"))
    assert copy.last_slot() is None
    copy.advance_slot(local_slot)
    transfer(store.path, root / "transfer")
    if online:
        localize(root / "transfer", target=copy.path)
    (root / "transfer").replace(copy.path)
    copy.initialize(Path("absent"))
    assert copy.last_slot() == local_slot and store.last_slot() == source_slot


def test_failed_job_commit_does_not_spend_scheduled_slot(store, monkeypatch):
    from vastarmorai_service_manager import state

    previous = "2026-12-16T03:00:00+08:00"
    due = "2026-12-17T03:00:00+08:00"
    store.advance_slot(previous)
    persist = state.write_json

    def fail_after_reservation(path, data):
        persist(path, data)
        raise OSError("interrupted before SQLite commit")

    with monkeypatch.context() as patch:
        patch.setattr(state, "write_json", fail_after_reservation)
        with pytest.raises(OSError):
            store.start("failed", "update", due)
    assert store.last_slot() == previous and store.report("failed") is None
    store.initialize(Path("absent"))
    store.start("retry", "update", due)
    assert store.last_slot() == due
    store.initialize(Path("absent"))
    assert store.report("retry")["status"] == "interrupted" and store.last_slot() == due


@pytest.mark.parametrize("outcome", ["confirmed", "discarded", "aborted", "interrupted"])
def test_absence_advances_only_on_confirmed_publication(store, root, outcome):
    candidate = store.stage(1, {OTHER: DOC + "v2"}, missing={KEY: 1})
    assert not store.missing()
    if outcome == "discarded":
        store.discard(candidate)
    else:
        assert not store.missing()
        target = Repository(root / "snapshot.sqlite3")
        backup.export_database(store.path, target.path)
        assert not target.missing() and not target.maintenance("missingDraft")
        if outcome == "confirmed":
            store.activate(candidate, 1)
        elif outcome == "aborted":
            store.discard(candidate)
    store.initialize(SEED)
    assert store.missing() == ({KEY: 1} if outcome == "confirmed" else {})
    assert not store.maintenance("missingDraft")


@pytest.mark.parametrize("status", ["success", "failed", "cancelled", "interrupted"])
def test_metadata_refresh_failure_never_counts_as_verified_absence(store, root, status):
    store.start("scheduled", "update")
    store.refresh(1, sources={}, assets={}, missing={KEY: 1})
    assert not store.missing()
    if status != "interrupted":
        store.finish("scheduled", status, {})
    store.initialize(SEED)
    transferred = Repository(root / "transfer.sqlite3")
    backup.export_database(store.path, transferred.path)
    localize(transferred.path)
    transferred.initialize(Path("absent"))
    assert transferred.missing() == store.missing() == ({KEY: 1} if status == "success" else {})
    assert not store.maintenance("missingDraft")


def test_reappearance_resets_absence_across_rollback_and_import(store, root):
    asset = {"sha256": store.put_blob(b"before")}
    store.refresh(1, sources={KEY: {"missing": 1}}, assets={"image": asset}, links={KEY: ["image"]},
                  missing={KEY: 1})
    assert store.missing()[KEY] == 1
    store.set_missing({KEY: 0})
    candidate = store.stage(1, {KEY: DOC + "v2"}, sources={KEY: {"missing": 0}}, links={KEY: []})
    store.activate(candidate, 1)
    assert store.sources(1)[KEY]["missing"] == 1
    assert store.links(1)[KEY] == ["image"] and store.assets(1)["image"] == asset
    assert not store.links() and not store.assets()
    store.rollback()
    store.initialize(SEED)
    assert not store.missing()
    store.refresh(1, sources={}, assets={}, missing={KEY: store.missing().get(KEY, 0) + 1})
    assert store.missing() == {KEY: 1}


def test_one_observation_updates_both_revisions_and_durable_original_status(store, root):
    candidate = store.stage(1, {KEY: DOC + "v2"})
    store.activate(candidate, 1)
    before = store.head().epoch
    reasons = {candidate: {KEY: "新版本原件失效"}, 1: {OTHER: "旧版本原件失效"}}
    url = "https://www.vastarmor.com.cn/static/upload/manual.jpg"
    store.restrict_versions(reasons, withdrawn={url: True})
    assert store.head().epoch == before + 1
    store.restrict_versions(reasons, withdrawn={url: True})
    assert store.head().epoch == before + 1
    store.rollback()
    store.initialize(SEED)
    assert store.withdrawn() == {url}
    for version, expected in reasons.items():
        assert store.snapshot(version).restrictions == expected
    migrated = Repository(root / "export.sqlite3")
    backup.export_database(store.path, migrated.path)
    localize(migrated.path)
    migrated.initialize(Path("absent"))
    assert migrated.withdrawn() == {url}
    assert migrated.head().epoch == before + 3
    migrated.restrict_versions({1: {}}, withdrawn={url: False})
    assert migrated.head().epoch == before + 4
    migrated.rollback()
    migrated.initialize(Path("absent"))
    assert not migrated.withdrawn()
    assert migrated.snapshot().restrictions == reasons[candidate]
    assert store.withdrawn() == {url}


def test_original_state_without_cached_document_survives_unrelated_observations(store):
    a = "https://www.vastarmor.com.cn/static/upload/a.png"
    b = "https://www.vastarmor.com.cn/static/upload/b.png"
    store.restrict_versions({1: {}}, withdrawn={a: True})
    store.restrict_versions({}, withdrawn={b: True})
    store.restrict_versions({1: {KEY: "其他来源变更"}}, withdrawn={b: False})
    store.initialize(SEED)
    assert store.withdrawn() == {a}
    with pytest.raises(ValueError):
        store.restrict_versions({1: {OTHER: "原件变更"}, 999: {KEY: "错误版本"}}, withdrawn={a: False})
    assert OTHER not in store.snapshot().restrictions and store.withdrawn() == {a}


def test_interrupted_multi_version_observation_never_partially_commits(store, monkeypatch):
    from vastarmorai_service_manager.materials_sync import repository

    candidate = store.stage(1, {KEY: DOC + "v2"})
    store.activate(candidate, 1)
    before = store.head()
    seal = repository._seal
    touched = []

    def interrupt(db, version):
        touched.append(version)
        if version == 1:
            raise OSError("interrupted while sealing previous revision")
        seal(db, version)

    with monkeypatch.context() as patch:
        patch.setattr(repository, "_seal", interrupt)
        with pytest.raises(OSError):
            store.restrict_versions({candidate: {KEY: "失效"}, 1: {OTHER: "失效"}},
                                    withdrawn={"https://www.vastarmor.com.cn/image.png": True})
    assert touched == [candidate, 1]
    store.initialize(SEED)
    assert store.head() == before and not store.withdrawn()
    assert not store.snapshot().restrictions and not store.snapshot(1).restrictions


def test_retention_after_clock_correction_and_arbitrary_switch(store, root, monkeypatch):
    from vastarmorai_service_manager.materials_sync import repository

    # 前两次更新的时间完全相同，切换后系统时钟回拨。
    monkeypatch.setattr(repository, "_now", lambda: "2099-12-18T03:00:00+00:00")
    for version in (2, 3):
        store.activate(store.stage(version - 1, {KEY: DOC + str(version)}), version - 1)
    assert store.confirmed_versions() == (3, 2, 1)
    original = catalog.versions(store.path)["items"]
    revision = store.head().revision
    assert store.rollback(1) == 1
    assert catalog.versions(store.path)["items"] == original
    assert store.overview()["latestVersion"] == 3
    assert store.snapshot().documents[KEY] == DOC
    monkeypatch.setattr(repository, "_now", lambda: "2099-12-17T03:00:00+00:00")
    store.activate(store.stage(1, {OTHER: DOC + "4"}), 1)
    assert store.confirmed_versions() == (3, 4, 1)
    assert store.overview()["versionName"] == "2099-12-17-11-00-00"
    assert store.overview()["latestVersionName"] == "2099-12-18-11-00-00"
    assert backup.export_database(store.path, root / "all") == "materials-all-2099-12-18-11-00-00.sqlite3"
    assert backup.export_database(store.path, root / "one", version=4) == "materials-2099-12-17-11-00-00.sqlite3"
    assert store.snapshot().documents[KEY] == DOC
    assert store.snapshot(3).documents[KEY] == DOC + "3"
    assert store.head().revision != revision
    for version in (5, 6):
        store.activate(store.stage(version - 1, {KEY: DOC + str(version)}), version - 1)
    assert store.confirmed_versions() == (3, 6, 5)
    assert store.head().active == 6 and store.head().previous == 5
    with pytest.raises(RuntimeError):
        store.prepare_rollback(4)
    with pytest.raises(ValueError):
        store.snapshot(4)


def test_same_second_versions_keep_exact_order_and_separate_identity(store, root, monkeypatch):
    from vastarmorai_service_manager.materials_sync import repository

    # 同一秒内的微秒差异不能舍入，完全相同时才按内部序号倒序排列。
    stamps = ("2098-12-31T16:00:00.000002Z", "2099-01-01T00:00:00.000002+08:00", "2099-01-01T01:00:00.000001+09:00")
    for parent, stamp in enumerate(stamps, 1):
        monkeypatch.setattr(repository, "_now", lambda value=stamp: value)
        store.activate(store.stage(parent, {KEY: DOC + str(parent)}), parent)
    items = catalog.versions(store.path)["items"]
    assert [row["version"] for row in items] == [3, 2, 4]
    assert [row["createdAt"] for row in items] == [stamps[1], stamps[0], stamps[2]]
    assert {row["versionName"] for row in items} == {"2099-01-01-00-00-00"}
    assert store.overview()["latestVersion"] == 3
    assert store.rollback(2) == 2 and store.snapshot().documents[KEY] == DOC + "1"
    destination = root / "materials-2099-01-01-00-00-00.sqlite3"
    assert backup.export_database(store.path, destination, version=3) == destination.name
    with pytest.raises(FileExistsError):
        backup.export_database(store.path, destination, version=2)
    assert database.snapshot(destination).version == 3


@pytest.mark.parametrize("single", [False, True])
def test_export_never_writes_private_task_or_maintenance_bytes(store, root, single):
    from vastarmorai_service_manager.materials_sync import repository

    secret = "TEST_PRIVATE_UNRELATED_CONTENT"
    store.start(secret, "update")
    store.progress(secret, {"done": 3, "title": secret})
    store.finish(secret, "failed", {
        "complete": False, "counts": {"pages": 9, "assets": True, "bytes": secret, secret: 7},
        "external": {"complete": True, "pending": 4, "blocked": secret, "error": secret},
        "errors": [secret], "changes": [{"path": secret}], "versionName": secret,
    })
    with repository._writer(store.path) as db:
        repository._update_observations(db, "unrelatedFutureMetadata", {"data": secret})
    destination = root / "portable.sqlite3"
    backup.export_database(store.path, destination, version=1 if single else None)
    assert secret.encode() not in destination.read_bytes()
    with database.reader(destination) as db:
        assert not db.execute("SELECT 1 FROM maintenance WHERE name='unrelatedFutureMetadata'").fetchone()
        tasks = db.execute("SELECT id,kind,status,progress,report FROM tasks").fetchall()
    if single:
        assert tasks == []
    else:
        (ident, kind, status, progress, report), = tasks
        assert len(ident) == 32 and (kind, status, json.loads(progress)) == ("update", "failed", {})
        assert json.loads(report) == {"complete": False, "counts": {"pages": 9},
                                     "external": {"complete": True, "pending": 4}}
    assert store.report(secret)["report"]["errors"] == [secret]


def test_reports_preserve_version_names_across_pruning_and_export(store, root, monkeypatch):
    from vastarmorai_service_manager.materials_sync import repository

    seed = store.overview()["versionName"]
    store.start("legacy", "update")
    store.finish("legacy", "success", {"published": 1, "prunedVersions": [99]})
    assert store.report("legacy")["report"]["versionName"] == seed
    assert store.report("legacy")["report"]["prunedVersionNames"] == [None]
    monkeypatch.setattr(repository, "_now", lambda: "2099-01-01T00:01:02+08:00")
    store.start("update", "update")
    store.activate(store.stage(1, {}), 1, task="update", max_versions=1)
    store.start("next", "update")
    store.activate(store.stage(2, {}), 2, task="next", max_versions=1)
    backup.export_database(store.path, root / "export")
    copy = Repository(root / "export")
    for repo in (store, copy):
        assert repo.confirmed_versions() == (3,)
        latest, update, first = repo.history()["items"]
        if repo is copy:
            assert {latest["id"], update["id"], first["id"]}.isdisjoint({"next", "update", "legacy"})
        assert first["report"]["versionName"] == seed
        assert update["report"] == repo.report(update["id"])["report"]
        assert update["report"]["versionName"] == "2099-01-01-00-01-02"
        assert update["report"]["prunedVersionNames"] == [seed]
        assert latest["report"]["prunedVersionNames"] == ["2099-01-01-00-01-02"]


def test_lower_limit_waits_for_fresh_publication(store):
    for parent in range(1, 11):
        store.activate(store.stage(parent, {KEY: DOC + str(parent)}), parent, max_versions=10)
    assert store.confirmed_versions() == tuple(range(11, 1, -1))
    store.activate(store.prepare_rollback(3), 11, max_versions=1)
    store.initialize(SEED)
    assert store.confirmed_versions() == tuple(range(11, 1, -1))
    candidate = store.stage(3, {KEY: DOC + "12"})
    for invalid in (0, 11, True):
        with pytest.raises(ValueError):
            store.activate(candidate, 3, max_versions=invalid)
    store.activate(candidate, 3, max_versions=1)
    assert store.confirmed_versions() == (candidate,) and store.head().previous is None
    with pytest.raises(RuntimeError):
        store.prepare_rollback()


def test_stale_generation_or_safety_epoch_cannot_commit(store):
    store.activate(store.stage(1, {KEY: DOC + "2"}), 1)
    store.prepare_rollback(1)
    first = store.head()
    store.discard(1)
    store.prepare_rollback(1)
    second = store.head()
    assert first.operation < second.operation and first.epoch == second.epoch
    with pytest.raises(RuntimeError):
        store.activate(1, 2, generation=first.operation, expected_epoch=first.epoch)
    store.restrict({KEY: "重新核验"})
    with pytest.raises(RuntimeError):
        store.activate(1, 2, generation=second.operation, expected_epoch=second.epoch)
    assert store.head().active == 2 and store.confirmed_versions() == (2, 1)


@pytest.mark.parametrize("complete", [True, False])
def test_atomic_publication_and_crash_before_final_cleanup(store, complete):
    store.start("task", "update", "2026-12-18T03:00:00+08:00")
    candidate = store.stage(1, {KEY: DOC + "v2"}, missing={OTHER: 1})
    report = {"complete": complete, "counts": {"pages": 7}, "errors": [] if complete else ["timeout"]}
    with pytest.raises(RuntimeError):
        store.activate(candidate, 1, task="wrong", report=report, max_versions=1)
    assert store.head().active == 1 and not store.missing()
    assert store.report("task")["status"] == "running" and store.confirmed_versions() == (1,)
    store.activate(candidate, 1, task="task", report=report, max_versions=1)
    assert report["prunedVersions"] == [1] and report["published"] == candidate
    # Restart before the scheduler's finally block.
    store.initialize(SEED)
    assert store.confirmed_versions() == (candidate,)
    assert store.report("task")["report"] == report and store.report("task")["status"] == "success"
    assert store.last_slot() == "2026-12-18T03:00:00+08:00"
    assert store.missing() == ({OTHER: 1} if complete else {})
    store.finish("task", "failed", {"errors": ["late shutdown"]})
    assert store.report("task")["report"] == report and store.report("task")["status"] == "success"


def test_unique_identity_survives_move_and_ambiguous_keys_stay_distinct(store):
    source = {"identityKey": "product_detail:AH-TEST"}
    store.activate(store.stage(1, {KEY: DOC + "2"}, sources={KEY: source}), 1)
    identity = store.identities()[KEY]
    moved = "Products/moved.md"
    store.activate(store.stage(2, {KEY: None, moved: DOC}, sources={moved: source}), 2)
    assert store.identities()[moved] == identity == store.identities(2)[KEY]
    store.activate(store.stage(3, {OTHER: DOC + "4"}, sources={OTHER: source}), 3)
    assert len(set(store.identities().values())) == 2
    assert store.document(OTHER)["identityReview"] and store.document(moved)["identityReview"]
    before = store.identities()
    changed = {"identityKey": "product_detail:DIFFERENT", "identityReview": True}
    store.activate(store.stage(4, {OTHER: DOC + "5"}, sources={OTHER: changed}), 4)
    assert store.identities()[OTHER] != before[OTHER]
    assert store.identities()[moved] == identity
    store.initialize(SEED)
    assert store.document(OTHER)["identityReview"]


def test_archive_backfills_only_identical_pages_and_survives_export(store, root):
    page = b"<html>original</html>"
    digest = sha256(page).hexdigest()
    source = {"htmlSha256": digest, "checkedAt": "2026-12-18T03:00:00+08:00"}
    store.activate(store.stage(1, {KEY: DOC + "v2"}, sources={KEY: source}), 1)
    assert store.document(KEY)["htmlArchive"] == "digest"
    store.start("template", "update")
    other = store.put_blob(b"<html>new navigation</html>")
    store.refresh(2, sources={KEY: {"htmlSha256": other, "checkedAt": "2026-12-19T03:00:00+08:00"}}, assets={})
    store.finish("template", "success", {})
    assert store.sources()[KEY]["htmlSha256"] == digest
    assert store.sources()[KEY]["capturedAt"] == source["checkedAt"]
    assert store.document(KEY)["htmlArchive"] == "digest" and not store.has_blob(other)
    store.start("evidence", "update")
    assert store.put_blob(page) == digest
    candidate = store.stage(2, {OTHER: DOC + "v3"}, sources={OTHER: source})
    store.activate(candidate, 2, task="evidence", report={"complete": True})
    store.finish("evidence", "success", {})
    assert store.document(KEY, version=2)["htmlArchive"] == "stored"
    with database.reader(store.path) as db:
        assert db.execute("SELECT count(*),count(DISTINCT digest) FROM source_pages").fetchone() == (3, 1)
    archive = Repository(root / "archive.sqlite3")
    backup.export_database(store.path, archive.path, version=2, revision=store.head().revision)
    localize(archive.path)
    archive.initialize(SEED)
    assert archive.has_blob(digest) and archive.document(KEY)["htmlArchive"] == "stored"
    with database.reader(archive.path) as db:
        assert db.execute("SELECT data FROM blobs").fetchone() == (page,)


def test_observation_without_version_survives_restart_once(store):
    store.start("first", "update")
    store.refresh(1, sources={}, assets={}, missing={KEY: 1})
    store.finish("first", "success", {"complete": True})
    store.initialize(SEED)
    assert store.missing() == {KEY: 1} and store.confirmed_versions() == (1,)
    with pytest.raises(RuntimeError):
        store.finish("first", "success", {"complete": True})
    store.start("partial", "update")
    store.refresh(1, sources={}, assets={}, missing={KEY: 2})
    store.finish("partial", "success", {"complete": False})
    assert store.missing() == {KEY: 1}
    store.start("second", "update")
    candidate = store.stage(1, {KEY: None}, missing={KEY: 2})
    store.activate(candidate, 1, task="second", report={"complete": True})
    store.initialize(SEED)
    assert store.missing_by_identity() == {store.identities(1)[KEY]: 2}
    assert not store.missing()
    assert KEY not in store.snapshot().documents


def test_absence_tracks_identity_across_moves_reuse_and_retention(store):
    alpha = {"identityKey": "product_detail:AH-ALPHA"}
    beta = {"identityKey": "product_detail:AH-BETA"}
    store.activate(store.stage(1, {KEY: DOC + "alpha"}, sources={KEY: alpha}), 1)
    first = store.identities()[KEY]
    store.refresh(2, sources={}, assets={}, missing={first: 1})
    assert store.maintenance("missing") == {first: 1}
    moved = "Products/moved.md"
    store.activate(store.stage(2, {KEY: DOC + "beta", moved: DOC + "alpha"},
                               sources={KEY: beta, moved: alpha}), 2)
    second = store.identities()[KEY]
    assert store.identities()[moved] == first != second
    assert store.missing() == {moved: 1}
    store.set_missing({second: 1})
    store.rollback(2)
    store.initialize(SEED)
    assert store.missing() == {KEY: 1}
    store.set_missing({first: 0})
    assert not store.missing() and store.missing_by_identity() == {second: 1}
    store.rollback(3)
    assert store.missing() == {KEY: 1}
    store.activate(store.stage(3, {KEY: None}, missing={second: 2}), 3, max_versions=1)
    assert not store.missing_by_identity()


def test_unidentified_official_documents_are_pending_review_and_manual_records_stay_independent(store):
    manual = DOC.replace("www.vastarmor.com.cn", "mp.weixin.qq.com")
    store.activate(store.stage(1, {KEY: manual, OTHER: manual}), 1)
    assert not store.document(KEY)["identityReview"] and not store.document(OTHER)["identityReview"]
    before = store.identities()
    assert before[KEY] != before[OTHER]
    store.activate(store.stage(2, {KEY: manual + " updated", OTHER: DOC}), 2)
    assert store.identities()[KEY] == before[KEY]
    assert store.identities()[OTHER] != before[OTHER]
    assert store.document(OTHER)["identityReview"]
    unknown = store.identities()[OTHER]
    store.activate(store.stage(3, {OTHER: DOC + " changed"}), 3)
    assert store.identities()[OTHER] != unknown and store.document(OTHER)["identityReview"]


def test_invalid_observation_identity_never_creates_a_draft(store):
    with pytest.raises(ValueError, match="身份"):
        store.stage(1, {KEY: DOC + " changed"}, missing={"0" * 32: 1})
    assert not store.missing_by_identity() and store.head().pending is None
    assert not store.maintenance("missingDraft")


def test_retained_identity_conflict_survives_a_branch_export_and_restart(store, root):
    from vastarmorai_mcp_materials.database_index import build_snapshot

    product = DOC.replace("型号：AH-TEST", "产品编号：AH-TEST")
    original = "https://www.vastarmor.com.cn/vga/"
    first = product.replace(original, original + "first/")
    second = product.replace(original, original + "second/")
    driver = "Products/derived.md"
    dependent = DOC.replace("product_detail", "about").replace(original, original + "derived/")
    sources = {driver: {"dependencies": [original + "first/"]}}
    both = store.stage(1, {KEY: first, OTHER: second, driver: dependent}, sources=sources)
    store.activate(both, 1)
    assert store.identities()[KEY] != store.identities()[OTHER]
    assert set(store.snapshot().restrictions) == {KEY, OTHER, driver}
    assert all(store.sources()[path]["identityReview"] for path in (KEY, OTHER))

    # The parent does not contain either SKU. Retained evidence still prevents
    # choosing a business identity solely by its current URL.
    store.rollback(1)
    branch = store.stage(1, {KEY: first, driver: dependent}, sources=sources)
    assert set(store.snapshot(branch).restrictions) == {KEY, driver}
    assert store.sources(branch)[KEY]["identityReview"]
    store.activate(branch, 1, max_versions=1)
    store.initialize(SEED)
    exported = Repository(root / "selected.sqlite3")
    backup.export_database(store.path, exported.path, version=branch, revision=store.head().revision)
    localize(exported.path)
    exported.initialize(Path("absent"))
    assert exported.snapshot().restrictions == store.snapshot().restrictions
    assert exported.document(KEY)["identityReview"]
    docs = {doc.relative_path: doc for doc in build_snapshot(exported.snapshot()).documents}
    assert all(not docs[path].body for path in (KEY, driver))
    assert docs[OTHER].body


def test_membership_narrowing_is_atomic_with_other_withdrawals(store):
    article = "SocialMedia/ProductReviews/001.md"
    raw = """+++
title = "评测"
section = "SocialMedia"
source_url = "https://mp.weixin.qq.com/s/abc"
wechat_categories = ["SocialMedia", "ServiceSupport"]
related_urls = ["album-a", "album-b"]
source_status = "body_verified"
page_type = "product_review_entry"
+++

原文
"""
    narrow = raw.replace(', "ServiceSupport"', '').replace(', "album-b"', '')
    v2 = store.stage(1, {article: raw})
    store.activate(v2, parent=1)
    v3 = store.stage(v2, {KEY: DOC.replace("产品甲", "产品乙")})
    store.activate(v3, parent=v2)
    before = store.head()
    for invalid in (narrow.replace("原文", "新文"), narrow.replace("album-a", "album-c"),
                    narrow.replace('["SocialMedia"]', "[]")):
        with pytest.raises(ValueError):
            store.restrict_versions({v3: {OTHER: "已撤回"}}, memberships={
                v2: {article: (raw, narrow)}, v3: {article: (raw, invalid)}})
        assert store.head() == before and OTHER not in store.snapshot().restrictions
        assert database.snapshot(store.path, v2).documents[article] == raw
    store.restrict_versions({v3: {OTHER: "已撤回"}}, memberships={
        version: {article: (raw, narrow)} for version in (v2, v3)})
    assert store.head().epoch == before.epoch + 1 and OTHER in store.snapshot().restrictions
    assert store.snapshot().documents[article] == narrow
    assert store.rollback() == v2
    assert store.snapshot().documents[article] == narrow


def test_wechat_identity_survives_rollback_recollection_and_share_card(store):
    article = "SocialMedia/ProductReviews/001.md"
    original = "https://mp.weixin.qq.com/s?__biz=ABC%3D%3D&mid=21&idx=1&sn=" + "a" * 32
    raw = f"""+++
title = "评测"
section = "SocialMedia"
source_url = "{original}&chksm=abc#rd"
content_source_url = "https://example.org/article"
source_status = "body_verified"
verified_at = "2026-11-20"
page_type = "product_review_entry"
+++

原刊
"""
    v2 = store.stage(1, {article: raw})
    store.activate(v2, parent=1)
    identity = store.identities()[article]
    assert store.rollback() == 1
    current = raw.replace("&chksm=abc#rd", "").replace('content_source_url = "https://example.org/article"', '')
    updated = "SocialMedia/ProductReviews/rediscovered.md"
    v3 = store.stage(1, {updated: current}, sources={updated: {"wechatIdentity": "ABC==|21|1|" + "a" * 32}})
    store.activate(v3, parent=1)
    assert store.identities()[updated] == identity
    v4 = store.stage(v3, {article: raw})
    store.activate(v4, parent=v3)
    assert store.identities()[article] != store.identities()[updated]
    assert store.document(article)["identityReview"] and store.document(updated)["identityReview"]


@pytest.mark.parametrize("stage", ["new_task", "new_candidate"])
def test_startup_cannot_reap_concurrent_work(store, monkeypatch, tmp_path, stage):
    from vastarmorai_service_manager.materials_sync import repository

    writer = repository._writer

    def interleave(path):
        monkeypatch.setattr(repository, "_writer", writer)
        if stage == "new_task":
            store.start("live", "update")
        else:
            store.stage(1, {})
        return writer(path)

    monkeypatch.setattr(repository, "_writer", interleave)
    with pytest.raises(ValueError, match="启动检查"):
        store.initialize(tmp_path)
    if stage == "new_task":
        assert store.report("live")["status"] == "running"
    else:
        assert store.head().pending is not None
        with pytest.raises(RuntimeError, match="待发布"):
            store.start("foreign", "check")
