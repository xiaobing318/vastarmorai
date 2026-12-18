"""Real v1 layout, rejected imports and both sides of the migration cutover."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import migration, ownership, repository


_KEY = "Products/sample.md"
_DOC = """+++
title = "样例"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 样例

- 产品编号：AH-TEST
"""
_UID = "a" * 32
_SLOT = "2026-12-17T03:00:00+08:00"
_DATA = b"original"
_HASH = sha256(_DATA).hexdigest()


@pytest.fixture
def old():
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "materials.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(f"PRAGMA application_id={database.APPLICATION_ID}")
            db.execute("PRAGMA user_version=1")
            db.executescript(migration._V1)
            db.execute("INSERT INTO blobs VALUES(?,?)", (_HASH, _DATA))
            for version in (1, 3, 5):
                db.execute("INSERT INTO versions(id,created) VALUES(?,?)", (version, f"2026-12-1{version}T00:00:00Z"))
                db.execute("INSERT INTO documents VALUES(?,?,?,'{}',?,'Products','样例',"
                           "'https://www.vastarmor.com.cn/vga/','body_verified','2026-12-17')",
                           (version, _KEY, _DOC + str(version), "失效" if version == 1 else ""))
                db.execute("INSERT INTO assets VALUES(?,'img',?,?)", (version, _HASH, json.dumps({"sha256": _HASH})))
                db.execute("INSERT INTO links VALUES(?,?,0,'img')", (version, _KEY))
                db.execute("UPDATE versions SET digest=? WHERE id=?",
                           (repository._version_digest(db, version, legacy=True), version))
            db.execute("INSERT INTO maintenance VALUES('missing',?)", (json.dumps({_KEY: 1}),))
            db.execute("INSERT INTO maintenance VALUES('missingDraft',?)",
                       (json.dumps({"candidate": 5, "changes": {_KEY: 2}}),))
            db.execute("INSERT INTO publication VALUES(1,?,3,1,5,7,?)", (_UID, repository._seed_digest(db)))
            db.execute("INSERT INTO tasks VALUES('job','update','2026-12-16',NULL,'running','{}','{}')")
            db.execute("INSERT INTO vectors VALUES('old','bad',?)", (b"discard this derived value",))
        yield repository.Repository(path)


def _register(old):
    state.write_json(old.path.with_suffix(".registration.json"),
                     {**ownership.identity(old.path), "uuid": _UID, "owned": True,
                      "reservation": {"task": "job", "slot": _SLOT}})


@pytest.mark.parametrize("mode", ["candidate", "provisional", "rollback"])
def test_legacy_cutover(old, mode, caplog):
    if mode != "candidate":
        with closing(sqlite3.connect(old.path)) as db, db:
            target = 5 if mode == "provisional" else 1
            db.execute("INSERT INTO maintenance VALUES('unconfirmed',?)",
                       (json.dumps({"version": target, "parent": 3, "previous": 1}),))
            db.execute("UPDATE publication SET active=?,previous=3,pending=NULL", (target,))
    original = old.path.read_bytes()
    old.initialize(Path("absent"))
    assert "嵌入索引格式异常" in caplog.text
    assert not ownership.is_owned(old.path)
    assert old.head() == database.Head(3, 1, None, 7, _UID)
    assert old.snapshot().documents == {_KEY: _DOC + "3"}
    assert old.snapshot(1).restrictions == {_KEY: "失效"}
    assert old.report("job")["status"] == "interrupted"
    assert old.missing() == {_KEY: 1} and not old.maintenance("missingDraft")
    assert old.maintenance("missing") == {old.identities()[_KEY]: 1}
    assert not old.maintenance("unconfirmed") and old.has_blob(_HASH)
    assert b"discard this derived value" not in old.path.read_bytes()
    with database.reader(old.path) as db:
        assert db.execute("SELECT id FROM versions ORDER BY id").fetchall() == [(1,), (3,)]
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name='vectors'").fetchone()
        assert db.execute("SELECT count(*) FROM identities").fetchone() == (2,)
    old.initialize(Path("absent"))
    backup, = old.path.parent.glob("materials.v1-*.sqlite3")
    assert backup.read_bytes() == original
    assert old.stage(3, {_KEY: _DOC + "new"}) > 5


@pytest.mark.parametrize("damage", [
    "UPDATE documents SET raw='bad'",
    "UPDATE maintenance SET content='{}' WHERE name='missing'",
    "UPDATE blobs SET data=X'1234'",
    "DELETE FROM blobs",
    "UPDATE publication SET previous=NULL",
    "DELETE FROM sqlite_sequence",
    "UPDATE versions SET created='2026-12-17'",
    "CREATE TRIGGER unexpected AFTER INSERT ON tasks BEGIN SELECT 1; END",
    "PRAGMA application_id=123",
])
def test_legacy_damage_is_not_excused_by_bad_vectors(old, damage):
    with closing(sqlite3.connect(old.path)) as db, db:
        if "previous=NULL" in damage:
            db.execute("INSERT INTO maintenance VALUES('unconfirmed','{}')")
        db.execute(damage)
    original = old.path.read_bytes()
    with pytest.raises(ValueError):
        old.initialize(Path("absent"))
    assert list(old.path.parent.iterdir()) == [old.path] and old.path.read_bytes() == original


def test_no_space_never_modifies_the_source(old, monkeypatch):
    original = old.path.read_bytes()
    usage = migration.shutil.disk_usage(old.path.parent)._replace(free=1)
    monkeypatch.setattr(migration.shutil, "disk_usage", lambda directory: usage)
    with pytest.raises(OSError, match="空间不足"):
        old.initialize(Path("absent"))
    assert list(old.path.parent.iterdir()) == [old.path] and old.path.read_bytes() == original


def test_no_space_for_the_stage_marker(old, monkeypatch):
    original = old.path.read_bytes()

    def fail(*args):
        raise OSError("no space")

    monkeypatch.setattr(state, "write_json", fail)
    with pytest.raises(OSError, match="no space"):
        old.initialize(Path("absent"))
    assert list(old.path.parent.iterdir()) == [old.path] and old.path.read_bytes() == original


def test_registered_hot_journal_is_recovered_before_backup(old):
    _register(old)
    original = old.path.read_bytes()
    subprocess.run([sys.executable, "-B", "-c", """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE documents SET raw='bad'")
db.execute("INSERT INTO blobs VALUES('orphan',zeroblob(100000))")
os._exit(0)
""", str(old.path)], check=True, timeout=15)
    assert old.path.with_name(old.path.name + "-journal").exists()
    old.initialize(Path("absent"))
    assert ownership.is_owned(old.path) and old.last_slot() == _SLOT
    backup, = old.path.parent.glob("materials.v1-*.sqlite3")
    assert backup.read_bytes() == original


@pytest.mark.parametrize("point", ["copying", "ready", "installed", "registered"])
def test_recover_files_registration_and_slot(old, point, monkeypatch):
    _register(old)
    original = old.path.read_bytes()
    stage = old.path.with_suffix(".migration.json")
    persist = state.write_json

    def stop(*args):
        raise OSError("interrupted")

    def cutover(path, data):
        if path.name.endswith(".registration.json"):
            if point == "registered":
                persist(path, data)
            stop()
        persist(path, data)

    with monkeypatch.context() as patch:
        if point == "copying":
            patch.setattr(migration, "_convert", stop)
        elif point == "ready":
            patch.setattr(migration, "_resume", lambda *args, **kwargs: stop())
        else:
            patch.setattr(state, "write_json", cutover)
        with pytest.raises(OSError, match="interrupted"):
            old.initialize(Path("absent"))
    assert stage.exists()
    if point in ("copying", "ready"):
        assert old.path.read_bytes() == original
    old.initialize(Path("absent"))
    assert ownership.is_owned(old.path) and old.last_slot() == _SLOT
    backup, = old.path.parent.glob("materials.v1-*.sqlite3")
    assert backup.read_bytes() == original and not stage.exists()
    assert len(list(old.path.parent.iterdir())) == 3


@pytest.mark.parametrize("file", ["source", "target", "backup"])
def test_recovery_does_not_overwrite_substitutions(old, file, monkeypatch):
    def stop(*args, **kwargs):
        raise OSError("stop before swap")

    with monkeypatch.context() as patch:
        patch.setattr(migration, "_resume", stop)
        with pytest.raises(OSError, match="stop before swap"):
            old.initialize(Path("absent"))
    phase = state.read_json(old.path.with_suffix(".migration.json"))
    backup, target = migration._files(old.path, phase["nonce"])
    changed = {"source": old.path, "backup": backup, "target": target}[file]
    changed.write_bytes(b"new external content")
    original = old.path.read_bytes()
    with pytest.raises(ValueError):
        old.initialize(Path("absent"))
    assert old.path.read_bytes() == original and changed.read_bytes() == b"new external content"


@pytest.mark.parametrize("replacement", ["AH-UNRELATED", ""])
def test_legacy_absence_cannot_cross_ambiguous_or_unknown_identities(old, replacement):
    with closing(sqlite3.connect(old.path)) as db, db:
        db.execute("UPDATE documents SET raw=replace(raw,'AH-TEST',?) WHERE version=3", (replacement,))
        db.execute("UPDATE versions SET digest=? WHERE id=3", (repository._version_digest(db, 3, legacy=True),))
    original = old.path.read_bytes()
    old.initialize(Path("absent"))
    assert not old.missing_by_identity()
    assert old.identities(1)[_KEY] != old.identities(3)[_KEY]
    assert old.document(_KEY)["identityReview"] is (not replacement)
    backup, = old.path.parent.glob("materials.v1-*.sqlite3")
    assert backup.read_bytes() == original


def test_duplicate_legacy_skus_block_all_applicable_evidence_before_serving(old):
    from vastarmorai_mcp_materials.database_index import build_snapshot

    duplicate = "Products/duplicate.md"
    with closing(sqlite3.connect(old.path)) as db, db:
        url = "https://www.vastarmor.com.cn/vga/other/"
        db.execute("INSERT INTO documents VALUES(3,?,?,'{}','','Products','样例',?,'body_verified','2026-12-17')",
                   (duplicate, _DOC.replace("/vga/", "/vga/other/"), url))
        db.execute("UPDATE versions SET digest=? WHERE id=3", (repository._version_digest(db, 3, legacy=True),))
    original = old.path.read_bytes()
    old.initialize(Path("absent"))
    assert set(old.snapshot().restrictions) == {_KEY, duplicate}
    assert all(not doc.body for doc in build_snapshot(old.snapshot()).documents)
    assert all(old.sources()[path]["identityReview"] for path in (_KEY, duplicate))
    assert not old.missing_by_identity()
    old.rollback(1)
    old.initialize(Path("absent"))
    assert old.document(_KEY)["identityReview"] and old.snapshot().restrictions[_KEY] == "失效"
    backup, = old.path.parent.glob("materials.v1-*.sqlite3")
    assert backup.read_bytes() == original
