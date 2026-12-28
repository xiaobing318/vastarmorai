"""Startup admits only the current native format. Rejected files stay untouched."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import migration, ownership
from vastarmorai_service_manager.materials_sync.repository import Repository


_UID = "b" * 32
_NONCE = "a" * 32


def _create(path, *, version=3, app=database.APPLICATION_ID, wal=False):
    with closing(sqlite3.connect(path)) as db, db:
        if wal:
            db.execute("PRAGMA journal_mode=WAL")
        db.execute(f"PRAGMA application_id={app}")
        db.execute(f"PRAGMA user_version={version}")
        db.execute("CREATE TABLE publication(id INTEGER PRIMARY KEY, uuid TEXT)")
        db.execute("INSERT INTO publication VALUES (1,?)", (_UID,))
        db.execute("CREATE TABLE originals(value BLOB)")
        db.execute("INSERT INTO originals VALUES (?)", (b"original",))


def _register(path, *, owned=True, stale=False):
    identity = ownership.identity(path)
    if stale:
        identity["inode"] += 1
    state.write_json(path.with_suffix(".registration.json"), {
        **identity, "uuid": _UID, "owned": owned, "lastSlot": "2026-12-17T03:00:00+08:00",
    })


def _snapshot(directory):
    return {
        item.name: (item.lstat().st_ino, item.lstat().st_mtime_ns,
                    os.readlink(item) if item.is_symlink() else item.read_bytes())
        for item in directory.iterdir()
    }


def _no_sqlite(*args, **kwargs):
    pytest.fail("SQLite opened before native file checks")


def _reject(path, monkeypatch):
    before = _snapshot(path.parent)
    monkeypatch.setattr(sqlite3, "connect", _no_sqlite)
    with pytest.raises(ValueError):
        migration.check_current(path)
    with pytest.raises(ValueError):
        Repository(path).initialize(path.parent / "missing")
    assert _snapshot(path.parent) == before


def test_missing_database_needs_no_directory_or_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", _no_sqlite)
    migration.check_current(tmp_path / "missing" / "materials.sqlite3")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("registered", [False, True])
def test_current_format_without_a_journal_needs_only_a_readonly_header(tmp_path, monkeypatch, registered):
    assert database.FORMAT == 3
    path = tmp_path / "materials.sqlite3"
    _create(path)
    if registered:
        _register(path)
    before = _snapshot(tmp_path)
    monkeypatch.setattr(sqlite3, "connect", _no_sqlite)
    migration.check_current(path)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("version", [0, 1, 2, 4, 999])
@pytest.mark.parametrize("registered", [False, True])
def test_other_formats_cannot_be_migrated_even_with_registration(tmp_path, monkeypatch, version, registered):
    path = tmp_path / "materials.sqlite3"
    _create(path, version=version)
    if registered:
        _register(path)
    _reject(path, monkeypatch)


@pytest.mark.parametrize("damage", ["magic", "empty", "short", "application", "wal", "write-mode", "read-mode"])
def test_unrecognized_header_does_not_create_sidecars(tmp_path, monkeypatch, damage):
    path = tmp_path / "materials.sqlite3"
    _create(path, app=123 if damage == "application" else database.APPLICATION_ID, wal=damage == "wal")
    if damage in ("short", "empty"):
        path.write_bytes(path.read_bytes()[:72 if damage == "short" else 0])
    if damage in ("magic", "write-mode", "read-mode"):
        with path.open("r+b") as stream:
            stream.seek({"magic": 0, "write-mode": 18, "read-mode": 19}[damage])
            stream.write(b"\x02")
    _reject(path, monkeypatch)


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("obstacle", [
    "materials.migration.json", ".materials.migration.json.unfinished.tmp",
    f"materials.v1-{_NONCE}.sqlite3", f".materials.v2-{_NONCE}.sqlite3",
    ".materials.v2-unrecognized.sqlite3-journal", "materials.sqlite3-wal", "materials.sqlite3-shm",
    "materials.sqlite3-journal",
])
def test_legacy_artifacts_and_unknown_sidecars_are_preserved(tmp_path, monkeypatch, exists, obstacle):
    path = tmp_path / "materials.sqlite3"
    if exists:
        _create(path)
    (tmp_path / obstacle).write_bytes(b"unclaimed")
    _reject(path, monkeypatch)


@pytest.mark.parametrize("artifact", ["materials.migration.json", ".materials.v2-stage.sqlite3",
                                      "materials.sqlite3-journal", "materials.sqlite3-wal"])
def test_dangling_link_cannot_hide_an_unfinished_operation(tmp_path, monkeypatch, artifact):
    try:
        (tmp_path / artifact).symlink_to(tmp_path / "missing")
    except OSError as exc:
        pytest.skip(f"symlink unavailable: {exc}")
    _reject(tmp_path / "materials.sqlite3", monkeypatch)


def test_missing_registered_file_is_not_reseeded(tmp_path, monkeypatch):
    path = tmp_path / "materials.sqlite3"
    _create(path)
    _register(path)
    path.unlink()
    _reject(path, monkeypatch)


def _interrupt_write(path: Path):
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE originals SET value=zeroblob(100000)")
db.execute("INSERT INTO originals VALUES(zeroblob(100000))")
os._exit(0)
""", str(path)], check=True, timeout=15)
    journal = path.with_name(path.name + "-journal")
    assert journal.stat().st_size > 512
    return journal


@pytest.mark.parametrize("reason", ["unregistered", "stale", "legacy", "migration", "foreign"])
def test_hot_journal_needs_registered_current_database(tmp_path, monkeypatch, reason):
    path = tmp_path / "materials.sqlite3"
    _create(path, version=2 if reason == "legacy" else 3, app=123 if reason == "foreign" else database.APPLICATION_ID)
    if reason != "unregistered":
        _register(path, stale=reason == "stale")
    _interrupt_write(path)
    if reason == "migration":
        state.write_json(path.with_suffix(".migration.json"), {"phase": "ready"})
    _reject(path, monkeypatch)


@pytest.mark.parametrize("owned", [True, False])
def test_registered_hot_journal_recovers_without_altering_registration(tmp_path, owned):
    path = tmp_path / "资料库 3.sqlite3"
    _create(path)
    _register(path, owned=owned)
    original = path.read_bytes()
    marker = ownership.registration(path)
    journal = _interrupt_write(path)
    assert path.read_bytes() != original
    migration.check_current(path)
    assert not journal.exists()
    assert path.read_bytes() == original
    assert ownership.registration(path) == marker and ownership.registered(path, marker)
    with database.reader(path) as db:
        assert db.execute("SELECT value FROM originals").fetchall() == [(b"original",)]
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
