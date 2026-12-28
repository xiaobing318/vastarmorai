"""Exercise both portable formats on disk, including failures after inner seals are rebuilt."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from tests.test_knowledge_files import _pdf
from tests.test_knowledge_frames import _load
from tests.test_knowledge_intake import queue
from tests.test_knowledge_reapply import FAST, FULL, SHORT, _pair, _review
from tests.test_knowledge_store import _DOC, _ID, _KEY, _Publisher, _publish, repo
from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_service_manager import __version__
from vastarmorai_service_manager.materials_sync import (
    backup, knowledge_frames, knowledge_store, knowledge_worker, portable, repository, review_ledger,
)
from vastarmorai_service_manager.materials_sync.schema import encode, fingerprint, writer


_GUIDE = "留在原机的私有审核指引-735"
_DRAFT = "未发布的候选版本-483"
_RECEIPT = "ed1fc0" * 5 + "ec"
_ASSET = "https://www.vastarmor.com.cn/issued.png"
_ORIGINAL = b"only the attachment of the published edition"


def _export(repo, folder, version=None):
    folder.mkdir()
    path = folder / "materials.sqlite3"
    backup.export_database(repo.path, path, version=version, revision=repo.head().revision)
    return path


def _guide(repo):
    head = repo.head()
    op = str(uuid4())
    body = dict(operationId=op, sheetId="official-" + "4" * 64, version=head.active,
                revision=head.revision, epoch=head.epoch, snapshot="b" * 64, seq=0, last=True,
                items=[dict(itemId="example", choice="guide", guide=_GUIDE)])
    rows = {"example": ({"choices": ["guide"]}, None)}
    with patch.object(review_ledger.sheets, "checked", return_value=({}, rows)):
        assert review_ledger.stage(SimpleNamespace(repository=repo), "private-session", body)["state"] == "staged"
    return op


def _history(repo):
    """Both issued and unissued numbers above the selected version must stay reserved."""
    data = dict(sha256=repo.put_blob(_ORIGINAL), size=len(_ORIGINAL), mime="image/png")
    repo.start("private-operation", "update")
    assert repo.stage(1, {_KEY: _DOC + "第二版\n"}, assets={_ASSET: data}, links={_KEY: [_ASSET]}) == 2
    repo.activate(2, 1, task="private-operation", receipt=_RECEIPT, report={"counts": {"pages": 3}})
    assert repo.stage(2, {_KEY: _DOC + "第三版\n"}) == 3
    repo.activate(3, 2)
    repo.rollback(2)
    repo.discard(repo.stage(2, {_KEY: _DOC + _DRAFT}))
    op = _guide(repo)
    assert repo.stage(2, {_KEY: _DOC + _DRAFT}) == 5
    return op


@pytest.fixture(scope="module")
def archives():
    """Only read these two fixtures. Every mutation gets its own file and directory."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        seed = root / "seed"
        (seed / _KEY).parent.mkdir(parents=True)
        (seed / _KEY).write_text(_DOC, encoding="utf-8")
        repo = repository.Repository(root / "user/materials.sqlite3")
        repo.initialize(seed)
        _history(repo)
        yield repo, {False: _export(repo, root / "all"), True: _export(repo, root / "single", 3)}


def _copy(archives, tmp_path, single=False):
    _, paths = archives
    return shutil.copyfile(paths[single], tmp_path / "materials.sqlite3")


def _reseal(db):
    for version, in db.execute("SELECT id FROM versions").fetchall():
        repository._seal(db, version)
    db.execute("UPDATE publication SET seed_digest=?", (repository._seed_digest(db),))
    kind, = db.execute("SELECT kind FROM transfer_manifest").fetchone()
    db.execute("UPDATE transfer_manifest SET digest=?", (portable._manifest(db, kind),))


def _reject(path):
    """Even a caller presenting the exact digest of this damaged file cannot localize it."""
    before = {f.name: f.read_bytes() for f in path.parent.iterdir()}
    with pytest.raises(ValueError):
        portable.inspect_file(path)
    with pytest.raises(ValueError):
        portable.prepare_import(path, None, sha256=fingerprint(before[path.name]))
    assert {f.name: f.read_bytes() for f in path.parent.iterdir()} == before


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("phase", ["preflight", "staging"])
def test_same_format_different_application_release_is_rejected(archives, tmp_path, monkeypatch, single, phase):
    path = _copy(archives, tmp_path, single)
    with database.reader(path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
    transfer = portable.inspect_file(path)
    before = path.read_bytes()
    # Simulate an importer at another release with the exact same SQLite schema.
    monkeypatch.setattr(portable, "__version__", __version__ + ".post1")
    with pytest.raises(ValueError, match="程序版本"):
        if phase == "preflight":
            portable.inspect_file(path)
        else:
            portable.prepare_import(path, None, sha256=transfer.sha256)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("single", [True, False])
def test_changing_the_producer_label_cannot_reuse_a_different_release_manifest(
        archives, tmp_path, monkeypatch, single):
    path = _copy(archives, tmp_path, single)
    with writer(path) as db:
        assert db.execute("SELECT producer FROM transfer_manifest").fetchall() == [(__version__,)]
        monkeypatch.setattr(portable, "__version__", __version__ + ".post1")
        db.execute("UPDATE transfer_manifest SET producer=?", (portable.__version__,))
    with pytest.raises(ValueError, match="摘要不匹配"):
        portable.inspect_file(path)


@pytest.mark.parametrize("single", [True, False])
def test_format_three_without_a_producer_is_not_upgraded(archives, tmp_path, single):
    path = _copy(archives, tmp_path, single)
    with writer(path) as db:
        db.execute("ALTER TABLE transfer_manifest DROP COLUMN producer")
    _reject(path)


@pytest.mark.parametrize("single", [True, False])
def test_rollback_then_pending_edit_preserves_issued_numbers_without_private_receipts(repo, tmp_path, single):
    op = _history(repo)
    before = repo.path.read_bytes()
    path = _export(repo, tmp_path / "交付", 3 if single else None)
    sealed = path.read_bytes()
    transfer = portable.inspect_file(path)
    assert transfer.complete is not single and transfer.sha256 == fingerprint(sealed)
    assert transfer.versions == ((3,) if single else (1, 2, 3))
    assert transfer.active == (3 if single else 2)
    assert transfer.size == len(sealed) and transfer.uuid != repo.head().uuid
    assert repo.path.read_bytes() == before and repo.head().pending == 5
    for secret in (_RECEIPT, op, _GUIDE, _DRAFT, "private-session", "private-operation"):
        assert secret.encode() in before and secret.encode() not in sealed
    with database.reader(path) as db:
        assert database.read_head(db).previous == (None if single else 3)
        assert db.execute("SELECT seq FROM sqlite_sequence WHERE name='versions'").fetchall() == [(5,)]
        assert not db.execute("SELECT 1 FROM review_operations UNION ALL SELECT 1 FROM review_chunks").fetchall()
        assert db.execute("SELECT count(*) FROM tasks").fetchone() == (int(not single),)
    restored = repository.Repository(path)
    with pytest.raises(ValueError, match="导出文件"):
        restored.initialize(tmp_path / "unused")
    assert path.read_bytes() == sealed and list(path.parent.iterdir()) == [path]
    uid = portable.prepare_import(path, None, sha256=transfer.sha256)
    assert uid not in (transfer.uuid, repo.head().uuid)
    with pytest.raises(ValueError):
        portable.inspect_file(path)
    with pytest.raises(ValueError):
        portable.inspect_file(repo.path)
    restored.initialize(tmp_path / "unused")
    current = restored.head()
    assert current.uuid == uid and current.active == transfer.active and current.pending is None
    assert restored.stage(current.active, {}) == 6


@pytest.mark.parametrize("change", ["active", "epoch", "version", "sequence", "history", "scope"])
def test_manifest_covers_an_otherwise_consistent_publication(archives, tmp_path, change):
    path = _copy(archives, tmp_path)
    with writer(path) as db:
        if change == "version":
            db.execute("UPDATE documents SET raw=raw||'changed' WHERE version=1")
            repository._seal(db, 1)
        else:
            db.execute({
                "active": "UPDATE publication SET active=1",
                "epoch": "UPDATE publication SET epoch=epoch+1",
                "sequence": "UPDATE sqlite_sequence SET seq=seq+10 WHERE name='versions'",
                "history": """UPDATE tasks SET report='{"complete":true}'""",
                "scope": "UPDATE transfer_manifest SET kind='single'",
            }[change])
        repository._validate(db, full=True)
    _reject(path)


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("change", [
    "orphan", "unlinked", "unknown_table", "operation", "receipt", "private_review", "guide", "reused_number",
    "duplicate_metadata", "audit_shape",
])
def test_fresh_seals_are_insufficient_for_unreleased_or_unrelated_rows(archives, tmp_path, single, change):
    repo, _ = archives
    path = _copy(archives, tmp_path, single)
    with writer(path) as db:
        if change in ("orphan", "unlinked"):
            payload = _GUIDE.encode()
            digest = fingerprint(payload)
            db.execute("INSERT INTO blobs VALUES(?,?)", (digest, payload))
            if change == "unlinked":
                db.execute("INSERT INTO assets VALUES(3,?,?,?)",
                           (_ASSET + ".other", digest, encode(dict(sha256=digest, size=len(payload)))))
        elif change == "unknown_table":
            db.execute("CREATE TABLE private_queue(text TEXT) STRICT")
        elif change == "operation":
            db.execute("UPDATE publication SET operation=1")
        elif change == "receipt":
            db.execute("INSERT INTO maintenance VALUES(?,?)", (repository.RECEIPTS, encode({_RECEIPT: 3})))
        elif change == "private_review":
            with database.reader(repo.path) as source:
                for table in ("review_operations", "review_chunks"):
                    row, = source.execute(f"SELECT * FROM {table}").fetchall()
                    db.execute(f"INSERT INTO {table} VALUES({','.join('?' for _ in row)})", row)
        elif change == "guide":
            db.execute("UPDATE maintenance SET content=? WHERE name='reviewed'",
                       (encode({_KEY: {"guide": _GUIDE}}),))
        elif change == "duplicate_metadata":
            row, = db.execute("SELECT metadata FROM assets WHERE version=3 AND url=?", (_ASSET,)).fetchone()
            duplicate = '{"size":' + encode({"guide": _GUIDE}) + "," + row[1:]
            assert json.loads(duplicate) == json.loads(row)
            assert db.execute("SELECT json_extract(?, '$.size.guide')", (duplicate,)).fetchone() == (_GUIDE,)
            db.execute("UPDATE assets SET metadata=? WHERE version=3 AND url=?", (duplicate, _ASSET))
        elif change == "audit_shape":
            counts = dict(total=0, new_or_changed=0, other_resources=0)
            audit = dict(schema_version=1, checked_at="2026-12-01", counts=counts, items={"guide": _GUIDE}, resources=[])
            db.execute("INSERT INTO maintenance VALUES('manual-downloads',?)", (encode(audit),))
        else:
            db.execute("UPDATE sqlite_sequence SET seq=2 WHERE name='versions'")
        _reseal(db)
    _reject(path)


@pytest.mark.parametrize("change", ["diagnostic", "guide", "unfinished", "false_single"])
def test_full_export_must_have_a_valid_scope_and_sanitized_finished_history(archives, tmp_path, change):
    path = _copy(archives, tmp_path)
    with writer(path) as db:
        if change == "diagnostic":
            db.execute("UPDATE tasks SET progress=?", (encode({"stage": _GUIDE}),))
        elif change == "guide":
            db.execute("UPDATE tasks SET report=?", (encode({"counts": {"guide": _GUIDE}}),))
        elif change == "unfinished":
            db.execute("UPDATE tasks SET status='running',finished=NULL")
        else:
            db.execute("UPDATE transfer_manifest SET kind='single'")
        _reseal(db)
    _reject(path)


@pytest.mark.parametrize("single", [True, False])
def test_a_sealed_package_cannot_silently_replace_a_different_preflight(repo, tmp_path, single):
    original = _export(repo, tmp_path / "incoming", 1 if single else None)
    staged = _export(repo, tmp_path / "staging", 1 if single else None)
    first, second = map(portable.inspect_file, (original, staged))
    assert first.versions == second.versions and first.active == second.active
    assert first.sha256 != second.sha256
    with pytest.raises(ValueError, match="摘要"):
        portable.prepare_import(staged, None, sha256=first.sha256)
    assert portable.inspect_file(staged) == second and portable.inspect_file(original) == first


def _managed_search(path):
    # Follow the managed MCP startup path in-process, without binding a socket.
    from vastarmorai_mcp_materials.config import load_server_config
    from vastarmorai_mcp_materials.server import create_mcp

    config = Path(__file__).resolve().parents[1] / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
    _, index = create_mcp(load_server_config(config, database=path))
    return index.search("Products", "AH-TEST")["results"]


@pytest.mark.parametrize("single", [True, False])
def test_managed_mcp_cannot_serve_the_export_before_localization(repo, tmp_path, single):
    path = _export(repo, tmp_path / "managed", 1 if single else None)
    transfer = portable.inspect_file(path)
    assert _managed_search(repo.path)
    with pytest.raises(ValueError):
        _managed_search(path)
    assert portable.inspect_file(path) == transfer
    portable.prepare_import(path, None, sha256=transfer.sha256)
    repository.Repository(path).initialize(tmp_path / "unused")
    assert _managed_search(path)


def test_hot_journal_is_preserved_even_with_an_otherwise_recoverable_export(repo, tmp_path):
    path = _export(repo, tmp_path / "journal")
    original = path.read_bytes()
    # A process exit after a real page spill leaves a recoverable rollback journal.
    subprocess.run([sys.executable, "-IB", "-c", """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("PRAGMA cache_spill=ON")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE documents SET raw='not committed'")
db.execute("INSERT INTO blobs VALUES('uncommitted',zeroblob(131072))")
os._exit(0)
""", str(path)], check=True, timeout=20)
    journal = path.with_name(path.name + "-journal")
    assert path.read_bytes() != original and journal.stat().st_size > 512
    assert journal.read_bytes()[:8] != bytes(8)
    _reject(path)


def _sealed_pdf(queue):
    job, item = _load(queue, "two pages.pdf", _pdf())
    knowledge_frames.prepare(queue, job, 0, item)
    repo = queue.repository
    request = {**item, **knowledge_worker.initial(item, lambda: False)}
    knowledge_store.publish(repo, _Publisher(repo), [request], lambda: False)
    issued = repo.head().active
    repo.activate(repo.stage(issued, {}), issued)
    return repo, issued, f"Knowledge/{item['id']}.md", item


def _corrupt_image(db, version, path):
    raw, = db.execute("SELECT source FROM documents WHERE version=? AND path=?", (version, path)).fetchone()
    record = json.loads(raw)
    item = record["knowledge"]
    frame = item["frameSet"]["frames"][0]
    old = frame["digest"]
    data, = db.execute("SELECT data FROM blobs WHERE sha256=?", (old,)).fetchone()
    # Keep the hash, occurrence, pair, version and manifest internally consistent.
    damaged = data + _GUIDE.encode()
    frame["digest"] = digest = fingerprint(damaged)
    db.execute("INSERT INTO blobs VALUES(?,?)", (digest, damaged))
    db.execute("UPDATE manual_frames SET digest=? WHERE version=? AND path=? AND location=?",
               (digest, version, path, frame["location"]))
    db.execute("DELETE FROM blobs WHERE sha256=? AND NOT EXISTS (SELECT 1 FROM manual_frames WHERE digest=?)",
               (old, old))
    item["stamp"] = database.pair_stamp(item)
    db.execute("UPDATE documents SET raw=?,source=? WHERE version=? AND path=?",
               (database.pair_raw(item), encode(record), version, path))


@pytest.mark.parametrize("single", [True, False])
def test_frame_occurrences_and_png_structure_are_checked_before_localizing(queue, tmp_path, single):
    pytest.importorskip("PySide6.QtPdf")
    repo, issued, path, item = _sealed_pdf(queue)
    export = _export(repo, tmp_path / "frames", issued if single else None)
    transfer = portable.inspect_file(export)
    assert transfer.active == (issued if single else issued + 1)
    (_, first), (_, second) = manual_frames.references(item)
    assert first != second
    for damage in ("swap", "extra", "unsealed_pixels"):
        folder = tmp_path / damage
        folder.mkdir()
        staged = folder / export.name
        shutil.copyfile(export, staged)
        with writer(staged) as db:
            if damage == "swap":
                db.execute("UPDATE manual_frames SET digest=CASE digest WHEN ? THEN ? ELSE ? END WHERE version=?",
                           (first, second, first, issued))
            elif damage == "extra":
                db.execute("INSERT INTO manual_frames VALUES(?,?,?,?)", (issued, _KEY, "PDF 第 1 页", first))
            else:
                _corrupt_image(db, issued, path)
            _reseal(db)
        _reject(staged)
    portable.prepare_import(export, None, sha256=transfer.sha256)
    with database.reader(export) as db:
        manual_frames.check(db, issued, path, item)
        restored = knowledge_frames.read(db, issued, path, item)
    for index in (1, 2):
        assert restored.read(page=index) == item["_frames"].read(page=index)


@pytest.mark.parametrize("single", [True, False])
def test_destination_revoke_applies_during_localization_and_survives_rollback_and_reexport(repo, tmp_path, single):
    _pair(repo)
    first = repo.head().active
    second = repo.stage(first, {})
    repo.activate(second, first)
    incoming = _export(repo, tmp_path / "before", first if single else None)
    transfer = portable.inspect_file(incoming)
    assert FULL.encode() in incoming.read_bytes()
    _publish(repo, _review(repo, "revoke", FULL))
    before = repo.path.read_bytes()
    destination = tmp_path / "staged"
    destination.mkdir()
    staged = destination / incoming.name
    shutil.copyfile(incoming, staged)
    uid = portable.prepare_import(staged, repo.path, sha256=transfer.sha256)
    assert portable.inspect_file(incoming) == transfer and repo.path.read_bytes() == before
    restored = repository.Repository(staged)
    restored.initialize(tmp_path / "unused")
    assert restored.head().uuid == uid
    if not single:
        restored.rollback(first)
    for version in ([first] if single else [first, second]):
        public = str(restored.snapshot(version).knowledge[_ID])
        assert FAST in public and FULL not in public and SHORT not in public
    next_copy = _export(restored, tmp_path / "after")
    assert FAST.encode() in next_copy.read_bytes() and FULL.encode() not in next_copy.read_bytes()
    assert portable.inspect_file(next_copy).active == first
