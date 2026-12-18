"""Only the supervisor writes the local, resumable materials vector cache."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
import os
from pathlib import Path
import sqlite3
import uuid

from vastarmorai_mcp_materials import database, retrieval, vector_store as store
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from .. import state


_SCHEMA = f"""
PRAGMA application_id = {store.APPLICATION_ID};
PRAGMA user_version = {store.FORMAT};
CREATE TABLE metadata(
    id INTEGER PRIMARY KEY CHECK(id=1),
    generation TEXT NOT NULL,
    revision TEXT NOT NULL,
    model TEXT NOT NULL,
    manifest TEXT NOT NULL,
    total INTEGER NOT NULL,
    ready INTEGER NOT NULL CHECK(ready IN (0,1))
) STRICT;
CREATE TABLE vectors(
    digest TEXT PRIMARY KEY,
    value BLOB NOT NULL,
    checksum BLOB NOT NULL
) STRICT;
"""


def _identity(info: os.stat_result, token: str) -> dict:
    if not info.st_ino:
        raise ValueError("无法确认向量缓存文件身份")
    return {"cache": store.FILENAME, "device": info.st_dev, "inode": info.st_ino, "stage": token}


def registered_marker(path: Path) -> bool:
    try:
        store.registration(path)
        return True
    except (ValueError, OSError, RecursionError):
        return False


def _registered(path: Path, *, allow_damage: bool = False) -> bool:
    """Only repair a damaged registered file. Never touch another SQLite application."""
    try:
        if path.name != store.FILENAME:
            return False
        store.stamp(path)
        with path.open("rb") as file:
            header = file.read(72)
        if not header.startswith(b"SQLite format 3\x00"):
            return allow_damage
        return int.from_bytes(header[68:72], "big") == store.APPLICATION_ID
    except (ValueError, OSError, RecursionError):
        return False


def is_owned(path: Path) -> bool:
    """Uninstall requires a valid SQLite header as well as the file registration."""
    return _registered(path)


def _publish(source: Path, target: Path) -> None:
    """Use the same atomic no-overwrite primitive as package installation."""
    if os.name == "nt":
        source.rename(target)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError("向量缓存需要支持原子发布的文件系统")
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD and RENAME_NOREPLACE prevent replacing a concurrent creation.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def _sync_parent(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _create(path: Path) -> None:
    """Publish an initialized file only after its durable identity is recorded."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = path.with_suffix(".registration.json")
    prior = store.registration(marker) if checked_path(marker).exists() else {}
    if checked_path(path.with_name(path.name + "-journal")).exists():
        raise ValueError("向量缓存存在未确认归属的日志")
    # Only the empty schema is serialized. No SQLite journal is needed in staging.
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(_SCHEMA)
        image = db.serialize()

    if token := prior.get("stage"):
        staged = checked_path(path.with_name(f".{path.name}.stage-{token}"))
        if staged.is_file():
            with staged.open("rb") as stream:
                info = os.fstat(stream.fileno())
                valid = _identity(info, token) == prior and stream.read(len(image) + 1) == image
            # Only recover a registered, intact empty cache from an interrupted rename.
            if valid and os.path.samestat(info, checked_path(staged).lstat()):
                _sync_parent(path)
                _publish(staged, database.checked_file(path))
                _sync_parent(path)
                return

    token = uuid.uuid4().hex
    staged = checked_path(path.with_name(f".{path.name}.stage-{token}"))
    creation = None
    try:
        fd = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            creation = os.fstat(fd)
            stream.write(image)
            stream.flush()
            os.fsync(fd)
        if not os.path.samestat(creation, checked_path(staged).lstat()):
            raise ValueError("向量缓存暂存文件已被替换")
        if (store.registration(marker) if checked_path(marker).exists() else {}) != prior:
            raise ValueError("向量缓存登记已被替换")
        record = _identity(creation, token)
        state.write_json(marker, record)
        _sync_parent(path)
        if (store.registration(marker) != record or not os.path.samestat(creation, checked_path(staged).lstat())
                or checked_path(path.with_name(path.name + "-journal")).exists()):
            raise ValueError("向量缓存登记或暂存文件已更改")
        _publish(staged, database.checked_file(path))
        _sync_parent(path)
    finally:
        with suppress(FileNotFoundError):
            if creation and os.path.samestat(creation, checked_path(staged).lstat()):
                staged.unlink()


@contextmanager
def _writer(path: Path) -> Iterator[sqlite3.Connection]:
    if not _registered(path, allow_damage=True):
        raise ValueError("无法确认向量缓存归属，已保留原文件")
    uri = ordinary_path(path).as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        yield db


def _check_or_create(path: Path) -> None:
    if not database.checked_file(path).exists():
        _create(path)
        return
    try:
        with _writer(path) as db:
            store.check_format(db)
            names = db.execute("SELECT type,name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name")
            if (list(names) != [("table", "metadata"), ("table", "vectors")]
                    or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]):
                raise sqlite3.DatabaseError("向量缓存结构损坏")
            db.execute("SELECT id,generation,revision,model,manifest,total,ready FROM metadata LIMIT 0")
            db.execute("SELECT digest,value,checksum FROM vectors LIMIT 0")
    except (ValueError, sqlite3.DatabaseError) as exc:
        if (isinstance(exc, sqlite3.OperationalError) and getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_ERROR
                or not _registered(path, allow_damage=True) or path.with_name(path.name + "-journal").exists()):
            raise
        # Preserve the damaged file. The name is never used again for reads.
        path.rename(path.with_name(f"{path.name}.corrupt-{uuid.uuid4().hex}"))
        _create(path)


def prepare(path: Path, target: store.Manifest) -> tuple[str, set[str]]:
    """Keep matching, validated passages and retire every other passage atomically."""
    _check_or_create(path)
    with _writer(path) as db:
        db.execute("BEGIN IMMEDIATE")
        store.check_format(db)
        row = db.execute("SELECT generation,revision,model,manifest,total,ready FROM metadata WHERE id=1").fetchone()
        reuse, remove = set(), set()
        for key, value, fingerprint in db.execute("SELECT digest,value,checksum FROM vectors"):
            if row and row[2] == target.model and key in target.prompts:
                try:
                    store.checked_chunk(target.model, key, value, fingerprint)
                except ValueError:
                    pass
                else:
                    reuse.add(key)
                    continue
            remove.add(key)
        if (row and store.valid_generation(row[0]) and row[1:] == (*target.identity, 1)
                and not remove and len(reuse) == len(target.prompts)):
            return row[0], reuse
        db.executemany("DELETE FROM vectors WHERE digest=?", ((key,) for key in remove))
        generation = uuid.uuid4().hex
        db.execute("INSERT OR REPLACE INTO metadata VALUES(1,?,?,?,?,?,0)", (generation, *target.identity))
        return generation, reuse


@contextmanager
def _transaction(path: Path, target: store.Manifest, generation: str) -> Iterator[sqlite3.Connection]:
    with _writer(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT generation,revision,model,manifest,total FROM metadata WHERE id=1").fetchone()
        if row != (generation, *target.identity):
            raise ValueError("向量构建代次已更改")
        yield db


def put(path: Path, target: store.Manifest, generation: str, key: str, vector: retrieval.Vector) -> None:
    if key not in target.prompts:
        raise ValueError("无效的向量分块")
    value = retrieval.BINARY_VECTOR.pack(*retrieval.checked_vector(vector))
    with _transaction(path, target, generation) as db:
        db.execute("INSERT INTO vectors VALUES(?,?,?)", (key, value, store.checksum(target.model, key, value)))


def finish(path: Path, target: store.Manifest, generation: str) -> store.Stamp:
    with _transaction(path, target, generation) as db:
        store.checked_rows(db, target)
        db.execute("UPDATE metadata SET ready=1 WHERE id=1 AND ready=0")
    return store.stamp(path)
