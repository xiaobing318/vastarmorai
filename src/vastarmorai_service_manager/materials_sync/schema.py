"""The portable materials store, format 3. Derived indexes are kept outside this schema."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import ordinary_path


# Only text and small references are copied when creating a candidate revision.
SCHEMA = """
CREATE TABLE versions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, digest TEXT NOT NULL DEFAULT '',
    confirmed INTEGER NOT NULL DEFAULT 1 CHECK(confirmed IN (0,1))
) STRICT;
CREATE TABLE publication(
    id INTEGER PRIMARY KEY CHECK(id=1), uuid TEXT NOT NULL,
    active INTEGER NOT NULL REFERENCES versions, previous INTEGER REFERENCES versions,
    pending INTEGER REFERENCES versions, epoch INTEGER NOT NULL CHECK(epoch>=0), seed_digest TEXT NOT NULL,
    operation INTEGER NOT NULL DEFAULT 0 CHECK(operation>=0),
    CHECK(active IS NOT previous AND active IS NOT pending)
) STRICT;
CREATE TABLE documents(
    version INTEGER NOT NULL REFERENCES versions ON DELETE CASCADE,
    path TEXT NOT NULL, raw TEXT NOT NULL, source TEXT NOT NULL, restriction TEXT NOT NULL,
    section TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL, status TEXT NOT NULL, verified TEXT NOT NULL,
    PRIMARY KEY(version,path)
) STRICT;
CREATE TABLE identities(
    version INTEGER NOT NULL, path TEXT NOT NULL, identity TEXT NOT NULL CHECK(length(identity)=32),
    alias TEXT NOT NULL, review INTEGER NOT NULL CHECK(review IN (0,1)),
    PRIMARY KEY(version,path), UNIQUE(version,identity),
    FOREIGN KEY(version,path) REFERENCES documents ON DELETE CASCADE
) STRICT;
CREATE INDEX identity_alias ON identities(alias);
CREATE TABLE blobs(sha256 TEXT PRIMARY KEY, data BLOB NOT NULL) STRICT;
CREATE TABLE source_pages(
    version INTEGER NOT NULL, path TEXT NOT NULL, digest TEXT NOT NULL REFERENCES blobs,
    PRIMARY KEY(version,path), FOREIGN KEY(version,path) REFERENCES documents ON DELETE CASCADE
) STRICT;
CREATE INDEX page_digest ON source_pages(digest);
CREATE TABLE manual_frames(
    version INTEGER NOT NULL, path TEXT NOT NULL, location TEXT NOT NULL, digest TEXT NOT NULL REFERENCES blobs,
    PRIMARY KEY(version,path,location), FOREIGN KEY(version,path) REFERENCES documents ON DELETE CASCADE
) STRICT;
CREATE INDEX frame_digest ON manual_frames(digest);
CREATE TABLE assets(
    version INTEGER NOT NULL REFERENCES versions ON DELETE CASCADE, url TEXT NOT NULL,
    digest TEXT NOT NULL REFERENCES blobs, metadata TEXT NOT NULL, PRIMARY KEY(version,url)
) STRICT;
CREATE INDEX asset_digest ON assets(digest);
CREATE TABLE links(
    version INTEGER NOT NULL, path TEXT NOT NULL, position INTEGER NOT NULL, url TEXT NOT NULL,
    PRIMARY KEY(version,path,position),
    FOREIGN KEY(version,path) REFERENCES documents ON DELETE CASCADE,
    FOREIGN KEY(version,url) REFERENCES assets ON DELETE CASCADE
) STRICT;
CREATE INDEX linked_asset ON links(version,url);
CREATE TABLE maintenance(name TEXT PRIMARY KEY, content TEXT NOT NULL) STRICT;
CREATE TABLE tasks(
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, started TEXT NOT NULL, finished TEXT,
    status TEXT NOT NULL, progress TEXT NOT NULL, report TEXT NOT NULL
) STRICT;
CREATE UNIQUE INDEX one_task ON tasks(status) WHERE status='running';
CREATE TABLE transfer_manifest(
    id INTEGER PRIMARY KEY CHECK(id=1), kind TEXT NOT NULL CHECK(kind IN ('single','all')),
    producer TEXT NOT NULL CHECK(length(producer)>0),
    digest TEXT NOT NULL CHECK(length(digest)=64)
) STRICT;
CREATE TABLE review_operations(
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, library TEXT NOT NULL, sheet TEXT NOT NULL,
    version INTEGER NOT NULL, revision TEXT NOT NULL, epoch INTEGER NOT NULL, snapshot TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('staging','staged','queued','processing','done','failed','aborted','expired')),
    changed INTEGER NOT NULL, digest TEXT NOT NULL DEFAULT '', receipt TEXT NOT NULL DEFAULT '{}'
) STRICT;
CREATE INDEX review_outstanding ON review_operations(state,changed);
CREATE TABLE review_chunks(
    operation TEXT NOT NULL REFERENCES review_operations ON DELETE CASCADE, seq INTEGER NOT NULL CHECK(seq>=0),
    final INTEGER NOT NULL CHECK(final IN (0,1)), digest TEXT NOT NULL, body TEXT NOT NULL,
    PRIMARY KEY(operation,seq)
) STRICT;
"""


@contextmanager
def writer(path: Path) -> Iterator[sqlite3.Connection]:
    uri = ordinary_path(database.checked_file(path)).as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=EXTRA")
        db.execute("PRAGMA cache_spill=OFF")
        database.check_format(db)
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def encode(value: object) -> str:
    """Canonical record encoding for the portable database."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(data: bytes) -> str:
    return sha256(data).hexdigest()
