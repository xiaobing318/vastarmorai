"""Content-addressed storage for originals and archived HTML, with ordered per-version links."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3

from vastarmorai_mcp_materials import database

from .schema import encode, fingerprint, writer


def update_assets(db: sqlite3.Connection, version: int, assets: dict[str, dict], links: dict[str, list[str]],
                   *, supplement: bool) -> None:
    for url, asset in assets.items():
        if supplement:
            old = db.execute("SELECT digest FROM assets WHERE version=? AND url=?", (version, url)).fetchone()
            if old and old[0] != asset["sha256"]:
                raise ValueError("附件内容变化必须通过候选版本发布")
        db.execute("INSERT INTO assets VALUES(?,?,?,?) ON CONFLICT(version,url) DO UPDATE "
                   "SET digest=excluded.digest,metadata=excluded.metadata",
                   (version, url, asset["sha256"], encode(asset)))
    for path, urls in links.items():
        if supplement:
            old_links = db.execute("SELECT url FROM links WHERE version=? AND path=? ORDER BY position",
                                   (version, path))
            remaining = iter(urls)
            if any(url not in remaining for url, in old_links):
                raise ValueError("移除或调整附件顺序必须通过候选版本发布")
        db.execute("DELETE FROM links WHERE version=? AND path=?", (version, path))
        db.executemany("INSERT INTO links VALUES(?,?,?,?)",
                       ((version, path, i, url) for i, url in enumerate(urls)))
    db.execute("DELETE FROM assets WHERE version=? AND NOT EXISTS "
               "(SELECT 1 FROM links WHERE version=assets.version AND url=assets.url)", (version,))


def assets(store: Path, version: int | None = None) -> dict[str, dict]:
    with database.reader(store) as db:
        return {url: json.loads(value) for url, value in
                db.execute("SELECT url,metadata FROM assets WHERE version=?", (version or database.read_head(db).active,))}


def links(store: Path, version: int | None = None) -> dict[str, list[str]]:
    items = {}
    with database.reader(store) as db:
        for path, url in db.execute("SELECT path,url FROM links WHERE version=? ORDER BY path,position",
                                    (version or database.read_head(db).active,)):
            items.setdefault(path, []).append(url)
    return items


def has_blob(store: Path, sha256: str) -> bool:
    with database.reader(store) as db:
        row = db.execute("SELECT data FROM blobs WHERE sha256=?", (sha256,)).fetchone()
    return row is not None and fingerprint(row[0]) == sha256


@dataclass(frozen=True, slots=True)
class Blob:
    """Keep the worker's digest bound to the immutable bytes it verified."""

    data: bytes = field(repr=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise TypeError("资料原件必须是不可变字节串")
        if len(self.data) > 32 * 1024 * 1024:
            raise ValueError("资料附件超过单文件大小限制")
        object.__setattr__(self, "digest", fingerprint(self.data))


def put_blob(store: Path, data: bytes | Blob) -> str:
    blob = data if isinstance(data, Blob) else Blob(data)
    with writer(store) as db:
        db.execute("INSERT INTO blobs VALUES(?,?) ON CONFLICT(sha256) DO UPDATE "
                   "SET data=excluded.data WHERE blobs.data<>excluded.data", (blob.digest, blob.data))
    return blob.digest


def prune_blobs(store: Path) -> None:
    with database.reader(store) as db:
        if db.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone():
            return
        unused = db.execute("SELECT sha256 FROM blobs EXCEPT SELECT digest FROM assets "
                            "EXCEPT SELECT digest FROM source_pages").fetchall()
    # No network or hashing in a transaction. Limit journal growth to one resource per commit.
    for row in unused:
        with writer(store) as db:
            db.execute("DELETE FROM blobs WHERE sha256=? AND NOT EXISTS "
                       "(SELECT 1 FROM tasks WHERE status='running') AND NOT EXISTS "
                       "(SELECT 1 FROM assets WHERE digest=blobs.sha256) AND NOT EXISTS "
                       "(SELECT 1 FROM source_pages WHERE digest=blobs.sha256)", row)
