"""Administrators' paged, read-only view of committed WebUI messages and attachments."""
from __future__ import annotations

import base64
import json
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .admin_auth import API_PATH, AdminError
from .session_archive import TITLE_PREVIEW_LENGTH, existing_archive_path, readonly_archive_uri
from .session_live_hub import MAX_LIVE_SESSIONS

PAGE_SIZE = 20
# The first ledger page merges live reservations with one page of committed archives.
MAX_DELETE_IDS = PAGE_SIZE + MAX_LIVE_SESSIONS
PAGE_BYTES = 1024 * 1024
TREE_PAGE_SIZE = 256
SNAPSHOT_BYTES = 32 * 1024 * 1024
SNAPSHOT_TTL = 120
_MAX_INT = 2**53 - 1
_MIME = re.compile(r"[\w.+-]+/[\w.+-]+", re.ASCII)
_DATA_URL = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,", re.ASCII | re.IGNORECASE)
_BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}\Z", re.ASCII)


def _token(*values) -> str:
    data = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unpack(value: str) -> list:
    try:
        if not (0 < len(value) <= 8192):
            raise ValueError
        decoded = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
        result = json.loads(decoded)
        if not isinstance(result, list):
            raise ValueError
        return result
    except (ValueError, UnicodeError, RecursionError):
        raise AdminError(400, "invalid_archive_token") from None


def _mime(value: object) -> str:
    return value if isinstance(value, str) and _MIME.fullmatch(value) else "application/octet-stream"


def _saved_field(extra: dict) -> tuple[str, str] | None:
    data_url = extra.get("base64Url")
    if isinstance(data_url, str):
        match = _DATA_URL.match(data_url, 0, 256)
        if match and (len(data_url) - match.end()) % 4 == 0 and _BASE64.fullmatch(data_url, match.end()):
            return "base64Url", match[1]
    data = extra.get("base64Data")
    if isinstance(data, str) and len(data) % 4 == 0 and _BASE64.fullmatch(data):
        return "base64Data", _mime(extra.get("mimeType", "application/pdf" if extra.get("type") == "PDF" else None))
    if isinstance(extra.get("content"), str):
        return "content", "text/plain"
    return None


def _stored_original(extra: dict, key: str, decoded_size: int | None = None) -> bool:
    # In the locked WebUI these three representations come from readAsDataURL(File);
    # image previews and readAsText output can have different bytes from the upload.
    if key != "base64Data" or extra.get("type") not in ("AUDIO", "VIDEO", "PDF"):
        return False
    data = extra[key]
    size = decoded_size if decoded_size is not None else len(data) // 4 * 3 - data[-2:].count("=")
    return extra.get("size", size) == size


def message_view(message: dict, media=None) -> bytes | None:
    """Materialize a transcript without binary previews; the unchanged export is stored beside it."""
    extras = message.get("extra")
    if not isinstance(extras, list) or not extras:
        return None
    visible = []
    for index, extra in enumerate(extras):
        if not isinstance(extra, dict):
            visible.append(extra)
            continue
        projected = {k: v for k, v in extra.items()
                     if k not in {"base64Data", "base64Url", "images", "_archiveDownloads"}}
        field = _saved_field(extra)
        if field:
            key, mime = field
            name = extra.get("name") or "attachment"
            span = media.get((index, key)) if media else None
            descriptor = {
                "id": _token("saved", message["id"], index, key), "name": name, "mime": mime,
                "original": _stored_original(extra, key, span.decoded_size if span else None),
            }
            if span:
                descriptor["encodedRange"] = [span.data, span.encoded_size]
            projected["_archiveDownloads"] = [descriptor]
            if key == "content" and len(extra[key]) > 65536:
                # Long text documents have a UTF-8 download and remain intact in the raw export.
                del projected["content"]
        visible.append(projected)
    return _json_bytes({**message, "extra": visible})


def _json_bytes(value: object) -> bytes:
    # JS strings can contain unpaired UTF-16 units. Preserve their JSON escapes while
    # leaving Chinese transcript text in UTF-8, the same representation as WebUI export.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8", "backslashreplace")


def _check_revision(explicit: str | None, revision: int) -> None:
    if explicit is not None:
        if not explicit.isascii() or not explicit.isdigit() or len(explicit) > 16:
            raise AdminError(400, "invalid_archive_revision")
        if int(explicit) != revision:
            raise AdminError(409, "stale_revision")


def _page_after(request: Request, scope: str, revision: int) -> tuple[int, str] | None:
    _check_revision(request.query_params.get("revision"), revision)
    cursor = request.query_params.get("cursor")
    if cursor is None:
        return None
    values = _unpack(cursor)
    if (len(values) != 4 or values[0] != scope or type(values[1]) is not int
            or type(values[2]) is not int or abs(values[2]) > _MAX_INT or not _valid_id(values[3])):
        raise AdminError(400, "invalid_archive_token")
    if values[1] != revision:
        raise AdminError(409, "stale_revision")
    return values[2], values[3]


def _valid_id(value: object) -> bool:
    if not isinstance(value, str) or not 0 < len(value) <= 256 or "\x00" in value:
        return False
    # IDs are bound to SQLite TEXT. JSON input can also carry an unpaired UTF-16 unit.
    return not any(0xD800 <= ord(char) <= 0xDFFF for char in value)


def _listed_title(index: str) -> dict:
    if len(index) > TITLE_PREVIEW_LENGTH:
        if index[-1] == "1":
            return {"title": index[:-1], "titleMayBeTruncated": True, "titleTruncated": True}
        return {"title": index[:-1]}
    return {"title": index}


def _sessions(db: sqlite3.Connection, request: Request) -> dict:
    revision = db.execute("SELECT revision FROM archive_catalog WHERE singleton=1").fetchone()[0]
    after = _page_after(request, "list", revision)
    clause = "AND (activity,id) < (?,?)" if after else ""
    rows = db.execute(f"""
        SELECT id,revision,name,activity,received,EXISTS(
            SELECT 1 FROM archive_batches b WHERE b.archive_id=archives.id AND b.revision>archives.revision
        ) AS pending FROM archives WHERE deleted=0 AND revision>0 {clause}
        ORDER BY activity DESC,id DESC LIMIT ?
    """, (*(after or ()), PAGE_SIZE + 1)).fetchall()
    next_cursor = None
    if len(rows) > PAGE_SIZE:
        rows = rows[:PAGE_SIZE]
        next_cursor = _token("list", revision, rows[-1]["activity"], rows[-1]["id"])
    sessions = []
    for row in rows:
        archive_id = row["id"]
        count = db.execute("SELECT count(*) FROM archive_message_rows WHERE archive_id=? AND is_question=1",
                           (archive_id,)).fetchone()[0]
        models = db.execute("SELECT DISTINCT model FROM archive_message_rows WHERE archive_id=? AND model IS NOT NULL "
                            "AND model<>'' ORDER BY model", (archive_id,))
        sessions.append({"id": archive_id, "revision": row["revision"], **_listed_title(row["name"]),
                         "updatedAt": row["activity"],
                         "syncState": "pending" if row["pending"] else "committed",
                         "receivedAt": row["received"], "questionCount": count, "models": [m[0] for m in models]})
    pending_count = db.execute("""
        SELECT count(DISTINCT b.archive_id) FROM archive_batches b JOIN archives a ON a.id=b.archive_id
        WHERE a.deleted=0 AND a.revision=0
    """).fetchone()[0]
    return {"sessions": sessions, "revision": revision, "nextCursor": next_cursor, "pendingCount": pending_count}


def _title(db: sqlite3.Connection, archive_id: str) -> dict:
    # Return the JSON string literal so escapes, including lone UTF-16 units,
    # survive without deserializing unrelated WebUI header fields in Python.
    row = db.execute("""
        SELECT name, CAST(header AS TEXT) -> '$.name' AS title
        FROM archives WHERE id=? AND deleted=0 AND revision>0
    """, (archive_id,)).fetchone()
    if row is None:
        raise AdminError(404, "session_not_found")
    return {"title": json.loads(row["title"]) if row["title"] is not None else row["name"]}


def _session_state(db: sqlite3.Connection, archive_id: str) -> dict:
    row = db.execute("""
        SELECT epoch,revision,curr_node,coverage,manifest_digest,EXISTS(
            SELECT 1 FROM archive_batches b WHERE b.archive_id=archives.id AND b.revision>archives.revision
        ) AS pending FROM archives WHERE id=? AND deleted=0
    """, (archive_id,)).fetchone()
    if row is None:
        raise AdminError(404, "session_not_found")
    return {"id": archive_id, "epoch": row["epoch"], "revision": row["revision"], "currNode": row["curr_node"],
            "coverage": row["coverage"], "manifestDigest": row["manifest_digest"],
            "syncState": "pending" if row["pending"] or not row["revision"] else "committed"}


def _published_tree(db: sqlite3.Connection, archive_id: str) -> dict:
    state = _session_state(db, archive_id)
    if not state["revision"]:
        raise AdminError(404, "session_not_found")
    return state


def _tree_nodes(db: sqlite3.Connection, archive_id: str, clause: str, params: tuple):
    # A result owns a structural edge to its real parent. Its associated call can
    # live elsewhere, provided that the call ID is unique among published records.
    # Start that fallback at the scoped call-key index, even before ANALYZE has run.
    rows = db.execute(f"""
        SELECT m.id,m.role,m.timestamp,n.parent,n.kind,n.preview,n.label_truncated,
            CASE WHEN m.role='tool' AND n.tool_key IS NOT NULL THEN coalesce(
                (SELECT CASE WHEN count(*)>0 THEN json_array(n.parent,CASE WHEN count(*)=1 THEN min(ordinal) END) END
                 FROM (SELECT c.ordinal FROM archive_message_rows p JOIN archive_tree_calls c
                       ON c.payload_id=p.payload_id AND c.archive_id=p.archive_id
                       WHERE p.archive_id=m.archive_id AND p.id=n.parent AND c.call_key=n.tool_key LIMIT 2)),
                (SELECT CASE WHEN count(*)=1 THEN json_array(min(id),min(ordinal)) END FROM (
                    SELECT p.id,c.ordinal FROM archive_tree_calls c CROSS JOIN archive_message_rows p
                    WHERE c.archive_id=m.archive_id AND c.call_key=n.tool_key
                        AND p.payload_id=c.payload_id AND p.archive_id=c.archive_id LIMIT 2))
            ) END AS tool_link
        FROM archive_message_rows m JOIN archive_tree_nodes n ON n.payload_id=m.payload_id
        WHERE m.archive_id=? {clause}
    """, (archive_id, *params))
    for row in rows:
        owner, ordinal = json.loads(row["tool_link"]) if row["tool_link"] is not None else (None, None)
        yield {"id": row["id"], "parent": row["parent"], "role": row["role"], "type": row["kind"],
               "timestamp": row["timestamp"], "preview": row["preview"], "labelTruncated": bool(row["label_truncated"]),
               "toolOwner": owner, "toolCallIndex": ordinal}


def _tree(db: sqlite3.Connection, request: Request) -> dict:
    archive_id = request.path_params["session_id"]
    state = _published_tree(db, archive_id)
    scope = "tree:" + archive_id
    after = _page_after(request, scope, state["revision"])
    clause = "AND (m.timestamp,m.id) > (?,?)" if after else ""
    rows = _tree_nodes(db, archive_id, clause + " ORDER BY m.timestamp,m.id LIMIT ?",
                       (*(after or ()), TREE_PAGE_SIZE + 1))
    nodes, size, cursor = [], 0, None
    for node in rows:
        node_size = len(_json_bytes(node)) + 1
        if nodes and (len(nodes) >= TREE_PAGE_SIZE or size + node_size > PAGE_BYTES):
            cursor = _token(scope, state["revision"], nodes[-1]["timestamp"], nodes[-1]["id"])
            break
        nodes.append(node)
        size += node_size
    return {**state, "nodes": nodes, "nextCursor": cursor}


def _label(db: sqlite3.Connection, request: Request) -> dict:
    archive_id = request.path_params["session_id"]
    message_id = request.query_params.get("message")
    requested = request.query_params.get("revision")
    if not _valid_id(message_id) or requested is None:
        raise AdminError(400, "invalid_fields")
    revision = _published_tree(db, archive_id)["revision"]
    _check_revision(requested, revision)
    segment = 0
    cursor = request.query_params.get("cursor")
    if cursor is not None:
        values = _unpack(cursor)
        if (len(values) != 5 or values[:3] != ["label", archive_id, message_id] or type(values[3]) is not int
                or type(values[4]) is not int or not 1 <= values[4] <= _MAX_INT):
            raise AdminError(400, "invalid_archive_token")
        if values[3] != revision:
            raise AdminError(409, "stale_revision")
        segment = values[4]
    node = db.execute("""
        SELECT m.payload_id,n.preview,n.label_truncated FROM archive_message_rows m
        JOIN archive_tree_nodes n ON n.payload_id=m.payload_id WHERE m.archive_id=? AND m.id=?
    """, (archive_id, message_id)).fetchone()
    if node is None:
        raise AdminError(404, "message_not_found")
    if not node["label_truncated"] and segment == 0:
        return {"text": node["preview"], "nextCursor": None}
    row = db.execute("""
        SELECT text, EXISTS(SELECT 1 FROM archive_tree_labels WHERE payload_id=? AND segment=?) AS has_next
        FROM archive_tree_labels WHERE payload_id=? AND segment=?
    """, (node["payload_id"], segment + 1, node["payload_id"], segment)).fetchone()
    if row is None:
        raise AdminError(400, "invalid_archive_token")
    return {"text": row["text"], "nextCursor": _token("label", archive_id, message_id, revision, segment + 1)
            if row["has_next"] else None}


def _detail(db: sqlite3.Connection, request: Request) -> dict:
    archive_id = request.path_params["session_id"]
    session = db.execute("""
        SELECT header,revision,EXISTS(
            SELECT 1 FROM archive_batches b WHERE b.archive_id=archives.id AND b.revision>archives.revision
        ) AS pending FROM archives WHERE id=? AND deleted=0 AND revision>0
    """, (archive_id,)).fetchone()
    if session is None:
        raise AdminError(404, "session_not_found")
    revision = session["revision"]
    after = _page_after(request, archive_id, revision)
    clause = "AND (timestamp,id) > (?,?)" if after else ""
    # Read indexed keys and byte counts first. A page containing one unusually large answer
    # travels alone, and binary WebUI previews stay in the database until explicitly downloaded.
    rows = db.execute(f"""
        SELECT id,timestamp,coalesce(length(view),length(data)) AS size FROM archive_messages
        WHERE archive_id=? {clause} ORDER BY timestamp,id LIMIT ?
    """, (archive_id, *(after or ()), PAGE_SIZE + 1)).fetchall()
    page = _message_page(db, archive_id, rows)
    consumed = page.pop("consumed")
    next_cursor = None
    if consumed < len(rows):
        end = rows[consumed - 1]
        next_cursor = _token(archive_id, revision, end["timestamp"], end["id"])
    return {"id": archive_id, "header": json.loads(session["header"]), "revision": revision,
            "syncState": "pending" if session["pending"] else "committed", **page, "nextCursor": next_cursor}


def _message_record(db, archive_id, message_id):
    payload, digest = db.execute("""
        SELECT coalesce(m.view,p.data),p.sha256 FROM archive_message_rows m
        JOIN archive_payloads p ON p.id=m.payload_id WHERE m.archive_id=? AND m.id=?
    """, (archive_id, message_id)).fetchone()
    message = json.loads(payload)
    message["_archiveExportId"] = _token(message_id)
    message["_archiveSHA256"] = digest
    return message


def _originals(db, archive_id, ids):
    if not ids:
        return
    placeholders = ",".join("?" for _ in ids)
    for item in db.execute(f"""
        SELECT key,message_id,idx,name,mime,size,sha256 FROM archive_originals
        WHERE archive_id=? AND message_id IN ({placeholders}) ORDER BY message_id,idx,key
    """, (archive_id, *ids)):
        yield {"id": _token("original", item["message_id"], item["idx"]), "messageId": item["message_id"],
               "index": item["idx"], "name": item["name"], "mime": item["mime"], "size": item["size"],
               "sha256": item["sha256"]}


def _message_page(db: sqlite3.Connection, archive_id: str, rows) -> dict:
    ids, messages = [], []
    size = 0
    for row in rows:
        if len(ids) == PAGE_SIZE or (ids and size + row["size"] > PAGE_BYTES):
            break
        messages.append(_message_record(db, archive_id, row["id"]))
        ids.append(row["id"])
        size += row["size"]
    return {"messages": messages, "originals": list(_originals(db, archive_id, ids)), "consumed": len(ids)}


def _message_sizes(db: sqlite3.Connection, archive_id: str, ids: list[str]) -> dict:
    placeholders = ",".join("?" for _ in ids)
    rows = db.execute(f"""
        SELECT m.id,coalesce(length(m.view),p.size) AS size
        FROM archive_message_rows m JOIN archive_payloads p ON p.id=m.payload_id
        WHERE m.archive_id=? AND m.id IN ({placeholders})
    """, (archive_id, *ids))
    return {row["id"]: row for row in rows}


def _read_messages(db: sqlite3.Connection, archive_id: str, ids: list[str], revision: int) -> dict:
    _check_published_revision(db, archive_id, str(revision))
    by_id = _message_sizes(db, archive_id, ids)
    if any(key not in by_id for key in ids):
        raise AdminError(404, "message_not_found")
    return _message_page(db, archive_id, (by_id[key] for key in ids))


def _first_bodies(db, archive_id, ids):
    # Include a message only when both its body and its entire attachment list fit.
    # Deferred messages remain available through the ordinary viewport batch reader.
    messages, originals = [], []
    sizes = _message_sizes(db, archive_id, ids) if ids else {}
    remaining = PAGE_BYTES
    for key in ids:
        if sizes[key]["size"] > remaining:
            continue
        message = _message_record(db, archive_id, key)
        size = len(_json_bytes(message)) + 1
        if size > remaining:
            continue
        files = []
        for entry in _originals(db, archive_id, [key]):
            size += len(_json_bytes(entry)) + 1
            if size > remaining:
                break
            files.append(entry)
        else:
            messages.append(message)
            originals.extend(files)
            remaining -= size
    return {"messages": messages, "originals": originals, "consumed": len(messages)}


def _first_view(db: sqlite3.Connection, request: Request) -> dict:
    """Read a bounded path ending at the selected node before paginating the whole tree."""
    archive_id = request.path_params["session_id"]
    state = _session_state(db, archive_id)
    selected = request.query_params.get("selected")
    if selected is not None and not _valid_id(selected):
        raise AdminError(400, "invalid_fields")
    candidate = state["currNode"] if selected is None else selected
    nodes, seen = [], set()
    if state["revision"]:
        node = next(_tree_nodes(db, archive_id, "AND m.id=?", (candidate,)), None)
        if node is None and selected is None:
            node = next(_tree_nodes(db, archive_id, "ORDER BY m.timestamp,m.id LIMIT 1", ()), None)
        while node is not None and node["id"] not in seen:
            nodes.append(node)
            seen.add(node["id"])
            if not node["parent"] or len(nodes) >= PAGE_SIZE:
                break
            node = next(_tree_nodes(db, archive_id, "AND m.id=?", (node["parent"],)), None)
    ids = [node["id"] for node in nodes]
    return {**state, "selectedId": ids[0] if ids else None, "nodes": list(reversed(nodes)),
            "nextCursor": None, **_first_bodies(db, archive_id, ids)}


@dataclass
class _IndexSnapshot:
    state: dict
    pages: list[bytes]
    size: int
    expires: float


class _TreeSnapshots:
    """Keep only encoded index pages. SQLite is released before a client reads the next page."""

    def __init__(self):
        self.lock = threading.Lock()
        self.build_slot = threading.BoundedSemaphore(1)
        self.entries: dict[str, _IndexSnapshot] = {}

    def discard(self, archive_ids):
        with self.lock:
            self.entries = {handle: item for handle, item in self.entries.items()
                            if item.state["id"] not in archive_ids}

    def _prune(self):
        now = time.monotonic()
        self.entries = {key: item for key, item in self.entries.items() if item.expires > now}

    @staticmethod
    def _capture(db, state):
        pages, parts = [], []
        size = page_size = 0
        for node in _tree_nodes(db, state["id"], "ORDER BY m.timestamp,m.id", ()):
            part = _json_bytes(node)
            if parts and (len(parts) >= TREE_PAGE_SIZE or page_size + len(part) + 1 > PAGE_BYTES):
                pages.append(b"[" + b",".join(parts) + b"]")
                parts, page_size = [], 0
            size += len(part) + 2
            if size > SNAPSHOT_BYTES:
                raise AdminError(503, "snapshot_capacity")
            parts.append(part)
            page_size += len(part) + 1
        pages.append(b"[" + b",".join(parts) + b"]")
        return _IndexSnapshot(state, pages, size, time.monotonic() + SNAPSHOT_TTL)

    def page(self, db, request):
        archive_id = request.path_params["session_id"]
        state = _published_tree(db, archive_id)
        cursor = request.query_params.get("cursor")
        requested = request.query_params.get("revision")
        if cursor is not None:
            values = _unpack(cursor)
            if (len(values) != 4 or values[:2] != ["tree-snapshot", archive_id]
                    or not isinstance(values[2], str) or type(values[3]) is not int or values[3] < 1):
                raise AdminError(400, "invalid_archive_token")
            _, _, handle, index = values
            with self.lock:
                self._prune()
                item = self.entries.get(handle)
            if (not item or item.state["id"] != archive_id or item.state["epoch"] != state["epoch"]
                    or item.state["revision"] > state["revision"] or (
                        item.state["revision"] == state["revision"]
                        and item.state["manifestDigest"] != state["manifestDigest"])):
                raise AdminError(409, "snapshot_expired")
            if index >= len(item.pages):
                raise AdminError(400, "invalid_archive_token")
            _check_revision(requested, item.state["revision"])
        else:
            _check_revision(requested, state["revision"])
            index = 0
            with self.lock:
                self._prune()
                existing = next(((key, s) for key, s in self.entries.items() if s.state == state), None)
            if existing:
                handle, item = existing
            else:
                if not self.build_slot.acquire(blocking=False):
                    raise AdminError(503, "snapshot_capacity")
                try:
                    item = self._capture(db, state)
                    handle = secrets.token_urlsafe(24)
                    if len(item.pages) > 1:
                        with self.lock:
                            # Insertion order gives precedence to recent snapshots. The per-build
                            # slot also bounds peak memory while the index is being encoded.
                            while self.entries and (len(self.entries) >= 16 or
                                    sum(s.size for s in self.entries.values()) + item.size > 2 * SNAPSHOT_BYTES):
                                del self.entries[next(iter(self.entries))]
                            self.entries[handle] = item
                finally:
                    self.build_slot.release()
        next_cursor = (_token("tree-snapshot", archive_id, handle, index + 1)
                       if index + 1 < len(item.pages) else None)
        return {**item.state, "nodes": json.loads(item.pages[index]), "nextCursor": next_cursor}


def _transaction(path: Path, query, *args, write=False):
    from .session_archive import UnsupportedArchiveSchema, open_db

    try:
        with open_db(path) as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            result = query(db, *args)
            db.commit()
            return result
    except UnsupportedArchiveSchema as exc:
        raise AdminError(exc.status, exc.code) from None
    except (sqlite3.Error, OSError):
        raise AdminError(503, "archive_unavailable") from None


class _BlobResponse(StreamingResponse):
    """Hold a WAL read snapshot through download even if the archive is deleted concurrently."""

    def __init__(self, db: sqlite3.Connection, blob: sqlite3.Blob, name: str, mime: str, *, encoded=False, length=None):
        self.db, self.blob = db, blob
        name = str(name).replace("\\", "/").split("/")[-1]
        name = "".join(c for c in name if c.isprintable())[:255] or "attachment"
        source_size = len(blob) - blob.tell() if length is None else length
        size = source_size
        if encoded and size:
            start = blob.tell()
            blob.seek(start + size - min(2, size))
            padding = blob.read(min(2, size)).count(b"=")
            blob.seek(start)
            size = size // 4 * 3 - padding

        def stream():
            remaining = source_size
            while remaining:
                block = blob.read(min(64 * 1024, remaining))
                if not block:
                    raise ValueError("Unexpected end of archive BLOB")
                remaining -= len(block)
                yield base64.b64decode(block, validate=True) if encoded else block

        super().__init__(stream(), media_type=_mime(mime), headers={
            "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name, safe=""),
            "Content-Length": str(size),
        })

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The sync iterator can run on different AnyIO worker threads; the connection is
            # used serially and closed on disconnect, including cancellation before the first chunk.
            self.blob.close()
            self.db.close()


def _check_published_revision(db: sqlite3.Connection, session_id: str, revision: str | None) -> None:
    published = db.execute("SELECT revision FROM archives WHERE id=? AND deleted=0 AND revision>0",
                           (session_id,)).fetchone()
    if published is None:
        raise AdminError(404, "session_not_found")
    _check_revision(revision, published[0])


def _download(path: Path, session_id: str, token: str, *, export: bool = False, revision: str | None = None) -> Response:
    from .session_archive import is_current_archive

    keys = _unpack(token)
    try:
        archive = existing_archive_path(path)
        if archive is None:
            raise AdminError(404, "attachment_not_found")
        db = sqlite3.connect(readonly_archive_uri(archive), uri=True, timeout=5,
                             isolation_level=None, check_same_thread=False)
    except (sqlite3.Error, OSError):
        raise AdminError(503, "archive_unavailable") from None
    try:
        db.execute("BEGIN")
        if not is_current_archive(db):
            raise AdminError(409, "archive_format_unsupported")
        _check_published_revision(db, session_id, revision)
        if export and len(keys) == 1 and _valid_id(keys[0]):
            row = db.execute("SELECT payload_id FROM archive_messages WHERE archive_id=? AND id=?",
                             (session_id, keys[0])).fetchone()
            if row:
                blob = db.blobopen("archive_payloads", "data", row[0], readonly=True)
                return _BlobResponse(db, blob, "message.json", "application/json")
        elif (not export and len(keys) == 3 and keys[0] == "original" and _valid_id(keys[1])
              and type(keys[2]) is int and 0 <= keys[2] <= _MAX_INT):
            row = db.execute("""SELECT payload_id,name,mime FROM archive_originals
                                WHERE archive_id=? AND message_id=? AND idx=?""",
                             (session_id, keys[1], keys[2])).fetchone()
            if row:
                blob = db.blobopen("archive_payloads", "data", row[0], readonly=True)
                return _BlobResponse(db, blob, row[1], row[2])
        elif (not export and len(keys) == 4 and keys[0] == "saved" and _valid_id(keys[1])
              and type(keys[2]) is int and 0 <= keys[2] <= _MAX_INT and keys[3] in ("base64Data", "base64Url", "content")):
            row = db.execute("SELECT view,payload_id,length(data) FROM archive_messages WHERE archive_id=? AND id=?",
                             (session_id, keys[1])).fetchone()
            if row and row[0]:
                extras = json.loads(row[0]).get("extra", [])
                descriptors = (extras[keys[2]].get("_archiveDownloads", [])
                               if keys[2] < len(extras) and isinstance(extras[keys[2]], dict) else [])
                entry = next((x for x in descriptors if x.get("id") == token), None)
                if entry:
                    if "encodedRange" in entry:
                        # The offsets were verified against this exact message at commit time.
                        offset, length = entry["encodedRange"]
                        blob = db.blobopen("archive_payloads", "data", row[1], readonly=True)
                        blob.seek(offset)
                        return _BlobResponse(db, blob, entry["name"], entry["mime"], encoded=True, length=length)
                    # Project once in SQLite to a temporary, connection-local BLOB. Repeated
                    # json_extract per HTTP chunk would keep reparsing the whole WebUI export.
                    db.execute("CREATE TEMP TABLE saved(payload BLOB)")
                    from .session_archive import COMPACT_MESSAGE_THRESHOLD, MAX_JSON_RECORD, ArchiveError, _json

                    if row[2] >= COMPACT_MESSAGE_THRESHOLD:
                        # A small saved field can share a message with hundreds of MiB of
                        # media. json_extract would parse the entire wire object into RAM.
                        from .session_large_record import read_large_message

                        try:
                            with db.blobopen("archive_payloads", "data", row[1], readonly=True) as source:
                                parts = iter(lambda: source.read(256 * 1024), b"")
                                _, projected, spans = read_large_message(parts, None, MAX_JSON_RECORD, _json)
                        except ArchiveError as exc:
                            raise AdminError(exc.status, exc.code) from None
                        span = spans.get((keys[2], keys[3]))
                        if span:
                            blob = db.blobopen("archive_payloads", "data", row[1], readonly=True)
                            blob.seek(span.data)
                            return _BlobResponse(db, blob, entry["name"], entry["mime"],
                                                 encoded=True, length=span.encoded_size)
                        data = projected["extra"][keys[2]][keys[3]]
                        db.execute("INSERT INTO saved VALUES (CAST(? AS BLOB))", (data,))
                    else:
                        db.execute("""INSERT INTO saved SELECT CAST(json_extract(CAST(data AS TEXT), ?) AS BLOB)
                                      FROM archive_messages WHERE archive_id=? AND id=?""",
                                   (f"$.extra[{keys[2]}].{keys[3]}", session_id, keys[1]))
                    blob = db.blobopen("saved", "payload", 1, readonly=True, name="temp")
                    if keys[3] == "base64Url":
                        prefix = blob.read(256)
                        blob.seek(prefix.index(b",") + 1)
                    return _BlobResponse(db, blob, entry["name"], entry["mime"], encoded=keys[3] != "content")
        raise AdminError(404, "attachment_not_found")
    except (sqlite3.Error, OSError) as exc:
        db.close()
        if getattr(exc, "sqlite_errorcode", 0) & 0xff in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_FORMAT):
            raise AdminError(409, "archive_format_unsupported") from None
        raise AdminError(503, "archive_unavailable") from None
    except BaseException:
        db.close()
        raise


def session_routes(path: Path) -> list[Route]:
    from .admin import _object
    snapshots = _TreeSnapshots()

    async def sessions(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(_transaction, path, _sessions, request))

    def title(request: Request) -> Response:
        result = _transaction(path, _title, request.path_params["session_id"])
        return Response(_json_bytes(result), media_type="application/json")

    def detail(request: Request) -> Response:
        return Response(_json_bytes(_transaction(path, _detail, request)), media_type="application/json")

    def state(request: Request) -> Response:
        return JSONResponse(_transaction(path, _session_state, request.path_params["session_id"]))

    def view(request: Request) -> Response:
        return Response(_json_bytes(_transaction(path, _first_view, request)), media_type="application/json")

    def tree(request: Request) -> Response:
        snapshot = request.query_params.get("snapshot")
        if snapshot not in (None, "1"):
            raise AdminError(400, "invalid_fields")
        read = snapshots.page if snapshot else _tree
        return Response(_json_bytes(_transaction(path, read, request)), media_type="application/json")

    def label(request: Request) -> Response:
        return Response(_json_bytes(_transaction(path, _label, request)), media_type="application/json")

    async def read_messages(request: Request) -> Response:
        body = await _object(request, required={"ids", "revision"})
        ids, revision = body["ids"], body["revision"]
        if (not isinstance(ids, list) or not 0 < len(ids) <= PAGE_SIZE or not all(_valid_id(key) for key in ids)
                or len(set(ids)) != len(ids) or type(revision) is not int or not 1 <= revision <= _MAX_INT):
            raise AdminError(400, "invalid_fields")

        def read_page():
            result = _transaction(path, _read_messages, request.path_params["session_id"], ids, revision)
            return Response(_json_bytes(result), media_type="application/json")

        return await run_in_threadpool(read_page)

    async def delete(request: Request) -> Response:
        from .session_archive import delete_archives

        body = await _object(request, required={"ids"})
        ids = body["ids"]
        if not isinstance(ids, list) or not 0 < len(ids) <= MAX_DELETE_IDS or not all(_valid_id(key) for key in ids):
            raise AdminError(400, "invalid_fields")
        count = await run_in_threadpool(_transaction, path, delete_archives, list(dict.fromkeys(ids)), write=True)
        snapshots.discard(set(ids))
        return JSONResponse({"deleted": count})

    def download(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        revision = request.query_params.get("revision")
        if request.method == "HEAD":
            # The UI checks for a stale detail page before the browser starts a native download.
            # Do not allocate, decode or even open a payload during this preflight.
            _transaction(path, _check_published_revision, session_id, revision)
            return Response(status_code=204)
        export = "export_id" in request.path_params
        token = request.path_params["export_id" if export else "token"]
        return _download(path, session_id, token, export=export, revision=revision)

    prefix = API_PATH + "/sessions"
    return [
        Route(prefix, sessions),
        Route(prefix + "/delete", delete, methods=["POST"]),
        Route(prefix + "/{session_id}", detail),
        Route(prefix + "/{session_id}/state", state),
        Route(prefix + "/{session_id}/view", view),
        Route(prefix + "/{session_id}/title", title),
        Route(prefix + "/{session_id}/tree", tree),
        Route(prefix + "/{session_id}/label", label),
        Route(prefix + "/{session_id}/messages/read", read_messages, methods=["POST"]),
        Route(prefix + "/{session_id}/attachments/{token}", download),
        Route(prefix + "/{session_id}/messages/{export_id}/export", download),
    ]
