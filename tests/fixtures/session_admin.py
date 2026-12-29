"""Admin and chat clients sharing an isolated archive."""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
from starlette.applications import Starlette

from tests.admin_client import reader_app

from vastarmorai_service_manager import session_archive
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.session_archive import archive_routes


ADMIN = "http://127.0.0.1:31811"
CHAT = "http://127.0.0.1:31810"
PREFIX = API_PATH + "/sessions"


@asynccontextmanager
async def clients(root: Path):
    manager_app = reader_app(root)
    writer_app = Starlette(routes=archive_routes(root / "sessions.sqlite3", [CHAT]))
    async with (httpx.AsyncClient(transport=httpx.ASGITransport(app=manager_app), base_url=ADMIN,
                                  headers={"Origin": ADMIN}) as manager,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=writer_app), base_url=CHAT,
                                  headers={"Origin": CHAT, "x-archive-source": "39" * 32}) as writer):
        yield manager, writer


async def publish(writer, conv_id, messages, *, originals=(), revision=1, title=None):
    route = "/vastarmorai/archive/"
    opened = await writer.post(route + "open", json={"convId": conv_id})
    assert opened.status_code == 200, opened.text
    epoch = opened.json()["epoch"]
    header = {"type": "session", "harness": "llama.app", "id": conv_id, "name": title if title is not None else "屏幕 " + conv_id,
              "currNode": messages[-1]["id"], "lastModified": 1730000000000, "reasoningEffort": "high"}
    def raw(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()

    entries = [("header", raw(header)), *(("message:" + m["id"], raw(m)) for m in messages)]
    manifest = []
    metadata = []
    for key, content, message_id, idx, name, mime in originals:
        entries.append((key, content))
        metadata.append({"key": key, "messageId": message_id, "index": idx, "name": name, "mime": mime})
    common = {"convId": conv_id, "epoch": epoch, "revision": revision}
    for key, content in entries:
        digest = hashlib.sha256(content).hexdigest()
        manifest.append({"key": key, "size": len(content), "sha256": digest})
        parts = [content[i:i + 262144] for i in range(0, len(content), 262144)] or [b""]
        for index, part in enumerate(parts):
            chunk = await writer.post(route + "chunk", json={
                **common, "key": key, "index": index, "total": len(parts), "sha256": digest,
                "data": base64.b64encode(part).decode(),
            })
            assert 200 <= chunk.status_code < 300, chunk.text
    sent = await writer.post(route + "commit", json={**common, "baseline": revision == 1,
                                                    "items": manifest, "originals": metadata})
    assert 200 <= sent.status_code < 300, sent.text


def message(conv_id, identifier, role, stamp, **fields):
    return {"convId": conv_id, "id": identifier, "role": role, "timestamp": stamp, "type": "text",
            "parent": None, "children": [], "content": "example", **fields}


def allow_index_reads_only(monkeypatch, *, labels=False):
    open_db = session_archive.open_db
    forbidden = {("archives", "header"), ("archive_message_rows", "view"), ("archive_payloads", "data")}
    if not labels:
        forbidden.add(("archive_tree_labels", "text"))

    @contextmanager
    def indexed_only(path):
        with open_db(path) as db:
            def authorize(action, table, column, *_):
                if action == sqlite3.SQLITE_READ and (table, column) in forbidden:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(authorize)
            yield db

    monkeypatch.setattr(session_archive, "open_db", indexed_only)
