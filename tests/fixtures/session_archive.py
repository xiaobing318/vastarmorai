"""Archive packets, browser requests and publication helpers."""
from __future__ import annotations

import base64
import hashlib
import json
from contextlib import contextmanager

from starlette.applications import Starlette
from starlette.testclient import TestClient

from vastarmorai_service_manager import session_archive


ORIGIN = "http://127.0.0.1:31810"
CONVERSATION = "conv_short-id"
SOURCE = "01" * 32
CHUNK_SIZE = 256 * 1024


@contextmanager
def browser(database, source=SOURCE):
    app = Starlette(routes=session_archive.archive_routes(database, [ORIGIN]))
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN, "x-archive-source": source}) as client:
        yield client


def post(client, operation, payload, **kwargs):
    return client.post("/vastarmorai/archive/" + operation, json={"convId": CONVERSATION, **payload}, **kwargs)


def body(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def message(identifier, role, content, parent=None, **fields):
    return {
        "id": identifier, "convId": CONVERSATION, "timestamp": 100, "type": "text",
        "role": role, "content": content, "parent": parent, "children": [], **fields,
    }


def header(current="u1"):
    return body({"id": CONVERSATION, "name": "Test session", "lastModified": 100, "currNode": current})


def packets(epoch, revision, key, value):
    digest = hashlib.sha256(value).hexdigest()
    chunks = [value[offset:offset + CHUNK_SIZE] for offset in range(0, len(value), CHUNK_SIZE)] or [b""]
    return [
        {"epoch": epoch, "revision": revision, "key": key, "sha256": digest,
         "index": index, "total": len(chunks), "data": base64.b64encode(chunk).decode("ascii")}
        for index, chunk in enumerate(chunks)
    ]


def manifest(epoch, revision, records, *, baseline=True, originals=(), base_revision=None):
    result = {
        "epoch": epoch, "revision": revision, "baseline": baseline, "originals": list(originals),
        "items": [
            {"key": key, "size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
            for key, value in records.items()
        ],
    }
    if base_revision is not None:
        result["baseRevision"] = base_revision
    return result


def stage(client, epoch, revision, records):
    for key, value in records.items():
        for packet in packets(epoch, revision, key, value):
            response = post(client, "chunk", packet)
            assert response.is_success, response.text


def publish(client, epoch, revision, records, **kwargs):
    stage(client, epoch, revision, records)
    response = post(client, "commit", manifest(epoch, revision, records, **kwargs))
    assert response.is_success, response.text
