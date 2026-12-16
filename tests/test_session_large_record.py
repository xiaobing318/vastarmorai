"""Verify large WebUI attachment records through the gateway and authenticated admin."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from starlette.applications import Starlette

from tests.test_session_admin import ADMIN, CHAT, PREFIX, clients, login, message, publish
from vastarmorai_service_manager import admin, state, session_archive


async def test_large_projection_preserves_other_strings_and_mixed_attachments(tmp_path, monkeypatch):
    monkeypatch.setattr(session_archive, "COMPACT_MESSAGE_THRESHOLD", 32 * 1024)
    data = bytes(range(256)) * 512
    preview = "data:image/png;base64," + base64.b64encode(data).decode()
    untouched = base64.b64encode(data[:32768]).decode()
    extras = [
        {"type": "IMAGE", "name": "preview.png", "base64Url": preview},
        {"type": "AUDIO", "name": "tiny.wav", "base64Data": "aGk=", "size": 2, "mimeType": "audio/wav"},
        {"type": "TEXT", "name": "small.txt", "content": "会话中的资料"},
    ]
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, "mix", [message("mix", "user1", "user", 1, extra=extras, content=untouched)])
        session = (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        path = f"{PREFIX}/{session}"
        displayed = (await manager.get(path)).json()["messages"][0]
        assert displayed["content"] == untouched
        for extra, expected in zip(displayed["extra"], [data, b"hi", "会话中的资料".encode()], strict=True):
            token = extra["_archiveDownloads"][0]["id"]
            response = await manager.get(f"{path}/attachments/{token}")
            assert response.content == expected


def make_pdf(path: Path, size: int) -> None:
    """Create an exact-sized single-page PDF without materializing the page stream."""
    header = b"%PDF-1.4\n"
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R >>\nendobj\n",
    ]
    offsets = []
    for item in objects:
        offsets.append(len(header))
        header += item
    offsets.append(len(header))
    header += b"4 0 obj\n<< /Length %010d >>\nstream\n"
    end_object = b"\nendstream\nendobj\n"
    xref = b"xref\n0 5\n0000000000 65535 f \n"
    xref += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    xref += b"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n%010d\n%%EOF\n"
    # The placeholder for the xref offset occupies ten bytes; EOF contains two literal % signs.
    trailer = xref.replace(b"%010d", b"0000000000")
    trailer = xref.replace(b"%010d", f"{size - len(trailer):010d}".encode())
    prefix = header.replace(b"%010d", b"0000000000")
    stream_size = size - len(prefix) - len(end_object) - len(trailer)
    prefix = header.replace(b"%010d", f"{stream_size:010d}".encode())
    block = b"q Q\n" * 16384
    with path.open("wb") as out:
        out.write(prefix)
        remaining = stream_size
        while remaining >= len(block):
            out.write(block)
            remaining -= len(block)
        out.write(b" " * remaining)
        out.write(end_object + trailer)
    assert path.stat().st_size == size


def make_message(path: Path, pdf: Path) -> None:
    row = {"id": "m", "convId": "bulk", "timestamp": 5, "type": "text", "role": "user",
           "parent": None, "children": [], "extra": [
               {"base64Data": "PAYLOAD_MARKER", "name": "大附件.pdf", "mimeType": "application/pdf",
                "type": "PDF", "size": pdf.stat().st_size, "content": "One page"}],
           "content": "Read the attached page.", "model": "test model"}
    prefix, suffix = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode().split(b"PAYLOAD_MARKER")
    with pdf.open("rb") as source, path.open("wb") as out:
        out.write(prefix)
        # All non-final writes must be multiples of three to avoid interior Base64 padding.
        while part := source.read(3 * 65536):
            out.write(base64.b64encode(part))
        out.write(suffix)


async def stage_file(writer, context, key, path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    size = path.stat().st_size
    count = (size + session_archive.CHUNK - 1) // session_archive.CHUNK
    with path.open("rb") as source:
        for index in range(count):
            data = source.read(session_archive.CHUNK)
            response = await writer.post("/vastarmorai/archive/chunk", json={
                **context, "key": key, "index": index, "total": count, "sha256": digest,
                "data": base64.b64encode(data).decode("ascii"),
            })
            assert response.status_code == 200, (key, index, response.text)
    return {"key": key, "size": size, "sha256": digest}


async def downloaded_digest(app, manager, endpoint, revision):
    """httpx's ASGITransport buffers complete responses. Hash the ASGI send stream instead."""
    request = manager.build_request("GET", endpoint, params={"revision": revision})
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "method": "GET",
        "http_version": "1.1", "scheme": "http", "path": request.url.path, "query_string": request.url.query,
        "headers": [(k.lower(), v) for k, v in request.headers.raw], "server": ("127.0.0.1", 31811),
        "client": ("127.0.0.1", 46000),
    }
    digest = hashlib.sha256()
    length = 0
    headers = {}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(event):
        nonlocal length
        if event["type"] == "http.response.start":
            assert event["status"] == 200
            headers.update(event["headers"])
        elif event["type"] == "http.response.body":
            part = event.get("body", b"")
            digest.update(part)
            length += len(part)

    await app(scope, receive, send)
    assert int(headers[b"content-length"]) == length
    assert headers[b"cache-control"] == b"no-store"
    assert headers[b"x-content-type-options"] == b"nosniff"
    return length, digest.hexdigest()


@pytest.fixture
def attachment_workspace(tmp_path):
    # Pytest retains recent tmp_path directories; the optional large case uses
    # hundreds of MiB of disposable, synthetic input and database files.
    with TemporaryDirectory(dir=tmp_path) as directory:
        yield Path(directory)


@pytest.mark.parametrize("size", [
    512 * 1024 + 1,
    pytest.param(97 * 1024 * 1024, id="97-MiB", marks=pytest.mark.skipif(
        os.environ.get("RUN_LARGE_ARCHIVE_TEST") != "1", reason="set RUN_LARGE_ARCHIVE_TEST=1 for the 97 MiB release check")),
])
async def test_large_saved_and_original_attachments_and_export(attachment_workspace, monkeypatch, size):
    tmp_path = attachment_workspace
    if size < 1024**2:
        monkeypatch.setattr(session_archive, "COMPACT_MESSAGE_THRESHOLD", 32 * 1024)
    pdf = tmp_path / "input.pdf"
    record = tmp_path / "exported-message.json"
    header = tmp_path / "header.json"
    make_pdf(pdf, size)
    make_message(record, pdf)
    if size > 96 * 1024**2:
        assert record.stat().st_size > 128 * 1024**2
    header.write_bytes(b'{"id":"bulk","name":"PDF","lastModified":5,"currNode":"m"}')
    manager_app = admin.create_admin_app(object(), state.default_config_path(), tmp_path, 31811, tmp_path)
    writer_app = Starlette(routes=session_archive.archive_routes(tmp_path / "sessions.sqlite3", [CHAT]))
    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app=writer_app), base_url=CHAT,
                          headers={"Origin": CHAT, "x-archive-source": "39" * 32}) as writer,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=manager_app), base_url=ADMIN,
                          headers={"Origin": ADMIN}) as manager,
    ):
        epoch = (await writer.post("/vastarmorai/archive/open", json={"convId": "bulk"})).json()["epoch"]
        context = {"convId": "bulk", "epoch": epoch, "revision": 1}
        items = [await stage_file(writer, context, key, file) for key, file in (
            ("header", header), ("message:m", record), ("original:pdf", pdf))]
        originals = [{"key": "original:pdf", "messageId": "m", "index": 0,
                      "name": "大附件.pdf", "mime": "application/pdf"}]
        response = await writer.post("/vastarmorai/archive/commit", json={
            **context, "baseline": True, "items": items, "originals": originals})
        assert response.status_code == 200, response.text
        assert (await manager.get(PREFIX)).status_code == 401
        await login(manager)
        summary = (await manager.get(PREFIX)).json()["sessions"][0]
        assert summary["questionCount"] == 1 and summary["models"] == ["test model"]
        base = PREFIX + "/" + summary["id"]
        tree = (await manager.get(base + "/tree")).json()
        assert tree["currNode"] == "m" and tree["nextCursor"] is None
        assert [(node["id"], node["preview"]) for node in tree["nodes"]] == [("m", "Read the attached page.")]
        label = await manager.get(base + "/label", params={"message": "m", "revision": tree["revision"]})
        assert label.json() == {"text": "Read the attached page.", "nextCursor": None}
        selection = await manager.post(base + "/messages/read", json={"ids": ["m"], "revision": tree["revision"]})
        assert selection.is_success, selection.text[:500]
        detail = selection.json()
        assert detail["consumed"] == 1
        message = detail["messages"][0]
        extra = message["extra"][0]
        assert "base64Data" not in extra
        assert message["content"] == "Read the attached page." and extra["content"] == "One page"
        original = detail["originals"][0]
        assert original["size"] == size and original["sha256"] == items[2]["sha256"]
        paths = [
            ("/attachments/" + original["id"], items[2]),
            ("/attachments/" + extra["_archiveDownloads"][0]["id"], items[2]),
            ("/messages/" + message["_archiveExportId"] + "/export", items[1]),
        ]
        for path, expected in paths:
            assert await downloaded_digest(manager_app, manager, base + path, tree["revision"]) == (
                expected["size"], expected["sha256"])
