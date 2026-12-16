from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sqlite3
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from vastarmorai_service_manager import admin, state, session_admin, session_archive
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.session_archive import archive_routes


ADMIN = "http://127.0.0.1:31811"
CHAT = "http://127.0.0.1:31810"
PREFIX = API_PATH + "/sessions"


@asynccontextmanager
async def clients(root: Path):
    manager_app = admin.create_admin_app(object(), state.default_config_path(), root, 31811, root)
    writer_app = Starlette(routes=archive_routes(root / "sessions.sqlite3", [CHAT]))
    async with (httpx.AsyncClient(transport=httpx.ASGITransport(app=manager_app), base_url=ADMIN,
                                  headers={"Origin": ADMIN}) as manager,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=writer_app), base_url=CHAT,
                                  headers={"Origin": CHAT, "x-archive-source": "39" * 32}) as writer):
        yield manager, writer


async def login(manager):
    response = await manager.post(API_PATH + "/login", json={"password": "xbyang"})
    assert response.status_code == 200
    manager.headers["x-csrf-token"] = response.json()["csrfToken"]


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


async def test_title_endpoint_reads_archived_full_name_only(tmp_path, monkeypatch):
    title = "会话🚀" * 683 + " 最后一个字🌕"
    async with clients(tmp_path) as (manager, writer):
        assert (await manager.get(PREFIX + "/example/title")).status_code == 401
        await login(manager)
        await publish(writer, "long", [message("long", str(i), "user", i) for i in range(25)], title=title)
        for conv, name in (("short", "短标题"), ("empty", ""), ("limit", "A" * 2048)):
            await publish(writer, conv, [message(conv, "q", "user", 1)], title=name)
        rows = {row["title"]: row for row in (await manager.get(PREFIX)).json()["sessions"]}
        assert rows[title[:2048]]["titleMayBeTruncated"] is True
        assert rows[title[:2048]]["titleTruncated"] is True
        assert "titleMayBeTruncated" not in rows["A" * 2048] and "titleTruncated" not in rows["A" * 2048]
        assert "titleMayBeTruncated" not in rows["短标题"] and "titleMayBeTruncated" not in rows[""]
        archive_id = rows[title[:2048]]["id"]
        url = PREFIX + "/" + archive_id + "/title"
        open_db = session_archive.open_db

        @contextmanager
        def headers_only(path):
            with open_db(path) as db:
                def authorize(action, table, column, database, trigger):
                    if action == sqlite3.SQLITE_READ and table != "archives":
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                db.set_authorizer(authorize)
                yield db

        with monkeypatch.context() as patch:
            patch.setattr(session_archive, "open_db", headers_only)
            assert (await manager.get(url)).json() == {"title": title}
            for name in ("短标题", "", "A" * 2048):
                assert (await manager.get(PREFIX + "/" + rows[name]["id"] + "/title")).json() == {"title": name}
        assert (await manager.post(PREFIX + "/delete", json={"ids": [archive_id]})).json() == {"deleted": 1}
        assert (await manager.get(url)).status_code == 404


async def test_list_reports_archive_revision_for_suffix_only_title_change(tmp_path):
    prefix = "字" * 2048
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        messages = [message("same-prefix", "q", "user", 1)]
        await publish(writer, "same-prefix", messages, title=prefix + "旧")
        before = (await manager.get(PREFIX)).json()
        await publish(writer, "same-prefix", messages, revision=2, title=prefix + "新")
        after = (await manager.get(PREFIX)).json()
        first, second = before["sessions"][0], after["sessions"][0]
        assert before["revision"] == after["revision"]  # Membership and ordering did not change.
        assert first["id"] == second["id"] and first["title"] == second["title"] == prefix
        assert first["titleTruncated"] and second["titleTruncated"]
        assert (first["revision"], second["revision"]) == (1, 2)
        assert (await manager.get(PREFIX + "/" + second["id"] + "/title")).json() == {"title": prefix + "新"}


def test_full_title_projects_only_its_json_literal(tmp_path):
    name = '字' * 2048 + '🚀"\\\n\ud800\x00尾'
    with session_archive.open_db(tmp_path / "sessions.sqlite3") as db:
        db.executemany("""INSERT INTO archives(id,source,conv_id,revision,header,name)
                          VALUES (?,'source',?,1,?,?)""", [
            ("long", "long", json.dumps({"metadata": "M" * 1000000, "name": name}).encode(), "bounded"),
            ("missing", "missing", b'{"id":"missing"}', "旧标题"),
            ("null", "null", None, "旧索引"),
        ])

        def limited_row(cursor, values):
            assert all(len(value) < 20000 for value in values if isinstance(value, (bytes, str)))
            return sqlite3.Row(cursor, values)

        db.row_factory = limited_row
        assert session_admin._title(db, "long") == {"title": name}
        assert session_admin._title(db, "missing") == {"title": "旧标题"}
        assert session_admin._title(db, "null") == {"title": "旧索引"}


async def test_title_preview_collapses_visual_spaces_without_reading_headers(tmp_path, monkeypatch):
    padding = " \r\n\t\f" * 500
    js_padding = "\u3000\u00a0\ufeff\v\u1680\u2002\u2028\u2029\u202f\u205f" * 205
    names = {"leading": padding + "显示器", "interior": "A" + padding + "B" * 4000,
             "nbsp": "\u00a0" * 2049, "ideographic": "\u3000" * 2049, "bom": "\ufeff" * 2049,
             "mixed": js_padding, "padded": js_padding + "甲\u00a0\u3000乙" + js_padding,
             "nbsp-prefix": "\u00a0" * 2048 + "显示器", "wide-prefix": "\u3000" * 2048 + "尾",
             "not-js-space": js_padding + "\u0085", "invisible": "\u200b" * 2048 + "后缀",
             "exact": "界" * 2048, "ordinary": "字" * 2050}
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        for conv, name in names.items():
            await publish(writer, conv, [message(conv, "q", "user", 1)], title=name)
        with closing(sqlite3.connect(tmp_path / "sessions.sqlite3")) as db:
            ids = dict(db.execute("SELECT conv_id,id FROM archives"))
        original_title = session_admin._title
        reads = []

        def record_header(db, archive_id):
            reads.append(archive_id)
            return original_title(db, archive_id)

        monkeypatch.setattr(session_admin, "_title", record_header)
        async def previews():
            return {r["id"]: r for r in (await manager.get(PREFIX)).json()["sessions"]}

        def check(row, preview, truncated=False):
            assert row["title"] == preview
            assert row.get("titleTruncated", False) is truncated
            assert row.get("titleMayBeTruncated", False) is truncated

        def check_visual_titles(rows):
            for conv in ("nbsp", "ideographic", "bom", "mixed"):
                check(rows[ids[conv]], "")
            for conv in ("leading", "nbsp-prefix"):
                check(rows[ids[conv]], "显示器")
            check(rows[ids["wide-prefix"]], "尾")
            check(rows[ids["padded"]], "甲\u00a0\u3000乙")
            check(rows[ids["not-js-space"]], "\u0085")
            check(rows[ids["interior"]], "A " + "B" * 2046, True)
            check(rows[ids["invisible"]], "\u200b" * 2048, True)

        rows = await previews()
        check_visual_titles(rows)
        check(rows[ids["exact"]], names["exact"])
        check(rows[ids["ordinary"]], "字" * 2048, True)
        assert reads == []
        for conv, name in names.items():
            path = PREFIX + "/" + ids[conv]
            assert (await manager.get(path + "/title")).json() == {"title": name}
            assert (await manager.get(path)).json()["header"]["name"] == name


async def test_admin_page_boundaries_and_revision_conflicts(tmp_path, monkeypatch):
    monkeypatch.setattr(session_admin, "PAGE_SIZE", 3)
    async with clients(tmp_path) as (manager, writer):
        assert (await manager.get(PREFIX)).status_code == 401
        await login(manager)
        assert (await manager.get(PREFIX)).json()["sessions"] == []
        # Six results follow five assistant messages; not every parallel result leads to currNode.
        conv = "多工具"
        rows = [message(conv, "root", "system", 1, type="root", children=["q"]),
                message(conv, "q", "user", 2, parent="root", children=["a0"])]
        for i in range(5):
            rows.append(message(conv, "a" + str(i), "assistant", 3 + i * 2, reasoningContent="思考",
                                parent="q" if i == 0 else "t" + str(i - 1), model="Qwen",
                                toolCalls=[{"id": "call" + str(i)}]))
            rows.append(message(conv, "t" + str(i), "tool", 4 + i * 2, parent="a" + str(i),
                                toolCallId="call" + str(i), content="证" * 22000 if i == 0 else "结果"))
        rows.append(message(conv, "parallel", "tool", 4, parent="a0", toolCallId="parallel-call"))
        rows[2]["toolCalls"].append({"id": "parallel-call"})
        await publish(writer, conv, rows)
        listed = (await manager.get(PREFIX)).json()["sessions"][0]
        assert listed["questionCount"] == 1 and listed["models"] == ["Qwen"]
        path = PREFIX + "/" + listed["id"]
        result = (await manager.get(path)).json()
        cursor = result["nextCursor"]
        messages = list(result["messages"])
        while result["nextCursor"]:
            result = (await manager.get(path, params={"cursor": result["nextCursor"],
                                                      "revision": result["revision"]})).json()
            messages.extend(result["messages"])
        assert [m["id"] for m in messages] == [m["id"] for m in sorted(rows, key=lambda m: (m["timestamp"], m["id"]))]
        assert next(m for m in messages if m["id"] == "t0")["content"] == "证" * 22000
        assert {m["toolCallId"] for m in messages if m["role"] == "tool"} == {
            "call0", "call1", "call2", "call3", "call4", "parallel-call",
        }
        await publish(writer, conv, [message(conv, "second", "user", 15, parent="t4")], revision=2)
        stale = await manager.get(path, params={"cursor": cursor})
        assert stale.status_code == 409 and stale.json()["error"] == "stale_revision"
        for name in ("chat-a", "chat-b", "chat-c"):
            await publish(writer, name, [message(name, "q", "user", 3)])
        first = (await manager.get(PREFIX)).json()
        last = (await manager.get(PREFIX, params={"cursor": first["nextCursor"]})).json()
        assert len({v["id"] for v in first["sessions"] + last["sessions"]}) == 4
        ids = [first["sessions"][0]["id"], last["sessions"][0]["id"]]
        assert (await manager.post(PREFIX + "/delete", json={"ids": ids},
                                   headers={"x-csrf-token": "invalid"})).status_code == 403
        assert (await manager.post(PREFIX + "/delete", json={"ids": ids})).json() == {"deleted": 2}
        assert (await manager.post(PREFIX + "/delete", json={"ids": ids})).json() == {"deleted": 0}
        assert (await manager.get(PREFIX, params={"cursor": first["nextCursor"]})).status_code == 409
        assert (await manager.get(PREFIX + "/" + ids[0])).status_code == 404


def seed_mixed_ledger(path, count):
    # The first page may include 20 committed rows and 128 distinct live reservations.
    ids = [f"{i:032x}" for i in range(count)]
    with session_archive.open_db(path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.executemany("INSERT INTO archives(id,source,conv_id,revision,received) VALUES(?,?,?,?,1)",
                       [(key, str(i // 32), key, int(i < 20)) for i, key in enumerate(ids)])
        db.commit()
    return ids


@pytest.mark.parametrize("count", [100, 101, 148])
async def test_delete_mixed_ledger_page_in_one_request(tmp_path, count):
    path = tmp_path / "sessions.sqlite3"
    ids = seed_mixed_ledger(path, count)
    async with clients(tmp_path) as (manager, _):
        await login(manager)
        assert len((await manager.get(PREFIX)).json()["sessions"]) == 20
        result = await manager.post(PREFIX + "/delete", json={"ids": ids})
        assert result.status_code == 200 and result.json() == {"deleted": count}
        assert (await manager.post(PREFIX + "/delete", json={"ids": ids})).json() == {"deleted": 0}
    with session_archive.open_db(path) as db:
        assert db.execute("SELECT count(*) FROM archives WHERE deleted=1 AND epoch=2").fetchone()[0] == count
        assert db.execute("SELECT revision FROM archive_catalog").fetchone()[0] == 1


async def test_delete_invalid_or_interrupted_batch_preserves_entire_page(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    ids = seed_mixed_ledger(path, 148)
    async with clients(tmp_path) as (manager, _):
        await login(manager)
        for invalid in [ids + ["extra"], [ids[0], "\x00"], [ids[0], "\ud800"], [ids[0], "\udfff"]]:
            result = await manager.post(PREFIX + "/delete", content=json.dumps({"ids": invalid}),
                                        headers={"content-type": "application/json"})
            assert result.status_code == 400 and result.json()["error"] == "invalid_fields"
        assert (await manager.post(PREFIX + "/delete", json={"ids": ["x" * 256] * 148})).status_code == 413
        with session_archive.open_db(path) as db:
            assert db.execute("SELECT count(*) FROM archives WHERE deleted=0").fetchone()[0] == 148
            db.execute("""CREATE TRIGGER abort_live_delete BEFORE UPDATE OF deleted ON archives
                          WHEN OLD.revision=0 BEGIN SELECT RAISE(ABORT,'interrupt after committed rows'); END""")
        result = await manager.post(PREFIX + "/delete", json={"ids": ids})
        assert result.status_code == 503 and result.json()["error"] == "archive_unavailable"
    with session_archive.open_db(path) as db:
        assert db.execute("SELECT count(*) FROM archives WHERE deleted=0 AND epoch=1").fetchone()[0] == 148
        assert db.execute("SELECT revision FROM archive_catalog").fetchone()[0] == 0


async def test_original_webui_representation_and_snapshot_download(tmp_path, monkeypatch):
    original = b"\xef\xbb\xbf" + "第一行\n".encode() * 13000
    preview = b"example preview" * 5000
    extras = [
        {"name": "原文.txt", "type": "TEXT", "content": original.decode("utf-8-sig")},
        {"name": "预览.webp", "type": "IMAGE", "base64Url": "data:image/png;base64," + base64.b64encode(preview).decode()},
        {"name": "介绍.wav", "type": "AUDIO", "size": 4, "base64Data": base64.b64encode(b"wave").decode(),
         "mimeType": "audio/wav"},
    ]
    conv = "附件"
    source = message(conv, "odd / 附件", "user", 56, extra=extras)
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, conv, [source], originals=[("original:sample", original, source["id"], 0,
                                                          "原文.txt", "text/plain")])
        session_id = (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        path = PREFIX + "/" + session_id
        detail = (await manager.get(path)).json()
        visible = detail["messages"][0]
        assert "base64Url" not in visible["extra"][1]
        assert not visible["extra"][1]["_archiveDownloads"][0]["original"]
        assert visible["extra"][2]["_archiveDownloads"][0]["original"]
        legacy_id = visible["extra"][1]["_archiveDownloads"][0]["id"]
        response = await manager.get(path + "/attachments/" + legacy_id)
        assert response.content == preview and response.headers["content-type"] == "image/png"
        served = detail["originals"][0]
        assert served["sha256"] == hashlib.sha256(original).hexdigest()
        download = path + "/attachments/" + served["id"]
        response = await manager.get(download)
        assert response.content == original and response.headers["cache-control"] == "no-store"
        assert (await manager.get(download, params={"revision": 999})).status_code == 409
        export_link = path + "/messages/" + visible["_archiveExportId"] + "/export"
        with monkeypatch.context() as patch:
            def unexpected_read(*args, **kwargs):
                raise AssertionError("A revision preflight must not open an attachment or export")

            patch.setattr(session_admin, "_download", unexpected_read)
            for link in (download, path + "/attachments/" + legacy_id, export_link):
                head = await manager.head(link, params={"revision": detail["revision"]})
                assert head.status_code == 204 and head.content == b""
                assert (await manager.head(link, params={"revision": 999})).status_code == 409
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["content-disposition"].startswith("attachment; filename*=UTF-8''")
        raw = await manager.get(export_link)
        assert raw.json() == source
        # Keep an actual download pending across a delete. The authorized stream reads the original
        # snapshot; a new download with the deleted id must fail.
        stream = session_admin._download(tmp_path / "sessions.sqlite3", session_id, served["id"])
        first_chunk = asyncio.Event()
        resume = asyncio.Event()
        received = bytearray()

        async def send(event):
            if event["type"] == "http.response.body":
                received.extend(event.get("body", b""))
                if not first_chunk.is_set():
                    first_chunk.set()
                    await resume.wait()

        async def receive():
            await asyncio.Future()

        task = asyncio.create_task(stream({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send))
        try:
            await asyncio.wait_for(first_chunk.wait(), 5)
            assert (await manager.post(PREFIX + "/delete", json={"ids": [session_id]})).json() == {"deleted": 1}
        finally:
            resume.set()
            await asyncio.wait_for(task, 5)
        assert received == original
        assert (await manager.get(download)).status_code == 404
        await manager.post(API_PATH + "/logout", json={})
        assert (await manager.get(download)).status_code == 401


async def test_pending_baseline_and_updates_do_not_surface_partial_content(tmp_path):
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        conv = "pending"
        payload = json.dumps(message(conv, "draft", "assistant", 16, content="unpublished text")).encode()
        partial = {
            "convId": conv, "epoch": 1, "revision": 1, "key": "message:draft", "index": 0, "total": 1,
            "sha256": hashlib.sha256(payload).hexdigest(), "data": base64.b64encode(payload).decode(),
        }
        assert (await writer.post("/vastarmorai/archive/chunk", json=partial)).is_success
        baseline = (await manager.get(PREFIX)).json()
        assert baseline["sessions"] == [] and baseline["pendingCount"] == 1
        await publish(writer, conv, [message(conv, "done", "assistant", 17)])
        summary = (await manager.get(PREFIX)).json()
        assert summary["pendingCount"] == 0 and summary["sessions"][0]["syncState"] == "committed"
        partial["revision"] = 2
        assert (await writer.post("/vastarmorai/archive/chunk", json=partial)).is_success
        entry = (await manager.get(PREFIX)).json()["sessions"][0]
        assert entry["syncState"] == "pending"
        details = (await manager.get(PREFIX + "/" + entry["id"])).json()
        assert details["syncState"] == "pending" and [m["id"] for m in details["messages"]] == ["done"]


@pytest.mark.parametrize("format_kind", ["v2", "non_database", "unmarked_v3", "foreign_v3"])
async def test_existing_archive_format_error_is_actionable_and_leaves_the_database_intact(tmp_path, format_kind):
    path = tmp_path / "sessions.sqlite3"
    if format_kind == "non_database":
        path.write_bytes(b"existing file with a different format")
    else:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE existing(value TEXT)")
            db.execute("INSERT INTO existing VALUES ('preserve')")
            db.execute("PRAGMA user_version=2" if format_kind == "v2" else "PRAGMA user_version=3")
            if format_kind == "foreign_v3":
                db.execute("PRAGMA application_id=123")
    previous = path.read_bytes()
    link = PREFIX + "/archive/messages/" + session_admin._token("m") + "/export"
    async with clients(tmp_path) as (manager, _):
        await login(manager)
        for method, url in (("GET", link), ("HEAD", link), ("GET", PREFIX), ("GET", PREFIX + "/archive/tree"),
                            ("GET", PREFIX + "/archive/label"), ("POST", PREFIX + "/archive/messages/read")):
            if method == "POST":
                received = await manager.post(url, json={"revision": 9, "ids": ["m"]})
            else:
                received = await manager.request(method, url, params={"revision": 9, "message": "m"})
            assert received.status_code == 409
            if method != "HEAD":
                assert received.json()["error"] == "archive_format_unsupported"
    assert path.read_bytes() == previous


def test_download_rechecks_session_database_before_readonly_open(tmp_path, monkeypatch):
    root = tmp_path / "data"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sessions.sqlite3"
    sentinel.write_bytes(b"untouched")
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires privileges")

    def unexpected_open(*args, **kwargs):
        pytest.fail("attachment download opened the redirected archive")

    monkeypatch.setattr(sqlite3, "connect", unexpected_open)
    with pytest.raises(session_admin.AdminError) as error:
        session_admin._download(root / sentinel.name, "session", session_admin._token("message"), export=True)
    assert (error.value.status, error.value.code) == (503, "archive_unavailable")
    assert sentinel.read_bytes() == b"untouched"


async def test_archive_rejects_unsafe_journal_then_recovers_without_restart(tmp_path):
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, "preserve", [message("preserve", "m", "user", 1)])
        journal = tmp_path / "sessions.sqlite3-journal"
        other = tmp_path / "other"
        other.write_bytes(b"untouched")
        journal.hardlink_to(other)
        try:
            for response in (await manager.get(PREFIX),
                             await writer.post("/vastarmorai/archive/open", json={"convId": "preserve"})):
                assert response.status_code == 503
                assert response.json() == {"error": "archive_unavailable"}
        finally:
            journal.unlink()
        assert other.read_bytes() == b"untouched"
        assert (await manager.get(PREFIX)).json()["sessions"][0]["title"] == "屏幕 preserve"
        opened = await writer.post("/vastarmorai/archive/open", json={"convId": "preserve"})
        assert opened.json()["revision"] == 1
