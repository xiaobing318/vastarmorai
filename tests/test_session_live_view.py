"""Read a changing archive through the authenticated management API."""
import asyncio
import hashlib
import sqlite3
from contextlib import closing, contextmanager
from threading import Event

import pytest

from tests.test_session_admin import PREFIX, clients, login, message, publish
from tests.test_session_archive import body, packets
from tests.test_session_tree_admin import allow_index_reads_only
from vastarmorai_service_manager import session_admin, session_archive
from vastarmorai_service_manager.admin_auth import API_PATH


async def test_unpublished_state_and_first_view_use_the_same_archive_id(tmp_path, monkeypatch):
    conv = "first-conversation"
    question = message(conv, "question", "user", 1, content="How does it work?")
    async with clients(tmp_path) as (manager, writer):
        # An actual upload allocates the v3 ID before the first complete revision.
        for packet in packets(1, 1, "message:question", body(question)):
            response = await writer.post("/vastarmorai/archive/chunk", json={"convId": conv, **packet})
            assert response.is_success, response.text
        with closing(sqlite3.connect(tmp_path / "sessions.sqlite3")) as db:
            archive_id, = db.execute("SELECT id FROM archives WHERE conv_id=?", (conv,)).fetchone()
        path = f"{PREFIX}/{archive_id}"
        for endpoint in ("/state", "/view", "/tree?snapshot=1"):
            assert (await manager.get(path + endpoint)).status_code == 401
        await login(manager)
        state = (await manager.get(path + "/state")).json()
        assert (state["id"], state["epoch"], state["revision"], state["syncState"]) == (archive_id, 1, 0, "pending")
        empty = (await manager.get(path + "/view")).json()
        assert empty["selectedId"] is None
        assert empty["messages"] == empty["nodes"] == []
        await publish(writer, conv, [question])
        open_db = session_archive.open_db

        @contextmanager
        def state_metadata_only(db_path):
            with open_db(db_path) as db:
                def authorize(action, table, column, *_):
                    if action == sqlite3.SQLITE_READ and (
                        table not in {"archives", "archive_batches"} or column == "header"
                    ):
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                db.set_authorizer(authorize)
                yield db

        with monkeypatch.context() as patch:
            patch.setattr(session_archive, "open_db", state_metadata_only)
            published = (await manager.get(path + "/state")).json()
        assert (published["id"], published["epoch"], published["revision"]) == (archive_id, 1, 1)
        assert published["currNode"] == question["id"] and len(published["manifestDigest"]) == 64
        assert (await manager.get(path + "/view")).json()["selectedId"] == question["id"]


async def test_first_view_returns_selected_body_and_same_revision_attachment_digest(tmp_path, monkeypatch):
    conv = "chain"
    nodes = [message(conv, str(i), "assistant", i, parent=str(i - 1) if i else None,
                     content="正文" * 700) for i in range(28)]
    chosen = nodes[-1]
    chosen["content"] = "the selected reply"
    chosen["extra"] = [{"type": "text", "name": "report.txt", "content": "saved view"}]
    original = b"the input bytes"
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, conv, nodes,
                      originals=[("original:attachment", original, chosen["id"], 0, "report.txt", "text/plain")])
        path = PREFIX + "/" + (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        # Keep the first-screen byte budget small; the selected message must still be readable.
        monkeypatch.setattr(session_admin, "PAGE_BYTES", 2048)
        view = (await manager.get(path + "/view")).json()
        assert [node["id"] for node in view["nodes"]] == [str(i) for i in range(8, 28)]
        assert [record["id"] for record in view["messages"]] == [chosen["id"]]
        assert view["consumed"] == 1 and view["revision"] == 1
        record, = view["messages"]
        assert record["_archiveSHA256"] == hashlib.sha256(body(chosen)).hexdigest()
        assert record["_archiveExportId"] and record["extra"][0]["_archiveDownloads"]
        file, = view["originals"]
        assert (file["messageId"], file["sha256"]) == (chosen["id"], hashlib.sha256(original).hexdigest())
        selected = (await manager.get(path + "/view", params={"selected": "3"})).json()
        assert selected["selectedId"] == "3"
        assert [node["id"] for node in selected["nodes"]] == ["0", "1", "2", "3"]
        assert not selected["messages"]
        full = await manager.post(path + "/messages/read", json={"revision": 1, "ids": ["3"]})
        assert full.json()["messages"][0]["content"] == nodes[3]["content"]
        missing = (await manager.get(path + "/view", params={"selected": "absent"})).json()
        assert missing["selectedId"] is None and missing["nodes"] == missing["messages"] == []


async def test_first_view_defers_over_budget_attachment_descriptions_as_one_message(tmp_path, monkeypatch):
    monkeypatch.setattr(session_admin, "PAGE_BYTES", 2048)
    conv = "files"
    originals = [(f"original:{i}", b"x", "q", i, f"{i}-" + "a" * 230 + ".txt", "text/plain") for i in range(20)]
    extras = [{"type": "text", "size": 1} for _ in originals]
    record = message(conv, "q", "user", 1, content="Review these files", extra=extras)
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, conv, [record], originals=originals)
        path = PREFIX + "/" + (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        view = (await manager.get(path + "/view")).json()
        assert view["selectedId"] == "q" and view["nodes"][0]["preview"] == record["content"]
        assert view["messages"] == view["originals"] == [] and view["consumed"] == 0
        full = await manager.post(path + "/messages/read", json={"ids": ["q"], "revision": view["revision"]})
        assert full.json()["messages"][0]["id"] == "q"
        assert [file["name"] for file in full.json()["originals"]] == [original[4] for original in originals]


async def test_first_view_state_topology_and_body_share_one_read_transaction(tmp_path, monkeypatch):
    conv = "switch-during-read"
    original = message(conv, "answer", "assistant", 1, content="the original answer")
    changed = {**original, "content": "the later answer"}
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, conv, [original])
        path = PREFIX + "/" + (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        reading_nodes = Event()
        writer_committed = Event()
        open_db = session_archive.open_db

        @contextmanager
        def pause_reader_after_metadata(db_path):
            with open_db(db_path) as db:
                def trace(statement):
                    query = statement.lower()
                    if "select" in query and "archive_tree_nodes" in query and not reading_nodes.is_set():
                        reading_nodes.set()
                        writer_committed.wait(5)

                db.set_trace_callback(trace)
                yield db

        monkeypatch.setattr(session_archive, "open_db", pause_reader_after_metadata)
        pending = asyncio.create_task(manager.get(path + "/view"))
        try:
            assert await asyncio.to_thread(reading_nodes.wait, 5)
            await publish(writer, conv, [changed], revision=2)
        finally:
            writer_committed.set()
            response = await pending
        view = response.json()
        assert view["revision"] == 1
        assert view["nodes"][0]["preview"] == view["messages"][0]["content"] == original["content"]
        assert view["messages"][0]["_archiveSHA256"] == hashlib.sha256(body(original)).hexdigest()
        assert (await manager.get(path + "/view")).json()["messages"][0]["content"] == changed["content"]


async def test_fixed_index_finishes_while_each_page_contends_with_a_new_revision(tmp_path, monkeypatch):
    conv = "continuous"
    monkeypatch.setattr(session_admin, "TREE_PAGE_SIZE", 2)
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        rows = [message(conv, f"n{i}", "user", i, content=f"revision-one-{i}") for i in range(5)]
        await publish(writer, conv, rows, title="Continuous")
        await publish(writer, "other", [message("other", "private", "user", 0)], title="Other")
        paths = {row["title"]: PREFIX + "/" + row["id"] for row in (await manager.get(PREFIX)).json()["sessions"]}
        path = paths["Continuous"]
        with monkeypatch.context() as patch:
            allow_index_reads_only(patch)
            first = (await manager.get(path + "/tree", params={"snapshot": 1})).json()
        old_strict = (await manager.get(path + "/tree")).json()["nextCursor"]
        cross = await manager.get(paths["Other"] + "/tree", params={"snapshot": 1, "cursor": first["nextCursor"]})
        assert 400 <= cross.status_code < 500 and "revision-one" not in cross.text
        assert first["revision"] == 1 and first["currNode"] == "n4"
        cursor = first["nextCursor"]
        collected = list(first["nodes"])
        for revision in (2, 3):
            await publish(writer, conv, [message(conv, "n3", "user", 3, content=f"new-{revision}"),
                                         message(conv, f"added{revision}", "user", 10 + revision)], revision=revision)
            # A client waiting for the next page cannot pin a SQLite WAL snapshot.
            with closing(sqlite3.connect(tmp_path / "sessions.sqlite3", timeout=0)) as db:
                assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            assert (await manager.get(path + "/tree", params={"cursor": old_strict})).status_code == 409
            with monkeypatch.context() as patch:
                allow_index_reads_only(patch)
                response = await manager.get(path + "/tree", params={"snapshot": 1, "cursor": cursor, "revision": 1})
            assert response.status_code == 200, response.text
            page = response.json()
            assert page["revision"] == first["revision"] and page["currNode"] == first["currNode"]
            collected.extend(page["nodes"])
            cursor = page["nextCursor"]
        assert cursor is None
        assert [(n["id"], n["preview"]) for n in collected] == [(r["id"], r["content"]) for r in rows]
        current = (await manager.get(path + "/view", params={"selected": "n3"})).json()
        assert current["revision"] == 3 and current["messages"][0]["content"] == "new-3"
        params = {"snapshot": 1, "cursor": first["nextCursor"]}
        await manager.post(API_PATH + "/logout", json={})
        assert (await manager.get(path + "/tree", params=params)).status_code == 401
        await login(manager)
        assert (await manager.post(PREFIX + "/delete", json={"ids": [first["id"]]})).json() == {"deleted": 1}
        for endpoint, query in (("/state", {}), ("/view", {}), ("/tree", params)):
            assert (await manager.get(path + endpoint, params=query)).status_code == 404


@pytest.mark.parametrize("limit", ["expiry", "capacity"])
async def test_index_limit_does_not_block_first_view(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(session_admin, "TREE_PAGE_SIZE", 1)
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, "limits", [message("limits", "parent", "user", 0),
                                         message("limits", "child", "assistant", 1, parent="parent")])
        path = PREFIX + "/" + (await manager.get(PREFIX)).json()["sessions"][0]["id"]
        if limit == "capacity":
            monkeypatch.setattr(session_admin, "SNAPSHOT_BYTES", 1)
            response = await manager.get(path + "/tree", params={"snapshot": 1})
            assert response.status_code == 503 and response.json()["error"] == "snapshot_capacity"
        else:
            monkeypatch.setattr(session_admin, "SNAPSHOT_TTL", 0)
            response = await manager.get(path + "/tree", params={"snapshot": 1})
            assert response.is_success, response.text
            page = await manager.get(path + "/tree", params={"snapshot": 1, "cursor": response.json()["nextCursor"]})
            assert page.status_code == 409 and page.json()["error"] == "snapshot_expired"
        assert (await manager.get(path + "/view")).json()["selectedId"] == "child"
