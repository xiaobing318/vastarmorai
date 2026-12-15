"""Exercise the branch reader through the same archive and admin routes as the WebUI."""
import json
import sqlite3
from contextlib import contextmanager

from tests.test_session_admin import PREFIX, clients, login, message, publish
from vastarmorai_service_manager import session_admin, session_archive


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


async def test_tree_is_paged_index_only_and_tool_ownership_uses_the_entire_session(tmp_path, monkeypatch):
    monkeypatch.setattr(session_admin, "TREE_PAGE_SIZE", 2)
    conv = "branches"
    calls = [{"id": "reused", "function": {"arguments": "private arguments"}}]
    records = [
        message(conv, "root", "system", 9, type="root", content=""),
        message(conv, "ask", "user", 1, parent="root", content="A" * 500 + "全文尾部"),
        message(conv, "a", "assistant", 3, parent="ask",
                toolCalls=json.dumps(calls + [{"id": "duplicate"}, {"id": "duplicate"}])),
        message(conv, "t", "tool", 2, parent="a", toolCallId="reused"),
        message(conv, "same-owner", "tool", 2, parent="a", toolCallId="duplicate"),
        message(conv, "indirect", "tool", 4, parent="ask", toolCallId="unique"),
        message(conv, "ambiguous", "tool", 4, parent="ask", toolCallId="reused"),
        message(conv, "unrelated", "tool", 5, parent="root", toolCallId="elsewhere"),
        message(conv, "orphan", "user", 5, parent="missing-parent"),
        message(conv, "answer", "assistant", 6, parent="t"),
        message(conv, "b", "assistant", 7, parent="ask", toolCalls=calls + [{"id": "unique"}]),
    ]
    async with clients(tmp_path) as (manager, writer):
        assert (await manager.get(f"{PREFIX}/private/tree")).status_code == 401
        assert (await manager.get(f"{PREFIX}/private/label")).status_code == 401
        assert (await manager.post(f"{PREFIX}/private/messages/read", json={"ids": ["a"], "revision": 1})).status_code == 401
        await login(manager)
        await publish(writer, conv, records, title="A different, lengthy conversation title")
        await publish(writer, "other", [message("other", "independent", "assistant", 1,
                                                toolCalls=[{"id": "elsewhere"}, {"id": "unique"}])])
        ledger = (await manager.get(PREFIX)).json()["sessions"]
        by_title = {row["title"]: PREFIX + "/" + row["id"] for row in ledger}
        path = by_title["A different, lengthy conversation title"]
        other_path = by_title["屏幕 other"]

        with monkeypatch.context() as patch:
            allow_index_reads_only(patch)
            params = {}
            collected = []
            cursors = []
            while True:
                response = await manager.get(path + "/tree", params=params)
                assert response.status_code == 200, response.text
                page = response.json()
                assert page["currNode"] == "b" and page["revision"] == 1 and page["syncState"] == "committed"
                assert "private arguments" not in response.text and "全文尾部" not in response.text
                assert len(page["nodes"]) <= 2
                collected.extend(page["nodes"])
                if not page["nextCursor"]:
                    break
                assert page["nextCursor"] not in cursors
                cursors.append(page["nextCursor"])
                params = {"cursor": page["nextCursor"], "revision": 1}
            assert cursors
        nodes = {node["id"]: node for node in collected}
        assert len(collected) == len(nodes) == len(records)
        assert nodes["ask"]["parent"] == "root" and nodes["ask"]["labelTruncated"]
        assert (nodes["t"]["toolOwner"], nodes["t"]["toolCallIndex"]) == ("a", 0)
        assert (nodes["same-owner"]["toolOwner"], nodes["same-owner"]["toolCallIndex"]) == ("a", None)
        assert nodes["answer"]["parent"] == "t" and nodes["indirect"]["parent"] == "ask"
        assert (nodes["indirect"]["toolOwner"], nodes["indirect"]["toolCallIndex"]) == ("b", 1)
        for identifier in ("ambiguous", "unrelated"):
            assert nodes[identifier]["toolOwner"] is None and nodes[identifier]["toolCallIndex"] is None
        assert nodes["orphan"]["parent"] == "missing-parent"
        assert (await manager.get(other_path + "/tree", params={"cursor": cursors[0]})).status_code == 400
        assert (await manager.get(path, params={"cursor": cursors[0]})).status_code == 400
        await publish(writer, conv, [message(conv, "later", "user", 10, parent="b")], revision=2)
        old_page = await manager.get(path + "/tree", params={"cursor": cursors[0]})
        assert old_page.status_code == 409 and old_page.json()["error"] == "stale_revision"


async def test_ordered_reads_consume_the_budgeted_prefix_and_scope_every_id(tmp_path):
    conv = "ordered"
    texts = {"first": "小", "a": "A" * (700 * 1024), "b": "B" * (700 * 1024),
             "solo": "C" * (1024 * 1024 + 1), "last": "末尾"}
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        await publish(writer, conv, [message(conv, key, "user", i, content=text)
                                     for i, (key, text) in enumerate(texts.items())])
        await publish(writer, "another", [message("another", "unshared", "user", 9)])
        ledger = (await manager.get(PREFIX)).json()["sessions"]
        path = PREFIX + "/" + next(row["id"] for row in ledger if row["title"].endswith(conv))
        endpoint = path + "/messages/read"
        request_ids = ["last", "b", "a", "solo", "first"]
        consumed = []
        received = []
        while request_ids:
            response = await manager.post(endpoint, json={"ids": request_ids, "revision": 1})
            assert response.status_code == 200, response.text[:500]
            batch = response.json()
            count = batch["consumed"]
            assert 0 < count == len(batch["messages"]) <= len(request_ids)
            assert [row["id"] for row in batch["messages"]] == request_ids[:count]
            assert all(row["content"] == texts[row["id"]] and row["_archiveExportId"] for row in batch["messages"])
            received.extend(row["id"] for row in batch["messages"])
            consumed.append(count)
            request_ids = request_ids[count:]
        assert consumed == [2, 1, 1, 1]
        assert received == ["last", "b", "a", "solo", "first"]
        for missing in ("unshared", "not-in-either-session"):
            result = await manager.post(endpoint, json={"ids": ["solo", missing], "revision": 1})
            assert result.status_code == 404
        for ids in ([], [""], ["\0"], ["x" * 257], ["\ud800"], [str(i) for i in range(21)]):
            result = await manager.post(endpoint, content=json.dumps({"ids": ids, "revision": 1}).encode(),
                                        headers={"content-type": "application/json"})
            assert result.status_code == 400
        assert (await manager.post(endpoint, json={"ids": ["first"], "revision": False})).status_code == 400
        assert (await manager.post(endpoint, json={"ids": ["first"], "revision": 2})).status_code == 409
        assert (await manager.post(endpoint, json={"ids": ["first"], "revision": 1},
                                   headers={"x-csrf-token": "invalid"})).status_code == 403


async def test_label_reassembles_unicode_and_cursor_is_tied_to_archive_revision_and_message(tmp_path, monkeypatch):
    width = session_archive.LABEL_SEGMENT_LENGTH
    text = "界" * (width - 1) + "👩‍💻e\u0301" + "续" * width + "末🌙"
    conv = "labels"
    async with clients(tmp_path) as (manager, writer):
        await login(manager)
        for name in (conv, "second"):
            await publish(writer, name, [message(name, "文/字", "user", 1, content=text),
                                         message(name, "other", "assistant", 2, content="different")])
        ledger = (await manager.get(PREFIX)).json()["sessions"]
        paths = {row["title"].split()[-1]: PREFIX + "/" + row["id"] for row in ledger}
        base = paths[conv]
        label = base + "/label"
        params = {"message": "文/字", "revision": 1}
        with monkeypatch.context() as patch:
            allow_index_reads_only(patch, labels=True)
            initial = await manager.get(label, params=params)
        assert initial.status_code == 200
        first = initial.json()
        cursor = first["nextCursor"]
        assert cursor and len(first["text"]) < len(text)
        for endpoint, wrong in ((label, {**params, "message": "other"}),
                                (paths["second"] + "/label", params),
                                (base + "/tree", {"revision": 1})):
            result = await manager.get(endpoint, params={**wrong, "cursor": cursor})
            assert result.status_code == 400
        pieces = [first["text"]]
        seen = set()
        while cursor:
            assert cursor not in seen
            seen.add(cursor)
            result = await manager.get(label, params={**params, "cursor": cursor})
            assert result.status_code == 200
            data = result.json()
            pieces.append(data["text"])
            cursor = data["nextCursor"]
        assert "".join(pieces) == text
        await publish(writer, conv, [message(conv, "other", "assistant", 3, content="updated")], revision=2)
        stale = await manager.get(label, params={**params, "cursor": first["nextCursor"]})
        assert stale.status_code == 409 and stale.json()["error"] == "stale_revision"
        assert (await manager.get(label, params={"message": "missing", "revision": 2})).status_code == 404
        assert (await manager.post(PREFIX + "/delete", json={"ids": [base.rsplit("/", 1)[-1]]})).is_success
        assert (await manager.get(label, params={**params, "revision": 2})).status_code == 404
        assert (await manager.get(base + "/tree", params={"revision": 2})).status_code == 404
