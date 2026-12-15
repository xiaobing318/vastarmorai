from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Barrier, Event
from urllib.parse import unquote, urlsplit

import pytest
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


def test_large_checkpoint_missing_chunk_restart_and_byte_exact_attachments(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    original = b"\xef\xbb\xbf" + b"original input\r\n" * 25000
    user = message("u1", "user", "Read this file", children=["a1"],
                   extra=[{"type": "text", "name": "note.txt", "size": len(original), "content": "converted"}])
    assistant = message("a1", "assistant", "输出" * 90000, "u1", reasoningContent="保存的推理")
    records = {"header": header("a1"), "message:u1": body(user), "message:a1": body(assistant),
               "original:input": original}
    originals = [{"key": "original:input", "messageId": "u1", "index": 0,
                  "name": "note.txt", "mime": "text/plain"}]
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        stage(client, epoch, 1, {"header": records["header"], "message:u1": records["message:u1"]})
        for packet in reversed(packets(epoch, 1, "message:a1", records["message:a1"])):
            assert post(client, "chunk", packet).is_success
            assert post(client, "chunk", packet).is_success
        first, last = packets(epoch, 1, "original:input", original)
        assert post(client, "chunk", last).is_success
        commit = manifest(epoch, 1, records, originals=originals)
        assert 400 <= post(client, "commit", commit).status_code < 500
        with session_archive.open_db(database) as connection:
            assert connection.execute("SELECT COUNT(*) FROM archives WHERE revision > 0").fetchone()[0] == 0

    with browser(database) as client:
        assert post(client, "chunk", first).is_success
        assert post(client, "commit", commit).is_success
        assert post(client, "commit", commit).is_success
        with session_archive.open_db(database) as connection:
            stored_header = connection.execute("SELECT header FROM archives WHERE revision=1").fetchone()[0]
            assert json.loads(stored_header) == json.loads(records["header"])
            rows = connection.execute("SELECT id, data FROM archive_messages").fetchall()
            assert {row["id"]: json.loads(row["data"]) for row in rows} == {"u1": user, "a1": assistant}
            row = connection.execute("SELECT data, sha256, mime, name FROM archive_originals").fetchone()
            assert row["data"] == original and row["sha256"] == hashlib.sha256(original).hexdigest()
            assert (row["mime"], row["name"]) == ("text/plain", "note.txt")


def test_stale_revision_cannot_replace_newer_message_or_drop_a_branch(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    branch = message("other", "assistant", "Alternative answer", "u1")
    user = message("u1", "user", "question", children=["other", "a"])
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        publish(client, epoch, 1, {
            "header": header("a"), "message:u1": body(user), "message:other": body(branch),
            "message:a": body(message("a", "assistant", "", "u1")),
        })
        edited_user = message("u1", "user", "edited question", children=["other", "a"])
        earlier = {"message:a": body(message("a", "assistant", "partial", "u1")),
                   "message:u1": body(edited_user)}
        later = {"message:a": body(message("a", "assistant", "completed", "u1"))}
        stage(client, epoch, 2, earlier)
        stage(client, epoch, 3, later)
        # The later tab cannot assume the preceding edit reached SQLite.
        pending_prefix = manifest(epoch, 3, later, baseline=False, base_revision=2)
        assert post(client, "commit", pending_prefix).status_code == 409
        cumulative = {**earlier, **later}
        publish(client, epoch, 3, cumulative, baseline=False, base_revision=1)
        old = manifest(epoch, 2, earlier, baseline=False, base_revision=1)
        assert post(client, "commit", old).status_code == 409
        with session_archive.open_db(database) as connection:
            answers = dict(connection.execute("SELECT id, data FROM archive_messages"))
            assert json.loads(answers["a"])["content"] == "completed"
            assert json.loads(answers["other"]) == branch
            assert json.loads(answers["u1"]) == edited_user


def test_full_tree_preserves_parallel_tool_results_outside_the_current_path(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    nodes = [
        ("root", "system", None), ("u1", "user", "root"), ("a1", "assistant", "u1"),
        ("t1", "tool", "a1"), ("t2", "tool", "a1"), ("a2", "assistant", "t1"),
        ("t3", "tool", "a2"), ("a3", "assistant", "t3"), ("t4", "tool", "a3"),
        ("t5", "tool", "a3"), ("a4", "assistant", "t4"), ("t6", "tool", "a4"),
        ("a5", "assistant", "t6"),
    ]
    messages = {}
    for index, (identifier, role, parent) in enumerate(nodes):
        children = [child for child, _, owner in nodes if owner == identifier]
        node = message(identifier, role, "x" * 70000 if identifier == "t2" else identifier,
                       parent, timestamp=100 + index, children=children)
        if role == "assistant":
            node["reasoningContent"] = "recorded reasoning"
            node["toolCalls"] = [
                {"id": "call_" + child, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                for child in children if child.startswith("t")
            ]
        if role == "tool":
            node["toolCallId"] = "call_" + identifier
        messages[identifier] = node

    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        records = {"header": header("a5")}
        records.update({"message:" + identifier: body(node) for identifier, node in messages.items()})
        publish(client, epoch, 1, records)
        with session_archive.open_db(database) as connection:
            rows = connection.execute("SELECT id, data FROM archive_messages").fetchall()
            assert {row["id"]: json.loads(row["data"]) for row in rows} == messages


def test_delete_rejects_old_replays_until_foreground_action_establishes_a_new_epoch(tmp_path, monkeypatch):
    database = tmp_path / "sessions.sqlite3"
    records = {"header": header(), "message:u1": body(message("u1", "user", "question"))}
    clock = [1_900_000_000]
    monkeypatch.setattr(session_archive, "_now", lambda: clock[0])
    action = str(uuid.uuid4())
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        publish(client, epoch, 1, records)
        with session_archive.open_db(database) as connection:
            old_id = connection.execute("SELECT id FROM archives").fetchone()[0]
            connection.execute("BEGIN IMMEDIATE")
            assert session_archive.delete_archives(connection, [old_id]) == 1
            connection.commit()
        assert post(client, "chunk", packets(epoch, 2, "header", records["header"])[0]).status_code == 410
        assert post(client, "commit", manifest(epoch, 1, records)).status_code == 410
    with browser(database) as client:
        dormant = post(client, "open", {}).json()
        assert dormant["deleted"] and dormant["epoch"] != epoch
        assert "challenge" not in dormant
        assert "challenge" not in post(client, "open", {"recoverIntentId": action}).json()
        assert not post(client, "open", {"challenge": "invalid", "actionId": str(uuid.uuid4())}).is_success
        # A background scan might pick up the new epoch. It must still be unable to republish.
        blocked = packets(dormant["epoch"], 3, "header", records["header"])[0]
        assert post(client, "chunk", blocked).status_code == 410
        with session_archive.open_db(database) as connection:
            assert connection.execute("SELECT count(*) FROM archive_messages").fetchone()[0] == 0
            assert connection.execute("SELECT count(*) FROM archives WHERE revision>0 AND deleted=0").fetchone()[0] == 0
        # The foreground click reaches the gateway, but the browser loses its reply.
        assert post(client, "open", {"intentId": action}).is_success
    clock[0] += 180
    with browser(database) as client:
        # A queue worker may recover only the already-issued intent after a gateway restart.
        proof = post(client, "open", {"recoverIntentId": action}).json()["challenge"]
        assert "challenge" not in post(client, "open", {"recoverIntentId": str(uuid.uuid4())}).json()
        assert not post(client, "open", {"challenge": proof, "actionId": str(uuid.uuid4())}).is_success
        activate = {"challenge": proof, "actionId": action}
        opened = post(client, "open", activate)
        assert opened.is_success, opened.text
        revived = opened.json()
        assert not revived["deleted"] and revived["epoch"] != epoch
    with browser(database) as client:
        # An exchange whose response was lost may likewise be retried.
        exchange_again = post(client, "open", activate)
        assert exchange_again.is_success and exchange_again.json()["epoch"] == revived["epoch"]
        publish(client, revived["epoch"], 3, records)
        with session_archive.open_db(database) as connection:
            new_id = connection.execute("SELECT id FROM archives WHERE revision=3 AND deleted=0").fetchone()[0]
            assert new_id != old_id
            connection.execute("BEGIN IMMEDIATE")
            assert session_archive.delete_archives(connection, [new_id]) == 1
            connection.commit()
        assert not post(client, "open", activate).is_success
        assert "challenge" not in post(client, "open", {"recoverIntentId": action}).json()
        next_action = str(uuid.uuid4())
        new_proof = post(client, "open", {"intentId": next_action}).json()["challenge"]
        assert new_proof != proof
        latest = post(client, "open", {"challenge": new_proof, "actionId": next_action})
        assert latest.is_success and latest.json()["epoch"] != revived["epoch"]


def test_list_pagination_changes_only_when_a_session_moves_appears_or_is_deleted(tmp_path):
    database = tmp_path / "sessions.sqlite3"

    def catalog_version():
        with session_archive.open_db(database) as db:
            return db.execute("SELECT revision FROM archive_catalog WHERE singleton=1").fetchone()[0]

    with browser(database) as client:
        initial = catalog_version()
        epoch = post(client, "open", {}).json()["epoch"]
        user = message("u1", "user", "first question", children=["a1"])
        assistant = message("a1", "assistant", "", "u1")
        publish(client, epoch, 1, {"header": header("a1"), "message:u1": body(user),
                                   "message:a1": body(assistant)})
        assert catalog_version() == initial + 1
        assistant["content"] = "progress"
        publish(client, epoch, 2, {"message:a1": body(assistant)}, baseline=False, base_revision=1)
        renamed = {**json.loads(header("a1")), "name": "Updated title"}
        publish(client, epoch, 3, {"header": body(renamed)}, baseline=False, base_revision=2)
        assert catalog_version() == initial + 1
        with session_archive.open_db(database) as db:
            row = db.execute("SELECT id,revision,name FROM archives").fetchone()
            assert row["revision"] == 3 and row["name"] == "Updated title"
        newer = message("u2", "user", "another question", "a1", timestamp=101)
        publish(client, epoch, 4, {"message:u2": body(newer)}, baseline=False, base_revision=3)
        assert catalog_version() == initial + 2
        with session_archive.open_db(database) as db:
            db.execute("BEGIN IMMEDIATE")
            assert session_archive.delete_archives(db, [row["id"]]) == 1
            db.commit()
        assert catalog_version() == initial + 3


def publish_then_delete(database, client, *, source=SOURCE, conv=CONVERSATION):
    state = post(client, "open", {"convId": conv}).json()
    assert not state["deleted"]
    epoch, revision = state["epoch"], state["revision"] + 1
    data = body({"id": conv, "name": "Archived", "lastModified": 18, "currNode": None})
    packet = packets(epoch, revision, "header", data)[0]
    assert post(client, "chunk", {**packet, "convId": conv}).is_success
    commit = manifest(epoch, revision, {"header": data})
    assert post(client, "commit", {**commit, "convId": conv}).is_success
    with session_archive.open_db(database) as db:
        db.execute("BEGIN IMMEDIATE")
        identifier = db.execute("SELECT id FROM archives WHERE source=? AND conv_id=?",
                                (hashlib.sha256(source.encode()).hexdigest(), conv)).fetchone()[0]
        assert session_archive.delete_archives(db, [identifier]) == 1
        db.commit()
    return post(client, "open", {"convId": conv}).json()


def test_click_lost_before_mint_recovers_using_only_its_observed_deletion(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    action = str(uuid.uuid4())
    with browser(database) as client, browser(database) as delayed_tab:
        deleted = publish_then_delete(database, client)
        observation = deleted["observation"]
        # Tab A takes its own snapshot at the instant of the click, before B resumes the session.
        at_click = post(delayed_tab, "open", {}).json()
        delayed_action = str(uuid.uuid4())
        delayed_mint = {"intentId": delayed_action, "observation": at_click["observation"]}
        assert at_click["observation"] == observation
        assert "challenge" not in deleted
        assert "challenge" not in post(client, "open", {"recoverIntentId": action}).json()
        assert not post(client, "open", {"actionId": action, "challenge": observation}).is_success
        # The browser has recorded a user click and its exact observed deletion.
        # No intentId request from that click ever reached this server.
        recovered = post(client, "open", {"recoverIntentId": action, "observation": observation})
        assert recovered.is_success, recovered.text
        challenge = recovered.json()["challenge"]
        assert post(client, "open", {"actionId": action, "challenge": challenge}).is_success
        next_deletion = publish_then_delete(database, client)
        assert next_deletion["epoch"] == deleted["epoch"] + 1
        assert next_deletion["observation"] != observation
        # After the second deletion, A's original foreground request arrives for the first time.
        late = post(delayed_tab, "open", delayed_mint)
        assert late.is_success, late.text
        assert late.json()["deleted"] and late.json()["epoch"] == next_deletion["epoch"]
        assert "challenge" not in late.json()
        assert "challenge" not in post(delayed_tab, "open", {"recoverIntentId": delayed_action}).json()
        obsolete = post(delayed_tab, "open", {"recoverIntentId": delayed_action, "observation": observation})
        assert "challenge" not in obsolete.json()
        substituted = {"recoverIntentId": delayed_action, "observation": next_deletion["observation"]}
        assert "challenge" not in post(delayed_tab, "open", substituted).json()
        assert not post(client, "open", {"actionId": delayed_action, "challenge": observation}).is_success
        assert post(client, "open", {}).json()["deleted"]
        # Only a new user action is paired with the newly observed deletion.
        fresh_action = str(uuid.uuid4())
        minted = post(client, "open", {"intentId": fresh_action, "observation": next_deletion["observation"]})
        assert minted.is_success, minted.text
        exchanged = post(client, "open", {"actionId": fresh_action, "challenge": minted.json()["challenge"]})
        assert exchanged.is_success and not exchanged.json()["deleted"]


def test_observation_is_scoped_to_source_conversation_and_database_not_just_epoch(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    with browser(database) as client:
        reference = publish_then_delete(database, client)
    # Each deployment/session below has the same numeric epoch as the origin.
    for path, source, conv in (
        (database, "97" * 32, CONVERSATION),
        (database, SOURCE, "another-conversation"),
        (tmp_path / "second.sqlite3", SOURCE, CONVERSATION),
    ):
        with browser(path, source) as client:
            actual = publish_then_delete(path, client, source=source, conv=conv)
            assert actual["epoch"] == reference["epoch"] and actual["observation"] != reference["observation"]
            action = str(uuid.uuid4())
            foreign = {"convId": conv, "recoverIntentId": action, "observation": reference["observation"]}
            assert "challenge" not in post(client, "open", foreign).json()
            assert post(client, "open", {"convId": conv}).json()["deleted"]
            assert "challenge" not in post(client, "open", {**foreign, "observation": actual["observation"]}).json()
            local = post(client, "open", {"convId": conv, "intentId": str(uuid.uuid4()),
                                          "observation": actual["observation"]})
            assert local.is_success and "challenge" in local.json()


@pytest.mark.parametrize("version", [0, 1, 2, 3, 4])
def test_existing_foreign_or_unsupported_store_is_untouched(tmp_path, version):
    database = tmp_path / "sessions.sqlite3"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE unrelated(value)")
        db.execute(f"PRAGMA user_version={version}")
    original = database.read_bytes()
    with browser(database) as client:
        response = post(client, "open", {})
        assert response.status_code == 409
        assert response.json() == {"error": "archive_format_unsupported"}
    assert database.read_bytes() == original


def test_simultaneous_first_connections_create_one_complete_wal_store(tmp_path):
    with ThreadPoolExecutor(max_workers=6) as pool:
        for trial in range(8):
            database = tmp_path / f"new-{trial}.sqlite3"
            ready = Barrier(6)

            def open_fresh():
                ready.wait(timeout=5)
                with session_archive.open_db(database) as db:
                    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
                    assert db.execute("PRAGMA user_version").fetchone()[0] == 3
                    assert db.execute("PRAGMA application_id").fetchone()[0] == session_archive.ARCHIVE_APPLICATION_ID
                    return db.execute("SELECT count(*) FROM archive_catalog").fetchone()[0]

            workers = [pool.submit(open_fresh) for _ in range(6)]
            assert [worker.result() for worker in workers] == [1] * 6


def test_rejected_store_with_uncheckpointed_wal_stays_byte_exact(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    wal = database.with_name(database.name + "-wal")
    write_and_exit = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA user_version=2")
db.execute("CREATE TABLE unrelated(value)")
os._exit(0)
"""
    subprocess.run([sys.executable, "-I", "-c", write_and_exit, str(database)], check=True, timeout=15)
    original, uncheckpointed = database.read_bytes(), wal.read_bytes()
    assert uncheckpointed
    with pytest.raises(session_archive.UnsupportedArchiveSchema), session_archive.open_db(database):
        pass
    assert database.read_bytes() == original
    assert wal.read_bytes() == uncheckpointed


def test_current_store_checkpoints_on_final_close(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    wal = database.with_name(database.name + "-wal")
    with session_archive.open_db(database) as db:
        db.execute("UPDATE archive_catalog SET revision=42")
        assert wal.stat().st_size > 0
    assert not wal.exists()
    with session_archive.open_db(database) as db:
        assert db.execute("SELECT revision FROM archive_catalog").fetchone()[0] == 42


def test_empty_database_owned_by_another_application_is_untouched(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA application_id=12345")
    original = database.read_bytes()
    with pytest.raises(session_archive.UnsupportedArchiveSchema), session_archive.open_db(database):
        pass
    assert database.read_bytes() == original


def test_non_sqlite_file_reports_unsupported_format(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    original = b"unsupported database format" * 16
    database.write_bytes(original)
    with browser(database) as client:
        response = post(client, "open", {})
        assert response.status_code == 409
        assert response.json()["error"] == "archive_format_unsupported"
    assert database.read_bytes() == original


def test_published_tree_index_survives_restart_and_follows_content_lifetime(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    long = "中" * (session_archive.LABEL_SEGMENT_LENGTH - 1) + "👩‍🔬e\u0301最后"
    calls = json.dumps([{"id": "tool-1", "function": {"arguments": "never exported in the index"}}])
    records = {
        "header": body({"id": CONVERSATION, "currNode": "answer", "vastarmorArchiveCoverage": "available-records"}),
        "message:q": body(message("q", "user", "short")),
        "message:answer": body(message("answer", "assistant", long, "q", toolCalls=calls)),
        "message:r": body(message("r", "tool", "result", "answer", toolCallId="tool-1")),
    }
    with browser(database) as client:
        publish(client, 1, 1, records)
    with session_archive.open_db(database) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert tuple(db.execute("SELECT curr_node,coverage FROM archives").fetchone()) == ("answer", "available-records")
        nodes = dict((row["id"], row) for row in db.execute(
            "SELECT m.id,n.* FROM archive_message_rows m JOIN archive_tree_nodes n USING(payload_id)"))
        assert nodes["q"]["preview"] == "short" and not nodes["q"]["label_truncated"]
        assert nodes["answer"]["parent"] == "q" and nodes["answer"]["preview"] == long[:120]
        assert nodes["answer"]["label_truncated"] == 1
        assert db.execute("SELECT call_key FROM archive_tree_calls").fetchone()[0] == nodes["r"]["tool_key"]
        parts = [row[0] for row in db.execute("SELECT text FROM archive_tree_labels ORDER BY segment")]
        assert len(parts) == 2 and "".join(parts) == long

    with browser(database) as client:
        replacement = {"message:answer": body(message("answer", "assistant", "edited", "q"))}
        stage(client, 1, 2, replacement)
        with session_archive.open_db(database) as db:
            old = db.execute("""SELECT n.preview FROM archive_message_rows m JOIN archive_tree_nodes n
                                USING(payload_id) WHERE m.id='answer'""").fetchone()
            assert old[0] == long[:120]
        assert post(client, "commit", manifest(1, 2, replacement, baseline=False, base_revision=1)).is_success
    with session_archive.open_db(database) as db:
        assert not db.execute("SELECT 1 FROM archive_tree_calls").fetchone()
        assert not db.execute("SELECT 1 FROM archive_tree_labels").fetchone()
        archive = db.execute("SELECT id,curr_node FROM archives").fetchone()
        assert archive["curr_node"] == "answer"
        db.execute("BEGIN IMMEDIATE")
        assert session_archive.delete_archives(db, [archive["id"]]) == 1
        db.commit()
        assert tuple(db.execute("SELECT curr_node,coverage FROM archives").fetchone()) == (None, None)
        assert not db.execute("SELECT 1 FROM archive_tree_nodes").fetchone()


def test_uploads_are_origin_scoped_and_source_scoped_even_for_identical_ids(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    with browser(database) as first:
        assert post(first, "open", {}, headers={"origin": "https://elsewhere.example"}).status_code == 403
        assert not post(first, "open", {}, headers={"x-archive-source": "invalid"}).is_success
        epoch = post(first, "open", {}).json()["epoch"]
        records = {"header": header(), "message:u1": body(message("u1", "user", "first user's question"))}
        stage(first, epoch, 1, records)
        with browser(database, source="23" * 32) as second:
            other_epoch = post(second, "open", {}).json()["epoch"]
            assert not post(second, "commit", manifest(other_epoch, 1, records)).is_success
            second_body = {"header": header(), "message:u1": body(message("u1", "user", "second user's question"))}
            publish(second, other_epoch, 1, second_body)
        assert post(first, "commit", manifest(epoch, 1, records)).is_success
        with session_archive.open_db(database) as connection:
            rows = connection.execute("SELECT archive_id,data FROM archive_messages WHERE id='u1'").fetchall()
            assert len({row["archive_id"] for row in rows}) == 2
            questions = {json.loads(row["data"])["content"] for row in rows}
            assert questions == {"first user's question", "second user's question"}


def test_two_tabs_committing_the_same_baseline_publish_once(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    publish_together = Barrier(2)
    with browser(database) as first, browser(database) as second:
        epoch = post(first, "open", {}).json()["epoch"]
        records = {"header": header(), "message:u1": body(message("u1", "user", "shared"))}
        stage(first, epoch, 1, records)
        payload = manifest(epoch, 1, records)

        def commit(client):
            publish_together.wait(timeout=5)
            return post(client, "commit", payload)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(commit, [first, second]))
        for response in responses:
            assert response.is_success, response.text
        with session_archive.open_db(database) as connection:
            assert connection.execute("SELECT count(*) FROM archives WHERE revision=1").fetchone()[0] == 1
            assert connection.execute("SELECT count(*) FROM archive_messages").fetchone()[0] == 1


@pytest.mark.parametrize("race", ["before_seal", "after_seal", "conflict", "newer", "deleted"])
def test_manifest_commit_rechecks_revision_when_staging_is_retired(tmp_path, monkeypatch, race):
    database = tmp_path / "sessions.sqlite3"
    records = {"header": header(), "message:u1": body(message("u1", "user", "shared"))}
    catalog = body({"items": manifest(1, 1, records)["items"], "originals": []})
    ref = {"size": len(catalog), "sha256": hashlib.sha256(catalog).hexdigest()}
    commit = {"epoch": 1, "revision": 1, "baseline": True, "manifest": ref}
    delayed = {**commit, "manifest": {**ref, "sha256": "0" * 64}} if race == "conflict" else commit
    paused, resume = Event(), Event()
    seal = session_archive._seal

    def pause_first(db, archive, revision, conv, item):
        if item[0] != "manifest" or paused.is_set():
            return seal(db, archive, revision, conv, item)
        if race == "after_seal":
            seal(db, archive, revision, conv, item)
        paused.set()
        assert resume.wait(15)
        if race != "after_seal":
            seal(db, archive, revision, conv, item)

    with browser(database) as first, browser(database) as second:
        stage(first, 1, 1, {**records, "manifest": catalog})
        monkeypatch.setattr(session_archive, "_seal", pause_first)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(post, first, "commit", delayed)
            try:
                assert paused.wait(15)
                assert post(second, "commit", commit).is_success
                if race == "newer":
                    publish(second, 1, 2, records)
                if race == "deleted":
                    with session_archive.open_db(database) as db:
                        db.execute("BEGIN IMMEDIATE")
                        archive = db.execute("SELECT id FROM archives").fetchone()[0]
                        assert session_archive.delete_archives(db, [archive]) == 1
                        db.commit()
            finally:
                resume.set()
            response = pending.result()
        if race == "deleted":
            assert response.status_code == 410 and response.json()["error"] == "archive_deleted"
        elif race in {"conflict", "newer"}:
            assert response.status_code == 409 and response.json()["error"] == "stale_revision"
        else:
            assert response.status_code == 200 and response.json() == {"ok": True, "revision": 1}
        with session_archive.open_db(database) as db:
            expected = {"deleted": (0, 1), "newer": (2, 0)}.get(race, (1, 0))
            assert tuple(db.execute("SELECT revision,deleted FROM archives").fetchone()) == expected
            assert db.execute("SELECT revision FROM archive_catalog").fetchone()[0] == (2 if race == "deleted" else 1)
            assert not db.execute("SELECT 1 FROM archive_batches").fetchone()


def test_manifest_reference_retries_and_preserves_a_zero_byte_original(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    records = {"header": header(), "message:u1": body(message("u1", "user", "Attached empty file")),
               "original:empty": b""}
    originals = [{"key": "original:empty", "messageId": "u1", "index": 0,
                  "name": "empty.bin", "mime": "application/octet-stream"}]
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        inline = manifest(epoch, 1, records, originals=originals)
        catalog = body({"items": inline["items"], "originals": inline["originals"]})
        stage(client, epoch, 1, {**records, "manifest": catalog})
        commit = {"epoch": epoch, "revision": 1, "baseline": True,
                  "manifest": {"size": len(catalog), "sha256": hashlib.sha256(catalog).hexdigest()}}
        assert post(client, "commit", commit).is_success
        assert post(client, "commit", commit).is_success
        with session_archive.open_db(database) as connection:
            archived_id = connection.execute("SELECT id FROM archives").fetchone()[0]
            connection.execute("BEGIN IMMEDIATE")
            session_archive.delete_archives(connection, [archived_id])
            connection.rollback()
            # An interrupted deletion cannot detach even a zero-length original.
            row = connection.execute("SELECT size, data FROM archive_originals").fetchone()
            assert tuple(row) == (0, b"")
            assert connection.execute("SELECT revision FROM archives").fetchone()[0] == 1


def test_mismatched_digest_never_publishes_and_oversize_chunk_is_rejected(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        correct = header()
        packet = packets(epoch, 1, "header", correct)[0]
        damaged = {**packet, "data": base64.b64encode(correct.replace(b"Test", b"Fail")).decode("ascii")}
        staged = post(client, "chunk", damaged)
        if staged.is_success:
            assert 400 <= post(client, "commit", manifest(epoch, 1, {"header": correct})).status_code < 500
        else:
            assert 400 <= staged.status_code < 500
        oversized = base64.b64encode(b"x" * (CHUNK_SIZE + 1)).decode("ascii")
        assert not post(client, "chunk", {**packet, "data": oversized}).is_success
        with session_archive.open_db(database) as connection:
            assert connection.execute("SELECT count(*) FROM archives WHERE revision>0").fetchone()[0] == 0


def test_limits_and_invalid_browser_payloads_have_actionable_errors(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    with browser(database) as client:
        assert post(client, "open", {}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        epoch = post(client, "open", {}).json()["epoch"]
        packet = packets(epoch, 1, "header", header())[0]
        too_large = post(client, "chunk", {**packet, "total": 100_000})
        assert too_large.status_code == 413
        assert too_large.json()["error"] == "archive_item_too_large"
        malformed = body({"id": CONVERSATION, "name": "test", "lastModified": float("nan")})
        rejected = post(client, "chunk", packets(epoch, 1, "header", malformed)[0])
        if rejected.is_success:
            rejected = post(client, "commit", manifest(epoch, 1, {"header": malformed}))
        assert rejected.status_code == 400
        assert rejected.json()["error"] == "invalid_archive"


def test_readonly_archive_uri_preserves_native_unc_name():
    path = Path(r"\\?\UNC\server\share\测试 #50%.sqlite3")
    parts = urlsplit(session_archive.readonly_archive_uri(path))
    assert not parts.netloc and not parts.fragment
    assert parts.query == "mode=ro"
    assert unquote(parts.path) == str(path.absolute())


def test_live_lookup_escapes_filename_and_never_creates_an_archive(tmp_path):
    path = tmp_path / "会话 #50%.sqlite3"
    assert session_archive.lookup_live_archive(path, SOURCE, CONVERSATION, 1) is None
    assert not path.exists()
    identifier = session_archive.reserve_live_archive(path, SOURCE, CONVERSATION, 1)
    assert session_archive.lookup_live_archive(path, SOURCE, CONVERSATION, 1) == identifier
    with closing(sqlite3.connect(session_archive.readonly_archive_uri(path), uri=True)) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM archives")


def test_live_reservation_shares_staged_identity_and_only_confirms_exact_published_bytes(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    source = hashlib.sha256(SOURCE.encode()).hexdigest()
    assert session_archive.live_archive_states(path, ["missing"]) == {}
    assert not path.exists()
    with browser(path) as client:
        first = {"header": header("answer"), "message:answer": body(message("answer", "assistant", "终🌿"))}
        stage(client, 1, 1, first)
        with session_archive.open_db(path) as db:
            staged_id = db.execute("SELECT id FROM archives").fetchone()[0]
        archive = session_archive.reserve_live_archive(path, source, CONVERSATION, 1)
        assert archive == staged_id
        foreign = session_archive.reserve_live_archive(path, "ff" * 32, CONVERSATION, 1)
        assert foreign != archive
        assert session_archive.live_archive_states(path, [archive, foreign]) == {archive: (1, 0), foreign: (1, 0)}
        assert session_archive.published_message_hashes(path, archive, 1, ["answer"]) == {}
        assert post(client, "commit", manifest(1, 1, first)).is_success
        assert session_archive.reserve_live_archive(path, source, CONVERSATION, 1) == archive
        assert session_archive.live_archive_states(path, [archive, foreign]) == {archive: (1, 1), foreign: (1, 0)}
        assert session_archive.published_message_hashes(path, archive, 1, ["missing", "answer"]) == {
            "answer": hashlib.sha256(first["message:answer"]).hexdigest()
        }
        edited = {"message:answer": body(message("answer", "assistant", "改"))}
        publish(client, 1, 2, edited, baseline=False, base_revision=1)
        assert session_archive.published_message_hashes(path, archive, 1, ["answer"]) == {
            "answer": hashlib.sha256(edited["message:answer"]).hexdigest()
        }
        assert session_archive.published_message_hashes(path, foreign, 1, ["answer"]) == {}
        assert session_archive.published_message_hashes(path, archive, 2, ["answer"]) == {}


def test_live_reservation_quota_lease_cleanup_and_tombstones(tmp_path, monkeypatch):
    path = tmp_path / "sessions.sqlite3"
    source = hashlib.sha256(SOURCE.encode()).hexdigest()
    clock = [2_000_000_000]
    monkeypatch.setattr(session_archive, "_now", lambda: clock[0])
    monkeypatch.setattr(session_archive, "SOURCE_LIVE_RESERVATIONS", 3)
    monkeypatch.setattr(session_archive, "TOTAL_LIVE_RESERVATIONS", 4)
    with browser(path) as client:
        staged = session_archive.reserve_live_archive(path, source, CONVERSATION, 1)
        kept = session_archive.reserve_live_archive(path, source, "keep", 1)
        expired = session_archive.reserve_live_archive(path, source, "gone", 1)
        with pytest.raises(session_archive.ArchiveError, match="live_reservations_full"):
            session_archive.reserve_live_archive(path, source, "overflow", 1)
        foreign = session_archive.reserve_live_archive(path, "ff" * 32, "keep", 1)
        with pytest.raises(session_archive.ArchiveError, match="live_reservations_full"):
            session_archive.reserve_live_archive(path, "ee" * 32, "global-overflow", 1)
        stage(client, 1, 1, {"header": header()})
        clock[0] += session_archive.LIVE_RESERVATION_TTL - 1
        assert session_archive.touch_live_archive(path, source, "keep", 1, kept)
        clock[0] += 2
        assert session_archive.expire_live_reservations(path) == 2
        assert session_archive.live_archive_states(path, [expired, foreign, kept, staged]) == {
            kept: (1, 0), staged: (1, 0)
        }
        with pytest.raises(session_archive.ArchiveError, match="archive_deleted"):
            session_archive.touch_live_archive(path, source, "gone", 1, expired)
        with session_archive.open_db(path) as db, session_archive._write(db):
            assert session_archive.delete_archives(db, [staged]) == 1
            assert db.execute("SELECT revision FROM archive_catalog").fetchone()[0] == 0
        assert not session_archive.live_archive_states(path, [staged])
        with pytest.raises(session_archive.ArchiveError, match="archive_deleted"):
            session_archive.reserve_live_archive(path, source, CONVERSATION, 1)
        with pytest.raises(session_archive.ArchiveError, match="archive_deleted"):
            session_archive.reserve_live_archive(path, source, CONVERSATION, 2)
        assert post(client, "commit", manifest(1, 1, {"header": header()})).status_code == 410
        action = str(uuid.uuid4())
        proof = post(client, "open", {"intentId": action}).json()["challenge"]
        assert post(client, "open", {"challenge": proof, "actionId": action}).json()["epoch"] == 2
        renewed = session_archive.reserve_live_archive(path, source, CONVERSATION, 2)
        assert renewed != staged
        clock[0] += session_archive.LIVE_RESERVATION_TTL + 1
        session_archive.expire_live_reservations(path)
        assert session_archive.live_archive_states(path, [staged, renewed]) == {renewed: (2, 0)}
        # The redeemed identity survives an expired writer without consuming a
        # slot indefinitely. Late heartbeats must still honor the active quota.
        monkeypatch.setattr(session_archive, "SOURCE_LIVE_RESERVATIONS", 1)
        session_archive.reserve_live_archive(path, source, "new", 1)
        with pytest.raises(session_archive.ArchiveError, match="live_reservations_full"):
            session_archive.touch_live_archive(path, source, CONVERSATION, 2, renewed)
        with pytest.raises(session_archive.ArchiveError, match="live_reservations_full"):
            session_archive.reserve_live_archive(path, source, CONVERSATION, 2)


def test_simultaneous_live_reserve_cleanup_commit_and_deletion(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    source = hashlib.sha256(SOURCE.encode()).hexdigest()
    starts = Barrier(8)

    def reserve():
        starts.wait()
        return session_archive.reserve_live_archive(path, source, CONVERSATION, 1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        identifiers = [future.result() for future in [pool.submit(reserve) for _ in range(8)]]
    assert len(set(identifiers)) == 1
    identifier = identifiers[0]
    with browser(path) as client:
        records = {"header": header()}
        stage(client, 1, 1, records)
        # Age the lease but retain the live first upload. Deletion must win,
        # independently of whether the first commit is observed briefly.
        with session_archive.open_db(path) as db:
            db.execute("UPDATE archives SET received=1")
        gate = Barrier(3)

        def commit():
            gate.wait()
            return post(client, "commit", manifest(1, 1, records)).status_code

        def remove():
            gate.wait()
            with session_archive.open_db(path) as db, session_archive._write(db):
                return session_archive.delete_archives(db, [identifier])

        def sweep():
            gate.wait()
            return session_archive.expire_live_reservations(path)

        with ThreadPoolExecutor(max_workers=3) as pool:
            publishing, removing, expiring = [pool.submit(fn) for fn in (commit, remove, sweep)]
            assert publishing.result() in {200, 410}
            assert removing.result() == 1
            assert expiring.result() == 0
        assert session_archive.live_archive_states(path, [identifier]) == {}
        with session_archive.open_db(path) as db:
            assert tuple(db.execute("SELECT id,epoch,deleted FROM archives").fetchone()) == (identifier, 2, 1)


def test_archive_stage_expiration_keeps_the_active_live_session(tmp_path, monkeypatch):
    path = tmp_path / "sessions.sqlite3"
    source = hashlib.sha256(SOURCE.encode()).hexdigest()
    clock = [2_000_000_000]
    monkeypatch.setattr(session_archive, "_now", lambda: clock[0])
    with browser(path) as client:
        identifier = session_archive.reserve_live_archive(path, source, CONVERSATION, 1)
        stage(client, 1, 1, {"header": header()})
        clock[0] += session_archive.STAGE_TTL + 1
        assert session_archive.touch_live_archive(path, source, CONVERSATION, 1, identifier)
        with session_archive.open_db(path) as db, session_archive._write(db):
            session_archive._expire(db, clock[0])
            assert db.execute("SELECT count(*) FROM archive_batches").fetchone()[0] == 0
        assert session_archive.live_archive_states(path, [identifier]) == {identifier: (1, 0)}
        publish(client, 1, 2, {"header": header()})
        assert session_archive.live_archive_states(path, [identifier]) == {identifier: (1, 2)}


def test_abandoned_revisions_do_not_fill_the_source_quota_or_revive_staging(tmp_path):
    database = tmp_path / "sessions.sqlite3"
    other = "other-session"
    with browser(database) as client:
        epoch = post(client, "open", {}).json()["epoch"]
        other_records = {"header": body({"id": other, "name": "Separate tab", "lastModified": 1})}
        other_part = packets(epoch, 1, "header", other_records["header"])[0]
        assert post(client, "chunk", {**other_part, "convId": other}).is_success

        # Leave both a sealed file and missing content in each interrupted upload.
        for revision in range(1, 41):
            content = header(str(revision))
            records = {"header": content, "message:missing": body(message("missing", "user", "waiting"))}
            stage(client, epoch, revision, {"header": content})
            assert post(client, "commit", manifest(epoch, revision, records)).status_code == 409

        old_part = packets(epoch, 1, "header", header("1"))[0]
        assert post(client, "chunk", old_part).json()["error"] == "stale_revision"
        with session_archive.open_db(database) as connection:
            assert connection.execute("SELECT count(*) FROM archive_batches").fetchone()[0] == 2
            payload_count = connection.execute("""SELECT count(*) FROM archive_payloads p JOIN archives a
                                                  ON p.archive_id=a.id WHERE a.conv_id=?""", (CONVERSATION,))
            assert payload_count.fetchone()[0] == 1
        publish(client, epoch, 41, {"header": header("final")})
        other_commit = manifest(epoch, 1, other_records)
        assert post(client, "commit", {**other_commit, "convId": other}).is_success
        assert post(client, "chunk", old_part).json()["error"] == "stale_revision"
