"""Exercise volatile WebUI previews and their handoff to a committed archive."""

import asyncio
import hashlib
import json

import httpx
import pytest
from starlette.applications import Starlette

from tests.fixtures import session_archive as archive_fixture
from vastarmorai_service_manager.session_archive import ArchiveError
from vastarmorai_service_manager.session_live_hub import LiveHub
from vastarmorai_service_manager.session_live_routes import gateway_live_routes


SESSION = "a" * 32
SOURCE = "1" * 64


def send(hub, op, seq, *, message="answer", generation=1, archive=SESSION, source=SOURCE, **fields):
    frame = {"op": op, "messageId": message, "generation": generation, "seq": seq, **fields}
    return hub.publish(archive, source, "same-local-conversation", 1, frame)


def start(hub, *, message="answer", parent="user", generation=1, archive=SESSION, source=SOURCE):
    node = {"id": message, "parent": parent, "role": "assistant", "type": "text", "timestamp": 100}
    return send(hub, "start", 0, message=message, generation=generation, archive=archive,
                source=source, node=node, title="An active conversation", current=True)


async def test_rev_zero_catalog_structure_and_selected_payload_are_scoped():
    hub = LiveHub()
    start(hub)
    start(hub, message="alternative")
    start(hub, archive="b" * 32, source="2" * 64)
    send(hub, "patch", 1, contentOffset=0, content="first draft", reasoningOffset=0,
         reasoningContent="reasoning visible only to the first selected message")
    send(hub, "patch", 1, message="alternative", contentOffset=0, content="alternative draft",
         reasoningOffset=0, reasoningContent="second private reasoning")
    send(hub, "patch", 1, archive="b" * 32, source="2" * 64, contentOffset=0,
         content="isolated source")

    catalog = await hub.read(None, wait=0)
    assert {s["id"] for s in catalog["sessions"]} == {SESSION, "b" * 32}
    assert "private reasoning" not in str(catalog) and "first draft" not in str(catalog)
    tree = await hub.read(SESSION, wait=0)
    assert {n["id"]: n["parent"] for n in tree["nodes"]} == {"answer": "user", "alternative": "user"}
    assert tree["body"] is None and "isolated source" not in str(tree)

    first = await hub.read(SESSION, "answer", wait=0)
    assert first["body"]["content"] == "first draft"
    assert "second private reasoning" not in str(first)
    # Changing the selected message makes old cursor state unusable for the new subscription.
    alternative = await hub.read(SESSION, "alternative", first["cursor"], wait=0)
    assert alternative["body"]["contentOffset"] == 0
    assert alternative["body"]["content"] == "alternative draft"
    other = await hub.read("b" * 32, "answer", wait=0)
    assert other["body"]["content"] == "isolated source"


@pytest.mark.parametrize("model", ["", "🌱"*2048], ids=["empty", "max-length-model"])
async def test_live_model_name_uses_the_same_limits_as_the_archive(model):
    hub = LiveHub()
    start_node = {"id": "answer", "role": "assistant", "model": model}
    send(hub, "start", 0, node=start_node)
    page = await hub.read(SESSION, wait=0)
    assert page["nodes"][0]["model"] == model
    assert len(json.dumps(page, ensure_ascii=True)) < 1024 * 1024


@pytest.mark.parametrize(("field", "value"), [
    ("model", "a"*2049), ("model", "a\0b"), ("model", "\ud800"), ("model", 7),
    ("parent", "p"*257), ("parent", ""), ("toolCallId", "t"*257),
], ids=["oversized-model", "nul-model", "surrogate-model", "number-model", "oversized-parent",
        "empty-parent", "oversized-tool-id"])
def test_live_metadata_still_rejects_invalid_model_names_and_ids(field, value):
    hub = LiveHub()
    with pytest.raises(ArchiveError) as error:
        send(hub, "start", 0, node={"id": "answer", "role": "assistant", field: value})
    assert error.value.status == 400


async def test_offsets_count_utf16_units_and_tool_values_replace_previous_fragments():
    hub = LiveHub()
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="汉\ud83c", reasoningOffset=0,
         reasoningContent="想", toolCalls='[{"id":"one"}]')
    ack = send(hub, "patch", 2, contentOffset=2, content="\udf31e\u0301", reasoningOffset=1,
               reasoningContent="🌿", toolCalls='[{"id":"two"}]')
    assert (ack["contentLength"], ack["reasoningLength"]) == (5, 3)
    ack = send(hub, "patch", 3, contentOffset=5, content="终", reasoningOffset=3,
               reasoningContent="末")
    assert (ack["contentLength"], ack["reasoningLength"]) == (6, 4)
    body = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert body["content"] == "汉🌱e\u0301终"
    assert body["reasoningContent"] == "想🌿末"
    assert body["toolCalls"] == '[{"id":"two"}]'


@pytest.mark.parametrize(("name", "offset", "length"), [
    ("content", "contentOffset", "contentLength"),
    ("reasoningContent", "reasoningOffset", "reasoningLength"),
])
async def test_short_tree_preview_waits_for_a_split_surrogate_without_advancing_its_wire_offset(name, offset, length):
    hub = LiveHub()
    start(hub)
    first = send(hub, "patch", 1, **{name: "短\ud83c", offset: 0})
    partial = await hub.read(SESSION, "answer", wait=0)
    assert first[length] == 2 and partial["body"][name] == "短\ud83c"
    assert partial["nodes"][0]["preview"] == "短"
    assert not partial["nodes"][0]["labelTruncated"]
    second = send(hub, "patch", 2, **{name: "\udf31", offset: 2})
    finished = await hub.read(SESSION, "answer", partial["cursor"], wait=0)
    assert second[length] == 3 and finished["body"][offset] == 2
    assert finished["body"][name] == "\udf31"
    assert finished["nodes"][0]["preview"] == "短🌱"


async def test_duplicate_patch_and_late_owner_cannot_overwrite_a_continue():
    hub = LiveHub()
    start(hub)
    frame = {"contentOffset": 0, "content": "old"}
    send(hub, "patch", 1, **frame)
    ack = send(hub, "patch", 1, **frame)
    assert not ack["resetRequired"] and ack["seq"] == 1
    assert (await hub.read(SESSION, "answer", wait=0))["body"]["content"] == "old"

    start(hub, generation=2)
    send(hub, "patch", 1, generation=2, contentOffset=0, content="old continued")
    assert start(hub)["superseded"]
    assert send(hub, "finish", 2, sha256="f" * 64)["superseded"]
    body = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert (body["generation"], body["content"], body["status"]) == (2, "old continued", "streaming")


async def test_partial_reset_is_invisible_and_missing_prefix_requires_the_actual_producer():
    hub = LiveHub()
    assert send(hub, "ping", 9)["resetRequired"]
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="saved prefix")
    skipped = send(hub, "patch", 3, contentOffset=14, content="tail")
    assert skipped["resetRequired"]
    pending = await hub.read(SESSION, "answer", wait=0)
    assert pending["body"]["content"] == "saved prefix"

    send(hub, "reset", 2, resetStart=True, contentOffset=0, content="saved ")
    partial = await hub.read(SESSION, "answer", wait=0)
    assert partial["body"]["content"] == "saved prefix"
    send(hub, "reset", 3, resetEnd=True, contentOffset=6, content="prefix + tail")
    restored = await hub.read(SESSION, "answer", wait=0)
    assert restored["body"]["content"] == "saved prefix + tail"


async def test_only_the_exact_final_digest_releases_the_stream():
    now = [100.0]
    hub = LiveHub(clock=lambda: now[0], lease_seconds=2, retention_seconds=10)
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="confirmed final")
    sha = "f" * 64
    send(hub, "finish", 2, sha256=sha)
    assert hub.final_hashes(SESSION) == {"answer": sha}
    hub.confirm(SESSION, {"unrelated": sha, "answer": "e" * 64})
    body = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert body["content"] == "confirmed final" and body["status"] == "finishing"
    # Even a slow archive can finish after the retention interval if the writer is still attached.
    for _ in range(3):
        now[0] += 4
        assert not send(hub, "ping", 2)["archived"] and hub.final_hashes(SESSION) == {"answer": sha}
    hub.confirm(SESSION, {"answer": sha})
    assert send(hub, "ping", 2)["archived"]
    # A retry, orphaned writer or lost acknowledgement cannot reopen a confirmed node.
    send(hub, "finish", 2, sha256=sha)
    send(hub, "reset", 3, resetStart=True, resetEnd=True, contentOffset=0, content="older partial")
    send(hub, "finish", 3, sha256="e" * 64)
    assert send(hub, "ping", 2)["archived"] and not hub.final_hashes(SESSION)
    now[0] += 11
    assert not (await hub.read(None, wait=0))["sessions"]


async def test_metadata_change_before_first_commit_recovers_on_writer_heartbeat(tmp_path):
    """A different tab can publish the parent's final content with a new child."""
    db = tmp_path / "sessions.sqlite3"
    origin = archive_fixture.ORIGIN
    key = "test-handoff"
    app = Starlette(routes=gateway_live_routes(db, [origin], key))
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 1001))
    async with httpx.AsyncClient(transport=transport, base_url=origin) as client:
        base = {"convId": archive_fixture.CONVERSATION, "messageId": "answer", "epoch": 1}

        async def write(generation, op, seq, **fields):
            result = await client.post("/vastarmorai/archive/live",
                                       json={**base, "generation": generation, "op": op, "seq": seq, **fields},
                                       headers={"Origin": origin, "X-Archive-Source": archive_fixture.SOURCE})
            assert result.status_code == 200, result.text
            return result.json()

        message = archive_fixture.message("answer", "assistant", "unaltered answer")
        sha_before = hashlib.sha256(archive_fixture.body(message)).hexdigest()
        node = {k: message[k] for k in ("id", "role", "type", "parent", "timestamp")}
        ack = await write(1, "start", 0, node=node)
        base.update(archiveId=ack["archiveId"], run=ack["run"])
        await write(1, "patch", 1, contentOffset=0, content=message["content"])
        await write(1, "finish", 2, sha256=sha_before)

        # Only this later representation reaches SQLite. No matching commit ACK
        # for the original digest was delivered to the browser that owns gen 1.
        message["children"] = ["followup"]
        wire = archive_fixture.body(message)
        sha_after = hashlib.sha256(wire).hexdigest()
        assert sha_before != sha_after
        with archive_fixture.browser(db) as publisher:
            archive_fixture.publish(publisher, 1, 1, {
                "header": archive_fixture.header("followup"), "message:answer": wire,
                "message:followup": archive_fixture.body(archive_fixture.message("followup", "user", "more", "answer")),
            })
        ack = await write(1, "ping", 2)
        assert not ack["archived"] and ack["publishedSha"] == sha_after

        # The binding verifies the native row and takes a new generation. A late
        # terminal packet from the older owner cannot change the resulting state.
        await write(2, "start", 0, node=node, current=False)
        await write(2, "patch", 1, contentOffset=0, content=message["content"])
        await write(2, "finish", 2, sha256=sha_after)
        assert (await write(2, "ping", 2))["archived"]
        assert (await write(1, "finish", 3, sha256=sha_before))["superseded"]
        result = await client.post("/vastarmorai/internal/session-live/read",
                                   json={"archiveId": base["archiveId"], "messageId": "answer", "wait": 0, "cursor": None},
                                   headers={"x-vastarmor-live-key": key})
        assert result.status_code == 200, result.text
        body = result.json()["body"]
        assert (body["generation"], body["sha256"], body["status"]) == (2, sha_after, "archived")


async def test_paged_snapshot_and_following_delta_join_without_gaps():
    hub = LiveHub(page_units=4)
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="abcdefghijk")
    page = await hub.read(SESSION, "answer", wait=0)
    assert page["more"]
    result = page["body"]["content"]
    assert 0 < len(result) <= 4
    send(hub, "patch", 2, contentOffset=11, content="lm")
    for _ in range(8):
        page = await hub.read(SESSION, "answer", page["cursor"], wait=0)
        if body := page["body"]:
            assert body["contentOffset"] == len(result)
            result += body["content"]
        if result == "abcdefghijklm":
            break
    assert result == "abcdefghijklm"


async def test_large_escaped_structure_is_paged_and_newer_changes_follow_snapshot():
    hub = LiveHub()
    long = "🌱" * 245
    ids = [str(i) + long for i in range(2048)]
    for mid in ids:
        send(hub, "start", 0, message=mid, node={"id": mid, "role": "assistant", "type": "text",
             "timestamp": 100, "parent": long + "parent", "model": long + "model", "toolCallId": long})
    page = await hub.read(SESSION, ids[0], wait=0)
    assert page["reset"] and page["more"] and page["structureMore"]
    cursor_ids = []
    sizes = []
    confirmed = "new between pages"
    send(hub, "patch", 1, message=ids[0], contentOffset=0, content=confirmed)
    ancestor = await hub.read(SESSION, ids[0], wait=0, body_only=True)
    assert not ancestor["nodes"] and not ancestor["more"] and ancestor["body"]["content"] == confirmed
    assert ancestor["currNode"] is None
    while True:
        sizes.append(len(json.dumps(page, ensure_ascii=True, separators=(",", ":")).encode("ascii")))
        cursor_ids.extend(node["id"] for node in page["nodes"])
        if not page["more"]:
            break
        page = await hub.read(SESSION, ids[0], page["cursor"], wait=0)
        assert not page["reset"]
    assert cursor_ids == ids
    assert len(sizes) > 3 and sum(sizes) > 8 * 1024**2
    assert max(sizes) < 2 * 1024**2
    next_page = await hub.read(SESSION, ids[0], page["cursor"], wait=0)
    assert next_page["body"]["content"] == confirmed
    assert [node["id"] for node in next_page["nodes"]] == [ids[0]]


async def test_capacity_gap_keeps_the_trusted_prefix_until_the_exact_complete_archive_arrives():
    hub = LiveHub(max_bytes=24)
    start(hub)
    send(hub, "patch", 1, content="prefix", contentOffset=0)
    with pytest.raises(ArchiveError) as capacity:
        send(hub, "patch", 2, content="never fits in this preview", contentOffset=6)
    assert capacity.value.status == 429
    assert not send(hub, "gap", 2)["resetRequired"]
    sha = "f" * 64
    send(hub, "finish", 3, sha256=sha)
    assert hub.final_hashes(SESSION) == {"answer": sha}
    body = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert (body["content"], body["status"]) == ("prefix", "gap")
    hub.confirm(SESSION, {"answer": "a" * 64})
    assert not send(hub, "ping", 3)["archived"]
    hub.confirm(SESSION, {"answer": sha})
    assert send(hub, "ping", 3)["archived"]


async def test_pending_reader_receives_the_next_same_session_partial_before_finish():
    hub = LiveHub()
    start(hub)
    initial = await hub.read(SESSION, "answer", wait=0)
    task = asyncio.create_task(hub.read(SESSION, "answer", initial["cursor"], wait=5))
    async with asyncio.timeout(2):
        await asyncio.sleep(0)
        send(hub, "patch", 1, contentOffset=0, content="first live token")
        page = await task
    assert page["body"]["content"] == "first live token"
    assert page["body"]["status"] == "streaming"
    hub.forget(SESSION)
    assert hub.epoch(SESSION) is None
    assert not (await hub.read(None, wait=0))["sessions"]


async def test_quota_failures_do_not_mutate_the_previous_version_or_consume_the_sequence():
    hub = LiveHub(max_nodes=1, max_bytes=16)
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="123456")
    with pytest.raises(ArchiveError) as full:
        send(hub, "patch", 2, contentOffset=6, content="789")
    assert full.value.status == 429
    assert send(hub, "ping", 1)["seq"] == 1
    assert (await hub.read(SESSION, "answer", wait=0))["body"]["content"] == "123456"
    send(hub, "patch", 2, contentOffset=6, content="78")
    with pytest.raises(ArchiveError) as slots:
        start(hub, message="another")
    assert slots.value.status == 429
    # Removing the session must reclaim both slots and UTF-16 body bytes.
    hub.forget(SESSION)
    start(hub, archive="b" * 32)
    send(hub, "patch", 1, archive="b" * 32, contentOffset=0, content="abcdefgh")
    assert (await hub.read("b" * 32, "answer", wait=0))["body"]["content"] == "abcdefgh"


async def test_heartbeat_restores_a_silent_stream_and_expired_sessions_release_capacity():
    now = [100.0]
    hub = LiveHub(clock=lambda: now[0], lease_seconds=2, retention_seconds=10, max_sessions=1)
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="last confirmed text")
    now[0] += 3
    stalled = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert stalled["content"] == "last confirmed text" and stalled["status"] == "interrupted"
    send(hub, "ping", 1)
    resumed = (await hub.read(SESSION, "answer", wait=0))["body"]
    assert resumed["content"] == stalled["content"] and resumed["status"] == "streaming"
    now[0] += 11
    assert not (await hub.read(None, wait=0))["sessions"]
    assert hub.epoch(SESSION) is None
    start(hub, archive="b" * 32)


def test_source_epoch_and_run_are_checked_before_applying_data():
    hub = LiveHub()
    start(hub)
    frame = dict(op="patch", messageId="answer", generation=1, seq=1, contentOffset=0, content="private")
    for source, conv, epoch in [(SOURCE, "same-local-conversation", 2), ("other", "same-local-conversation", 1),
                                (SOURCE, "different-conversation", 1)]:
        with pytest.raises(ArchiveError) as wrong_archive:
            hub.publish(SESSION, source, conv, epoch, frame)
        assert wrong_archive.value.status == 410
    stale = hub.publish(SESSION, SOURCE, "same-local-conversation", 1, {**frame, "run": "obsolete"})
    assert stale["resetRequired"] and send(hub, "ping", 0)["seq"] == 0


async def test_native_delete_can_arrive_before_a_late_start_without_listing_a_phantom_session():
    hub = LiveHub()
    assert send(hub, "remove", 0, generation=2)["superseded"]
    assert not (await hub.read(None, wait=0))["sessions"]
    deleted = await hub.read(SESSION, "answer", wait=0)
    assert deleted["removed"] == ["answer"] and not deleted["nodes"] and deleted["body"] is None
    assert start(hub)["superseded"]
    assert start(hub, generation=2)["superseded"]
    assert not start(hub, generation=3)["superseded"]
    current = await hub.read(SESSION, "answer", deleted["cursor"], wait=0)
    assert not current["removed"] and current["body"]["generation"] == 3


@pytest.mark.parametrize("stale_text", ["for", "different content"])
async def test_same_generation_reset_cannot_truncate_or_rewrite_an_existing_prefix(stale_text):
    hub = LiveHub()
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="former draft")
    ack = send(hub, "reset", 2, resetStart=True, resetEnd=True, contentOffset=0, content=stale_text)
    assert ack["resetRequired"]
    assert (await hub.read(SESSION, "answer", wait=0))["body"]["content"] == "former draft"


async def test_removal_invalidates_selected_node_and_fences_replayed_generation():
    hub = LiveHub()
    start(hub, message="sibling")
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="text from the first answer")
    before = await hub.read(SESSION, "answer", wait=0)
    send(hub, "remove", 2)
    removed = await hub.read(SESSION, "answer", before["cursor"], wait=0)
    assert removed["reset"] and removed["body"] is None
    assert [node["id"] for node in removed["nodes"]] == ["sibling"]
    assert start(hub)["superseded"]
    assert send(hub, "patch", 3, contentOffset=0, content="late text")["superseded"]
    assert (await hub.read(SESSION, "answer", wait=0))["body"] is None

    start(hub, generation=2)
    send(hub, "patch", 1, generation=2, contentOffset=0, content="new answer")
    restored = await hub.read(SESSION, "answer", removed["cursor"], wait=0)
    assert restored["body"]["generation"] == 2 and restored["body"]["content"] == "new answer"


async def test_delayed_preview_withdrawal_never_hides_a_confirmed_archive_node():
    hub = LiveHub()
    start(hub)
    send(hub, "patch", 1, contentOffset=0, content="published")
    digest = "c" * 64
    send(hub, "finish", 2, sha256=digest)
    hub.confirm(SESSION, {"answer": digest})
    ack = send(hub, "remove", 0, generation=3)
    assert ack["archived"] and ack["superseded"]
    for gen in (1, 2, 3):
        assert start(hub, generation=gen)["superseded"]
    page = await hub.read(SESSION, "answer", wait=0)
    assert not page["removed"]
    assert [(node["id"], node["generation"], node["status"]) for node in page["nodes"]] == [
        ("answer", 1, "archived")
    ]
    assert page["body"]["sha256"] == digest
    assert not start(hub, generation=4)["superseded"]
