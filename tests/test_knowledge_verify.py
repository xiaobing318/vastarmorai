"""Exercise the private foreground path over an ephemeral loopback connection."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import json
import logging
import os
import struct
from types import SimpleNamespace
import threading
import time
from unittest.mock import AsyncMock, Mock
import zlib

import anyio
import pytest

from vastarmorai_mcp_materials import database, knowledge_metrics as metrics, knowledge_verify as client
from vastarmorai_service_manager import admin, state
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.materials_sync import knowledge_store, knowledge_verify as server
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.supervisor import reserve_listener

NAME = "vastarmorai-mcp-materials"
FACTS = ["运行环境 Ubuntu。", "测试环境使用双卡。"]
ENTRY = {"id": "a" * 32, "name": "private.txt", "restriction": "", "fragments": [
    {"location": "正文", "facts": FACTS, "text": " ".join(FACTS), "visual": False, "summary": "不可作为依据的模型草稿"},
]}


@pytest.fixture(autouse=True)
def stub_original(monkeypatch):
    monkeypatch.setattr(knowledge_store, "entry", Mock(return_value=dict(ENTRY)))
    monkeypatch.setattr(knowledge_store, "original", Mock(return_value=(" ".join(FACTS).encode(), {})))


@pytest.fixture
def manager(monkeypatch):
    logger = logging.getLogger("test-knowledge-verify")
    head = SimpleNamespace(revision="rev")
    scheduler = SimpleNamespace(repository=SimpleNamespace(head=lambda: head), available=True, log=logger,
                                vision=SimpleNamespace(unreleased=False), embedding=EmbeddingRuntime(False, logger))
    manager = SimpleNamespace(knowledge_keys={}, database_readers={NAME}, materials_sync=scheduler,
                              route_generation=1, stop_event=threading.Event(), runtime={"status": "running"},
                              sampler=object(), instance_states={NAME: {"status": "running"}})

    @asynccontextmanager
    async def connection(_sampler):
        yield "managed-model"

    monkeypatch.setattr(server.model, "connection", connection)
    monkeypatch.setattr(server.model, "resident", AsyncMock(return_value=(1, 2, 3.0)))
    monkeypatch.setattr(server.model, "slots", AsyncMock(return_value={1: True, 2: False}))
    monkeypatch.setattr(server.model, "complete", AsyncMock(return_value='{"selected":[1]}'))
    monkeypatch.setattr(server.model, "released", AsyncMock())
    return manager


@pytest.fixture
def channel(manager, tmp_path, monkeypatch):
    sock = reserve_listener("127.0.0.1", 0, "核读单元测试")
    port = sock.getsockname()[1]
    manager.config = SimpleNamespace(raw={"admin": {"port": port}})
    descriptor = server.issue_peer(manager, NAME)
    peer = json.loads(descriptor)
    manager.mcp_owners = {NAME: {"pid": peer["pid"], "createTime": peer["createTime"]}}
    monkeypatch.setenv("VASTARMORAI_KNOWLEDGE_PEER", descriptor)
    monkeypatch.setattr(client, "_peer", {})
    client.initialize()
    assert "VASTARMORAI_KNOWLEDGE_PEER" not in os.environ
    app = admin.create_admin_app(manager, state.default_config_path(), tmp_path, port, tmp_path / "static")
    manager.preparation = SimpleNamespace(writes=app.state.writes)
    listener = AdminListener(app, sock)
    settings = SimpleNamespace(database=tmp_path / "materials.sqlite3")

    async def verify(entry=ENTRY, query="请核对测试环境", records=None):
        return await anyio.to_thread.run_sync(partial(client.verify, settings, "rev", entry, 0, query, records=records))

    try:
        listener.start(5)
        yield verify
    finally:
        listener.stop()


async def test_managed_peer_selection_and_key_rotation(channel, manager):
    assert await channel() == [FACTS[1]]
    call = server.model.complete.await_args
    assert call.args[:2] == ("managed-model", 2)
    prompt = call.args[2]
    assert FACTS[1] in prompt and "模型草稿" not in prompt and ENTRY["name"] not in prompt
    server.model.released.assert_awaited_once_with("managed-model", 2)
    manager.mcp_owners[NAME]["createTime"] += 1
    assert await channel() is None
    manager.mcp_owners[NAME]["createTime"] -= 1
    client._peer["createTime"] += 1
    assert await channel() is None
    client._peer["createTime"] -= 1
    server.issue_peer(manager, NAME)
    assert await channel() is None
    server.model.complete.assert_awaited_once()


async def test_wait_for_supervisor_accept_before_sending(channel, monkeypatch):
    check = Mock(side_effect=[False, False, True])
    monkeypatch.setattr(client, "owns_connection", check)
    assert await channel() == [FACTS[1]]
    assert check.call_count == 3
    check.side_effect = None
    check.return_value = False
    assert await channel() is None
    assert check.call_count == 6
    knowledge_store.original.assert_called_once()
    server.model.complete.assert_awaited_once()


async def test_decline_busy_or_restricted_pair(channel, manager):
    embedding = manager.materials_sync.embedding
    assert embedding.vision_allowed(reserve=True)
    assert await channel() is None
    embedding.release_vision()
    knowledge_store.entry.return_value["restriction"] = "已撤下"
    assert await channel() is None
    knowledge_store.original.assert_not_called()
    server.model.complete.assert_not_awaited()


async def test_mismatched_original_is_never_sent_to_model(channel):
    knowledge_store.original.return_value = (b"wrong source", {})
    assert await channel() is None
    server.model.complete.assert_not_awaited()


async def test_visual_evidence_uses_rendered_original_not_summary(channel):
    gui = pytest.importorskip("PySide6.QtGui")
    from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes

    image = gui.QImage(24, 16, gui.QImage.Format.Format_RGB32)
    image.fill(0xffffff)
    knowledge_store.original.return_value = (png_bytes(image), {})
    knowledge_store.entry.return_value = {
        **ENTRY, "name": "source.png",
        "fragments": [{**ENTRY["fragments"][0], "location": "图片 总览", "visual": True, "text": ""}],
    }
    assert await channel() == [FACTS[1]]
    assert server.model.complete.await_args.args[3].startswith(b"\x89PNG")


@pytest.fixture
def chart(manager):
    from tests.test_knowledge_files import _picture
    from tests.test_knowledge_search import _record

    rows = [_record(3, 1698.837158), _record(1, 999.99), _record(2, 1737.015747)]
    png = _picture()
    chunk = b"tEXtRecords\0" + json.dumps(rows).encode()
    data = png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[-12:]
    item = {**ENTRY, "name": "private.png", "fragments": [
        {"location": "图片 总览", "visual": True, "text": "", "records": rows, "facts": []},
    ]}
    item["stamp"] = database.pair_stamp(item)
    knowledge_store.entry.return_value = item
    knowledge_store.original.return_value = data, {}
    return item


async def test_record_selection_uses_only_requested_rows_and_real_chart(chart, channel):
    query = "核对原图 R9700 双卡三卡 Qwen4-35B-A3B Q6_K 2048/128 ctx 98304 并发 8 批量总吞吐量"
    second = metrics.describe(chart["fragments"][0]["records"][2])
    assert await channel(chart, query, [0, 2]) == [second]
    prompt, view = server.model.complete.await_args.args[2:4]
    assert second in prompt and "1698.837158" in prompt and "999.99" not in prompt
    assert "原图内嵌记录" in prompt and '"cards": 2' in prompt and '"source"' not in prompt
    assert "private.png" not in prompt and view.startswith(b"\x89PNG") and b"Records" not in view
    # The returned position is relative to this subset, never an index into all original rows.
    server.model.complete.return_value = '{"selected":[2]}'
    assert await channel(chart, query, [0, 2]) is None


async def test_record_verification_rejects_mismatched_pair_and_changed_metadata(chart, channel):
    query = "核读 R9700 双卡 批量总吞吐量"
    for invalid in ([], [0], [2, 2], [-1], [True], [3], list(range(client.FACT_LIMIT + 1))):
        assert await channel(chart, query, invalid) is None
    assert await channel({**chart, "stamp": "f" * 64}, query, [2]) is None
    knowledge_store.original.assert_not_called()
    chart["fragments"][0]["records"][2]["median"] = 1900
    chart["stamp"] = database.pair_stamp(chart)
    assert await channel(chart, query, [2]) is None
    knowledge_store.original.assert_called_once()
    server.model.complete.assert_not_awaited()


async def test_switch_during_foreground_check_cancels_and_releases(channel, manager):
    event = threading.Event()

    async def slow(*_args, **_kwargs):
        event.set()
        await asyncio.sleep(20)

    server.model.complete.side_effect = slow
    task = asyncio.create_task(channel())
    assert await asyncio.to_thread(event.wait, 4)
    assert await channel() is None
    manager.materials_sync.repository.head().revision = "new"
    assert await asyncio.wait_for(task, 2) is None
    server.model.released.assert_awaited_once()
    assert manager.materials_sync.embedding.vision_allowed(reserve=True)
    manager.materials_sync.embedding.release_vision()


async def test_release_failure_stops_future_inference(channel, manager):
    server.model.released.side_effect = TimeoutError
    assert await channel() is None
    assert manager.materials_sync.vision.unreleased
    assert await channel() is None
    server.model.complete.assert_awaited_once()


async def test_inference_timeout_still_checks_release(manager):
    from vastarmorai_service_manager.request_gate import Writes

    manager.preparation = SimpleNamespace(writes=Writes())
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(20)

    server.model.complete.side_effect = slow
    payload = {"query": "核读", "revision": "rev", "index": 0,
               "id": ENTRY["id"], "deadline": time.monotonic() + 5.4}
    with pytest.raises(TimeoutError):
        await server._infer(manager, request, payload, NAME, 1)
    server.model.released.assert_awaited_once()
    assert not manager.materials_sync.vision.unreleased


async def test_client_disconnect_cancels_active_inference(channel):
    event = threading.Event()
    released = threading.Event()

    async def slow(*_args, **_kwargs):
        event.set()
        await asyncio.sleep(20)

    server.model.complete.side_effect = slow
    server.model.released.side_effect = lambda *_: released.set()
    async with anyio.create_task_group() as group:
        group.start_soon(channel)
        assert await asyncio.to_thread(event.wait, 4)
        group.cancel_scope.cancel()
    assert await asyncio.to_thread(released.wait, 2)


@pytest.mark.parametrize("reply", [{"selected": [True]}, {"selected": [-1]}, {"selected": [2]},
                                    {"selected": [0], "content": "模型生成内容"}, {}, []])
def test_only_approved_indices_accepted(reply):
    with pytest.raises(ValueError):
        client.selection(reply, len(FACTS))


def test_budget_is_capped_and_reserves_release_time():
    for duration in (4, 16, float("nan")):
        with pytest.raises(ValueError):
            server._validate({"query": "核读", "revision": "rev", "index": 0,
                              "id": ENTRY["id"], "deadline": time.monotonic() + duration})
