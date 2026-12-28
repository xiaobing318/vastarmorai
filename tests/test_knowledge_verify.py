"""Exercise the private foreground path over an ephemeral loopback connection."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
import json
import logging
import os
import struct
from types import SimpleNamespace
import threading
import time
from unittest.mock import AsyncMock, Mock
from hashlib import sha256
from copy import deepcopy
import zlib

import anyio
import pytest

from tests import pixel_permissions
from tests.evidence_fixtures import reviewed
from vastarmorai_mcp_materials import database, knowledge_metrics as metrics, knowledge_verify as client
from vastarmorai_service_manager import admin, state
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.materials_sync import knowledge_store, knowledge_verify as server
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.supervisor import reserve_listener

NAME = "vastarmorai-mcp-materials"
FACTS = ["运行环境 Ubuntu。", "测试环境使用双卡。"]
ENTRY = {"id": "a" * 32, "name": "private.txt", "restriction": "", "fragments": [
    {"location": "正文", "facts": FACTS, "text": "\n\n".join(FACTS), "visual": False, "summary": "不可作为依据的模型草稿"},
]}


def _seal(item, data, related=None):
    item["digest"] = sha256(data).hexdigest()
    item["relatedDigests"] = [{"name": k, "digest": sha256(v).hexdigest()} for k, v in (related or {}).items()]
    reviewed(item)
    item["stamp"] = database.pair_stamp({k: v for k, v in item.items() if k != "restriction"})
    return item


def _public(item):
    return database.serving_pair({k: v for k, v in item.items() if k != "restriction"})


@pytest.fixture(autouse=True)
def stub_original(monkeypatch):
    data = "\n\n".join(FACTS).encode()
    monkeypatch.setattr(knowledge_store, "entry", Mock(return_value=_seal(deepcopy(ENTRY), data)))
    monkeypatch.setattr(knowledge_store, "original", Mock(return_value=(data, {})))


@pytest.fixture
def manager(monkeypatch):
    logger = logging.getLogger("test-knowledge-verify")
    head = SimpleNamespace(revision="rev")
    scheduler = SimpleNamespace(repository=SimpleNamespace(head=lambda: head), available=True, log=logger,
                                vision=SimpleNamespace(unreleased=False, target=object()), embedding=EmbeddingRuntime(False, logger))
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

    async def verify(entry=None, query="请核对测试环境", records=None, *, facts=None):
        if entry is None:
            entry = _public(knowledge_store.entry.return_value)
        return await anyio.to_thread.run_sync(partial(
            client.verify, settings, "rev", entry, 0, query, facts=facts, records=records,
        ))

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


@pytest.mark.parametrize(("reply", "selection", "note"), [
    ('{"selected":[1]}', [FACTS[1]], "选中 1 项"),
    ('{"selected":[]}', [], "选中 0 项"),
    ('{"selected":[-1]}', None, "降级"),
])
async def test_verification_log_distinguishes_empty_selection_from_unavailability(
        channel, manager, caplog, reply, selection, note):
    query = "核对原件 测试环境"
    server.model.complete.return_value = reply
    logger = manager.materials_sync.log
    with caplog.at_level(logging.INFO, logger=logger.name):
        assert await channel(query=query) == selection
    logs = [r.getMessage() for r in caplog.records if r.name == logger.name and "原件核读 " in r.getMessage()]
    assert len(logs) == 1 and note in logs[0]
    assert ("选中" in logs[0]) == (selection is not None)
    assert all(value not in logs[0] for value in (query, reply, *FACTS))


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


async def test_invalid_fact_offsets_never_reach_supervisor(channel):
    for invalid in ([], [0, 0], [-1], [True], [len(FACTS)], "0"):
        assert await channel(facts=invalid) is None
    assert await channel(facts=[0], records=[0]) is None
    knowledge_store.entry.assert_not_called()
    server.model.complete.assert_not_awaited()


@pytest.fixture
def grants(manager, monkeypatch):
    manager.materials_sync.vision._resident = server.model.resident.return_value
    current = Mock(return_value=server.access.NONE)
    monkeypatch.setattr(server.pixel_access, "current", current)
    return current


async def test_visual_evidence_uses_rendered_original_not_summary(channel, grants):
    gui = pytest.importorskip("PySide6.QtGui")
    from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes

    image = gui.QImage(24, 16, gui.QImage.Format.Format_RGB32)
    image.fill(0xffffff)
    knowledge_store.original.return_value = (png_bytes(image), {})
    knowledge_store.entry.return_value = _seal({
        **ENTRY, "name": "source.png",
        "fragments": [{**ENTRY["fragments"][0], "location": "图片 总览", "visual": True, "text": ""}],
    }, png_bytes(image))
    entry = _public(knowledge_store.entry.return_value)
    assert await channel() is None
    grants.return_value = pixel_permissions.allowed("old", {entry["id"]: entry})
    assert await channel() is None
    server.model.complete.assert_not_awaited()
    grants.return_value = pixel_permissions.allowed("rev", {entry["id"]: entry})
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
    knowledge_store.entry.return_value = _seal(item, data)
    knowledge_store.original.return_value = data, {}
    return item


async def test_record_selection_uses_only_requested_rows_and_real_chart(chart, channel, grants):
    query = "核对原图 R9700 双卡三卡 Qwen4-35B-A3B Q6_K 2048/128 ctx 98304 并发 8 批量总吞吐量"
    second = metrics.describe(chart["fragments"][0]["records"][2])
    grants.return_value = pixel_permissions.allowed("rev", {chart["id"]: _public(chart)})
    assert await channel(_public(chart), query, [0, 2]) == [second]
    prompt, view = server.model.complete.await_args.args[2:4]
    assert second in prompt and "1698.837158" in prompt and "999.99" not in prompt
    assert "原图内嵌记录" in prompt and '"cards": 2' in prompt and '"source"' not in prompt
    assert "private.png" not in prompt and view.startswith(b"\x89PNG") and b"Records" not in view
    # The returned position is relative to this subset, never an index into all original rows.
    server.model.complete.return_value = '{"selected":[2]}'
    assert await channel(_public(chart), query, [0, 2]) is None


async def test_chart_rechecks_permission_before_sending_and_falls_back_to_native_records(chart, channel, grants):
    entry = _public(chart)
    query = "核对原图 R9700 双卡和三卡总吞吐量"
    grants.side_effect = [pixel_permissions.allowed("rev", {entry["id"]: entry}), server.access.NONE]
    assert await channel(entry, query, [0, 2]) is None
    server.model.complete.assert_not_awaited()
    grants.side_effect = None
    assert await channel(entry, query, [0, 2]) == [metrics.describe(chart["fragments"][0]["records"][2])]
    prompt, image = server.model.complete.await_args.args[2:4]
    assert image is None and "未提供原图" in prompt and "999.99" not in prompt


@pytest.mark.parametrize("reason", ["skipped", "blocked", "unknown"])
async def test_projected_pair_verifies_independent_chart_but_rejects_stale_proof(chart, channel, reason):
    from tests.test_knowledge_files import _picture
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

    query = "核对原图 R9700 双卡三卡 Qwen4-35B-A3B Q6_K 2048/128 ctx 98304 并发 8 批量总吞吐量"
    html = b'<img src="chart.png"><img src="panorama.png">'
    images = {"chart.png": knowledge_store.original.return_value[0], "panorama.png": _picture(width=2100)}
    knowledge_store.original.return_value = html, images
    first, second, *crops = iter_fragments("index.html", html, images, outline=True)
    chart.update(name="index.html", skipped=[p["location"] for p in crops], overview="跨图旧说明")
    chart["fragments"][0]["location"] = first["location"]
    chart["fragments"].append({"location": second["location"], "visual": True, "summary": "跨图旧说明"})
    if reason != "skipped":
        del chart["skipped"]
        chart["fragments"][1]["safety"] = reason
        chart["fragments"][0]["safety"] = "allowed"
    _seal(chart, html, images)
    raw = {k: v for k, v in chart.items() if k != "restriction"}
    chart["stamp"] = raw["stamp"] = database.pair_stamp(raw)
    current = database.serving_pair(raw)
    assert current["stamp"] != chart["stamp"]
    assert await channel(chart, query, [0, 2]) is None
    knowledge_store.original.assert_not_called()
    assert await channel(current, query, [0, 2]) == [metrics.describe(chart["fragments"][0]["records"][2])]
    assert "跨图旧说明" not in server.model.complete.await_args.args[2]


async def test_record_verification_rejects_mismatched_pair_and_changed_metadata(chart, channel):
    query = "核读 R9700 双卡 批量总吞吐量"
    for invalid in ([], [0], [2, 2], [-1], [True], [3], list(range(client.FACT_LIMIT + 1))):
        assert await channel(_public(chart), query, invalid) is None
    assert await channel({**_public(chart), "stamp": "f" * 64}, query, [2]) is None
    knowledge_store.original.assert_not_called()
    chart["fragments"][0]["records"][2].update(median=1900, maximum=1900)
    _seal(chart, *knowledge_store.original.return_value)
    assert await channel(_public(chart), query, [2]) is None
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
    public = _public(knowledge_store.entry.return_value)
    payload = {"query": "核读", "revision": "rev", "index": 0, "stamp": public["stamp"],
               "facts": public["fragments"][0]["factRefs"],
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


async def test_partial_chart_uses_original_record_number_and_digest_without_pixels(chart, channel):
    from vastarmorai_mcp_materials.evidence_projection import digest

    part, = chart["fragments"]
    part["proofs"][0]["manual"] = "rejected"
    del part["proofs"][2]
    chart["stamp"] = database.pair_stamp({k: v for k, v in chart.items() if k != "restriction"})
    public = _public(chart)
    approved = part["records"][1]
    refs = [{"index": 1, "digest": digest(approved)}]
    assert public["fragments"][0]["recordRefs"] == refs
    query = "核对原图 R9700 单卡 总吞吐量"
    server.model.complete.return_value = '{"selected":[0]}'
    assert await channel(public, query, [0]) == [metrics.describe(approved)]
    prompt, image = server.model.complete.await_args.args[2:4]
    assert image is None and "999.99" in prompt
    assert "1698.837158" not in prompt and "1737.015747" not in prompt
    data = dict(id=public["id"], revision="rev", index=0, query=query, stamp=public["stamp"],
                deadline=time.monotonic() + server.BUDGET)
    for forged in ([0], [dict(refs[0], index=0)], [dict(refs[0], index=True)], [dict(refs[0], digest="b" * 64)]):
        with pytest.raises(ValueError):
            server._prepare(None, dict(data, records=forged))
    knowledge_store.original.assert_called_once()


async def test_partial_table_reopens_only_the_reviewed_occurrence(channel):
    from vastarmorai_mcp_materials import evidence_projection
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand

    data = "工位,模式,流量(L/min)\n松鸦,ECO,40\n青松,ECO,60\n冷杉,BOOST,89\n".encode()
    fragment, = knowledge_files.iter_fragments("results.csv", data)
    part = knowledge_understand.extract(fragment)
    part.update(safety="allowed", facts=[part["candidates"][1]], pending=part["candidates"][::2])
    item = _seal({**ENTRY, "name": "results.csv", "fragments": [part]}, data)
    knowledge_store.entry.return_value = item
    knowledge_store.original.return_value = data, {}
    public = _public(item)
    refs = public["fragments"][0]["factRefs"]
    assert refs == [{"index": 1, "row": 3, "digest": evidence_projection.digest(part["facts"][0])}]
    server.model.complete.return_value = '{"selected":[0]}'
    assert await channel(public, "核对青松 ECO 流量") == part["facts"]
    prompt, image = server.model.complete.await_args.args[2:4]
    assert image is None and "松鸦" not in prompt and "冷杉" not in prompt
    assert json.loads(prompt.rsplit("\n", 1)[1])["原文"] == "工位\t模式\t流量(L/min)\n青松\tECO\t60"
    for key, wrong in (("row", 2), ("index", 0), ("digest", "a" * 64)):
        forged = deepcopy(public)
        forged["fragments"][0]["factRefs"][0][key] = wrong
        forged["stamp"] = database.pair_stamp(forged)
        assert await channel(forged, "核对青松 ECO 流量") is None
    server.model.complete.assert_awaited_once()


@pytest.mark.parametrize("heading", ["工位", "仓库", "仓库" + "列" * 620], ids=["exact", "ranked", "wide"])
async def test_search_reopens_last_of_33_approved_rows(channel, monkeypatch, tmp_path, heading):
    from tests.test_knowledge_search import SETTINGS
    from vastarmorai_mcp_materials import evidence_projection, knowledge
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand

    rows = [f"K{i:02},{100 + i}" for i in range(1, 34)]
    data = "\n".join([f"{heading},库存", "K33,待核数量", *rows]).encode()
    fragment, = knowledge_files.iter_fragments("stock.csv", data)
    part = knowledge_understand.extract(fragment)
    part.update(safety="allowed", facts=part["candidates"][1:], pending=part["candidates"][:1])
    item = _seal({**ENTRY, "name": "stock.csv", "dataset": "仓储", "fragments": [part]}, data)
    knowledge_store.entry.return_value = item
    knowledge_store.original.return_value = data, {}
    monkeypatch.setattr(client, "_request", AsyncMock(wraps=client._request))
    server.model.complete.return_value = '{"selected":[0]}'
    settings = replace(SETTINGS, database=tmp_path / "materials.sqlite3")
    head = SimpleNamespace(revision="rev", active=1, epoch=1)
    query = "核对 K33 工位的库存" if heading == "工位" else "核对 K33 的库存"
    reply = await anyio.to_thread.run_sync(knowledge.search, settings, head, {item["id"]: _public(item)}, query, 1)

    client._request.assert_awaited_once()
    refs = client._request.await_args.args[0]["facts"]
    assert refs[0] == {"index": 33, "row": 35, "digest": evidence_projection.digest(part["facts"][-1])}
    capacity = min(client.FACT_LIMIT, client.FACT_CHARACTER_LIMIT // len(part["facts"][-1]))
    assert len(refs) == (1 if heading == "工位" else capacity)
    assert all(ref["index"] > 0 for ref in refs)
    server.model.complete.assert_awaited_once()
    prompt, image = server.model.complete.await_args.args[2:4]
    context = json.loads(prompt.rsplit("\n", 1)[1])
    assert image is None and "待核数量" not in prompt
    assert context["候选"]["0"] == part["facts"][-1]
    assert context["原文"] == "\n".join(part["candidates"][ref["index"]] for ref in refs)
    assert reply["results"] == [{"content": f"{heading} K33\t库存 133"}]
