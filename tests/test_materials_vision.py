"""Local-only visual candidate tests. No server, model or user profile is needed."""

import asyncio
import base64
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from tests.fixtures.website_review import CURRENT, site as reviewed_site
from tests.fixtures.vision_wave import server as wave_server
from tests.fixtures.vision import _stream, _runtime
from vastarmorai_service_manager.materials_sync import reviews, vision, vision_model as model, vision_wave
from vastarmorai_service_manager.preset import render_preset


def test_projector_and_weights_both_affect_recognition(tmp_path):
    weights, projector = tmp_path / "main.gguf", tmp_path / "mmproj.gguf"
    preset = tmp_path / "models.ini"
    preset.write_text(f"[SmartXH]\nmodel = {weights.as_posix()}\nmmproj = {projector.as_posix()}\n")
    weights.write_bytes(b"GGUFmain")
    projector.write_bytes(b"GGUFprojector")
    first = model.fingerprint(preset, lambda: False)
    weights.write_bytes(b"GGUFMaiN")
    second = model.fingerprint(preset, lambda: False)
    projector.write_bytes(b"GGUFPROJECTOR")
    assert len({first, second, model.fingerprint(preset, lambda: False)}) == 3
    with pytest.raises(CancelledError):
        model.fingerprint(preset, lambda: True)
    preset.write_text("[Other]\nmmproj=wrong.gguf")
    with pytest.raises(ValueError):
        model.fingerprint(preset, lambda: False)


def test_deployed_smartxh_fingerprint_checks_both_qwen4_shards(tmp_path):
    folder = tmp_path / "SmartXH"
    folder.mkdir()
    for index in (1, 2):
        (folder / f"SmartXH-UD-Q6_K_XL-{index:05d}-of-00002.gguf").write_bytes(b"GGUF" + bytes([index]))
    (folder / "mmproj-F32.gguf").write_bytes(b"GGUFprojection")
    preset = tmp_path / "models.ini"
    source = Path(__file__).resolve().parents[1] / "configure/SmartXH.ini"
    preset.write_text(render_preset(source, tmp_path), encoding="utf-8")
    before = model.fingerprint(preset, lambda: False)
    second = folder / "SmartXH-UD-Q6_K_XL-00002-of-00002.gguf"
    second.write_bytes(b"GGUFchanged")
    assert model.fingerprint(preset, lambda: False) != before
    second.unlink()
    with pytest.raises(FileNotFoundError):
        model.fingerprint(preset, lambda: False)


def test_non_image_data_is_rejected():
    for bad in (b"", b"<svg/>", b"%PDF", b"\x00\x00\x01\x00", b"\x00\x00\x00\x00ftypavif"):
        with pytest.raises(model.InvalidImage):
            model.raster(bad)


async def test_reader_handoff_observes_only_actual_posts_and_keeps_plain_inference():
    on_send = Mock()

    def execute(request):
        on_send.assert_called_once_with()
        payload = json.loads(request.content)
        assert payload["id_slot"] == 3 and payload["max_tokens"] == 128
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert not {"reasoning_effort", "return_progress", "reasoning_control", "on_send"} & payload.keys()
        return httpx.Response(200, text=_stream('{"selected":[1]}'))

    async with httpx.AsyncClient(base_url="http://local", transport=httpx.MockTransport(execute)) as client:
        with pytest.raises(model.InvalidImage):
            await model.complete(client, 3, "fixture", b"invalid", on_send=on_send)
        on_send.assert_not_called()
        assert await model.complete(client, 3, "fixture", max_tokens=128, json_object=True,
                                    on_send=on_send) == '{"selected":[1]}'
    on_send.assert_called_once_with()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("size,expected", [
    ((2048, 1024), (1536, 768)), ((1024, 2048), (768, 1536)), ((57, 31), (57, 31)),
])
def test_only_bounded_rasters_are_passed_to_llama(monkeypatch, fmt, size, expected):
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    with pytest.raises(model.InvalidImage):
        model.raster(b"\x89PNG\r\n\x1a\n")
    source = QImage(*size, QImage.Format.Format_RGB32)
    source.fill(0xff337799)
    encoded = QBuffer()
    assert encoded.open(QIODevice.OpenModeFlag.WriteOnly)
    assert source.save(encoded, fmt)
    raw = bytes(encoded.data())
    url = model.raster(raw)
    assert url.startswith("data:image/png;base64,")
    image = QImage.fromData(base64.b64decode(url.split(",")[1], validate=True), "PNG")
    assert not image.isNull() and (image.width(), image.height()) == expected
    for key, bound in (("_MAX_PIXELS", expected[0] * expected[1] - 1), ("_MAX_BYTES", len(raw) - 1)):
        with monkeypatch.context() as bounds:
            bounds.setattr(model, key, bound)
            with pytest.raises(model.InvalidImage):
                model.raster(raw)


@pytest.mark.parametrize("port", [80, 10808])
async def test_only_managed_destination_receives_vision_data(monkeypatch, port):
    sampler = SimpleNamespace(router_port=port, url=f"http://127.0.0.1:{port}", _bearer=b"sample",
                              _verify_peer=AsyncMock())
    calls = []

    def execute(request):
        calls.append(request.url.path)
        assert request.extensions["trace"] is sampler._verify_peer
        assert request.headers["Authorization"] == "Bearer sample"
        assert request.url.params["autoload"] == "false"
        if request.url.path == "/props":
            assert request.url.params["model"] == "SmartXH"
            return httpx.Response(200, json={"total_slots": 3,
                                             "chat_template_caps": {"reasoning_effort_levels": ["high", "xhigh"]}})
        if request.url.path == "/metrics":
            assert request.url.params["model"] == "SmartXH"
            return httpx.Response(200, text="llamacpp:requests_deferred 0\n")
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 2, "is_processing": False}])
        payload = json.loads(request.content)
        assert payload["model"] == "SmartXH" and payload["id_slot"] == 2
        assert payload["tool_choice"] == "none" and "tools" not in payload
        assert payload["messages"][0]["content"][1]["image_url"]["url"] == "raster"
        return httpx.Response(200, text=_stream("接口 HDMI"))

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(execute), **kw))
    async with model.connection(model.Target(sampler, "SmartXH")) as client:
        for target in ("/impossible", "https://else.invalid/slots", "http://127.0.0.1:8080/slots",
                       "/props", "/metrics", "/slots?model=other&autoload=false", "/metrics?model=SmartXH",
                       "/props?model=other&autoload=false", "/props?model=SmartXH&autoload=true",
                       "/props?model=SmartXH&autoload=false&autoload=true"):
            with pytest.raises(ValueError):
                await client.get(target)
        assert await model.slots(client) == {2: False}
        assert not await model.deferred(client)
        assert await model.capabilities(client, True, 3) == ("high", "xhigh")
        assert await model.transcribe(client, "raster", 2) == "接口 HDMI"
    assert calls == ["/slots", "/metrics", "/props", "/v1/chat/completions"]
    sampler.url = "http://else.invalid"
    with pytest.raises(ValueError):
        async with model.connection(model.Target(sampler, "SmartXH")):
            pytest.fail("foreign destination accepted")


@pytest.mark.parametrize("props, expected", [
    ({"chat_template_caps": {"reasoning_effort_levels": ["off", "low", "high", "xhigh", "max"],
                             "reasoning_effort_rejected": ["max"]}}, "xhigh"),
    ({"chat_template_caps": {"reasoning_effort_levels": ["high", "max"]}}, "max"),
    ({"chat_template_caps": {"reasoning_effort_levels": ["none", "off"]}}, ""),
    ({"chat_template_caps": {}}, ""),
    ({"default_generation_settings": {}, "model_alias": "SmartXH"}, ""),
    ({"chat_template_caps": {"reasoning_effort_levels": "xhigh"}}, None),
    ({"chat_template_caps": {"reasoning_effort_rejected": [False]}}, None),
    ({"role": "router", "default_generation_settings": {}, "model_alias": "llama-server"}, None),
    ({"error": "unavailable"}, None),
    ({}, None),
])
async def test_template_effort_order_and_error_boundary(props, expected):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"total_slots": 3, **props}))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit",
                                 params={"model": "SmartXH"}) as client:
        if expected is None:
            with pytest.raises(ValueError):
                await model.capabilities(client, True, 3)
        else:
            levels = await model.capabilities(client, True, 3)
            assert (levels[-1] if levels else "") == expected


@pytest.mark.parametrize("slots", [None, True, 1.0, "1", 0, -1, 2])
async def test_capabilities_require_explicit_matching_total_slots(slots):
    props = {"chat_template_caps": {}}
    if slots is not None:
        props["total_slots"] = slots
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=props))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        with pytest.raises(ValueError, match="槽数"):
            await model.capabilities(client, True, 1)


@pytest.mark.parametrize("level", ["xhigh", ""])
async def test_deep_request_is_scoped_and_discards_reasoning(level):
    bodies = []
    private = "不应公开的推理" * 6000

    def execute(request):
        bodies.append(json.loads(request.content))
        thought = json.dumps({"choices": [{"delta": {"reasoning_content": private}}]})
        return httpx.Response(200, text="data: " + thought + "\n\n" + _stream('{"visible": true}'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(execute), base_url="http://unit") as client:
        started = Mock()
        with model.reasoning(level, started):
            assert await model.deep_complete(client, 1, "read", json_object=True) == '{"visible": true}'
        started.assert_called_once_with()
        await model.complete(client, 1, "check", max_tokens=128)
        await model.transcribe(client, "image", 1)
    deep, check, ocr = bodies
    assert deep["chat_template_kwargs"] == {"enable_thinking": True}
    assert deep["reasoning_control"] is True and deep["reasoning_format"] == "auto"
    assert deep.get("reasoning_effort") == (level or None)
    assert not {"thinking_budget_tokens", "reasoning_budget_tokens", "max_tokens"}.intersection(deep)
    assert deep["response_format"] == {"type": "json_object"}
    assert check["chat_template_kwargs"] == {"enable_thinking": False}
    assert check["max_tokens"] == 128 and "reasoning_effort" not in check
    assert ocr["chat_template_kwargs"] == {"enable_thinking": True}
    assert "max_tokens" not in ocr and "reasoning_effort" not in ocr


@pytest.mark.parametrize("stream, completed", [
    (_stream('{"answer": "截断"}', "length"), False),
    (_stream('{"answer": "ok"}').replace("[DONE]", ""), False),
    (_stream('{"answer": "重复", "answer": "覆盖"}'), True),
    (_stream('{"answer":"<think>private</think>"}'), True),
    (_stream(r'{"answer":"\u003cthink>hidden"}'), True),
    (_stream('{"answer":NaN}'), True),
    (_stream('["invalid"]'), True),
    (_stream(''), True),
    ('data: {"choices":[{"delta":{"tool_calls":[{}]}}]}\n' + _stream("{}"), False),
    ('data: {"choices":[{"delta":{"reasoning_content":1}}]}\n' + _stream("{}"), False),
    ('data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n' + _stream("{}"), False),
])
async def test_deep_protocol_rejects_ambiguous_responses(stream, completed):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        with pytest.raises(model.InvalidImage) as error:
            await model.deep_complete(client, 1, "read", json_object=True)
        assert isinstance(error.value, model.InvalidReply) is completed


async def test_screen_escalates_an_unusable_answer_only_after_normal_stream_completion():
    from vastarmorai_service_manager.materials_sync.pipeline.assessment import screen

    view = {"location": "原件首页", "text": "浅色说明"}
    stream = _stream("没有按要求返回 JSON")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        assert await screen(client, 1, view) == "uncertain"
        stream = stream.replace("[DONE]", "")
        with pytest.raises(model.InvalidImage) as error:
            await screen(client, 1, view)
        assert not isinstance(error.value, model.InvalidReply)


@pytest.mark.parametrize("delta", [None, {"content": ""}, {"reasoning_content": " "},
                                   {"reasoning_content": "思考"}, {"content": "正文"}])
@pytest.mark.parametrize("deep", [False, True])
async def test_stream_uses_only_real_increments_to_renew_deadline(monkeypatch, delta, deep):
    clock = Mock(return_value=1000)
    monkeypatch.setattr(asyncio.get_running_loop(), "time", clock)

    async def lines():
        for _ in range(5):
            clock.return_value += 40
            yield ": heartbeat" if delta is None else "data: " + json.dumps({"choices": [{"delta": delta}]})
        for line in _stream("结束").splitlines():
            yield line

    response = SimpleNamespace(aiter_lines=lines)
    if delta and (deep or "content" in delta) and next(iter(delta.values())).strip():
        text = await model._read(response, deep, False)
        assert text == ("正文" * 5 if "content" in delta else "") + "结束"
    else:
        with pytest.raises(TimeoutError):
            await model._read(response, deep, False)


async def test_empty_incomplete_and_truncated_answers():
    stream = _stream("[无文字]")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        assert await model.transcribe(client, "", 0) == ""
        for stream in (_stream("半句", "length"), _stream(""), _stream("有字")[:-10], "data: [DONE]\n"):
            with pytest.raises(ValueError):
                await model.transcribe(client, "", 0)


@pytest.mark.parametrize("body", [[], [{"id": 0, "is_processing": 0}], [{"id": -1, "is_processing": False}],
                                  [{"id": 0, "is_processing": True}] * 2])
async def test_invalid_slot_telemetry(body):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        with pytest.raises(ValueError):
            await model.slots(client)


async def test_release_requires_repeated_idle_slot_observations(monkeypatch):
    states = [{3: False}, httpx.ReadTimeout("telemetry"), {1: True}, {1: False}, {1: True}, {1: False}, {1: False}]
    probe = AsyncMock(side_effect=states)
    monkeypatch.setattr(model, "slots", probe)
    await model.released(None, 1)
    assert probe.await_count == len(states)


def test_pending_index_does_not_interrupt_the_current_exclusive_vision_turn():
    runtime = _runtime(hybrid=True)
    index = runtime.scheduler.embedding
    index._scheduler = runtime.scheduler
    index._writes = runtime.writes
    assert not runtime._allowed()
    index._report("ready", 3, 3, "")
    with runtime._reserve():
        assert not index.vision_allowed(reserve=True)
        assert not index._idle(Mock())
        assert runtime._allowed()
    assert index._idle(Mock())
    index._report("ready", 4, 4, "")
    assert runtime._allowed()
    runtime.stop()
    runtime.stop()
    runtime.start(runtime.writes)
    assert runtime._worker is None


def test_stop_includes_final_short_batch_flush_in_join_budget(monkeypatch):
    from vastarmorai_service_manager.materials_sync import reviews

    runtime = _runtime()
    entered, release = threading.Event(), threading.Event()

    def delayed(_):
        entered.set()
        release.wait(5)

    flush = Mock(side_effect=delayed)
    monkeypatch.setattr(reviews, "flush", flush)
    monkeypatch.setattr(runtime, "_loop", AsyncMock())
    runtime.start(runtime.writes)
    try:
        assert entered.wait(3)
        with pytest.raises(RuntimeError, match="线程未停止"):
            runtime.stop(deadline=0)
        assert runtime._worker.is_alive()
    finally:
        release.set()
        runtime.stop()
    runtime.stop()
    flush.assert_called_once_with(runtime.repository)
    assert runtime._worker is None and not runtime.repository.vision_model


@pytest.mark.parametrize("hybrid", [False, True])
def test_reader_quarantine_remains_visible_while_background_slots_drain(hybrid):
    runtime = _runtime(hybrid)
    runtime._resident = (10, 123, 1.5)
    vision.mark_unreleased(runtime, runtime.scheduler.embedding)
    for active in (1, 0):
        requests = [{"slot": 2}] if active else []
        runtime._report("running" if active else "ready", active=active, requests=requests)
        runtime.capacity.publish("automatic")
        snapshot = runtime.snapshot()
        progress = snapshot["visionProgress"]
        assert snapshot["visionStatus"] == "unavailable"
        assert progress == runtime.scheduling()[1]
        assert progress["unreleased"] == 1 and progress["reasonCode"] == "unreleased"
        assert progress["parallelTarget"] == progress["parallelBudget"] == 0
        assert progress["parallelActive"] == active and progress["requests"] == requests
        assert "重新启动" in progress["reason"]


@pytest.fixture
def pipeline(monkeypatch):
    item = dict(data=b"original", sha256=sha256(b"original").hexdigest(), revision="rev", done=0, total=2)
    monkeypatch.setattr(reviews, "next_image", Mock(return_value=item))
    monkeypatch.setattr(reviews, "submit_image", Mock())
    monkeypatch.setattr(reviews, "flush", Mock())

    @asynccontextmanager
    async def connection(_):
        yield None

    monkeypatch.setattr(model, "connection", connection)
    monkeypatch.setattr(model, "slots", AsyncMock(return_value={2: False}))
    rows = {i: {"id": i, "is_processing": False} for i in range(3)}
    monkeypatch.setattr(model, "slot_snapshot", AsyncMock(return_value=rows))
    monkeypatch.setattr(model, "deferred", AsyncMock(return_value=False))
    monkeypatch.setattr(model, "alive", Mock(return_value=True))
    monkeypatch.setattr(model, "resident", AsyncMock(return_value=(10, 123, 1.5)))
    monkeypatch.setattr(model, "raster", Mock(return_value="image"))
    monkeypatch.setattr(model, "transcribe", AsyncMock(return_value="HDMI"))
    runtime = _runtime()
    runtime._resident = model.resident.return_value
    return runtime, SimpleNamespace(ready=AsyncMock(return_value=True)), reviews


@pytest.fixture
def managed_pipeline(pipeline, monkeypatch, tmp_path):
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    runtime, probe, _ = pipeline
    runtime._resident = None
    runtime.manager.directory = tmp_path
    preset = tmp_path / "models.ini"
    preset.write_text("[Example]\nmodel=example.gguf\nparallel = 3 # pinned\n")
    monkeypatch.setattr(knowledge_understand, "fingerprints",
                        lambda *_: {"text": "text", "visual": "picture", "transcription": "ocr", "model": "a" * 64})
    monkeypatch.setattr(model, "capabilities", AsyncMock(return_value=()))
    return runtime, probe, preset


@pytest.mark.parametrize("setting", ["", "parallel=0", "parallel=-3", "parallel=3.0", "parallel=65537",
                                    "parallel=3\nnp=3", "parallel=2\nparallel=3"])
async def test_invalid_native_slot_preset_blocks_all_work(managed_pipeline, setting):
    runtime, probe, preset = managed_pipeline
    preset.write_text(f"[Example]\nmodel=example.gguf\n{setting}\n")
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    assert not runtime.current()
    model.capabilities.assert_not_awaited()


@pytest.mark.parametrize("fault", ["first", "second", "noncontiguous", "busy", "generation", "edited"])
async def test_native_slot_binding_requires_two_complete_same_generation_snapshots(managed_pipeline, fault):
    runtime, probe, preset = managed_pipeline
    full = model.slot_snapshot.return_value
    readings = [full, full]
    if fault in ("first", "second"):
        readings[int(fault == "second")] = {0: full[0], 1: full[1]}
    elif fault == "noncontiguous":
        readings[1] = {0: full[0], 1: full[1], 3: {"id": 3, "is_processing": False}}
    elif fault == "busy":
        readings[1] = {**full, 2: {"id": 2, "is_processing": True, "id_task": 77}}
    elif fault == "generation":
        model.resident.side_effect = [model.resident.return_value, (10, 123, 1.6)]
    else:
        def edit(*args):
            preset.write_text("[Example]\nmodel=example.gguf\nparallel=2\n")
            return ()

        model.capabilities.side_effect = edit
    model.slot_snapshot.side_effect = readings
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    model.capabilities.assert_awaited_once_with(None, True, 3)
    assert not runtime.current() and not runtime.identities and runtime._resident is None
    assert runtime.capacity.parallel == 1 and not runtime.writes.active


async def test_no_telemetry_preserves_verified_slot_identity_but_not_multi_lane_work(managed_pipeline, monkeypatch):
    from vastarmorai_service_manager.materials_sync import vision_resources

    runtime, probe, preset = managed_pipeline
    runtime.manager.config = SimpleNamespace(path=preset)
    monkeypatch.setattr(vision_resources, "profile", Mock(side_effect=ValueError("no GPU counters")))
    await runtime.prepare(probe)
    assert model.slot_snapshot.await_count == 2
    assert runtime.current() and runtime.capacity.parallel == 3 and runtime.capacity.width() == 1
    preset.write_text("[Example]\nmodel=example.gguf\nparallel=4\n")
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    assert not runtime.current() and runtime.capacity.parallel == 1


async def test_conflicting_capacity_profile_cannot_fall_back_to_one_lane(managed_pipeline, monkeypatch):
    from vastarmorai_service_manager.materials_sync import vision_resources

    runtime, probe, preset = managed_pipeline
    runtime.manager.config = SimpleNamespace(path=preset)
    monkeypatch.setattr(vision_resources, "profile", Mock(return_value=SimpleNamespace(parallel=2)))
    with pytest.raises(vision._Pause, match="槽数"):
        await runtime.prepare(probe)
    assert not runtime.current() and runtime.capacity.profile is None


async def test_rechecking_a_bound_worker_yields_only_for_an_incompatible_index(managed_pipeline):
    runtime, probe, _ = managed_pipeline
    identities = await runtime.prepare(probe)
    index = runtime.scheduler.embedding
    index.enabled = True
    index.status = "building"
    index._pin_batch("rev")
    assert await runtime.prepare(probe) == identities
    assert not index._vision_waiting and not runtime.writes.active
    model.capabilities.assert_awaited_once()
    model.resident.return_value = (10, 124, 1.6)
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    assert index._vision_waiting > 0 and not runtime.writes.active
    model.capabilities.assert_awaited_once()
    index._pin_batch(None)
    await runtime.prepare(probe)
    assert model.capabilities.await_count == 2
    index._pin_batch("another-revision")
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)


async def test_effort_changes_only_execution_identity_for_both_processors(managed_pipeline, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    runtime, probe, _ = managed_pipeline
    base = {"text": "text", "visual": "picture", "transcription": "ocr", "model": "a" * 64}
    weights = Mock(side_effect=lambda *_: base.copy())
    monkeypatch.setattr(knowledge_understand, "fingerprints", weights)
    monkeypatch.setattr(model, "capabilities", AsyncMock(side_effect=[("xhigh",), httpx.ConnectError("missing"), ()]))
    probe.ready.return_value = False
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    model.capabilities.assert_not_called()
    probe.ready.return_value = True
    first = await runtime.prepare(probe)
    assert first == await runtime.prepare(probe)
    model.capabilities.assert_awaited_once()
    assert runtime.snapshot()["visionProgress"]["reasoningEffort"] == "xhigh"
    execution = runtime.execution
    model.resident.return_value = (10, 124, 1.6)
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    assert not runtime.identities and not runtime.writes.active
    second = await runtime.prepare(probe)
    assert weights.call_count == 2
    assert first["transcription"] == second["transcription"] == "ocr"
    assert first == second
    assert all(execution[key] != runtime.execution[key] for key in ("text", "visual"))
    assert runtime.snapshot()["visionProgress"]["reasoningEffort"] == "webui-max"


async def test_failed_deep_probe_also_suspends_ocr(managed_pipeline):
    runtime, probe, _ = managed_pipeline
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    model.capabilities.side_effect = ValueError("unsupported")
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    with pytest.raises(vision._Pause):
        await runtime._step(probe)
    model.transcribe.assert_not_awaited()
    reviews.submit_image.assert_not_called()
    assert not runtime.identities and runtime.repository.vision_model == "ocr"
    assert runtime._resident is None and runtime._weights_worker == model.resident.return_value


@pytest.mark.parametrize("purpose", ["understand", "verify", "ocr"])
@pytest.mark.parametrize("scenario", ["queued", "unacknowledged", "reuse", "deadline", "preempt", "success"])
async def test_single_lane_uses_wave_protocol_without_calibration(wave_server, monkeypatch, purpose, scenario):
    server = wave_server
    runtime = server.vision = _runtime()
    runtime.level = "xhigh"
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    server.progress = scenario != "unacknowledged"
    server.deferred = scenario == "queued"

    @asynccontextmanager
    async def connection(_):
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond), base_url="http://local") as client:
            yield client

    monkeypatch.setattr(model, "connection", connection)
    assert runtime.parallelism == 1 and runtime.capacity.task is None
    if purpose == "ocr":
        runtime._resident = runtime._weights_worker = server.worker
        item = dict(data=b"original", sha256=sha256(b"original").hexdigest(), revision="rev", done=0, total=2)
        monkeypatch.setattr(reviews, "next_image", Mock(return_value=item))
        monkeypatch.setattr(reviews, "submit_image", Mock())
        monkeypatch.setattr(model, "raster", lambda _: "image")
        job = runtime._step(server)
    else:
        runtime._resident = server.worker
        generate = partial(model.deep_complete, prompt="read")
        generate.purpose = purpose
        job = runtime.generate(server, generate, lambda: False)
    task = asyncio.create_task(job)
    try:
        if scenario == "success":
            server.streaming[3].set()
            server.finish[3].set()
            assert await asyncio.wait_for(task, 2) == (True if purpose == "ocr" else "3")
            if purpose == "ocr":
                reviews.submit_image.assert_called_once_with(runtime.repository, item, "model", "3", error="")
        else:
            if not server.deferred:
                await server.wait(lambda: server.issued)
                if server.progress:
                    await server.wait(lambda: server.status()["requests"][0]["accepted"])
                assert server.status()["purpose"] == purpose and server.status()["width"] == 1
                assert runtime.writes.active == 1
                if scenario == "reuse":
                    server.rows[3]["id_task"] += 1
                if scenario == "deadline":
                    monkeypatch.setattr(vision_wave, "_DRAIN", .25)
                    server.paused_slots = asyncio.Event()
                server.idle = False
            unsafe = scenario in ("unacknowledged", "reuse", "deadline")
            with pytest.raises(vision._Unreleased if unsafe else vision._Pause):
                await asyncio.wait_for(task, 2)
            assert runtime.unreleased == unsafe
            if purpose == "ocr":
                reviews.submit_image.assert_not_called()
            if scenario == "preempt":
                assert server.observations[-2:] == [[], []]
        assert server.issued == ([] if server.deferred else [3])
        assert not runtime.writes.active and not runtime.dispatch.queue
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_ocr_fallback_rejects_changed_worker_after_effort_probe_failed(pipeline):
    runtime, probe, reviews = pipeline
    runtime._resident = None
    runtime._weights_worker = (10, 121, 1.4)
    with pytest.raises(vision._Pause):
        await runtime._step(probe)
    model.transcribe.assert_not_awaited()
    reviews.submit_image.assert_not_called()
    assert not runtime.writes.active


@pytest.mark.parametrize("reason", ["queue", "worker", "foreground", "timeout"])
async def test_long_review_stream_releases_slot_on_preemption(pipeline, reason):
    runtime, probe, _ = pipeline
    runtime._resident = model.resident.return_value
    runtime.scheduler.intake = SimpleNamespace(generation=3)

    async def lines():
        yield 'data: {"choices":[{"delta":{"reasoning_content":"正在思考"}}]}'
        status = runtime.snapshot()["visionProgress"]
        assert status["purpose"] == "verify" and status["streaming"]
        if reason == "queue":
            runtime.scheduler.intake.generation += 1
        elif reason == "worker":
            model.alive.return_value = False
        elif reason == "foreground":
            probe.ready.return_value = False
        elif reason == "timeout":
            raise TimeoutError
        await asyncio.Future()

    async def verify(_client, _slot):
        return await model._read(SimpleNamespace(aiter_lines=lines), True, False)

    verify.purpose = "verify"
    expected = {"timeout": ValueError, "worker": vision._Unreleased}.get(reason, vision._Pause)
    with pytest.raises(expected):
        await runtime.generate(probe, verify, lambda: False)
    assert runtime.snapshot()["visionProgress"]["cancelled"] == 1
    assert runtime.unreleased == (reason == "worker")
    assert not runtime.writes.active
    assert not runtime.snapshot()["visionProgress"]["streaming"]


@pytest.mark.parametrize("settle", [False, True])
async def test_rotation_gives_official_worker_a_turn_during_bulk_import(pipeline, monkeypatch, settle):
    from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding

    runtime, probe, _ = pipeline
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    monkeypatch.setattr(runtime, "current", lambda: True)
    order = []

    async def manual(_, _probe, *, defer_inference):
        order.append("deferred" if defer_inference else "manual")
        assert len(order) <= 3
        if not defer_inference:
            runtime._dispatches += 1
            return True
        return settle and len(order) == 2

    async def official(_, _probe, *, interleave):
        assert interleave
        order.append("official")
        runtime._stop.set()
        return True

    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", manual)
    monkeypatch.setattr(official_understanding.OfficialWorker, "step", official)
    async with asyncio.timeout(3):
        await runtime._loop(probe)
    assert order == ["manual"] + ["deferred"] * (2 if settle else 1) + ["official"]


async def test_private_queue_mismatch_is_distinct_from_a_model_failure(pipeline, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_intake, knowledge_worker

    runtime, probe, _ = pipeline
    runtime.scheduler.intake = SimpleNamespace(generation=1)

    async def mismatched(*args, **kwargs):
        runtime._stop.set()
        raise knowledge_intake.QueueMismatch()

    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", mismatched)
    async with asyncio.timeout(3):
        await runtime._loop(probe)
    status = runtime.snapshot()
    assert status["visionStatus"] == "unavailable" and "导入队列" in status["visionProgress"]["reason"]


async def test_vision_independent_of_hybrid_and_rescans_without_manual_retry(pipeline):
    runtime, probe, reviews = pipeline
    assert runtime.scheduler.embedding.snapshot()["hybridStatus"] == "disabled"
    assert await runtime._step(probe)
    reviews.submit_image.assert_called_once_with(runtime.repository, reviews.next_image.return_value,
                                                  "model", "HDMI", error="")
    assert not runtime.ocr_changed.is_set()
    reviews.next_image.return_value = None
    assert not await runtime._step(probe)
    reviews.flush.assert_called_once_with(runtime.repository)
    assert runtime.ocr_changed.is_set() and not runtime.backfill.is_set()
    runtime.scheduler.submit.assert_not_called()
    assert runtime.snapshot()["visionStatus"] == "ready"
    assert not runtime.writes.active


@pytest.mark.parametrize("reason", ["foreground", "update", "version", "drain", "stop", "release_timeout"])
async def test_preemption_never_commits_partial_content(pipeline, reason):
    runtime, probe, reviews = pipeline
    interrupted = asyncio.Event()

    async def stream(*_):
        model.slot_snapshot.reset_mock()
        if reason == "release_timeout":
            model.slot_snapshot.side_effect = TimeoutError
        if reason == "update":
            runtime.writes.materials_busy = True
        elif reason == "version":
            runtime.repository.head().revision = "switched"
        elif reason == "drain":
            assert not runtime.writes.drain()
        elif reason == "stop":
            runtime._stop.set()
        else:
            probe.ready.return_value = False
        try:
            await asyncio.Future()
        finally:
            interrupted.set()

    model.transcribe.side_effect = stream
    with pytest.raises(vision._Unreleased if reason == "release_timeout" else vision._Pause):
        await runtime._step(probe)
    assert interrupted.is_set()
    assert model.slot_snapshot.await_count == (1 if reason == "release_timeout" else 2)
    reviews.submit_image.assert_not_called()
    runtime.scheduler.submit.assert_not_called()
    assert not runtime.writes.active
    assert runtime.snapshot()["visionProgress"]["cancelled"] == 1
    if reason == "release_timeout":
        assert runtime.snapshot()["visionProgress"]["unreleased"] == 1
        assert runtime.snapshot()["visionProgress"]["reasonCode"] == "unreleased"
        runtime.reasoning_changed()
        assert runtime.snapshot()["visionProgress"]["reasonCode"] == "unreleased"
        assert runtime.snapshot()["visionStatus"] == "unavailable"
    elif reason == "foreground":
        model.transcribe.side_effect = None
        probe.ready.return_value = True
        assert await runtime._step(probe)
        assert runtime.snapshot()["visionProgress"]["resumed"] == 1
        assert reviews.submit_image.call_count == 1


async def test_stale_revision_worker_change_and_oversize_image(pipeline):
    runtime, probe, reviews = pipeline

    def worker_replaced(*_):
        model.resident.return_value = (10, 124, 1.6)
        return "HDMI"

    model.transcribe.side_effect = worker_replaced
    with pytest.raises(vision._Pause):
        await runtime._step(probe)
    runtime.repository.head().revision = "new revision"
    with pytest.raises(vision._Pause):
        await runtime._step(probe)
    reviews.submit_image.assert_not_called()
    assert model.transcribe.await_count == 1
    runtime.repository.head().revision = "rev"
    model.raster.side_effect = model.InvalidImage
    assert await runtime._step(probe)
    assert reviews.submit_image.call_args.kwargs["error"]
    assert not reviews.submit_image.call_args.args[-1]


async def test_timed_out_image_cannot_block_other_inputs(pipeline):
    runtime, probe, reviews = pipeline
    model.transcribe.side_effect = TimeoutError
    assert await runtime._step(probe)
    assert runtime.snapshot()["visionProgress"]["cancelled"] == 1
    assert not runtime.unreleased
    assert reviews.submit_image.call_args.kwargs["error"]
    assert not runtime.writes.active


@pytest.mark.parametrize("matched", [False, True])
async def test_actual_queue_requires_confirmation_before_publication(reviewed_site, monkeypatch, matched):
    from vastarmorai_service_manager.materials_sync import reviews

    repository, _ = reviewed_site
    runtime = _runtime()
    runtime.repository = runtime.scheduler.repository = repository
    runtime._resident = (10, 123, 1.5)
    monkeypatch.setattr(model, "alive", lambda worker: worker == runtime._resident)
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    text = CURRENT if matched else "仅图片存在，需核验"
    infer = AsyncMock(return_value=text)
    monkeypatch.setattr(runtime, "_infer", infer)
    original = repository.snapshot()
    assert await runtime._step(probe)
    assert not await runtime._step(probe)
    assert repository.snapshot() == original
    assert infer.await_count == 1
    row, = reviews.listing(repository)["items"]
    assert row["text"] == text and row["status"] == "pending"
    assert runtime.ocr_changed.is_set() and not runtime.backfill.is_set()
    runtime.scheduler.submit.assert_not_called()


@pytest.mark.parametrize("pending", ["retry", "publish"])
async def test_explicit_backfill_after_idle_keeps_following_same_revision(pipeline, monkeypatch, pending):
    from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding, public_review

    runtime, probe, _ = pipeline
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    monkeypatch.setattr(runtime, "current", lambda: True)
    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", AsyncMock(return_value=False))
    monkeypatch.setattr(public_review.PublicReviewWorker, "step", AsyncMock(return_value=False))
    monkeypatch.setattr(runtime, "_step", AsyncMock(return_value=False))
    calls = []

    async def advance(worker, _probe, *, interleave):
        assert not interleave
        worker.revision = "rev"
        if runtime.backfill.is_set():
            runtime.backfill.clear()
            calls.append("explicit")
            if pending == "retry":
                worker.paths.append("manual")
            else:
                worker.batch["manual"] = {}
            return True
        if worker.paths or worker.batch:
            calls.append(pending)
            runtime._stop.set()
            return True
        return False

    async def idle(_seconds):
        if calls:
            runtime._stop.set()
        else:
            runtime.backfill.set()

    monkeypatch.setattr(official_understanding.OfficialWorker, "step", advance)
    monkeypatch.setattr(vision, "asyncio", SimpleNamespace(sleep=idle))
    async with asyncio.timeout(3):
        await runtime._loop(probe)
    assert calls == ["explicit", pending]
