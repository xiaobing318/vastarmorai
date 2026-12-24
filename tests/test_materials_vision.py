"""Local-only visual candidate tests. No server, model or user profile is needed."""

import asyncio
import base64
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from functools import partial
from hashlib import sha256
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from tests.test_materials_reviews import CURRENT, site as reviewed_site
from tests.test_vision_wave import server as wave_server
from vastarmorai_service_manager import materials_sync
from vastarmorai_service_manager.materials_sync import vision, vision_model as model, vision_wave
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.preset import render_preset
from vastarmorai_service_manager.request_gate import Writes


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


def test_only_bounded_rasters_are_passed_to_llama(monkeypatch):
    for bad in (b"", b"<svg/>", b"%PDF", b"\x00\x00\x01\x00", b"\x00\x00\x00\x00ftypavif"):
        with pytest.raises(model.InvalidImage):
            model.raster(bad)
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtGui import QImage

    root = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
    for suffix in ("png", "jpg"):
        raw = next(root.rglob(f"*.{suffix}")).read_bytes()
        url = model.raster(raw)
        assert url.startswith("data:image/jpeg;base64,")
        image = QImage.fromData(base64.b64decode(url.split(",")[1]))
        assert not image.isNull() and max(image.width(), image.height()) <= 1024
    with pytest.raises(model.InvalidImage):
        model.raster(b"\x89PNG\r\n\x1a\n")
    with monkeypatch.context() as bounds:
        bounds.setattr(model, "_MAX_PIXELS", 1)
        with pytest.raises(model.InvalidImage):
            model.raster(raw)
    monkeypatch.setattr(model, "_MAX_BYTES", len(raw) - 1)
    with pytest.raises(model.InvalidImage):
        model.raster(raw)


def _stream(text, finish="stop"):
    values = [{"delta": {"content": text}}, {"delta": {}, "finish_reason": finish}]
    return "".join("data: " + json.dumps({"choices": [v]}) + "\n\n" for v in values) + "data: [DONE]\n\n"


async def test_only_managed_destination_receives_vision_data(monkeypatch):
    sampler = SimpleNamespace(router_port=10808, url="http://127.0.0.1:10808", _bearer=b"sample",
                              _verify_peer=AsyncMock())
    calls = []

    def execute(request):
        calls.append(request.url.path)
        assert request.extensions["trace"] is sampler._verify_peer
        assert request.headers["Authorization"] == "Bearer sample"
        assert request.url.params["autoload"] == "false"
        if request.url.path == "/props":
            assert request.url.params["model"] == "SmartXH"
            return httpx.Response(200, json={"chat_template_caps": {"reasoning_effort_levels": ["high", "xhigh"]}})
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
    async with model.connection(sampler) as client:
        for target in ("/impossible", "https://else.invalid/slots", "http://127.0.0.1:8080/slots",
                       "/props", "/metrics", "/slots?model=other&autoload=false", "/metrics?model=SmartXH",
                       "/props?model=other&autoload=false", "/props?model=SmartXH&autoload=true",
                       "/props?model=SmartXH&autoload=false&autoload=true"):
            with pytest.raises(ValueError):
                await client.get(target)
        assert await model.slots(client) == {2: False}
        assert not await model.deferred(client)
        assert await model.effort(client) == "xhigh"
        assert await model.transcribe(client, "raster", 2) == "接口 HDMI"
    assert calls == ["/slots", "/metrics", "/props", "/v1/chat/completions"]
    sampler.url = "http://else.invalid"
    with pytest.raises(ValueError):
        async with model.connection(sampler):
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
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=props))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        if expected is None:
            with pytest.raises(ValueError):
                await model.effort(client)
        else:
            assert await model.effort(client) == expected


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
    for body, limit in ((check, 128), (ocr, 1200)):
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == limit and "reasoning_effort" not in body


@pytest.mark.parametrize("stream", [
    _stream('{"answer": "截断"}', "length"),
    _stream('{"answer": "ok"}').replace("[DONE]", ""),
    _stream('{"answer": "重复", "answer": "覆盖"}'),
    _stream('{"answer":"<think>private</think>"}'),
    _stream(r'{"answer":"\u003cthink>hidden"}'),
    _stream('{"answer":NaN}'),
    _stream('["invalid"]'),
    'data: {"choices":[{"delta":{"tool_calls":[{}]}}]}\n' + _stream("{}"),
    'data: {"choices":[{"delta":{"reasoning_content":1}}]}\n' + _stream("{}"),
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n' + _stream("{}"),
])
async def test_deep_protocol_rejects_ambiguous_responses(stream):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    async with httpx.AsyncClient(transport=transport, base_url="http://unit") as client:
        with pytest.raises(model.InvalidImage):
            await model.deep_complete(client, 1, "read", json_object=True)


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


def _runtime(hybrid=False):
    log = logging.getLogger("test-vision")
    embedding = EmbeddingRuntime(hybrid, log)
    head = SimpleNamespace(revision="rev")
    repo = SimpleNamespace(vision_model="model", head=lambda: head)
    scheduler = SimpleNamespace(embedding=embedding, available=True, repository=repo,
                                submit=Mock(), log=log, settings=lambda: {"idleSeconds": 5})
    manager = SimpleNamespace(sampler=object())
    runtime = vision.VisionRuntime(manager, scheduler)
    runtime.writes = Writes()
    return runtime


def test_index_admission_preempts_vision_before_its_next_chunk():
    runtime = _runtime(hybrid=True)
    index = runtime.scheduler.embedding
    index._scheduler = runtime.scheduler
    index._writes = runtime.writes
    assert not runtime._allowed()
    index._report("ready", 3, 3, "")
    with runtime._reserve():
        assert not index.vision_allowed(reserve=True)
        assert not index._idle(Mock())
        assert not runtime._allowed()
    assert index._idle(Mock())
    index._report("ready", 4, 4, "")
    assert runtime._allowed()
    runtime.stop()
    runtime.stop()
    runtime.start(runtime.writes)
    assert runtime._worker is None


def test_stop_flushes_short_batch_after_join_once(monkeypatch):
    from vastarmorai_service_manager.materials_sync import reviews

    runtime = _runtime()
    worker = runtime._worker = Mock()
    worker.is_alive.side_effect = [True, False]
    flush = Mock()
    monkeypatch.setattr(reviews, "flush", flush)
    runtime.stop()
    runtime.stop()
    worker.join.assert_called_once()
    flush.assert_called_once_with(runtime.repository)
    assert not runtime.repository.vision_model


@pytest.fixture
def pipeline(monkeypatch):
    item = dict(data=b"original", sha256=sha256(b"original").hexdigest(), revision="rev", done=0, total=2)
    reviews = SimpleNamespace(next_image=Mock(return_value=item), submit_image=Mock(),
                              automatic=Mock(return_value=None))
    monkeypatch.setattr(materials_sync, "reviews", reviews, raising=False)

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
    return _runtime(), SimpleNamespace(ready=AsyncMock(return_value=True)), reviews


async def test_worker_identity_and_effective_level_bind_both_processors(pipeline, monkeypatch, tmp_path):
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    runtime, probe, _ = pipeline
    runtime.manager.directory = tmp_path
    base = {"text": "text", "visual": "picture", "transcription": "ocr"}
    weights = Mock(side_effect=lambda *_: base.copy())
    monkeypatch.setattr(knowledge_understand, "fingerprints", weights)
    monkeypatch.setattr(model, "effort", AsyncMock(side_effect=["xhigh", httpx.ConnectError("missing"), ""]))
    probe.ready.return_value = False
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    model.effort.assert_not_called()
    probe.ready.return_value = True
    first = await runtime.prepare(probe)
    assert first == await runtime.prepare(probe)
    model.effort.assert_awaited_once()
    assert runtime.snapshot()["visionProgress"]["reasoningEffort"] == "xhigh"
    model.resident.return_value = (10, 124, 1.6)
    with pytest.raises(vision._Pause):
        await runtime.prepare(probe)
    assert not runtime.identities and not runtime.writes.active
    second = await runtime.prepare(probe)
    assert weights.call_count == 2
    assert first["transcription"] == second["transcription"] == "ocr"
    assert first["text"] != second["text"] and first["visual"] != second["visual"]
    assert runtime.snapshot()["visionProgress"]["reasoningEffort"] == "webui-max"


async def test_failed_deep_probe_still_allows_independent_ocr(pipeline, monkeypatch, tmp_path):
    from vastarmorai_service_manager.materials_sync import knowledge_understand, knowledge_worker

    runtime, probe, reviews = pipeline
    runtime.manager.directory = tmp_path
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", AsyncMock(return_value=False))
    monkeypatch.setattr(knowledge_understand, "fingerprints",
                        lambda *_: {"text": "text", "visual": "picture", "transcription": "ocr"})
    monkeypatch.setattr(model, "effort", AsyncMock(side_effect=ValueError("unsupported")))
    reviews.submit_image.side_effect = lambda *_a, **_kw: runtime._stop.set()
    async with asyncio.timeout(3):
        await runtime._loop(probe)
    model.transcribe.assert_awaited_once()
    assert not runtime.identities and runtime.repository.vision_model == "ocr"
    assert runtime._resident is None and runtime._weights_worker == model.resident.return_value
    assert runtime.snapshot()["visionProgress"]["width"] == 1
    model.deferred.assert_awaited_once()


@pytest.mark.parametrize("purpose", ["understand", "verify", "ocr"])
@pytest.mark.parametrize("scenario", ["queued", "unacknowledged", "reuse", "deadline", "preempt", "success"])
async def test_single_lane_uses_wave_protocol_without_calibration(wave_server, monkeypatch, purpose, scenario):
    server = wave_server
    runtime = server.vision = _runtime()
    runtime._level = "xhigh"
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
        # The effort probe may have failed after the OCR weights were verified.
        runtime._weights_worker = server.worker
        item = dict(data=b"original", sha256=sha256(b"original").hexdigest(), revision="rev", done=0, total=2)
        reviews = SimpleNamespace(next_image=Mock(return_value=item), submit_image=Mock())
        monkeypatch.setattr(materials_sync, "reviews", reviews, raising=False)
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


async def test_rotation_gives_official_worker_a_turn_during_bulk_import(pipeline, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding

    runtime, probe, _ = pipeline
    runtime.scheduler.intake = SimpleNamespace(generation=1)
    monkeypatch.setattr(runtime, "current", lambda: True)
    order = []

    async def manual(_, _probe, *, urgent_only):
        order.append("urgent" if urgent_only else "manual")
        assert len(order) <= 3
        if not urgent_only:
            runtime._dispatches += 1
            return True
        return False

    async def official(_, _probe):
        order.append("official")
        runtime._stop.set()
        return True

    monkeypatch.setattr(knowledge_worker.KnowledgeWorker, "step", manual)
    monkeypatch.setattr(official_understanding.OfficialWorker, "step", official)
    async with asyncio.timeout(3):
        await runtime._loop(probe)
    assert order == ["manual", "urgent", "official"]


async def test_vision_independent_of_hybrid_and_publishes_only_review_batches(pipeline):
    runtime, probe, reviews = pipeline
    assert runtime.scheduler.embedding.snapshot()["hybridStatus"] == "disabled"
    assert await runtime._step(probe)
    reviews.submit_image.assert_called_once_with(runtime.repository, reviews.next_image.return_value,
                                                  "model", "HDMI", error="")
    runtime.scheduler.submit.assert_not_called()
    reviews.next_image.return_value = None
    request = {"ids": ["confirmed-by-independent-source"], "revision": "rev"}
    reviews.automatic.return_value = request
    runtime.scheduler.submit.return_value = "approval"
    runtime.repository.report = Mock(side_effect=[{"status": "running"}, {"status": "success"}])
    assert await runtime._step(probe)
    assert runtime.snapshot()["visionStatus"] == "waiting"
    assert runtime._review_busy("rev")
    reviews.automatic.return_value = None
    assert not runtime._review_busy("rev")
    assert not await runtime._step(probe)
    runtime.scheduler.submit.assert_called_once_with("review", review=request)
    runtime.repository.report.assert_called_with("approval")
    assert runtime.snapshot()["visionStatus"] == "ready"
    assert not runtime.writes.active


async def test_automatic_publication_waits_for_success_and_reselects_eligible_ids(pipeline, monkeypatch):
    runtime, probe, reviews = pipeline
    reviews.next_image.return_value = None
    reviews.automatic.side_effect = [
        *({"ids": [str(i)], "revision": "rev"} for i in range(5)), None,
    ]
    outcomes = iter(["running", "failed", "cancelled", "interrupted", None, "success"])
    calls = []
    now = 0

    def submit(action, *, review):
        assert action == "review" and review["ids"] == [str(len(calls))]
        calls.append(now)
        return f"task-{len(calls)}"

    def report(identifier):
        assert identifier == f"task-{len(calls)}"
        state = next(outcomes)
        return {"status": state} if state else None

    async def sleep(seconds):
        nonlocal now
        now += seconds
        assert not runtime.writes.active
        if runtime.snapshot()["visionStatus"] == "ready" or now > 100:
            runtime._stop.set()

    runtime.scheduler.submit.side_effect = submit
    runtime.repository.report = report
    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(vision, "asyncio", SimpleNamespace(sleep=sleep))
    await runtime._loop(probe)
    assert calls == [0, 5.5, 15.5, 35.5, 75.5]
    assert runtime.snapshot()["visionStatus"] == "ready"
    assert not runtime._retry_delay


def test_new_revision_discards_old_review_delay():
    runtime = _runtime()
    runtime._review_task = "approval"
    runtime._review_revision = "rev"
    runtime.repository.report = Mock(return_value={"status": "cancelled"})
    assert runtime._review_busy("rev")
    assert not runtime._review_busy("another revision")
    assert not runtime._retry_delay


async def test_retry_after_discarded_publication_uses_actual_task_outcome(reviewed_site, monkeypatch):
    from vastarmorai_service_manager.materials_sync import reviews

    repo, _ = reviewed_site
    runtime = _runtime()
    runtime.repository = runtime.scheduler.repository = repo
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    monkeypatch.setattr(runtime, "_infer", AsyncMock(return_value=CURRENT))
    clock = Mock(return_value=0)
    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic=clock))
    original = repo.head()
    attempts = []

    def submit(action, *, review):
        task = str(len(attempts))
        repo.start(task, action)
        attempts.append(review)
        return task

    runtime.scheduler.submit.side_effect = submit
    assert await runtime._step(probe)  # Recognized, not yet approved.
    assert await runtime._step(probe)
    assert runtime._review_busy(original.revision)
    failed = reviews.apply(repo, **attempts[0])
    repo.discard(failed["candidate"])
    repo.finish("0", "failed", failed)
    assert original.revision == repo.head().revision
    assert runtime._review_busy(original.revision)
    clock.return_value = 5
    assert not runtime._review_busy(original.revision)
    assert await runtime._step(probe)
    assert attempts == [attempts[0], attempts[0]]
    succeeded = reviews.apply(repo, **attempts[1])
    repo.activate(succeeded["candidate"], original.active, task="1", report=succeeded)
    repo.finish("1", "success", succeeded)
    assert not runtime._review_busy(repo.head().revision)
    assert not await runtime._step(probe)
    assert reviews.listing(repo)["items"][0]["status"] == "approved"
    assert runtime._infer.await_count == 1 and len(attempts) == 2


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
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    text = CURRENT if matched else "仅图片存在，需核验"
    infer = AsyncMock(return_value=text)
    monkeypatch.setattr(runtime, "_infer", infer)
    original = repository.snapshot()
    assert await runtime._step(probe)
    assert await runtime._step(probe) is matched
    assert repository.snapshot() == original
    assert infer.await_count == 1
    row, = reviews.listing(repository)["items"]
    assert row["text"] == text and row["status"] == "pending"
    if matched:
        runtime.scheduler.submit.assert_called_once_with("review", review=reviews.automatic(repository))
    else:
        runtime.scheduler.submit.assert_not_called()
