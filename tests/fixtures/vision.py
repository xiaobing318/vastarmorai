"""Controlled generation streams and an isolated dispatch runtime."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.vision_telemetry import LiveSample

from vastarmorai_service_manager.materials_sync import vision, vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.request_gate import Writes


def _stream(text, finish="stop"):
    values = [{"delta": {"content": text}}, {"delta": {}, "finish_reason": finish}]
    return "".join("data: " + json.dumps({"choices": [v]}) + "\n\n" for v in values) + "data: [DONE]\n\n"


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


@pytest.fixture
async def dispatch(monkeypatch):
    vision = _runtime()
    vision.scheduler.intake = SimpleNamespace(generation=1)
    vision._resident = (10, 123, 1.5)
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    rows = {i: {"is_processing": False, "n_ctx": 32768} for i in range(5)}
    capacity = vision.capacity
    capacity.testing = True
    capacity.task = asyncio.get_running_loop().create_future()
    capacity.profile = SimpleNamespace(parallel=5, kv_unified=False)
    capacity.limit = capacity.target = 4
    capacity.latest = LiveSample()
    capacity.tiers = {i: dict(vram=[0], foreground=[0], ram=0, cpu=1, tokens=1024) for i in (2, 3, 4)}
    state = SimpleNamespace(vision=vision, probe=probe, rows=rows, waves=[], during=None, on_close=None)

    @asynccontextmanager
    async def connection(sampler):
        assert sampler == vision.target
        yield object()
        if state.on_close:
            await state.on_close()

    async def run(runtime, active_probe, client, worker, revision, requests, guard):
        assert runtime is vision and active_probe is probe
        assert worker == runtime._resident and revision == runtime.repository.head().revision
        assert vision.writes.active == 1 and guard(rows)
        assert not vision.scheduler.embedding.vision_allowed(reserve=True, background=True)
        ids = [r.generate.tag if r.generate else r.image for r in requests]
        state.waves.append(ids)
        if state.during:
            await state.during(requests)
        return [f"result-{i}" for i in ids]

    monkeypatch.setattr(model, "connection", connection)
    monkeypatch.setattr(model, "slot_snapshot", AsyncMock(return_value=rows))
    monkeypatch.setattr(model, "alive", lambda worker: worker == vision._resident)
    monkeypatch.setattr(model, "resident", AsyncMock(return_value=vision._resident))
    monkeypatch.setattr(wave, "run", run)
    yield state
    capacity.task.cancel()
    if vision.dispatch.runner:
        await asyncio.wait_for(vision.dispatch.runner, 2)
    assert not vision.dispatch.queue and not capacity.measurement
    assert not vision.writes.active and vision.scheduler.embedding._vision_lease is None
    assert not vision.snapshot()["visionProgress"].get("waiting")
