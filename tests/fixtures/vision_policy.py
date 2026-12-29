"""Admission and cancellation of work during inference policy changes."""
import asyncio
import logging
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import admin_settings
from vastarmorai_service_manager.materials_sync import preview_store, vision_model as model
from vastarmorai_service_manager.materials_sync.public_review import PublicReviewWorker
from vastarmorai_service_manager.request_gate import Writes


class _Trial:
    def __init__(self, server, caplog):
        self.server, self.vision, self.caplog = server, server.vision, caplog
        self.setting = dict(reasoningEffort="auto", reasoningModel="")
        self.queue = SimpleNamespace(generation=1)
        self.tasks = []
        self.cancelled = False

    def bind(self):
        self.vision._bind(self.server.worker, ("low", "xhigh"))

    def change(self, effort="low"):
        identity = "" if effort == "auto" else self.vision._weights["model"]
        new = dict(reasoningEffort=effort, reasoningModel=identity)
        changed = admin_settings._check_reasoning(self.vision, new, self.setting, new)
        self.setting.update(new)
        if changed:
            self.vision.reasoning_changed()
        return changed

    def submit(self, request=None, *, review=False):
        request = request or partial(model.deep_complete, prompt="private")
        if review:
            job = PublicReviewWorker(self.vision)._wave(self.server, [request], self.queue.generation)
        else:
            job = self.vision.generate(self.server, request, lambda: self.cancelled)
        task = asyncio.create_task(job)
        self.tasks.append(task)
        return task

    def events(self, event, source="policy"):
        return [dict(pair.split("=", 1) for pair in record.message.split()[1:])
                for record in self.caplog.records
                if record.message.startswith(f"materials-vision-{source} event={event} ")]

    async def interrupt(self):
        assert self.change() and not self.vision.current()
        await self.server.wait(lambda: self.events("invalidated"))
        assert not self.server.ended and self.vision.writes.active == 1
        assert self.server.scheduler.embedding._vision_lease is not None


@pytest.fixture
async def trial(server, monkeypatch, caplog):
    """Real leases, request admission and stream parsing, without model or database access."""
    caplog.set_level(logging.DEBUG, logger="test-wave")
    state = _Trial(server, caplog)
    vision = server.vision
    del vision._block_reason
    vision.writes = Writes()
    vision._weights = dict.fromkeys(("model", "text", "visual", "transcription"), "a" * 64)
    vision._alias = "fixture"
    server.scheduler.available = True
    server.scheduler.settings = lambda: state.setting
    server.scheduler.intake = state.queue

    @asynccontextmanager
    async def connection(target):
        assert target == vision.target
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond), base_url="http://local",
                                     trust_env=False) as client:
            yield client

    monkeypatch.setattr(model, "connection", connection)
    monkeypatch.setattr(preview_store, "bind_reasoning", lambda *args, **kwargs: "synthetic")
    state.bind()
    try:
        yield state
    finally:
        for task in state.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*state.tasks, return_exceptions=True)
        if vision.dispatch.runner:
            await asyncio.wait_for(vision.dispatch.runner, 6)
        await server.wait(lambda: sorted(server.ended) == sorted(server.issued))
        assert not vision.dispatch.queue and not vision.writes.active
        assert server.scheduler.embedding._vision_lease is None and not vision.capacity.measurement
        assert all("never log this" not in record.message and "private" not in record.message
                   for record in caplog.get_records("call"))
