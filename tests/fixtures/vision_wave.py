"""A controllable model server for concurrent inference requests."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager.materials_sync import vision_model as model, vision_wave as wave
from vastarmorai_service_manager.materials_sync.embedding_runtime import EmbeddingRuntime
from vastarmorai_service_manager.materials_sync.vision import VisionRuntime
from vastarmorai_service_manager.materials_sync.vision_execution import capture


def _chunk(delta, finish=None, **extra):
    event = {"choices": [{"delta": delta, "finish_reason": finish}], **extra}
    return ("data: " + json.dumps(event) + "\n\n").encode()


class _Stream(httpx.AsyncByteStream):
    def __init__(self, server, slot):
        self.server = server
        self.slot = slot

    async def __aiter__(self):
        server, slot = self.server, self.slot
        try:
            if server.progress:
                if slot in server.prefill:
                    await server.prefill[slot].wait()
                yield _chunk({"role": "assistant"}, prompt_progress={"total": 200, "processed": 0})
            await server.streaming[slot].wait()
            yield _chunk({"reasoning_content": "never log this"})
            await server.finish[slot].wait()
            yield _chunk({"content": str(slot)}, finish="length" if slot == server.bad else "stop")
            server.rows[slot]["is_processing"] = False
            yield b"data: [DONE]\n\n"
        finally:
            server.ended.append(slot)
            if slot != server.stuck:
                server.rows[slot]["is_processing"] = False


class _Server:
    worker = (10001, 901, 1234.0)

    def __init__(self):
        self.rows = {i: {"id": i, "is_processing": False, "prompt": "private", "n_ctx": 8192} for i in range(4)}
        self.issued = []
        self.bodies = []
        self.prefill = {}
        self.expected_effort = "xhigh"
        self.task_base = 0
        self.ended = []
        self.revision = "current"
        self.streaming = [asyncio.Event() for _ in self.rows]
        self.finish = [asyncio.Event() for _ in self.rows]
        self.idle = self.progress = self.allowed = True
        self.block_probe = self.deferred = False
        self.bad = self.stuck = None
        self.observations = []
        self.paused_slots = None
        self.scheduler = SimpleNamespace(repository=SimpleNamespace(head=lambda: SimpleNamespace(revision=self.revision)),
                                         log=logging.getLogger("test-wave"))
        self.scheduler.embedding = EmbeddingRuntime(False, self.scheduler.log)
        self.vision = VisionRuntime(SimpleNamespace(sampler=object()), self.scheduler)
        self.vision._block_reason = lambda **_: "" if self.allowed and not self.vision.unreleased else "service"
        self.vision.level = "xhigh"

    async def ready(self, seconds):
        if self.block_probe:
            await asyncio.Future()
        return self.idle

    async def respond(self, request):
        assert request.url.params["autoload"] == "false"
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"llamacpp:requests_deferred {int(self.deferred)}\n")
        if request.url.path == "/slots":
            if self.paused_slots:
                await self.paused_slots.wait()
            self.observations.append([k for k, v in self.rows.items() if v["is_processing"]])
            return httpx.Response(200, json=list(self.rows.values()))
        body = json.loads(request.content)
        assert body["return_progress"]
        self.bodies.append(body)
        assert body["chat_template_kwargs"]["enable_thinking"]
        assert body["reasoning_control"] and body["reasoning_format"] == "auto"
        assert "max_tokens" not in body
        if self.expected_effort:
            assert body["reasoning_effort"] == self.expected_effort
        else:
            assert "reasoning_effort" not in body
        slot = body["id_slot"]
        assert slot not in self.issued
        self.issued.append(slot)
        self.rows[slot].update(is_processing=True, id_task=self.task_base + slot + 1)
        return httpx.Response(200, stream=_Stream(self, slot))

    def status(self):
        return self.vision.snapshot()["visionProgress"]

    async def wait(self, condition):
        async with asyncio.timeout(2):
            while not condition():
                await asyncio.sleep(.005)

    @asynccontextmanager
    async def run(self, count=2, guard=lambda rows: True, *, json_object=False, purpose="understand"):
        self.vision._resident = self.worker
        requests = []
        for index in range(count):
            request = partial(model.deep_complete, prompt=f"private {index}", json_object=json_object)
            request.purpose = purpose
            execution = capture(self.vision, self.revision, request)
            requests.append(wave.Request(request, lambda: False, execution=execution))
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.respond), base_url="http://local") as client:
            task = asyncio.create_task(wave.run(self.vision, self, client, self.worker, self.revision, requests, guard))
            try:
                async with asyncio.timeout(3):
                    yield task
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def server(monkeypatch):
    server = _Server()

    async def resident(_):
        return server.worker

    monkeypatch.setattr(model, "resident", resident)
    monkeypatch.setattr(model, "alive", lambda value: value == server.worker)
    return server
