"""Model identities, effort selection and captured outgoing requests."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import psutil
import pytest

from tests.fixtures.vision import _runtime, _stream

from vastarmorai_service_manager.materials_sync import reasoning_policy
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.runtime import read_schedule


@pytest.fixture
def service(tmp_path, deployment, repo, monkeypatch):
    root = tmp_path / "运行 目录"
    root.mkdir()
    preset = root / "models.ini"
    weights = root / "主模型.gguf"
    projector = root / "视觉投影.gguf"
    weights.write_bytes(b"GGUFweights")
    projector.write_bytes(b"GGUFprojector")
    process = psutil.Process()
    worker = (41234, process.pid, process.create_time())
    sampler = SimpleNamespace(router_port=40000, url="http://127.0.0.1:40000", _bearer=None,
                              _verify_peer=AsyncMock(), loaded_models=AsyncMock())
    state = SimpleNamespace(levels=["quick", "deep"], reject=[], sampler=sampler, props={}, calls=[],
                            probe=SimpleNamespace(ready=AsyncMock(return_value=True)), bodies=[], store=deployment)

    def switch(name):
        state.name = name
        state.sampler.loaded_models.return_value = {name: worker}
        preset.write_text(f"[{name}]\nmodel={weights.as_posix()}\nparallel=1\nmmproj={projector.as_posix()}",
                          encoding="utf-8")

    def start():
        runtime = _runtime()
        runtime.manager.directory = root
        runtime.manager.store = deployment
        runtime.manager.sampler = sampler
        runtime.scheduler.settings = lambda: read_schedule(deployment.path)
        runtime.scheduler.intake = Intake(repo)
        return runtime

    def execute(request):
        assert request.extensions["trace"] is sampler._verify_peer
        assert dict(request.url.params) == {"model": state.name, "autoload": "false"}
        state.calls.append(request.url.path)
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "is_processing": False}])
        if request.url.path == "/props":
            caps = dict(reasoning_effort_levels=state.levels, reasoning_effort_rejected=state.reject)
            return httpx.Response(200, json=dict(model_alias=state.name, total_slots=1, modalities={"vision": True},
                                                 chat_template_caps=caps) | state.props)
        assert request.url.path == "/v1/chat/completions"
        state.bodies.append(json.loads(request.content))
        return httpx.Response(200, text=_stream("结果"))

    def save(runtime, effort, **others):
        snapshot = deployment.materials_snapshot()
        selections = dict(reasoningEffort=effort, **others)
        if any(value != "auto" for value in selections.values()):
            selections["reasoningModel"] = runtime.reasoning()["identity"]
        return deployment.save_materials(snapshot["revision"], selections, vision=runtime)

    state.switch, state.start, state.save = switch, start, save
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(execute), **kw))
    switch("Model-A.1")
    return state


def _select(vision, level):
    # These tests isolate identity changes and cursor reuse with one advertised level per worker.
    vision.levels = (level,)
    vision.level = level
    vision.execution = reasoning_policy.execution(vision.identities, level)
