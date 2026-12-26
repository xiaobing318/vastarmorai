"""Exercise stage routing on HTTP requests, including cancellation and exact calibration grants."""

import asyncio
from dataclasses import FrozenInstanceError
from functools import partial
import time
from types import SimpleNamespace

import pytest

from tests.test_admin_settings import deployment
from tests.test_knowledge_store import repo
from tests.test_reasoning_policy import service
from tests.test_vision_dispatch import dispatch
from tests.test_vision_policy_wave import trial
from tests.test_vision_wave import server
from vastarmorai_service_manager.materials_sync import reasoning_policy, vision_model as model
from vastarmorai_service_manager.materials_sync.vision import _Pause
from vastarmorai_service_manager.materials_sync.vision_execution import capture, digest


@pytest.mark.parametrize("purpose, level", [
    ("validity", "minimal"), ("understand", "medium"), ("synthesize", "medium"), ("diff", "medium"),
    ("ocr", "medium"), ("verify", "low"), ("align", "low"), ("public_review", "medium"), ("confirm", "strong"),
])
@pytest.mark.parametrize("native", [True, False])
async def test_native_levels_reach_the_wire_without_sharing_thinking_or_token_limits(trial, purpose, level, native):
    vision = trial.vision
    server = trial.server
    if native:
        trial.setting.update(reasoningModel=vision._weights["model"], validityEffort="minimal",
                             reasoningEffort="medium", reviewEffort="low", previewEffort="medium")
        vision._bind(server.worker, ("minimal", "low", "medium", "strong"))
    else:
        level = ""
        vision._bind(server.worker, ())
    server.expected_effort = level
    server.streaming[3].set()
    server.finish[3].set()
    stage = reasoning_policy.stage(purpose)
    reason = "理解判空，使用最高有效档确认"
    if purpose == "ocr":
        with vision._reserve():
            assert await vision.dispatch.ocr(server, server.revision, ["raster"], positions=["private"]) == ["3"]
    else:
        operation = partial(model.complete, prompt="private", max_tokens=8)
        operation.purpose = purpose
        operation.location = "private"
        operation.reason = reason
        assert await vision.generate(server, operation, lambda: False) == "3"
        assert operation.effort == level and operation.input_digest == digest("private")
        assert operation.execution == vision.execution_for(purpose)["text"]
    body, = server.bodies
    assert not {"max_tokens", "thinking_budget_tokens", "reasoning_budget_tokens"} & body.keys()
    assert body.get("reasoning_effort") == (level or None)
    actual = level or "webui-max"
    state = vision.reasoning()
    assert server.status()["stage"] == stage and server.status()["reasoningEffort"] == actual
    assert f"purpose={purpose} reasoning={actual}" in trial.caplog.text
    assert f"field={'present' if level else 'omitted'} stage={stage}" in trial.caplog.text
    if purpose == "confirm":
        assert state["confirmation"] == dict(reason=reason, effort=actual)
        assert not state["actualByStage"]
    else:
        assert state["actualByStage"] == {stage: actual}


async def test_retirement_cancels_only_the_changed_stage_and_its_queued_siblings(dispatch):
    vision = dispatch.vision
    changed = False

    async def change_at_return(requests):
        nonlocal changed
        execution = requests[0].execution
        if not changed:
            assert execution.stage == "verify"
            with pytest.raises(FrozenInstanceError):
                execution.stage = "validity"
            vision.reasoning_changed(frozenset({"verify"}))
            changed = True
        else:
            assert execution.stage == "understand" and vision.current("understand")

    dispatch.during = change_at_return
    jobs = []
    for index, purpose in enumerate(("verify", "understand", "align", "understand")):
        request = partial(model.deep_complete, prompt="fragment")
        request.purpose, request.tag = purpose, index
        jobs.append(vision.generate(dispatch.probe, request, lambda: False))
    results = await asyncio.gather(*jobs, return_exceptions=True)
    assert isinstance(results[0], _Pause) and isinstance(results[2], _Pause)
    assert results[1::2] == ["result-1", "result-3"]
    assert dispatch.waves == [[0], [1, 3]]


async def test_mutation_of_queued_original_never_reaches_the_worker(dispatch):
    request = partial(model.deep_complete, prompt="original")
    request.tag = 1
    task = asyncio.create_task(dispatch.vision.generate(dispatch.probe, request, lambda: False))
    await asyncio.sleep(0)
    request.keywords["prompt"] = "replacement"
    with pytest.raises(_Pause):
        await task
    assert not dispatch.waves


@pytest.mark.parametrize("field", ["location", "purpose", "prompt"])
async def test_mutation_during_slot_admission_never_reaches_the_wire(trial, field):
    async def late(client, slot, **kwargs):
        if field == "prompt":
            request.keywords[field] = "replaced"
        else:
            setattr(request, field, "replaced")
        return await model.deep_complete(client, slot, **kwargs)

    request = partial(late, prompt="private")
    request.location = "page one"
    request.purpose = "verify"
    with pytest.raises(_Pause):
        await asyncio.wait_for(trial.submit(request), 1)
    assert not trial.server.issued and not trial.vision.unreleased


async def test_context_only_change_preserves_archive_and_preference_but_retires_preview_and_calibration(service):
    runtime = service.start()
    archive = await runtime.prepare(service.probe)
    service.save(runtime, "quick")
    await runtime.prepare(service.probe)
    managed = runtime.reasoning()["identity"]
    initial = runtime.execution
    public = runtime.preview_generation
    with (runtime.manager.directory / "models.ini").open("a", encoding="utf-8") as stream:
        stream.write("\nctx-size = 65536\n")
    other = service.start()
    assert await other.prepare(service.probe) == archive
    assert other.level == "quick" and other.reasoning()["identity"] == managed
    assert other.execution != initial and other.preview_generation != public
    for control in (runtime.capacity, other.capacity):
        control.key = "a" * 64
        control._bind_purposes()
    assert runtime.capacity.binding("verify") != other.capacity.binding("verify")


async def test_only_matching_purposes_can_use_the_measured_tier(trial):
    vision = trial.vision
    capacity = vision.capacity
    capacity.key = "a" * 64
    capacity.latest = SimpleNamespace(sampled_ns=time.monotonic_ns())
    capacity.limit = capacity.target = 3
    assert capacity.width("verify") == 1
    capacity._bind_purposes()
    understand, verify = (capacity.binding(p) for p in ("understand", "verify"))
    capacity.tiers = {2: {"bindings": [understand, verify]}, 3: {"bindings": [verify]}}
    assert capacity.width("understand") == 2 and capacity.width("verify") == 3
    assert capacity.width("ocr") == capacity.width("public_review") == capacity.width("align") == 1
    trial.setting.update(reasoningModel=vision._weights["model"], reviewEffort="low")
    trial.bind()
    capacity._bind_purposes()
    assert capacity.width("verify") == 1 and capacity.width("understand") == 2
    prior = capture(vision, trial.server.revision, partial(model.deep_complete, prompt="input"))
    vision._bind(trial.server.worker, vision.levels, context=16384)
    assert vision.superseded(prior)
