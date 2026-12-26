"""Exercise managed targets and setting changes against local synthetic shards and a private HTTP transport."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import psutil
import pytest

from tests.test_admin_settings import deployment
from tests.test_knowledge_store import repo
from tests.test_materials_vision import _runtime, _stream
from vastarmorai_service_manager.materials_sync import reasoning_policy as policy, vision, vision_model as model
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.runtime import read_schedule


@pytest.mark.parametrize("settings", ["", "[*]", "[A]\n[A]", "[A]\n[B]", "[A]B", "[]"])
def test_ambiguous_runtime_preset_is_never_guessed(settings):
    with pytest.raises(ValueError):
        model.preset_name(settings)


def test_legacy_processor_combinations_do_not_leak_into_the_native_menu():
    levels = policy.levels({"chat_template_caps": {"reasoning_effort_levels": [
        "none", "medium", "tiny", "off", "auto", "tiny", "default", "disabled", "turbo", "max", "tiny",
    ], "reasoning_effort_rejected": ["medium", "max"]}})
    assert levels == ("tiny", "turbo")
    base = dict(text="text", visual="image", transcription="ocr")
    options = policy.compatible(base, levels)
    assert options[0] == base
    for level in ("", "low", "high", "xhigh", "max", "turbo"):
        assert policy.execution(base, level) in options
    assert len({(row["text"], row["visual"]) for row in options}) == len(options)
    assert {row["transcription"] for row in options} == {"ocr"}


@pytest.mark.parametrize("levels, first, highest", [
    (("tiny", "low", "strong"), "low", "strong"), (("tiny", "medium"), "tiny", "medium"),
    (("only",), "only", "only"), ((), "", ""),
])
def test_automatic_stages_follow_native_order(levels, first, highest):
    assert policy.effective({}, levels) == {
        "validity": first, "understand": highest, "verify": highest, "public_review": highest,
    }
    assert policy.saved({}) == dict.fromkeys(policy.FIELDS, "auto")


def test_manual_stages_share_a_model_but_fall_back_individually():
    levels = ("fast", "low", "thorough")
    settings = dict(validityEffort="fast", reasoningEffort="low", reviewEffort="mid",
                    previewEffort="auto", reasoningModel="id")
    assert policy.invalid(settings, "id", levels) == {"reviewEffort": "mid"}
    assert policy.invalid(settings, "other", levels) == {
        "validityEffort": "fast", "reasoningEffort": "low", "reviewEffort": "mid",
    }
    assert policy.effective(settings, levels) == {
        "validity": "fast", "understand": "low", "verify": "thorough", "public_review": "thorough",
    }


def test_stage_execution_includes_purpose_and_actual_level_for_each_channel():
    base = dict(text="text", visual="image", transcription="ocr")
    purposes = {**{name: name for name in policy.FIELDS}, "align": "verify", "confirm": "confirm",
                "ocr": "understand", "synthesize": "understand", "diff": "understand"}
    assert {name: policy.stage(name) for name in purposes} == purposes
    with pytest.raises(ValueError):
        policy.stage("unexpected")
    for key in base:
        hashes = {policy.execution(base, level, purpose=purpose)[key]
                  for purpose in purposes for level in ("", "low", "high")}
        assert len(hashes) == len(purposes) * 3
        assert hashes.isdisjoint(row[key] for row in policy.compatible(base))
    assert policy.execution({"visual": ""}, "low", purpose="verify")["visual"] == ""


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
        preset.write_text(f"[{name}]\nmodel={weights.as_posix()}\nmmproj={projector.as_posix()}", encoding="utf-8")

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
            return httpx.Response(200, json=dict(model_alias=state.name, modalities={"vision": True},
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


async def test_manual_level_survives_restart_not_worker_replacement(service, monkeypatch):
    runtime = service.start()
    digest = Mock(wraps=model._file_digest)
    monkeypatch.setattr(model, "_file_digest", digest)
    first = await runtime.prepare(service.probe)
    previous = runtime.execution
    assert runtime.reasoning()["effective"] == "deep"
    assert runtime.reasoning()["multimodal"]
    service.save(runtime, "quick")
    assert not runtime.current()
    assert first == await runtime.prepare(service.probe)
    assert previous != runtime.execution and digest.call_count == 2
    async with model.connection(runtime.target) as client:
        with model.reasoning(runtime.level):
            await model.deep_complete(client, 0, "理解")
            await model.transcribe(client, "image", 0)
    deep, ocr = service.bodies
    assert deep["model"] == ocr["model"] == service.name
    assert deep["reasoning_effort"] == ocr["reasoning_effort"] == "quick"
    assert "max_tokens" not in deep and "thinking_budget_tokens" not in deep
    restarted = service.start()
    assert await restarted.prepare(service.probe) == first
    assert restarted.level == "quick" and restarted.preview_generation == runtime.preview_generation
    service.switch("Ornith-test")
    await restarted.prepare(service.probe)
    state = restarted.reasoning()
    assert state["effective"] == "deep" and state["notice"] and state["model"] == "Ornith-test"
    saved = service.store.materials_snapshot()["settings"]
    assert saved["reasoningEffort"] == "auto" and not saved["reasoningModel"]


async def test_verified_text_only_snapshot_dispatch_and_restoration(service, monkeypatch):
    runtime = service.start()
    await runtime.prepare(service.probe)
    runtime._report("paused", purpose="public_review", done=0, total=3, active=0, requests=[])
    assert runtime.snapshot()["visionProgress"]["purpose"] == "public_review"
    service.switch("Text-only")
    preset = runtime.manager.directory / "models.ini"
    preset.write_text(preset.read_text(encoding="utf-8").partition("\nmmproj=")[0], encoding="utf-8")
    service.props["modalities"] = {"vision": False}
    identities = await runtime.prepare(service.probe)
    assert identities["text"] and not identities["visual"] and not runtime.repository.vision_model
    async with model.connection(runtime.target) as client:
        with model.reasoning(runtime.level):
            await model.deep_complete(client, 0, "文字理解")
    body, = service.bodies
    assert body["model"] == service.name and body["reasoning_effort"] == "deep"

    # Give the real idle loop one turn with no import or website work.
    with monkeypatch.context() as pause:
        pause.setattr(runtime.scheduler, "intake", None)
        pause.setattr(vision.asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await runtime._loop(service.probe)
    snapshot = runtime.snapshot()
    assert snapshot["visionStatus"] == "unavailable"
    assert snapshot["reasoning"]["ready"] and not snapshot["reasoning"]["multimodal"]
    assert not snapshot["visionProgress"]["purpose"] and snapshot["visionProgress"]["total"] == 0
    assert snapshot["visionProgress"]["reasonCode"] == "no_projection"
    assert "仍可处理文字" in snapshot["visionProgress"]["reason"]
    with monkeypatch.context() as lost:
        lost.setattr(model, "alive", lambda worker: False)
        disconnected = runtime.snapshot()
        assert not disconnected["reasoning"]["ready"]
        assert "reasonCode" not in disconnected["visionProgress"]
        assert "仍可处理文字" not in str(disconnected)
    for status in ("paused", "unavailable"):
        runtime._report(status, "真实故障")
        assert runtime.snapshot()["visionProgress"]["reason"] == "真实故障"
        assert "reasonCode" not in runtime.snapshot()["visionProgress"]
        runtime._report("unavailable", reason_code="no_projection")
    runtime.reasoning_changed()
    assert "reasonCode" not in runtime.snapshot()["visionProgress"]
    service.switch("Restored")
    service.props.clear()
    await runtime.prepare(service.probe)
    restored = runtime.snapshot()
    assert restored["reasoning"]["multimodal"] and "reasonCode" not in restored["visionProgress"]


async def test_probe_failure_does_not_erase_a_valid_preference(service, monkeypatch):
    runtime = service.start()
    await runtime.prepare(service.probe)
    service.save(runtime, "quick")
    with monkeypatch.context() as disappeared:
        disappeared.setattr(model, "alive", lambda worker: False)
        with pytest.raises(vision._Pause):
            runtime._bind(runtime._resident, ("deep",))
        assert service.store.materials_snapshot()["settings"]["reasoningEffort"] == "quick"
    service.props["modalities"] = {"vision": False}
    with pytest.raises(vision._Pause):
        await runtime.prepare(service.probe)
    assert not runtime.reasoning()["ready"]
    assert service.store.materials_snapshot()["settings"]["reasoningEffort"] == "quick"
    service.props.clear()
    service.reject = ["quick"]
    await runtime.prepare(service.probe)
    assert runtime.reasoning()["levels"] == ["deep"] and runtime.reasoning()["notice"]
    assert service.store.materials_snapshot()["settings"]["reasoningEffort"] == "auto"
    service.levels = []
    runtime = service.start()
    await runtime.prepare(service.probe)
    assert runtime.reasoning()["levels"] == [] and runtime.level == ""
    with pytest.raises(ValueError):
        service.save(runtime, "deep")


async def test_new_probe_resets_only_rejected_stages_and_new_model_resets_all(service):
    runtime = service.start()
    service.levels = ["tiny", "low", "quick", "deep"]
    await runtime.prepare(service.probe)
    assert runtime.reasoning()["effectiveByStage"] == {
        "validity": "low", "understand": "deep", "verify": "deep", "public_review": "deep",
    }
    edited = service.save(runtime, "quick", validityEffort="tiny", reviewEffort="quick", previewEffort="low")
    identity = edited["settings"]["reasoningModel"]
    service.reject = ["quick"]
    denied = service.start()
    await denied.prepare(service.probe)
    snapshot = service.store.materials_snapshot()
    assert snapshot["settings"] == edited["settings"] | {"reasoningEffort": "auto", "reviewEffort": "auto"}
    assert snapshot["revision"] != edited["revision"]
    assert denied.reasoning()["notice"] and denied.reasoning()["identity"] == identity
    assert denied.reasoning()["effectiveByStage"] == {
        "validity": "tiny", "understand": "deep", "verify": "deep", "public_review": "low",
    }
    service.switch("Other")
    await denied.prepare(service.probe)
    saved = service.store.materials_snapshot()["settings"]
    assert not saved["reasoningModel"] and policy.saved(saved) == dict.fromkeys(policy.FIELDS, "auto")
    assert denied.reasoning()["identity"] != identity and denied.reasoning()["notice"]


async def test_context_round_trip_keeps_choices_and_copies_but_never_restores_public_approval(service):
    runtime = service.start()
    copies = await runtime.prepare(service.probe)
    settings = service.save(runtime, "quick", validityEffort="deep", reviewEffort="quick", previewEffort="quick")
    await runtime.prepare(service.probe)
    preset = runtime.manager.directory / "models.ini"
    original = preset.read_text(encoding="utf-8")
    first = {stage: runtime.execution_for(stage) for stage in policy.FIELDS}
    generations = {runtime.preview_generation}
    for changed in (True, False):
        preset.write_text(original + ("\nctx-size=16384" if changed else ""), encoding="utf-8")
        restarted = service.start()
        assert await restarted.prepare(service.probe) == copies
        assert service.store.materials_snapshot() == settings
        assert restarted.reasoning()["effectiveByStage"] == runtime.reasoning()["effectiveByStage"]
        assert all((restarted.execution_for(stage) != first[stage]) == changed for stage in policy.FIELDS)
        assert restarted.preview_generation and restarted.preview_generation not in generations
        generations.add(restarted.preview_generation)


async def test_rechecks_final_settings_and_does_not_publish_stale_probe(service, monkeypatch):
    runtime = service.start()
    await runtime.prepare(service.probe)
    service.save(runtime, "quick")
    original = model.capabilities

    async def change_concurrently(*args):
        result = await original(*args)
        service.save(runtime, "auto")
        return result

    monkeypatch.setattr(model, "capabilities", change_concurrently)
    await runtime.prepare(service.probe)
    assert runtime.current() and runtime.level == "deep"
    assert runtime.scheduler.intake.preview_generation == runtime.preview_generation


async def test_residency_and_props_must_match_the_rendered_preset(service):
    runtime = service.start()
    await runtime.prepare(service.probe)
    service.sampler.loaded_models.return_value["another"] = (41235, 1221, 11.0)
    before = service.calls.copy()
    with pytest.raises(vision._Pause):
        await runtime.prepare(service.probe)
    assert service.calls == before and not runtime.current()
    service.switch("Active")
    service.props["model_alias"] = "wrong"
    with pytest.raises(vision._Pause):
        await runtime.prepare(service.probe)
    assert not runtime.current() and not service.bodies
