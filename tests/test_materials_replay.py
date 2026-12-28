"""Exercise the source-only replay fixture with a synthetic deployment and no sockets."""
import json
import os
from types import SimpleNamespace
import time

import httpx
import pytest

from tests import materials_replay as replay
from tests.test_knowledge_understand import PNG, _fragment, _record, _stream
from vastarmorai_service_manager import analytics_sampler, processes, state
from vastarmorai_service_manager.materials_sync import knowledge_understand, reasoning_policy, vision_model
from vastarmorai_service_manager.materials_sync.vision_execution import digest
from vastarmorai_service_manager.preset import render_preset


_NAME = "Fixture"
_RUN = "a" * 32
_LIB = "b" * 32
_GOLD = {"summary": "检测记录显示外壳为绿色。", "facts": [], "detail": "局部显示接头为银色。"}
_WRONG = {"summary": "检测记录显示外壳为黑色。", "facts": []}


@pytest.fixture
def stack(tmp_path, monkeypatch):
    installed = replay.installed
    root = tmp_path / "stack"
    marker = dict(id="c" * 32, path=str(tmp_path), directory=installed._directory_id(tmp_path),
                  process=processes.identity(os.getpid()))
    (tmp_path / ".vastarmorai-test").write_text(json.dumps(marker))
    monkeypatch.setitem(installed._INITIALIZED, root, installed._prepare_profile(root, False))
    home = root / "home"
    config = home / "config/vastarmorai.json"
    source = config.parent / "configure/Fixture.ini"
    source.parent.mkdir()
    source.write_text("version=1\n[Fixture]\nmodel=m.gguf\nmmproj=v.gguf\nctx-size=8192\nparallel=1\nkv-unified=true\n")
    config.write_text(json.dumps({"llamaServer": {"modelsRoot": str(root), "modelsPreset": "./configure/Fixture.ini"}}))
    for weight in ("m.gguf", "v.gguf"):
        (root / weight).write_bytes(b"GGUF-test")
    db = state.state_dir(config, base=home / "data") / "materials.sqlite3"
    db.parent.mkdir()
    db.touch()
    directory = state.state_dir(config, base=home / "state")
    preset = directory / _RUN / "models.ini"
    preset.parent.mkdir(parents=True)
    preset.write_text(render_preset(source, root))
    logs = home / "state/logs" / _RUN
    logs.mkdir(parents=True)
    runtime = dict(status="running", runId=_RUN, supervisor=dict(pid=11, createTime=1.1),
                   processes={"llama": dict(pid=22, createTime=2.2, executablePath="mock")},
                   endpoints=dict(gateway="http://127.0.0.1:5020", llama="http://127.0.0.1:5021"))
    (directory / "runtime.json").touch()
    fixture = SimpleNamespace(db=db, gateway=runtime["endpoints"]["gateway"], root=root, logs=logs, runtime=runtime,
                              busy=False, queued=0, listener="owned", worker=33, levels=["high"], alias=_NAME,
                              model_state="loaded", answers=[_WRONG, _WRONG], posts=[], calls=[])
    monkeypatch.setattr(replay.database, "head", lambda _: SimpleNamespace(uuid=_LIB))
    monkeypatch.setattr(state, "read_state", lambda _: runtime)
    monkeypatch.setattr(replay.model_presets, "reference", lambda _: source)
    monkeypatch.setattr(replay.model_presets, "owned_runtime", lambda *_: None)
    monkeypatch.setattr(processes, "is_alive", lambda _: True)
    monkeypatch.setattr(processes, "listener_ownership", lambda *_, **kw: fixture.listener)
    monkeypatch.setattr(analytics_sampler, "_listeners", lambda *_a, **_kw: {5021: (22, 2.2), 5022: (fixture.worker, 3.3)})
    command = ["worker", "--model", (root / "m.gguf").as_posix(), "--mmproj", (root / "v.gguf").as_posix(),
               "--ctx-size", "8192", "--parallel", "1", "--kv-unified"]
    process = SimpleNamespace(create_time=lambda: 3.3, cmdline=lambda: command, is_running=lambda: True,
                              parents=lambda: [SimpleNamespace(pid=11, create_time=lambda: 1.1)])
    monkeypatch.setattr(replay, "psutil", SimpleNamespace(Process=lambda _: process))

    def router(req):
        fixture.calls.append(req.url.path)
        assert req.url.host == "127.0.0.1" and req.url.port == 5021
        assert req.headers["Authorization"] == "Bearer test-secret" and req.extensions["trace"]
        if req.url.path == "/models":
            status = {"value": fixture.model_state, "args": ["--port", "5022"]}
            return httpx.Response(200, json={"data": [{"id": _NAME, "status": status}]})
        assert dict(req.url.params) == {"autoload": "false", "model": _NAME}
        if req.url.path == "/props":
            return httpx.Response(200, json=dict(model_alias=fixture.alias, model_path=command[2], total_slots=1,
                                                  default_generation_settings=dict(n_ctx=8192), modalities=dict(vision=True),
                                                  chat_template_caps=dict(reasoning_effort_levels=fixture.levels)))
        if req.url.path == "/slots":
            return httpx.Response(200, json=[dict(id=0, n_ctx=8192, id_task=1, is_processing=fixture.busy)])
        if req.url.path == "/metrics":
            return httpx.Response(200, text=f"llamacpp:requests_deferred {fixture.queued}\n")
        assert req.url.path == "/v1/chat/completions" and req.method == "POST"
        fixture.posts.append(req.content)
        if getattr(fixture, "switched", False):
            fixture.worker = 44
        answer = fixture.answers.pop(0)
        return httpx.Response(200, text=_stream(answer if isinstance(answer, str) else json.dumps(answer)))

    original = httpx.AsyncClient

    def offline(**kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(router))
        return original(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", offline)
    return fixture


async def _sample(stack, chart=False):
    run = await replay.pin(stack.db, stack.gateway, _NAME, stack.root, key="test-secret")
    assert run is not None
    position = replay.Position("official" if chart else "knowledge", "sheet", 1, "private-entry")
    views = [_fragment("检测记录显示外壳为绿色。")]
    context, effort, purpose = "前一段私有信息", "high", "understand"
    if chart:
        views = [_fragment(image=PNG, records=[_record()]), dict(_fragment(image=PNG), location="局部")]
        context, effort, purpose = "", "", "confirm"
        stack.levels = []
    sent = []

    def capture(req):
        sent.append(req.content)
        return httpx.Response(200, text=_stream(json.dumps(_GOLD)))

    async with httpx.AsyncClient(base_url="http://original.invalid", params={"model": _NAME},
                                 transport=httpx.MockTransport(capture)) as client:
        with vision_model.reasoning(effort, observe=lambda _: None):
            if chart:
                await knowledge_understand.understand_chart(client, 0, *views)
            else:
                await knowledge_understand.understand(client, 0, views[0], context)
    stack.original, = sent
    content = json.loads(stack.original)["messages"][0]["content"]
    wire = digest(content[0]["text"], *(part["image_url"]["url"] for part in content[1:]))
    location = digest(json.dumps(position.fingerprint(views)))
    execution = reasoning_policy.execution(run.inputs, effort, purpose=purpose)["visual" if chart else "text"]
    wave, rid = time.monotonic_ns(), time.monotonic_ns()
    lane = f"wave={wave} request={rid} slot=0"
    stack.sent = stack.logs / "supervisor.log.1"
    stack.done = stack.logs / "supervisor.log"
    stack.sent.write_text(f"materials-vision outbound model={_NAME} purpose={purpose} reasoning={effort or 'webui-max'} "
                          f"monotonic_ns={time.monotonic_ns()} {lane} field={'present' if effort else 'omitted'} "
                          f"stage={purpose} generation=3 revision={_LIB}:1:0 input={wire} execution={execution} "
                          f"position={location} calibration=\n")
    stack.done.write_text(f"materials-vision complete monotonic_ns={time.monotonic_ns()} purpose={purpose} {lane} "
                          "elapsedMs=1.0\n")
    return dict(run=run, position=position, views=views, context=context, gold=_GOLD, purpose=purpose,
                correct=lambda raw: "绿色" in raw["summary"], accepted=lambda result: "绿色" in result[0]["summary"])


@pytest.mark.parametrize("chart", [True, False])
async def test_replays_exact_body_with_independent_gold_and_no_private_output(stack, chart):
    sample = await _sample(stack, chart)
    report = await replay.compare(**sample)
    assert report["status"] == "model_signal" and report["fixedReplay"] == "pass"
    assert report["input"] == report["reconstructed"]
    assert stack.posts == [stack.original] * 2
    assert all(not item["correct"] and not item["accepted"] for item in report["direct"])
    text = json.dumps(report, ensure_ascii=False)
    assert all(value not in text for value in ("test-secret", "私有信息", "外壳", "private-entry", str(stack.root), _LIB))


async def test_fixed_parse_failure_and_variable_replies_are_not_model_findings(stack):
    sample = await _sample(stack)
    report = await replay.compare(**(sample | {"accepted": lambda result: False}))
    assert report["status"] == "application_signal" and not stack.posts
    stack.answers[1] = _GOLD
    assert (await replay.compare(**sample))["status"] == "unresolved"


async def test_worker_change_after_direct_invalidates_reply_and_stops_retries(stack):
    sample = await _sample(stack)
    stack.switched = True
    report = await replay.compare(**sample)
    assert report["status"] == "insufficient" and not report["direct"]
    assert stack.posts == [stack.original]


async def test_refuse_frozen_process_and_wrong_gateway_before_connecting(stack, monkeypatch):
    assert await replay.pin(stack.db, "http://127.0.0.1:6001", _NAME, stack.root) is None
    monkeypatch.setattr(replay, "sys", SimpleNamespace(frozen=True))
    assert await replay.pin(stack.db, stack.gateway, _NAME, stack.root) is None
    assert not stack.calls


@pytest.mark.parametrize("case", [
    "context", "unknown", "position", "outbound_only", "wrong_slot", "execution", "discard", "duplicate",
    "identity", "directory", "run", "router", "worker", "foreign", "sleeping", "alias", "weights", "busy", "queue",
])
async def test_missing_or_stale_evidence_never_posts(stack, case):
    sample = await _sample(stack)
    if case == "context":
        sample["context"] = ""
    elif case == "unknown":
        sample["context"] = None
    elif case == "position":
        sample["position"] = replay.Position("knowledge", "sheet", 2, "private-entry")
    elif case == "outbound_only":
        stack.done.unlink()
    elif case == "wrong_slot":
        stack.done.write_text(stack.done.read_text().replace("slot=0", "slot=1"))
    elif case == "execution":
        stack.sent.write_text(stack.sent.read_text().replace("execution=", "execution=f"))
    elif case == "discard":
        lane = stack.done.read_text().split("purpose=understand ")[1].split(" elapsed")[0]
        stack.done.write_text(stack.done.read_text() + f"materials-vision-policy event=discarded {lane} resultDiscarded=1\n")
    elif case == "duplicate":
        stack.sent.write_text(stack.sent.read_text() * 2)
    elif case == "identity":
        (stack.root.parent / ".vastarmorai-test").write_text("{}")
    elif case == "directory":
        (stack.root / "profile").rename(stack.root / "replaced")
        (stack.root / "profile").mkdir()
    elif case == "run":
        stack.runtime["runId"] = "d" * 32
    elif case == "router":
        stack.runtime["processes"]["llama"]["createTime"] = 7
    elif case == "worker":
        stack.worker = 44
    elif case == "foreign":
        stack.listener = "foreign"
    elif case == "sleeping":
        stack.model_state = "sleeping"
    elif case == "alias":
        stack.alias = "unexpected"
    elif case == "weights":
        (stack.root / "v.gguf").write_bytes(b"GGUF-other")
    elif case == "busy":
        stack.busy = True
    elif case == "queue":
        stack.queued = 1
    stack.calls.clear()
    assert (await replay.compare(**sample))["status"] == "insufficient"
    assert "/v1/chat/completions" not in stack.calls
    if case not in ("worker", "sleeping", "alias", "busy", "queue"):
        assert not stack.calls
