"""Offline coverage of the small Linux package acceptance runner."""

from types import SimpleNamespace

import httpx
import pytest

from tests import knowledge_live as live


def test_calibration_checks_the_current_version_unless_exporting_for_upgrade(monkeypatch):
    monkeypatch.setattr(live, "__version__", "1.2.3")
    monkeypatch.setattr(live, "UPGRADE_TO", "1.2.4")
    for upgrade, expected, rejected in ((False, "1.2.3", "1.2.4"), (True, "1.2.4", "1.2.3")):
        live._calibration_release(expected, upgrade=upgrade)
        with pytest.raises(ValueError, match="校准程序"):
            live._calibration_release(rejected, upgrade=upgrade)


def test_verified_images_require_a_complete_current_manifest_after_review(tmp_path, monkeypatch):
    from tests import materials_visuals

    index = dict(revision="r", textDone=2, textTotal=2, imageDone=1, imageTotal=1)
    state = dict(revision="r", knowledgeIndex=index)
    preview = dict(pending=0, unavailable=False, retry=0)
    current = dict(revision="r", hybridStatus="ready", publicPreview=preview)
    monkeypatch.setattr(live.database, "head", lambda _: "head")
    monkeypatch.setattr(materials_visuals, "index_ready", lambda *args: args == (tmp_path, "head", index))
    assert live._indexed(state, tmp_path, current)
    for field in preview:
        assert not live._indexed(state, tmp_path, dict(current, publicPreview=preview | {field: 1}))
    assert not live._indexed(state, tmp_path, dict(current, revision="old"))
    assert not live._indexed(state, tmp_path / "unverified", current)
    index.update(imageTotal=0, imageDone=0)
    with pytest.raises(RuntimeError, match="无法验证图像检索"):
        live._indexed(state, tmp_path, current)


def test_small_import_uses_exactly_eight_sources_and_keeps_full_oracle_strict(tmp_path):
    (tmp_path / "SystemInfo.pdf").write_bytes(b"pdf")
    charts = tmp_path / "性能测试图表"
    for name in (*live._SMALL_CHARTS, "extra.png"):
        path = charts / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    uploaded = []

    def request(req):
        action = req.url.path.split("/")[-1]
        if action == "status":
            return httpx.Response(200, json={"entries": [], "revision": "first"})
        if action == "create":
            return httpx.Response(200, json={"id": "test"})
        if action == "upload":
            name = req.url.params["name"]
            uploaded.append(name)
            assert req.url.params["id"] == "test" and req.content == (
                b"pdf" if name == "SystemInfo.pdf" else name.encode())
            return httpx.Response(200, json={"name": name, "change": "new", "warnings": []})
        assert action == "commit"
        return httpx.Response(202)

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(request)) as client:
        live._import(client, tmp_path, small=True)
    assert uploaded == ["SystemInfo.pdf", *live._SMALL_CHARTS] and len(uploaded) == 8
    with pytest.raises(AssertionError, match="96"):
        live._files(tmp_path)
    (charts / live._SMALL_CHARTS[0]).unlink()
    with pytest.raises(AssertionError, match="02-decode"):
        live._files(tmp_path, small=True)


def test_model_diagnostic_checks_worker_limits_without_dumping_secrets(tmp_path, monkeypatch):
    runtime = {"runId": "run", "endpoints": {"llama": "http://127.0.0.1:5000"}, "processes": {"llama": {"pid": 1}}}
    props = {"chat_template_caps": {"reasoning_effort_levels": ["low", "xhigh", "max"],
                                    "reasoning_effort_rejected": ["max"]},
             "default_generation_settings": {"params": {"n_predict": -1}}, "chat_template": "private"}

    def response(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        assert request.url.path == "/props"
        assert dict(request.url.params) == {"model": "SmartXH", "autoload": "false"}
        return httpx.Response(200, json=props)

    def connect(**opts):
        assert not opts["trust_env"]
        return httpx.Client(transport=httpx.MockTransport(response), **opts)

    args = ["worker", "--api-key", "private", "--reasoning-budget=-1"]
    env = {"SECRET": "private"}
    worker = SimpleNamespace(create_time=lambda: 4, cmdline=lambda: args, environ=lambda: env)
    monkeypatch.setattr(live, "httpx", SimpleNamespace(Client=connect))
    monkeypatch.setattr(live, "loaded_workers", lambda *_: {"SmartXH": (1, 2, 4)})
    monkeypatch.setattr(live, "psutil", SimpleNamespace(Process=lambda _: worker))
    monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda _: 20)
    result = live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
    assert "private" not in str(result)
    assert result["observed"] == result["expected"] == "xhigh"
    for progress in ({}, {"reasoningEffort": ""}):
        assert not live._model(runtime, tmp_path, progress, diagnostic=True)["observed"]
        with pytest.raises(AssertionError, match="未观察"):
            live._model(runtime, tmp_path, progress)
    with pytest.raises(AssertionError):
        live._model(runtime, tmp_path, {"reasoningEffort": "low"})
    monkeypatch.setattr(live.processes, "listener_ownership", lambda *_, **kw: "unowned")
    with pytest.raises(AssertionError):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"}, key="private")
    for field in ("max_tokens", "max_completion_tokens", "thinking_budget_tokens", "reasoning_budget_tokens"):
        limits = props["default_generation_settings"]["params"]
        limits[field] = 0
        with pytest.raises(AssertionError, match="上限"):
            live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
        del limits[field]
    for name in ("LLAMA_ARG_N_PREDICT", "LLAMA_ARG_THINK_BUDGET"):
        env[name] = "512"
        with pytest.raises(AssertionError, match="上限"):
            live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
        del env[name]
    args.extend(["-n", "512"])
    with pytest.raises(AssertionError, match="上限"):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})


@pytest.mark.parametrize(("levels", "selection", "expected"), [
    (["off", "light", "future", "light", "disabled", "invalid"], "auto", "future"),
    (["off", "light", "future", "default", "invalid"], "light", "light"),
    ([], "auto", "webui-max"),
])
def test_actual_preset_and_manual_or_automatic_level(tmp_path, monkeypatch, levels, selection, expected):
    model = "另一个模型"
    runtime = {"runId": "id", "endpoints": {"llama": "http://127.0.0.1:5000"}, "processes": {"llama": {"pid": 1}}}

    def request(req):
        if req.url.path == "/models":
            return httpx.Response(200, json={})
        assert req.url.path == "/props" and dict(req.url.params) == {"model": model, "autoload": "false"}
        return httpx.Response(200, json={
            "chat_template_caps": {"reasoning_effort_levels": levels, "reasoning_effort_rejected": ["invalid"]},
            "default_generation_settings": {"params": {"n_predict": -1}},
            "model_alias": model, "modalities": {"vision": True},
        })

    worker = SimpleNamespace(create_time=lambda: 4, cmdline=lambda: [], environ=lambda: {})
    transport = httpx.MockTransport(request)
    monkeypatch.setattr(live, "httpx", SimpleNamespace(Client=lambda **kw: httpx.Client(transport=transport, **kw)))
    monkeypatch.setattr(live, "loaded_workers", lambda *_: {model: (1, 2, 4)})
    monkeypatch.setattr(live, "psutil", SimpleNamespace(Process=lambda _: worker))
    monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda _: 20)
    progress = {"reasoningEffort": expected}
    result = live._model(runtime, tmp_path, progress, model=model, requested=selection)
    assert result["model"] == model and result["vision"] and result["aliasMatches"]
    assert result["valid"] == (["light", "future"] if levels else [])
    assert result["expected"] == expected
    with pytest.raises(AssertionError, match="手选"):
        live._model(runtime, tmp_path, progress, model=model, requested="invalid")


def test_final_package_check_requires_observation_except_on_old_baseline(tmp_path, monkeypatch):
    gateway = "http://127.0.0.1:1234"
    runtime = {"runId": "run", "endpoints": {"admin": gateway}}
    current = {"revision": "1", "entries": [], "hybridStatus": "disabled"}
    monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
    monkeypatch.setattr(live.materials_live, "check_snapshot", lambda *_: current)
    monkeypatch.setattr(live.database, "head", lambda _: SimpleNamespace(active=1, revision="1"))
    monkeypatch.setattr(live, "_status", lambda _: current)
    monkeypatch.setattr(live, "_files", lambda *_, **kw: {})
    monkeypatch.setattr(live, "_pairs", lambda *_, **kw: {"verifiedOriginals": 8, "understood": 8, "models": 1})

    async def questions(*args, **opts):
        return True

    def model(runtime, logs, progress, *, key):
        assert progress.get("reasoningEffort"), "missing effort"
        assert key == "token"
        return {"observed": progress["reasoningEffort"]}

    monkeypatch.setattr(live, "_questions", questions)
    monkeypatch.setattr(live, "_model", model)
    with httpx.Client(base_url=gateway, transport=httpx.MockTransport(lambda _: pytest.fail())) as client:
        args = client, gateway, tmp_path / "data/profile/materials.sqlite3", tmp_path
        assert live.check(*args, require_ready=True, release="0.19.0")["mcp"]
        assert live.check(*args, require_ready=False, release="0.19.1")["mcp"]
        with pytest.raises(AssertionError, match="missing effort"):
            live.check(*args, require_ready=True, release="0.19.1")
        current["visionProgress"] = {"reasoningEffort": "xhigh"}
        result = live.check(*args, require_ready=True, release="0.19.1", key="token")
        assert result["model"] == {"observed": "xhigh"}

        partial = {"verifiedOriginals": 8, "understood": 6, "models": 1, "originalsOnly": 2}
        monkeypatch.setattr(live, "_pairs", lambda *_, **kw: partial.copy())
        assert not live.check(*args, require_ready=False)["mcp"]["covered"]
        with pytest.raises(AssertionError):
            live.check(*args, require_ready=True)


def test_official_check_distinguishes_stale_revision_waits_and_skipped_documents():
    replies = iter([httpx.Response(409), httpx.Response(200, json={"count": 0, "total": 0}),
                    httpx.Response(200, json={"count": 0, "total": 1})])
    transport = httpx.MockTransport(lambda _: next(replies))
    with httpx.Client(base_url="http://unit", transport=transport) as client:
        assert not live._official_idle(client, "old")
        assert live._official_idle(client, "current")
        with pytest.raises(RuntimeError, match="被跳过"):
            live._official_idle(client, "new")
