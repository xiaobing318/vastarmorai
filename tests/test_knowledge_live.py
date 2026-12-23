"""Offline coverage of the small Linux package acceptance runner."""

from types import SimpleNamespace

import httpx
import pytest

from tests import knowledge_live as live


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
