"""Offline checks for the isolated calibration command and its publication boundary."""
from contextlib import contextmanager
from io import StringIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from tests import knowledge_live as live, vision_index_probe as probe
from vastarmorai_mcp_runtime.paths import ordinary_path


def _argv(*extra):
    return ["tests.knowledge_live", "--package", "candidate.deb", "--sha256", "a" * 64,
            "--llama-install", "llama", "--models-root", "models", "--browser", "--calibrate", "1", *extra]


@pytest.mark.parametrize("hours", ["0", "25", "-1", "1.5"])
def test_bad_live_deadline_is_rejected_before_any_test_setup(monkeypatch, hours, capsys):
    monkeypatch.setattr(live.sys, "platform", "linux")
    monkeypatch.setattr(live.sys, "argv", _argv("--timeout-hours", hours))
    monkeypatch.setattr(live.model_presets, "preflight", lambda *a: pytest.fail("unexpected model preflight"))
    with pytest.raises(SystemExit) as err:
        live.main()
    assert err.value.code == 2 and "--timeout-hours" in capsys.readouterr().err


@pytest.mark.parametrize(("remove", "extra"), [
    ("--browser", []), ("--calibrate", []), ("--package", []), ("--sha256", []),
    ("--calibrate", ["--calibrate", "65537"]), (None, ["--calibration-ticket", "report"]),
])
def test_incomplete_calibration_never_starts(monkeypatch, remove, extra):
    args = _argv()
    if remove:
        start = args.index(remove)
        del args[start:start + (1 if remove == "--browser" else 2)]
    args.extend(extra)
    monkeypatch.setattr(live.sys, "platform", "linux")
    monkeypatch.setattr(live.sys, "argv", args)
    monkeypatch.setattr(live.model_presets, "preflight", lambda *_: pytest.fail("unexpected preflight"))
    with pytest.raises(SystemExit) as err:
        live.main()
    assert err.value.code == 2


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
@pytest.mark.parametrize("mode", ["apply", "ticket", "report", "abort", "cleanup", "audit"])
def test_calibration_requires_clean_exit_before_publication(tmp_path, monkeypatch, mode, capsys):
    events = []
    work = []
    target = tmp_path / "config"
    ticket = tmp_path / "ticket"
    options = ["--work-root", str(tmp_path)]
    if mode != "report":
        options.extend(["--hybrid", "--calibration-target", str(target)])
    if mode == "ticket":
        options.extend(["--calibration-ticket", str(ticket)])

    class Session:
        def __init__(self, config):
            assert config == (None if mode == "report" else target)

        @contextmanager
        def observe_index(self, db, gateway):
            events.append("observe")
            yield
            events.append("observed")

        def collect(self, root):
            assert work == [root] and root.exists() and not (root / "browser-login").exists()
            events.append("audit")
            if mode == "audit":
                raise ValueError("invalid evidence")

        def apply(self):
            assert not work[0].exists()
            events.append("apply")

        def export(self, path):
            assert path == ticket and not work[0].exists()
            events.append("ticket")

    @contextmanager
    def bundle(package, digest, *, work_root):
        assert package.name == "candidate.deb" and digest == "a" * 64
        work.append(work_root)
        (work_root / "VERSION.txt").write_text(live.__version__)
        events.append("package")
        yield work_root

    @contextmanager
    def deployment(launcher, stack, args, database, *, key):
        assert launcher == work[0] / "bin/vastarmorai-cli"
        assert stack == work[0] / "stack" and database is None and not key and args.browser
        assert (stack.parent / "calibration-width").read_text() == "1"
        events.append("running")
        try:
            yield None, "", stack / "home/data/id/materials.sqlite3", "private-password"
        finally:
            assert not (work[0] / "browser-login").exists()
            events.append("stopped")
            if mode == "cleanup":
                raise RuntimeError("stop not verified")

    def console():
        login = work[0] / "browser-login"
        assert login.read_text() == "private-password" and login.stat().st_mode & 0o777 == 0o600
        if mode == "abort":
            handlers[live.signal.SIGTERM](live.signal.SIGTERM, None)
        yield "quit\n"

    handlers = {}
    alarms = []
    monkeypatch.setattr(live.sys, "argv", _argv(*options))
    monkeypatch.setattr(live.sys, "stdin", console())
    monkeypatch.setattr(live.signal, "signal", lambda sig, handler: handlers.update({sig: handler}))
    monkeypatch.setattr(live.signal, "alarm", alarms.append)
    monkeypatch.setattr(live.model_presets, "preflight", lambda *_: None)
    monkeypatch.setattr(live, "Calibration", Session)
    monkeypatch.setattr(live, "verified_bundle", bundle)
    monkeypatch.setattr(live, "stage_test_launchers", lambda *_: events.append("launchers"))
    monkeypatch.setattr(live.materials_installed, "deployment", deployment)
    if mode == "abort":
        with pytest.raises(SystemExit) as err:
            live.main()
        assert err.value.code == 128 + live.signal.SIGTERM
    elif mode == "cleanup":
        with pytest.raises(RuntimeError, match="stop not verified"):
            live.main()
    elif mode == "audit":
        with pytest.raises(ValueError, match="invalid evidence"):
            live.main()
    else:
        live.main()
    assert alarms[0] == 6 * 3600 and alarms[-1] == 0
    assert not list(tmp_path.iterdir()) and "private-password" not in capsys.readouterr().out
    expected = ["package", "launchers", "running"]
    if mode != "report":
        expected += ["observe"] if mode == "abort" else ["observe", "observed"]
    expected.append("stopped")
    if mode not in ("abort", "cleanup"):
        expected.append("audit")
    if mode in ("apply", "ticket"):
        expected.append(mode)
    assert events == expected


def test_calibration_requires_exact_release(monkeypatch):
    monkeypatch.setattr(live, "__version__", "1.2.3")
    live._calibration_release("1.2.3")
    for rejected in ("1.2.2", "1.2.4"):
        with pytest.raises(ValueError, match="校准程序"):
            live._calibration_release(rejected)


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
@pytest.mark.parametrize("base", ["build", "自定义 scratch"])
@pytest.mark.parametrize("width", [0, 4])
def test_calibration_uses_the_packaged_marker_boundary(tmp_path, monkeypatch, base, width):
    from vastarmorai_service_manager import state
    from vastarmorai_service_manager.materials_sync import vision_calibration

    parent = tmp_path / base
    parent.mkdir()
    unrelated = parent / "build"
    unrelated.mkdir()
    (unrelated / "keep").write_bytes(b"existing")
    with live.ExitStack() as stack:
        root = live._workspace(stack, parent, width)
        assert root.is_relative_to(parent) and root.name.startswith("knowledge-live-p3_")
        assert root.parent != unrelated
        if width:
            assert root.parent.name == "build"
        else:
            assert root.parent == parent
        home = root / "stack/home"
        config = home / "config/vastarmorai.json"
        state.write_json(config, {})
        monkeypatch.setenv("VASTARMORAI_HOME", str(home))
        assert vision_calibration.testing(config) is None
        if width:
            live._calibration_width(root, width)
            marker = root / "calibration-width"
            assert marker.stat().st_mode & 0o777 == 0o600
            assert vision_calibration.testing(config) == root
            assert vision_calibration.width(root) == width
            marker.chmod(0o644)
            assert vision_calibration.testing(config) is None
    assert list(parent.iterdir()) == [unrelated] and (unrelated / "keep").read_bytes() == b"existing"


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
def test_killed_calibration_recovers_only_the_nested_private_build(tmp_path):
    script = """
import os, signal, sys
from pathlib import Path
from contextlib import ExitStack
src = Path(sys.argv[1]) / "src"
sys.path[:0] = [sys.argv[1], str(src), str(src / "vastarmorai-mcp-materials/src"),
               str(src / "vastarmorai-mcp-websearch/src")]
from tests import knowledge_live
with ExitStack() as stack:
    root = knowledge_live._workspace(stack, Path(sys.argv[2]), 3)
    knowledge_live._calibration_width(root, 3)
    print(root, flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
"""
    child = subprocess.run([live.sys.executable, "-IB", "-c", script, live.materials_installed.smoke.PROJECT,
                            tmp_path], capture_output=True, text=True, timeout=20)
    assert child.returncode == -live.signal.SIGKILL, child.stderr
    root = Path(child.stdout.strip())
    assert root.parents[2] == tmp_path and (root / "calibration-width").is_file()
    with live.ExitStack() as stack:
        fresh = live._workspace(stack, tmp_path, 2)
        assert not root.parents[1].exists() and fresh.is_dir()
    assert not list(tmp_path.iterdir())

def test_model_diagnostic_checks_worker_limits_without_dumping_secrets(tmp_path, monkeypatch):
    runtime = {"runId": "run", "endpoints": {"llama": "http://127.0.0.1:5000"}, "processes": {"llama": {"pid": 1}}}
    props = {"chat_template_caps": {"reasoning_effort_levels": ["low", "xhigh", "max"],
                                    "reasoning_effort_rejected": ["max"]},
             "default_generation_settings": {"params": {"n_predict": -1}}, "chat_template": "private",
             "model_alias": live.model_presets.DEFAULT}

    def response(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={})
        assert request.url.path == "/props"
        assert dict(request.url.params) == {"model": live.model_presets.DEFAULT, "autoload": "false"}
        return httpx.Response(200, json=props)

    def connect(**opts):
        assert not opts["trust_env"]
        return httpx.Client(transport=httpx.MockTransport(response), **opts)

    args = ["worker", "--api-key", "private", "--reasoning-budget=-1"]
    env = {"SECRET": "private"}
    worker = SimpleNamespace(create_time=lambda: 4, cmdline=lambda: args, environ=lambda: env)
    monkeypatch.setattr(live, "httpx", SimpleNamespace(Client=connect))
    monkeypatch.setattr(live, "loaded_workers", lambda *_: {live.model_presets.DEFAULT: (1, 2, 4)})
    monkeypatch.setattr(live, "psutil", SimpleNamespace(Process=lambda _: worker))
    monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda _: 20)
    result = live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
    assert "private" not in str(result)
    assert result["observed"] == result["expected"] == "xhigh"
    del props["model_alias"]
    with pytest.raises(AssertionError, match="模型别名"):
        live._model(runtime, tmp_path, {"reasoningEffort": "xhigh"})
    props["model_alias"] = live.model_presets.DEFAULT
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


def test_calibration_records_only_explicit_purposes_and_preserves_failure(tmp_path, monkeypatch, capsys):
    gateway = "http://127.0.0.1:1234"
    db = tmp_path / "stack/home/data/id/materials.sqlite3"
    runtime = {"runId": "run"}
    events = []
    proof = {"calibrationByWave": [["private-binding"]]}

    def probe_wave(client, address, key, service, logs, width, *, prefill=False, early=False, purpose, model,
                   attempt_bindings=None):
        assert address == gateway and service == runtime and width == 2
        assert not key and model == "model"
        if early:
            assert not prefill and attempt_bindings is None
            events.append("early")
        else:
            attempt_bindings.add("private-binding")
        if purpose == "verify":
            raise ValueError("incomplete proof")
        return proof

    session = SimpleNamespace(record=lambda *values: events.append(values),
                              failed=lambda n, **kw: events.append((n, kw)))
    args = SimpleNamespace(session=session, model="model")
    monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
    monkeypatch.setattr(live.materials_latency, "wave_preemption", probe_wave)
    commands = ("latency wave 2\nlatency prefill 2 understand\nlatency wave 2 understand\n"
                "latency early 2 understand\nlatency wave 2 verify\nquit\n")
    monkeypatch.setattr(live.sys, "stdin", StringIO(commands))
    live._browser(None, gateway, db, "private-password", args)
    assert events == [(2, True, proof), (2, False, proof), "early",
                      (2, dict(bindings={"private-binding"}, purpose="verify"))]
    report = capsys.readouterr().out
    assert "incomplete proof" in report
    assert "private-password" not in report and "private-binding" not in report


def test_interrupted_upload_cancels_only_the_uncommitted_batch():
    requests = []

    def handle(request):
        action = request.url.path.removeprefix(live._BASE)
        requests.append(action)
        if action == "create":
            return httpx.Response(200, json={"id": "job"})
        if action == "upload":
            assert request.url.params["id"] == "job"
            return httpx.Response(413)
        assert action == "control" and json.loads(request.content) == {"id": "job", "action": "cancel"}
        return httpx.Response(200)

    with httpx.Client(base_url="http://127.0.0.1:1234", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            live._upload(client, "batch", "current", {"1.png": b"image"})
    assert requests == ["create", "upload", "control"]


@pytest.mark.skipif(live.sys.platform != "linux", reason="Linux calibration workspace")
def test_calibration_inputs_require_the_owning_workspace_and_service(tmp_path, monkeypatch):
    gateway = "http://127.0.0.1:12000"
    admin = "http://127.0.0.1:12001"
    with live.ExitStack() as stack:
        root = live._workspace(stack, tmp_path, 1)
        home = root / "stack/home"
        config = home / "config/vastarmorai.json"
        live.state.write_json(config, {})
        db = live.state.data_dir(config, base=home / "data") / "materials.sqlite3"
        db.parent.mkdir(parents=True, exist_ok=True)
        db.touch()
        runtime = {"configPath": str(config), "supervisor": live.processes.identity(live.os.getpid()),
                   "endpoints": {"admin": admin, "gateway": gateway}}
        monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
        client = SimpleNamespace(base_url=httpx.URL(admin), follow_redirects=False)
        live._isolated(client, gateway, db)
        client.follow_redirects = True
        with pytest.raises(ValueError):
            live._isolated(client, gateway, db)
        client.follow_redirects = False
        with pytest.raises(ValueError):
            live._isolated(client, gateway, db.with_name("another.sqlite3"))
        with pytest.raises(ValueError):
            live._isolated(client, "http://example.org", db)
        runtime["endpoints"]["admin"] = gateway
        with pytest.raises(ValueError, match="切换"):
            live._isolated(client, gateway, db)


def test_instance_requires_local_gateway_and_matching_profile(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config = home / "config/vastarmorai.json"
    db = probe.state.data_dir(config, base=home / "data") / "materials.sqlite3"
    gateway = "http://127.0.0.1:12000"
    for path, url in ((db, "http://example.org:12000"), (db.with_name("other.db"), gateway)):
        with pytest.raises(ValueError):
            probe._instance(path, url)
    runtime = {"configPath": str(config), "endpoints": {"gateway": gateway}, "runId": "e" * 32,
               "supervisor": {}, "processes": {"embedding": {"pid": 123, "createTime": 1.0, "port": 4444}}}
    monkeypatch.setattr(probe.state, "read_state", lambda _: runtime)
    monkeypatch.setattr(probe.processes, "is_alive", lambda _: True)
    monkeypatch.setattr(probe, "current_embedding", lambda _: SimpleNamespace(pid=124, started=1.0, port=4444))
    with pytest.raises(RuntimeError, match="嵌入服务"):
        probe._instance(db, gateway)
    settings = SimpleNamespace(pid=123, started=1.0, port=4444)

    def resolve(options):
        assert ordinary_path(options.database) == ordinary_path(db)
        assert options.embedding_state.parent.name == runtime["runId"]
        return settings

    monkeypatch.setattr(probe, "current_embedding", resolve)
    assert probe._instance(db, gateway) == (runtime["runId"], settings)
    for changed in (dict(port=4445), dict(createTime=1.1)):
        with monkeypatch.context() as patch:
            for key, value in changed.items():
                patch.setitem(runtime["processes"]["embedding"], key, value)
            with pytest.raises(RuntimeError, match="嵌入服务"):
                probe._instance(db, gateway)
    runtime["runId"] = "stale"
    with pytest.raises(RuntimeError, match="切换"):
        probe._instance(db, gateway)
