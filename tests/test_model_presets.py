"""Offline tests of the real acceptance drivers. No model or server is started."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests import materials_installed as installed, materials_watch
from tests import model_presets as presets
from vastarmorai_service_manager import state


MODELS = {
    "Qwen3.8-27B": ("131072", "mmproj-F16.gguf", "draft-mtp", "3"),
    "Qwen4-35B-A3B": ("524288", "mmproj-F32.gguf", "draft-mtp", "1"),
    "Muse-Glimmer-1.5-30B": ("131072", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "draft-dflash2", "7"),
}


def _preset(root, name):
    source = presets.reference(name)
    settings = presets.options(source.read_text(encoding="utf-8-sig"), name)
    for field in ("model", "mmproj", "spec-draft-model"):
        if field in settings:
            path = root / settings[field]
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"GGUF")
            if "00001-of-00002" in path.name:
                path.with_name(path.name.replace("00001", "00002")).write_bytes(b"GGUF")
    return source, presets.expected(source, root, name)


def _command(values):
    aliases = {"model": "m", "parallel": "np", "n-gpu-layers": "ngl", "embedding": "embeddings",
               "spec-draft-model": "model-draft", "spec-draft-ngl": "n-gpu-layers-draft"}
    argv = ["llama-server", "--api-key", "never-print-this"]
    for key, value in values.items():
        if key == "load-on-startup":
            continue
        field = aliases.get(key, key)
        flag = ("-" if field in ("m", "np", "ngl") else "--") + field
        if value == "false":
            argv.append("--no-" + field)
        elif key == "model":
            argv.append(f"{flag}={value}")
        else:
            argv.append(flag)
            if value != "true":
                argv.append(value)
    return argv


@pytest.mark.parametrize("name", MODELS)
def test_original_workers_require_all_files_and_flags(tmp_path, name):
    source, values = _preset(tmp_path, name)
    assert (values["ctx-size"], Path(values["mmproj"]).name, values["spec-type"],
            values["spec-draft-n-max"]) == MODELS[name]
    assert values["parallel"] == "8" and values["fit"] == "on"
    assert values["fit-target"] == "2048"
    assert values["n-gpu-layers"] == "auto" and values["split-mode"] == "layer"
    assert values["batch-size"] == "2048" and values["ubatch-size"] == "512"
    if values["spec-type"] == "draft-dflash2":
        assert Path(values["spec-draft-model"]).name == "dflash-Muse-Glimmer-1.5-30B-BF16.gguf"
        assert values["spec-draft-ngl"] == "all"
    else:
        if name == "Qwen3.8-27B":
            assert values["cache-ram"] == "0"
            assert Path(values["model"]).name == "Qwen3.8-27B-UD-Q8_K_XL.gguf"
        else:
            assert Path(values["model"].replace("00001-of-00002", "00002-of-00002")).is_file()
        assert "spec-draft-model" not in values
    files = list(tmp_path.rglob("*.gguf"))
    assert len(files) == (2 if name == "Qwen3.8-27B" else 3)
    for part in files:
        part.unlink()
        with pytest.raises((FileNotFoundError, ValueError)):
            presets.expected(source, tmp_path, name)
        part.write_bytes(b"GGUF")
    files[0].write_bytes(b"none")
    with pytest.raises(ValueError, match="GGUF"):
        presets.expected(source, tmp_path, name)
    presets.verify_args(_command(values), values)
    for key in values.keys() - {"load-on-startup"}:
        command = _command(values | {key: "never-print-this" if values[key] != "true" else "true"})
        if values[key] == "true":
            command[command.index("--" + key)] = "--no-" + key
        with pytest.raises(ValueError, match=key) as failure:
            presets.verify_args(command, values)
        assert "never-print-this" not in str(failure.value)
    with pytest.raises(ValueError, match="ctx-size"):
        presets.verify_args(_command(values) + ["-c", "2048"], values)


def _worker(monkeypatch, name, command):
    worker = SimpleNamespace(create_time=lambda: 100, is_running=lambda: True, cmdline=lambda: command)
    monkeypatch.setattr(presets, "psutil", SimpleNamespace(Process=lambda pid: worker))
    monkeypatch.setattr(presets, "loaded_workers", lambda *a, **kw: {name: (9911, 1, 100)})


@pytest.mark.parametrize("name", MODELS)
def test_real_worker_and_props_must_agree_with_rendered_preset(tmp_path, monkeypatch, capsys, name):
    source, values = _preset(tmp_path, name)
    rendered = tmp_path / "models.ini"
    rendered.write_text(presets.render_preset(source, tmp_path), encoding="utf-8")
    runtime = dict(runId="a" * 32, processes=dict(llama={"pid": 3}), endpoints=dict(llama="http://127.0.0.1:9910"))
    props = dict(model_alias=name, model_path=values["model"], total_slots=8, modalities={"vision": True},
                 default_generation_settings={"n_ctx": int(values["ctx-size"])})

    def reply(request):
        assert request.headers["Authorization"] == "Bearer never-print-this"
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/props" and request.url.params["model"] == name
        assert request.url.params["autoload"] == "false"
        return httpx.Response(200, json=props)

    def verify():
        assert presets.verify_chat(runtime, name, source, tmp_path, rendered, "never-print-this", 1) == (1, 100)

    monkeypatch.setattr(presets, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(reply), **kw)))
    monkeypatch.setattr(presets.processes, "listener_ownership", lambda *a, **kw: "owned")
    _worker(monkeypatch, name, _command(values))
    verify()
    output = capsys.readouterr().out
    assert "never-print-this" not in output
    report = json.loads(output)
    assert report["model"] == name and report["verifiedParameters"]["ctx-size"] == MODELS[name][0]
    assert sum(map(len, report["files"].values())) == (2 if name == "Qwen3.8-27B" else 3)
    props["default_generation_settings"]["n_ctx"] = 4096
    with pytest.raises(ValueError, match="上下文"):
        verify()
    props["default_generation_settings"]["n_ctx"] = int(values["ctx-size"])
    props["modalities"]["vision"] = False
    with pytest.raises(ValueError, match="投影"):
        verify()
    rendered.write_text(rendered.read_text().replace("parallel = 8", "parallel = 1"))
    with pytest.raises(ValueError, match="实际运行"):
        verify()


@pytest.mark.parametrize("name", ["Qwen3-VL-Embedding-8B", "embeddinggemma-2"])
@pytest.mark.parametrize("device", ["none", "ROCm0", "ROCm0,ROCm1"])
def test_embedding_checks_bundled_projector_and_worker(tmp_path, monkeypatch, capsys, name, device):
    from vastarmorai_mcp_materials import embedding_client

    source, values = _preset(tmp_path, name)
    run = "c" * 32
    config = tmp_path / "config/vastarmorai.json"
    config.parent.mkdir()
    preset = config.parent / "configure" / source.name
    preset.parent.mkdir()
    # Both preset helpers preserve existing line endings, including CRLF checkouts.
    preset.write_text(presets.portable_preset(source), encoding="utf-8", newline="")
    profile = json.loads(source.with_suffix(".embedding.json").read_text(encoding="utf-8"))
    preset.with_suffix(".embedding.json").write_text(json.dumps(profile))
    mode = "cpu" if device == "none" else "gpu"
    config.write_text(json.dumps({"embeddingServer": {"modelsPreset": "./configure/" + source.name, "device": mode}}))
    folder = tmp_path / run
    folder.mkdir()
    runtime = dict(runId=run, configPath=str(config), processes=dict(embedding={"pid": 3, "createTime": 5.0}))
    key = folder / ("materials-embedding-" + "a" * 16 + ".key")
    key.write_text("never-print-this")
    descriptor = dict(model=name, pid=3, started=5.0, digest="a" * 64, port=9010, api_key_file=str(key),
                      dimensions=presets.EMBEDDING_DIMENSIONS[name], vision=True, query_template=profile["queryTemplate"],
                      document_template=profile["documentTemplate"], image_template=profile["imageTemplate"],
                      min_similarity=profile["minSimilarity"], image_min_similarity=profile.get("imageMinSimilarity"),
                      background_timeout_seconds=profile["backgroundTimeoutSeconds"])
    (folder / "materials-embedding.json").write_text(json.dumps(descriptor))
    offload = "false" if device == "none" else "true"
    extra = {"fit": "off", "device": device, "split-mode": "none", "mmproj-device": device,
             "n-gpu-layers": "0" if device == "none" else "all", "mmproj-offload": offload,
             "kv-offload": offload, "op-offload": offload}
    if "," in device:
        extra.update({"split-mode": "layer", "tensor-split": "2,3", "n-gpu-layers": "5",
                      "mmproj-device": "none", "mmproj-offload": "false"})
    elif device != "none":
        extra.update({"tensor-split": "1", "mmproj-device": "ROCm1"})
    ini = presets.render_preset(source, tmp_path) + "\n" + "".join(f"{k} = {v}\n" for k, v in extra.items())
    (folder / "materials-embedding.ini").write_text(ini, encoding="utf-8", newline="")
    monkeypatch.setattr(state, "state_dir", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(state, "read_state", lambda *a: runtime)
    monkeypatch.setattr(embedding_client, "router_request", lambda *a, **kw: {})
    _worker(monkeypatch, name, _command(values | extra))
    presets.verify_embedding(config, tmp_path, run)
    output = capsys.readouterr().out
    assert "never-print-this" not in output
    assert json.loads(output)["files"] == [Path(values[k]).name for k in ("model", "mmproj")]
    _worker(monkeypatch, name, _command(values | extra | {"mmproj": "different.gguf"}))
    with pytest.raises(ValueError, match="mmproj"):
        presets.verify_embedding(config, tmp_path, run)
    with pytest.raises(ValueError, match="嵌入服务"):
        presets.verify_placement(values | extra | {"mmproj-device": "ROCm0,ROCm1"}, values, mode)
    if device != "none":
        with pytest.raises(ValueError, match="嵌入服务"):
            presets.verify_placement(values | extra, values, "cpu")
        with pytest.raises(ValueError, match="嵌入服务"):
            presets.verify_placement(values | extra | {"n-gpu-layers": "0"}, values, mode)


@pytest.mark.parametrize("prefix", [["program"], ["python", "-m", "vastarmorai_service_manager"]])
def test_only_verified_supervisor_and_profile_may_be_stopped(tmp_path, monkeypatch, prefix):
    config = tmp_path / "stack/home/config/vastarmorai.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    (tmp_path / ".vastarmorai-test").write_text("{}")
    profile = tmp_path / "stack/profile"
    run = "d" * 32
    supervisor = dict(pid=15, createTime=200, executablePath="/bin/test")
    runtime = dict(supervisor=supervisor, runId=run, configPath=str(config))
    created = (tmp_path / ".vastarmorai-test").stat().st_mtime
    command = [*prefix, "_supervisor", "--config", str(config), "--run-id", run]
    env = {"HOME": str(profile)}
    worker = SimpleNamespace(create_time=lambda: created, cmdline=lambda: command, environ=lambda: env,
                             uids=lambda: SimpleNamespace(effective=os.geteuid()))
    monkeypatch.setattr(materials_watch.processes, "is_alive", lambda *a: True)
    monkeypatch.setattr(materials_watch, "psutil", SimpleNamespace(Process=lambda pid: worker))
    monkeypatch.setattr(state, "read_state", lambda *a: runtime)
    monkeypatch.setattr(presets.smoke, "remember_runtime", lambda *a: None)
    monkeypatch.setattr(presets.smoke, "require_stopped", lambda *a: None)
    stopped = []
    presets.stop_private(config, profile, {run: runtime}, stopped.append)
    assert stopped == [run]
    with pytest.raises(ValueError, match="运行实例"):
        presets.stop_private(config, profile, {run: {"supervisor": supervisor | {"pid": 25}}}, stopped.append)
    command[-1] = "e" * 32
    with pytest.raises(ValueError, match="私有配置"):
        presets.stop_private(config, profile, {run: runtime}, stopped.append)
    command[-1] = run
    env["HOME"] = str(tmp_path / "outside")
    with pytest.raises(ValueError, match="私有配置"):
        presets.stop_private(config, profile, {run: runtime}, stopped.append)
    assert stopped == [run]


def test_publication_requires_a_completed_crawl_even_when_edition_did_not_change():
    report = dict(complete=True, errors=[], candidate=None, counts={"requests": 8, "pages": 4})
    assert not installed._publication(report, {"version": 1}, 1)
    changed = report | {"candidate": 2, "published": 2}
    assert installed._publication(changed, {"version": 2, "previousVersion": 1}, 1)
    for invalid in ({"complete": False}, {"errors": ["failed"]}, {"candidate": 1, "published": 1},
                    {"counts": {"requests": 0, "pages": 0}}, {"published": 2}, {"candidate": 2, "published": 3}):
        with pytest.raises(AssertionError):
            installed._publication(report | invalid, {"version": 1}, 1)


def test_embedding_quality_requires_disjoint_samples_and_unique_first_hits():
    from tests import embedding_quality as quality

    for key in ("text", "image", "negative"):
        assert set(quality.TUNE[key]).isdisjoint(quality.HOLDOUT[key])
        assert len(quality.HOLDOUT[key]) >= (4 if key == "negative" else 8)
    rows = [("a", ["a"], .70), ("a", ["a", "b"], .92), ("c", ["a"], .79),
            ("b", ["b"], .69), (None, ["a"], .70), (None, ["b"], .69)]
    assert quality.evaluate(rows, .70) == dict(threshold=.70, hits=1, falseHits=1)
    best = dict(profile="native", text={"threshold": .73}, image={"threshold": .70}, hits=5, falseHits=0)
    assert quality.select([best | {"falseHits": 1, "hits": 6}, best | {"profile": "plain"},
                           best | {"image": {"threshold": .52}}, best]) is best


def test_embedding_quality_detects_repeated_eos(monkeypatch):
    from tests import embedding_quality as quality

    tokens = [{"piece": "test"}, {"piece": "<|im_end|>"}, {"piece": "\n"}, {"piece": "<|im_end|>"}]
    monkeypatch.setattr(quality.client, "router_request", lambda *a, **kw: {"tokens": tokens})
    settings = SimpleNamespace(model="test", input_bytes=2000, query_template="{query}", document_template="{text}")
    with pytest.raises(ValueError, match="Repeated EOS"):
        quality.token_check(settings)
