"""Offline checks of supervisor acceptance, with no live model or sockets."""
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests import model_managed as managed

OPTIONS = {"device": "ROCm1", "n-gpu-layers": "all", "tensor-split": "1", "mmproj-device": "ROCm0"}
REPORT = {"embeddingModel": managed.EMBEDDING, "embeddingDimensions": 4096,
          "embeddingDevice": "ROCm1（全部层，投影 ROCm0）"}


@pytest.mark.parametrize("change,usage", [
    ({"device": "none"}, (7, 8)),
    ({"device": "ROCm2"}, (7, 8)),
    ({"n-gpu-layers": "0"}, (7, 8)),
    ({"n-gpu-layers": "4"}, (7, 8)),  # Stale status
    ({}, (0, 8)),
    ({}, (7, 0)),  # Projector alone is insufficient.
])
def test_reject_unproven_gpu(change, usage):
    with pytest.raises(ValueError):
        managed._placement(OPTIONS | change, REPORT, usage)


def test_split_requires_each_positive_weight_device_in_selected_order():
    options = OPTIONS | {"device": "ROCm1,ROCm0", "mmproj-device": "none", "tensor-split": "2,0"}
    report = REPORT | {"embeddingDevice": "ROCm1,ROCm0（全部层，投影 CPU）"}
    managed._placement(options, report, (0, 8))
    for split, usage in (("2,0", (7, 0)), ("0,0", (7, 8)), ("2,1", (0, 8)), ("2,1", (7, 0))):
        with pytest.raises(ValueError, match="正权重"):
            managed._placement(options | {"tensor-split": split}, report, usage)


def _settings(folder):
    return managed.EmbeddingSettings(
        port=1234, digest="a" * 64, pid=14, started=7., model=managed.EMBEDDING,
        api_key_file=str(folder / "materials-embedding-0123456789abcdef.key"), dimensions=4096, vision=True)


@pytest.mark.parametrize("width,first", [(4095, 1.), (4096, 1.01), (4096, float("nan"))])
def test_reject_bad_raw_vector(monkeypatch, tmp_path, width, first):
    result = {"model": managed.EMBEDDING, "data": [{"embedding": [first] + [0.] * (width - 1)}]}
    monkeypatch.setattr(managed.embedding_client, "router_request", MagicMock(return_value=result))
    with pytest.raises(ValueError):
        managed._query(_settings(tmp_path))


@pytest.mark.parametrize("case", ["success", "timeout", "replaced", "observer-failed"])
def test_managed_lifecycle(case, tmp_path, monkeypatch, capsys):
    config = {"materialsSync": {"hybrid": True}, "startup": {"llamaReadyTimeoutSeconds": 0},
              "embeddingServer": {"device": "gpu", "modelsPreset": managed.EMBEDDING + ".ini"}}
    instance = {}

    @contextmanager
    def stack(*, model_name, model_paths):
        assert model_name == managed.CHAT and model_paths == (tmp_path, tmp_path)
        with tempfile.TemporaryDirectory(dir=tmp_path) as parent:
            root = Path(parent) / "stack"
            path = root / "home/config/vastarmorai.json"
            folder = managed.state.state_dir(path, base=root / "home/state") / ("a" * 32)
            folder.mkdir(parents=True)
            path.parent.mkdir()
            managed.state.write_json(path, config)
            setup = folder / "admin-setup.code"
            setup.write_text("private-setup-code")
            endpoints = {k: f"http://127.0.0.1:{i}" for i, k in enumerate(("admin", "gateway", "llama"), 4100)}
            instance.update(status="running", configPath=str(path), runId=folder.name, endpoints=endpoints,
                            adminSetupCodePath=str(setup), supervisor=dict(pid=10, createTime=1.),
                            processes=dict(llama=dict(pid=12, createTime=3.), embedding=dict(pid=14, createTime=7.)))
            managed.state.write_state(folder.parent, instance)
            if case != "timeout":
                descriptor = {k: v for k, v in asdict(_settings(folder)).items() if v is not None}
                managed.state.write_json(folder / "materials-embedding.json", descriptor)
                (folder / "materials-embedding.ini").write_text(
                    f"version = 1\n[{managed.EMBEDDING}]\nmodel = embedding.gguf\n"
                    + "".join(f"{k} = {v}\n" for k, v in OPTIONS.items()))
            yield root, instance

    monkeypatch.setattr(managed.customer_stack, "running_stack", stack)
    monkeypatch.setattr(managed.model_presets, "owned_runtime", MagicMock())
    monkeypatch.setattr(managed.model_presets, "verify_embedding", MagicMock())
    monkeypatch.setattr(managed, "AdminClient", MagicMock())
    monkeypatch.setattr(managed, "_loopback_ports", MagicMock())
    monkeypatch.setattr(managed, "status", MagicMock(return_value=REPORT))
    monkeypatch.setattr(managed, "_materials", AsyncMock())
    monkeypatch.setattr(managed.httpx, "get", MagicMock())
    created = iter([8., 9. if case == "replaced" else 8.])
    monkeypatch.setattr(managed, "loaded_workers", lambda *args, private=False:
                        {managed.EMBEDDING: (4568, 19, next(created))} if private else {managed.CHAT: (4567, 15, 4.)})
    monkeypatch.setattr(managed.vision_resources, "allocation", MagicMock(return_value=(7, 8)))
    vector = {"model": managed.EMBEDDING, "data": [{"embedding": [1 / 64] * 4096}]}
    monkeypatch.setattr(managed.embedding_client, "router_request", MagicMock(return_value=vector))
    args = tmp_path, tmp_path, ("card-1", "card-2")
    observed = []

    def observe(supervisor):
        managed.AdminClient.assert_not_called()
        assert Path(instance["configPath"]).exists()
        observed.append(supervisor)
        if case == "observer-failed":
            raise RuntimeError("sampling failed")

    if case == "observer-failed":
        with pytest.raises(RuntimeError, match="sampling failed"):
            managed.run(*args, observe=observe)
    elif case == "success":
        managed.run(*args, observe=observe)
        report = json.loads(capsys.readouterr().out)
        assert report["cleaned"] and report["norm"] == 1 and "private-setup-code" not in str(report)
        managed.model_presets.verify_embedding.assert_called_once()
        assert set(managed._loopback_ports.call_args.args[0]) == {4100, 4101, 4102, 1234, 4567, 4568}
    else:
        with pytest.raises(TimeoutError if case == "timeout" else ValueError, match="预热|子进程已更换"):
            managed.run(*args)
    assert observed == ([instance["supervisor"]] if case in {"success", "observer-failed"} else [])
    assert not Path(instance["configPath"]).exists()
