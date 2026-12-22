"""Portable local embedding presets, content identity and conservative device placement."""

import sys
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.materials_sync import embedding_model as model

ROOT = Path(__file__).resolve().parents[1]
BASE = """version = 1
[custom-encoder]
model = 模型/encoder.gguf
pooling = last
ctx-size = 4096
batch-size = 256
ubatch-size = 512
parallel = 2
"""


@pytest.fixture
def config(tmp_path):
    launcher = load_config(ROOT / "vastarmorai.json", validate_files=False)
    folder = tmp_path / "模型"
    folder.mkdir()
    (folder / "encoder.gguf").write_bytes(b"GGUFcustom")
    preset = tmp_path / "preset.ini"
    preset.write_text(BASE, encoding="utf-8")
    return replace(launcher, models_root=tmp_path, embedding_preset=preset)


def test_shipped_f16_preset_and_router(config, tmp_path):
    folder = tmp_path / "embeddinggemma-2"
    folder.mkdir()
    for filename in ("mmproj-F16.gguf", "embeddinggemma-2-F16.gguf"):
        (folder / filename).write_bytes(b"GGUF" + filename.encode())
    config = replace(config, embedding_preset=ROOT / "configure/embeddinggemma-2.ini")
    preset = model.read_preset(config)
    assert preset.input_bytes_limit == 2048 - 4
    target = tmp_path / "managed.ini"
    argv = model.server_args(config, preset, 50125, target, "ROCm7")
    assert argv[0] == str(config.executable)
    assert "--models-dir" not in argv and "--no-mmproj" not in argv
    assert {"--no-ui", "--no-ui-mcp-proxy", "--offline", "--no-models-autoload"} <= set(argv)
    for key, value in (("--host", "127.0.0.1"), ("--port", "50125"), ("--models-max", "1"),
                       ("--models-preset", str(target))):
        assert argv[argv.index(key) + 1] == value
    managed = target.read_text(encoding="utf-8").splitlines()
    assert {"[embeddinggemma-2]", "pooling = mean", "ctx-size = 16384", "batch-size = 2048",
            "ubatch-size = 2048", "parallel = 8", "load-on-startup = true", "sleep-idle-seconds = -1",
            "n-gpu-layers = all", "device = ROCm7", "mmproj-device = ROCm7", "fit = off", "split-mode = none",
            f"model = {(folder / 'embeddinggemma-2-F16.gguf').as_posix()}",
            f"mmproj = {(folder / 'mmproj-F16.gguf').as_posix()}"} <= set(managed)


def test_cpu_skips_probes_and_disables_offload(config, tmp_path, monkeypatch):
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(model, "_probe", probe)
    config.raw["embeddingServer"]["device"] = "cpu"
    preset = model.read_preset(config)
    assert model.choose_device(config, preset, lambda: False) is None
    target = tmp_path / "managed.ini"
    argv = model.server_args(config, preset, 50125, target, None)
    assert "--models-dir" not in argv and "--no-mmproj" in argv
    managed = target.read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith("mmproj = ") for line in managed)
    assert {
        "[custom-encoder]", "pooling = last", "device = none", "n-gpu-layers = 0", "embedding = true",
        "mmproj-device = none", "mmproj-offload = false", "op-offload = false", "kv-offload = false",
    } <= set(managed)
    assert config.embedding_preset.read_text(encoding="utf-8") == BASE
    probe.assert_not_called()


def test_model_only_preset_is_portable_and_does_not_pick_up_a_projector(config, tmp_path):
    original = config.models_root / "模型/encoder.gguf"
    original.with_name("mmproj.gguf").write_bytes(b"GGUFother")
    same_name = original.parent / "text-only"
    same_name.mkdir()
    (same_name / "mmproj.gguf").write_bytes(b"GGUFignored")
    source = "[text-only]\nmodel = 模型/encoder.gguf\n"
    config.embedding_preset.write_text(source, encoding="utf-8-sig")
    preset = model.read_preset(config)
    assert preset.files == (original,) and preset.mmproj is None
    target = tmp_path / "managed.ini"
    argv = model.server_args(config, preset, 50125, target, "ROCm0")
    assert "--models-dir" not in argv and "--no-mmproj" in argv
    managed = target.read_text(encoding="utf-8").splitlines()
    assert {"[text-only]", "device = ROCm0", "mmproj-device = none", "mmproj-offload = false"} <= set(managed)
    assert not any(line.startswith(("mmproj = ", "pooling = ")) for line in managed)
    before = model.fingerprint(config, preset, lambda: False)
    moved = tmp_path / "external model.gguf"
    original.rename(moved)
    config.embedding_preset.write_text(
        f"[text-only]\nmodel = {moved.as_posix()}\nn-gpu-layers = all\nfit = off\nctx-size = 016384\n",
        encoding="utf-8",
    )
    config = replace(config, models_root=original.parent)
    assert model.fingerprint(config, model.read_preset(config), lambda: False) == before
    moved.write_bytes(b"GGUFsecond")
    assert model.fingerprint(config, model.read_preset(config), lambda: False) != before


@pytest.mark.parametrize(("options", "expected_batch", "byte_limit"), [
    ("ctx-size = 512\nparallel = 4\nkv-unified = true", 2048, 508),
    ("ctx-size = 512\nparallel = 4\nkv-unified = false", 2048, 124),
    ("batch-size = 256\nubatch-size = 512", 256, 252),
    ("batch-size = 512\nubatch-size = 256", 256, 252),
    ("ubatch-size = 128", 128, 124),
])
def test_single_input_obeys_context_and_effective_batch(config, options, expected_batch, byte_limit, monkeypatch):
    config.embedding_preset.write_text(f"[text]\nmodel = 模型/encoder.gguf\n{options}\n", encoding="utf-8")
    preset = model.read_preset(config)
    assert preset.input_bytes_limit == byte_limit
    probe = Mock(return_value="GPU0 23 0 1\nHost 10 0 5")
    monkeypatch.setattr(model, "_probe", probe)
    assert model._estimate(config.executable, preset, "GPU0", lambda: False) == 24
    argv = probe.call_args.args[0]
    assert argv[argv.index("--batch-size") + 1] == preset.options["batch-size"] == str(expected_batch)
    assert argv[argv.index("--ubatch-size") + 1] == preset.options["ubatch-size"]


@pytest.mark.parametrize("extra", [
    "alias = another", "m = other.gguf", "device = CUDA0", "hf-repo = x", "model-url = https://example.org",
    "LLAMA_ARG_MODEL = other.gguf", "api-key-file = secret", "rpc = other", "host = 0.0.0.0", "port = 1234",
    "load-on-startup = false", "sleep-idle-seconds = 10", "embedding = false", "fit = on", "n-gpu-layers = 4",
    "kv-unified = maybe", "embd-normalize = -2", "parallel = 2", "model = 模型/encoder.gguf",
    "[extra]", "[*]", "mmproj = ../outside.gguf", "mmproj = 模型/picture.jpg",
])
def test_unmanaged_and_ambiguous_options_rejected(config, extra):
    config.embedding_preset.write_text(BASE + extra, encoding="utf-8")
    with pytest.raises(ValueError):
        model.read_preset(config)


@pytest.mark.parametrize("options", [
    "parallel = 0", "ubatch-size = 0", "ctx-size = 4294967296", "pooling = none", "batch-size = 7",
    "ctx-size = 28\nparallel = 4\nkv-unified = false",
])
def test_invalid_capacity_or_pooling_rejected(config, options):
    config.embedding_preset.write_text(f"[text]\nmodel = 模型/encoder.gguf\n{options}", encoding="utf-8")
    with pytest.raises(ValueError):
        model.read_preset(config)


def test_tiny_batch_must_fit_both_templates_and_a_complete_character(config):
    config.embedding_preset.write_text(BASE.replace("batch-size = 256", "batch-size = 8"), encoding="utf-8")
    with pytest.raises(ValueError, match="模板"):
        model.read_preset(config)
    config.raw["embeddingServer"].update(queryTemplate="{query}", documentTemplate="{text}")
    assert model.read_preset(config).input_bytes_limit == 4


@pytest.mark.parametrize("shard", ["x-00002-of-00002.gguf", "x-00001-of-00000.gguf", "x-00001-of-65536.gguf"])
def test_shard_sequence_must_start_at_one_and_fit_the_gguf_count(config, shard):
    config.embedding_preset.write_text(BASE.replace("encoder.gguf", shard), encoding="utf-8")
    with pytest.raises(ValueError, match="分片"):
        model.read_preset(config)


def test_shard_and_template_identity(config):
    folder = config.models_root / "模型"
    first, second = (folder / f"a-{index:05d}-of-00002.gguf" for index in (1, 2))
    projection, tail = (folder / f"p-{index:05d}-of-00002.GGUF" for index in (1, 2))
    first.write_bytes(b"GGUFa")
    projection.write_bytes(b"GGUFp")
    source = BASE.replace("encoder.gguf", first.name) + f"mmproj = 模型/{projection.name}\n"
    config.embedding_preset.write_text(source, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=second.name):
        model.read_preset(config)
    second.write_bytes(b"GGUFb")
    with pytest.raises(FileNotFoundError, match=tail.name):
        model.read_preset(config)
    tail.write_bytes(b"GGUFq")
    assert model.read_preset(config).files == (first, second, projection, tail)

    def digest():
        return model.fingerprint(config, model.read_preset(config), lambda: False)

    original = digest()
    for path in (first, second, projection, tail):
        data = path.read_bytes()
        path.write_bytes(b"GGUFx")
        assert digest() != original
        path.write_bytes(data)
    for field, value in (("queryTemplate", "{query}"), ("documentTemplate", "{text}"), ("inputBytes", 512)):
        settings = config.raw["embeddingServer"]
        old = settings[field]
        settings[field] = value
        assert digest() != original
        settings[field] = old
    config.raw["embeddingServer"].update(device="cpu", minSimilarity=0.1)
    config.embedding_preset.write_text(source + "# new comment\n", encoding="utf-8")
    assert digest() == original
    config.embedding_preset.write_text(source.replace("last", "mean"), encoding="utf-8")
    assert digest() != original
    with pytest.raises(CancelledError):
        model.fingerprint(config, model.read_preset(config), lambda: True)
    second.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="GGUF"):
        digest()


@pytest.mark.parametrize("sizes", [(2**20 + 1,), (2**19, 3 * 2**19)])
def test_fit_uses_matching_visible_device_and_exact_reserve(config, monkeypatch, sizes):
    # Both projections require 2 MiB. Round once, after summing all shards.
    names = [f"projection-{index:05d}-of-{len(sizes):05d}.gguf" for index in range(1, len(sizes) + 1)]
    config.embedding_preset.write_text(BASE + f"mmproj = 模型/{names[0]}\n", encoding="utf-8")
    for name, size in zip(names, sizes, strict=True):
        with (config.models_root / "模型" / name).open("wb") as stream:
            stream.write(b"GGUF")
            stream.truncate(size)
    preset = model.read_preset(config)
    probe = Mock(side_effect=[
        "Available devices:\n GPU0: x (3000 MiB, 2000 MiB free)\n GPU1: y (3000 MiB, 2600 MiB free)",
        "GPU1 900 121 42\nHost 42 100 0", "GPU0 400 60 2\nHost 500 600 700",
    ])
    monkeypatch.setattr(model, "_probe", probe)

    def cancelled():
        return False

    assert model.choose_device(config, preset, cancelled) == "GPU0"
    assert probe.call_args_list[0] == call([str(config.executable), "--list-devices"], cancelled)
    for args, expected in zip(probe.call_args_list[1:], ("GPU1", "GPU0"), strict=True):
        argv = args.args[0].copy()
        assert Path(argv[0]) == config.executable.with_name("llama-fit-params" + config.executable.suffix)
        assert "--offline" in argv
        argv.remove("--offline")
        assert dict(zip(argv[1::2], argv[2::2], strict=True)) == {
            "--model": str(preset.model), "--device": expected, "--split-mode": "none", "--fit-print": "on",
            "--n-gpu-layers": "all", "--ctx-size": "4096", "--batch-size": "256", "--ubatch-size": "512",
            "--parallel": "2",
        }


@pytest.mark.parametrize("result", ["Host 100 0 0", "GPU2 1 2 3", "GPU0 1 ? 2", "GPU0 0 0 3", "GPU0 500 0 0",
                                    "GPU0 1 2 3\nGPU1 1 2 3", FileNotFoundError(), TimeoutError()])
def test_insufficient_or_unconfirmed_fit_selects_cpu(config, result, monkeypatch):
    probe = Mock(side_effect=["  GPU0: test (3000 MiB, 2000 MiB free)", result])
    monkeypatch.setattr(model, "_probe", probe)
    assert model.choose_device(config, model.read_preset(config), lambda: False) is None


@pytest.mark.parametrize("listing", [
    "Available devices:\n", "GPU0: no memory data", "GPU0: x (4096 MiB, 1536 MiB free)",
    "GPU0: x (4096 MiB, 5000 MiB free)", "GPU0: x (4096 MiB, 3200 MiB free)\nGPU0: y (4096 MiB, 3400 MiB free)",
    FileNotFoundError(), TimeoutError(),
])
def test_missing_insufficient_or_invalid_device_list_skips_fit(config, listing, monkeypatch):
    probe = Mock(side_effect=[listing])
    monkeypatch.setattr(model, "_probe", probe)
    assert model.choose_device(config, model.read_preset(config), lambda: False) is None
    probe.assert_called_once()


def test_probe_environment_and_cancellation(monkeypatch):
    env = {"LLAMA_ARG_MODEL": "private", "LLAMA_ARG_MODELS_DIR": "other",
           "LLAMA_API_KEY": "key", "LLAMA_ARG_API_KEY_FILE": "secret",
           "MTMD_BACKEND_DEVICE": "GPU2", "HF_TOKEN": "token", "HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "2"}
    assert model.clean_environment(env) == {"HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "2"}
    assert env["LLAMA_API_KEY"] == "key"
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    code = "import os\nprint(os.environ.get('LLAMA_API_KEY'), os.environ['HIP_VISIBLE_DEVICES'])"
    probe = [sys.executable, "-B", "-c", code]
    assert model._probe(probe, lambda: False).strip() == "None 1"
    with pytest.raises(CancelledError):
        model._probe([sys.executable, "-B", "-c", "import time\ntime.sleep(60)"], Mock(side_effect=[False, True]))
