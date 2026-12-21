"""Exercise all four EmbeddingGemma presets against an installed Linux ROCm llama-server.

python -B -m tests.embedding_models --llama-install DIR --models-root DIR
Use --candidate-f16 or --baseline-q8 to test a weight pair without changing live presets.
"""
from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import secrets
import threading
import math
import struct
import wave
from collections import deque
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import psutil

from scripts.temporary_workspace import temporary_workspace
from tests.frozen_smoke import PROJECT, deployment_ports, isolated_environment
from vastarmorai_mcp_materials import retrieval
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import probe_embeddings, router_request
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.config import load_config, resolve_path
from vastarmorai_service_manager.materials_sync import embedding_model, embedding_runtime


def samples() -> dict:
    photos = PROJECT / "src/vastarmorai-materials/Products/_assets/images"
    photo = min(photos.glob("*.jpg"), key=lambda p: p.stat().st_size)
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(struct.pack("<16000h", *(int(5000 * math.sin(i * math.tau * 440 / 16000))
                                                for i in range(16000))))
    return {
        "query": "task: search result | query: 瀚铠显卡保修多久？",
        "document": "title: 驱动下载 | text: 选择与操作系统匹配的显卡驱动。",
        "image": {"content": [{"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(photo.read_bytes()).decode()}}]},
        "audio": {"content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(stream.getvalue()).decode(), "format": "wav"}}]},
    }


def vram_mib(pid: int) -> dict[str, float]:
    """Read only this router and its model workers, keyed by KFD GPU ID."""
    router = psutil.Process(pid)
    usage: dict[str, int] = {}
    for proc in [router, *router.children(recursive=True)]:
        for file in Path(f"/sys/class/kfd/kfd/proc/{proc.pid}").glob("vram_*"):
            card = file.name.removeprefix("vram_")
            usage[card] = usage.get(card, 0) + int(file.read_text())
    return {card: round(size / 2**20, 1) for card, size in usage.items() if size}


def exercise(settings: EmbeddingSettings) -> dict:
    vectors = {}
    trace = {}
    for name, data in samples().items():
        body = router_request(settings, "POST", "/v1/embeddings",
                              {"model": settings.model, "input": data}, timeout=60)
        raw = body["data"][0]["embedding"]
        vector = retrieval.checked_vector(raw, settings.dimensions)
        norm = math.hypot(*vector)
        vectors[name] = vector
        trace[name] = {"rawNorm": math.hypot(*raw), "norm": norm,
                       "tokens": body["usage"]["prompt_tokens"], "vramMiB": vram_mib(settings.pid)}
    similarity = max(math.sumprod(a, b) for a, b in itertools.combinations(vectors.values(), 2))
    if similarity >= 0.99999:
        raise ValueError(f"Collapsed embeddings for {settings.model}")
    return {"model": settings.model, "dimensions": settings.dimensions, "maxSimilarity": similarity, "samples": trace}


def weight_pair(root: Path, models: Path, preset: Path, candidate: bool) -> Path:
    """Select one historical comparison pair without editing the deployment preset."""
    contents = preset.read_text(encoding="utf-8")
    for q8, f16 in (("mmproj-embeddinggemma-2-Q8_0.gguf", "mmproj-F16.gguf"),
                    ("embeddinggemma-2-Q8_0.gguf", "embeddinggemma-2-F16.gguf")):
        old, new = (q8, f16) if candidate else (f16, q8)
        contents = contents.replace("/" + old, "/" + new)
        weight = models / "embeddinggemma-2" / new
        if "embeddinggemma-2/" + new not in contents or not weight.is_file():
            raise ValueError(f"Missing weight {weight} for {preset}")
    copy = root / preset.name
    copy.write_text(contents, encoding="utf-8")
    return copy


def run_router(args: list[str], cwd: Path, env: dict[str, str], port: int, model: str, key: Path,
               callback: Callable[[EmbeddingSettings], dict], **options) -> dict:
    log = deque(maxlen=50)
    with closing(processes.WindowsJob()) as job:
        child = processes.spawn_owned(args, name="embedding", cwd=cwd, env=env, job=job,
                                      on_created=lambda _: None, on_output=lambda _, line: log.append(line))
        try:
            settings = EmbeddingSettings(port=port, pid=child.record["pid"], started=child.record["createTime"],
                                         model=model, api_key_file=str(key), **options)
            worker = embedding_runtime._wait_ready(child, settings, threading.Event(), 90)
            result = callback(probe_embeddings(settings))
            if embedding_runtime._resident(child, settings) != worker:
                raise RuntimeError("Model worker changed during the benchmark")
            return result
        except Exception:
            print("\n".join(log.copy())[-4000:])
            raise
        finally:
            if not processes.terminate_owned(child.record):
                raise RuntimeError("Model worker did not exit")
            child.join_output()


def benchmark_model(config_path: Path, callback: Callable[[EmbeddingSettings], dict], *,
                    install: Path | None = None, models: Path | None = None, quant: str | None = None) -> dict:
    """Use the deployment parser, private router and probe for the retrieval comparison."""
    with temporary_workspace(PROJECT / "build", "embedding-smoke-") as work:
        root = Path(work)
        env = embedding_model.clean_environment(isolated_environment(root / "user"))
        env.update(TMPDIR=work, TEMP=work, TMP=work)
        config = load_config(config_path, validate_files=False, validate_mcp_files=False)
        options = config.raw["embeddingServer"]
        if models and install:
            config = replace(config, executable=install.resolve() / "bin" / config.executable.name,
                             models_root=models.resolve(),
                             embedding_models_dir=resolve_path(options["modelsDirectory"], models.resolve()))
        if quant:
            copy = weight_pair(root, config.models_root, config.embedding_preset, quant == "F16")
            config = replace(config, embedding_preset=copy)
        preset = embedding_model.read_preset(config)
        digest = embedding_model.fingerprint(config, preset, lambda: False)
        device = embedding_model.choose_device(config, preset, lambda: False)
        port = deployment_ports(1).start
        print(json.dumps({"model": preset.name, "device": device or "CPU", "digest": digest}), flush=True)
        with embedding_runtime.private_router(config, preset, port, root, device) as (args, key, cache):
            env["LLAMA_CACHE"] = str(cache)
            return run_router(args, config.executable.parent, env, port, preset.name, key, callback,
                              digest=digest, query_template=options["queryTemplate"],
                              document_template=options["documentTemplate"], min_similarity=options["minSimilarity"],
                              input_bytes=min(options["inputBytes"], preset.input_bytes_limit))


def probe(server: Path, models: Path, preset: Path, count: int, candidate: bool, *,
          baseline_q8: bool = False) -> dict:
    """Exercise the historical multimodal and multi-device presets separately."""
    with temporary_workspace(PROJECT / "build", "embedding-smoke-") as work:
        root = Path(work)
        env = embedding_model.clean_environment(isolated_environment(root / "user"))
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("ROCR_VISIBLE_DEVICES", None)
        env.update(TMPDIR=work, TEMP=work, TMP=work, HIP_VISIBLE_DEVICES=",".join(map(str, range(count))),
                   LLAMA_CACHE=str(root / "embedding-cache"))
        if candidate or baseline_q8:
            preset = weight_pair(root, models, preset, candidate)
        port = deployment_ports(1).start
        key = root / f"materials-embedding-{secrets.token_hex(8)}.key"
        key.touch(mode=0o600, exist_ok=False)
        key.write_text(secrets.token_hex(32), encoding="ascii")
        args = [str(server), "--models-preset", str(preset), "--host", "127.0.0.1", "--port", str(port),
                "--api-key-file", str(key), "--offline", "--no-ui", "--no-ui-mcp-proxy",
                "-dev", ",".join(f"ROCm{i}" for i in range(count)), "-ts", ",".join(["1"] * count)]
        return run_router(args, models, env, port, preset.stem, key, exercise,
                          digest=retrieval.prompt_digest(preset.read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--max-devices", type=int, choices=(1, 2, 3), default=3,
                        help="Run presets requiring up to this many ROCm devices (default: 3)")
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--candidate-f16", action="store_true")
    pair.add_argument("--baseline-q8", action="store_true")
    args = parser.parse_args()
    server = args.llama_install.resolve() / "bin/llama-server"
    models = args.models_root.resolve()
    presets = [(PROJECT / "configure/embeddinggemma-2.ini", 1)]
    for count, label in enumerate(["OneCard", "TwoCards", "ThreeCards"], 1):
        if count > args.max_devices:
            break
        presets.append((models / f"configure/embeddinggemma-2-{label}-32GB.ini", count))
    for preset, count in presets:
        result = probe(server, models, preset, count, args.candidate_f16, baseline_q8=args.baseline_q8)
        if preset == presets[0][0] and (result["dimensions"] != 768 or any(
                not math.isclose(sample["rawNorm"], 1.0, abs_tol=1e-3) for sample in result["samples"].values())):
            raise RuntimeError(f"Unexpected dimensions or raw L2 norm for the bundled preset: {result}")
        if any(len(sample["vramMiB"]) != count for sample in result["samples"].values()):
            raise RuntimeError(f"Expected {count} active ROCm devices for {preset.stem}: {result}")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
