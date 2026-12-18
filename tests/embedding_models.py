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
import math
import struct
import time
import wave
from collections import deque
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
import psutil

from scripts.temporary_workspace import temporary_workspace
from tests.frozen_smoke import PROJECT, deployment_ports, isolated_environment
from vastarmorai_service_manager import processes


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


def exercise(client: httpx.Client, model: str, pid: int) -> dict:
    vectors = {}
    trace = {}
    for name, data in samples().items():
        reply = client.post("/v1/embeddings", json={"model": model, "input": data})
        if not reply.is_success:
            raise RuntimeError(f"{name} failed {reply.status_code}: {reply.text[:300]}")
        body = reply.json()
        vector = body["data"][0]["embedding"]
        if len(vector) != 768 or not all(math.isfinite(value) for value in vector):
            raise ValueError(f"Invalid {name} vector")
        norm = math.hypot(*vector)
        if abs(norm - 1) > 0.001:
            raise ValueError(f"Invalid {name} norm {norm}")
        vectors[name] = vector
        trace[name] = {"norm": norm, "tokens": body["usage"]["prompt_tokens"], "vramMiB": vram_mib(pid)}
    similarity = max(math.sumprod(a, b) for a, b in itertools.combinations(vectors.values(), 2))
    if similarity >= 0.99999:
        raise ValueError(f"Collapsed embeddings for {model}")
    return {"model": model, "maxSimilarity": similarity, "samples": trace}


def probe(server: Path, models: Path, preset: Path, count: int, candidate: bool, *,
          baseline_q8: bool = False, callback: Callable[[httpx.Client, str, int], dict] = exercise) -> dict:
    if candidate and baseline_q8:
        raise ValueError("Select one weight pair")
    with temporary_workspace(PROJECT / "build", "embedding-smoke-") as work:
        root = Path(work)
        env = isolated_environment(root / "user")
        for name in list(env):
            if name.upper().startswith("LLAMA_ARG_") or name.upper() in {
                "LLAMA_API_KEY", "LLAMA_API_KEY_FILE", "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES", "MTMD_BACKEND_DEVICE",
            }:
                del env[name]
        env.update(TMPDIR=work, TEMP=work, TMP=work, HIP_VISIBLE_DEVICES=",".join(map(str, range(count))))
        if candidate or baseline_q8:
            contents = preset.read_text(encoding="utf-8")
            for q8, f16 in (("mmproj-embeddinggemma-2-Q8_0.gguf", "mmproj-F16.gguf"),
                            ("embeddinggemma-2-Q8_0.gguf", "embeddinggemma-2-F16.gguf")):
                old, new = (q8, f16) if candidate else (f16, q8)
                contents = contents.replace("/" + old, "/" + new)
                weight = models / "embeddinggemma-2" / new
                if "embeddinggemma-2/" + new not in contents or not weight.is_file():
                    raise ValueError(f"Missing weight {weight} for {preset}")
            preset = root / preset.name
            preset.write_text(contents, encoding="utf-8")
        port = deployment_ports(1).start
        args = [str(server), "--models-preset", str(preset), "--host", "127.0.0.1", "--port", str(port),
                "-dev", ",".join(f"ROCm{i}" for i in range(count)), "-ts", ",".join(["1"] * count)]
        log = deque(maxlen=50)
        with closing(processes.WindowsJob()) as job, httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False
        ) as client:
            child = processes.spawn_owned(args, name="llama", cwd=models, env=env, job=job,
                                          on_created=lambda _: None, on_output=lambda _, line: log.append(line))
            try:
                deadline = time.monotonic() + 90
                while child.process.poll() is None and time.monotonic() < deadline:
                    try:
                        ready = client.get("/health", timeout=2).is_success
                    except httpx.TransportError:
                        ready = False
                    if ready:
                        if processes.listener_ownership("127.0.0.1", port, child.record) != "owned":
                            raise RuntimeError("Cannot verify server ownership")
                        return callback(client, preset.stem, child.process.pid)
                    time.sleep(0.2)
                raise RuntimeError(f"{preset.stem} did not start")
            except Exception:
                print("\n".join(log.copy())[-4000:])
                raise
            finally:
                if not processes.terminate_owned(child.record):
                    raise RuntimeError("Model worker did not exit")
                child.join_output()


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
        if any(len(sample["vramMiB"]) != count for sample in result["samples"].values()):
            raise RuntimeError(f"Expected {count} active ROCm devices for {preset.stem}: {result}")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
