"""Isolated ROCm acceptance matrix for Qwen3.8-27B and the two embedding presets.

.venv/bin/python -B -m tests.model_matrix --llama-install DIR --models-root DIR --cases T01 T06

Select ordinals using --dual and --triple. The historical --main-layers auto
comparison includes T13 through T15, which pin the primary model to fewer layers
in a private copy to leave room for a partial embedding model.
T14 injects a zero-layer estimator reply and T15 simulates a missing tool, then
runs the real estimator again. Other cases use unmodified estimator replies.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
from unittest.mock import patch

import httpx
import psutil

from scripts.process_lock import stop_build_group
from scripts.temporary_workspace import profile_environment, temporary_workspace
from tests import model_presets
from tests.model_trials import _chart
from vastarmorai_mcp_materials import embedding_client as embeddings
from vastarmorai_mcp_materials.retrieval import document_prompts, query_prompt
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.materials_sync import embedding_model, embedding_placement, vision_resources
from vastarmorai_service_manager.materials_sync.embedding_runtime import private_router
from vastarmorai_service_manager.preset import render_preset

CHAT = "Qwen3.8-27B"
QWEN = "Qwen3-VL-Embedding-8B"
GEMMA = "embeddinggemma-2"
MIB = 1024 * 1024
KFD = Path("/sys/class/kfd/kfd")


def emit(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


class Meter:
    """Observe exactly the spawned worker trees and all cards, including masked ones."""

    def __init__(self, pci):
        self.pci = pci
        self.buses = vision_resources.kfd_buses()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.owners = {}
        self.peaks = {}
        self.cpu = {}
        self.stages = {}
        self.phase = "load"
        self.error = None

    def free(self):
        return [int((Path("/sys/bus/pci/devices") / bus / "mem_info_vram_total").read_text()) // MIB
                - (int((Path("/sys/bus/pci/devices") / bus / "mem_info_vram_used").read_text()) + MIB - 1) // MIB
                for bus in self.pci]

    def sample(self):
        free = self.free()
        phase = self.phase
        self.stages[phase] = list(map(min, free, self.stages.get(phase, free)))
        for parent in self.owners.copy().values():
            with suppress(psutil.NoSuchProcess, FileNotFoundError):
                members = [parent, *parent.children(recursive=True)]
                gpu = dict.fromkeys(self.buses.values(), 0)
                for proc in members:
                    for path in (KFD / "proc" / str(proc.pid)).glob("vram_*"):
                        gpu[self.buses[path.name[5:]]] += int(path.read_text())
                if any(count and bus not in self.pci for bus, count in gpu.items()):
                    raise RuntimeError("测试进程使用了掩码之外的显卡")
                values = {"rss": sum(p.memory_info().rss for p in members), **gpu}
                previous = self.peaks.setdefault(parent.pid, {})
                previous.update({k: max(previous.get(k, 0), (v + MIB - 1) // MIB) for k, v in values.items()})
                self.cpu[parent.pid] = round(sum(sum(p.cpu_times()[:2]) for p in members), 2)

    def run(self):
        try:
            while not self.stop.is_set():
                self.sample()
                self.stop.wait(.1)
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        for path in (KFD / "proc").glob("*/vram_*"):
            with suppress(FileNotFoundError):
                if self.buses[path.name[5:]] in self.pci and int(path.read_text()):
                    raise RuntimeError("选定显卡已有 KFD 工作负载，请在空闲时重试")
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop.set()
        self.thread.join()
        if self.error:
            raise self.error


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(proc, client, port, model):
    record = processes.identity(proc.pid)
    limit = time.monotonic() + 180
    while proc.poll() is None and time.monotonic() < limit:
        if processes.listener_ownership("127.0.0.1", port, record, expected_pid=proc.pid) == "owned":
            data = client.get("/models").raise_for_status().json()
            workers = loaded_workers(record, port, data, private=True)
            if workers.keys() == {model}:
                return workers[model]
            if any(row["status"].get("failed") for row in data["data"]):
                break
        time.sleep(.25)
    raise RuntimeError(f"{model} 未能完成预载")


@contextmanager
def server(home, model, argv, key, meter, cache):
    port = int(argv[argv.index("--port") + 1])
    path = home / f"{model}.log"
    start = time.monotonic()
    with path.open("wb") as log, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False,
                                             headers={"Authorization": "Bearer " + key.read_text()}) as client:
        proc = subprocess.Popen(argv, env=dict(os.environ, LLAMA_CACHE=str(cache)), cwd=home,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        worker = None
        try:
            meter.owners[model] = psutil.Process(proc.pid)
            worker = wait_ready(proc, client, port, model)
            lines = path.read_text(errors="replace").splitlines()
            layers = [m[1] for line in lines if (m := re.search(r"offloaded (\d+/\d+) layers", line))]
            buffers = [m.groups() for line in lines if (m := re.search(
                r"(ROCm[0-9]+) model buffer size = +([.0-9]+) MiB", line))]
            projector = [m[1] for line in lines if (m := re.search(r"mtmd_backends: using (\w+) backend", line))]
            if len(layers) != 1 or not projector:
                raise ValueError("无法确认卸载层数或视觉投影设备")
            emit(model=model, startup=round(time.monotonic() - start, 2), layers=layers, free=meter.free(),
                 buffers=buffers, projector=projector)
            yield client, proc, worker, layers[0], projector[0]
        finally:
            meter.owners.pop(model, None)
            # A router may exit before its worker is identifiable or ready.
            stop_build_group(proc, grace=3)
            if worker:
                with suppress(psutil.NoSuchProcess):
                    child = psutil.Process(worker[1])
                    if child.create_time() == worker[2]:
                        child.wait(timeout=5)
            for number in (port, worker[0]) if worker else (port,):
                with socket.socket() as sock:
                    if not sock.connect_ex(("127.0.0.1", number)):
                        raise RuntimeError("测试端口仍在使用")


def generate(client, chart=None):
    content = "请简要解释显卡和显存的区别。"
    if chart:
        url = "data:image/png;base64," + base64.b64encode(chart).decode("ascii")
        content = [{"type": "image_url", "image_url": {"url": url}},
                   {"type": "text", "text": "概括图表中的功率差异。"}]
    payload = dict(model=CHAT, messages=[dict(role="user", content=content)], stream=True,
                   temperature=0, max_tokens=64, ignore_eos=True, cache_prompt=False)
    start = time.monotonic()
    first = None
    timings = None
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            item = json.loads(line[6:])
            delta = item["choices"][0]["delta"]
            if first is None and (delta.get("content") or delta.get("reasoning_content")):
                first = round(1000 * (time.monotonic() - start))
            if "timings" in item:
                timings = item["timings"]
    if first is None or not timings:
        raise RuntimeError("生成未提供首字或有效耗时")
    return {"firstMs": first, "tokSec": round(timings["predicted_per_second"], 2)}


def primary_options(args, target, controlled):
    values = model_presets.options(render_preset(model_presets.reference(CHAT), args.models_root), CHAT)
    for key, value in {"ctx-size": "131072", "parallel": "8", "fit": "on", "n-gpu-layers": "all"}.items():
        if values[key] != value:
            raise ValueError(f"主模型参数不符合验收条件 {key}")
    values["fit-target"] = str(target)
    values["n-gpu-layers"] = str(args.controlled_layers) if controlled else args.main_layers
    return values


def verify_primary_layers(layers: str, requested: str) -> None:
    actual, total = map(int, layers.split("/"))
    if not 0 <= actual <= total or total <= 0:
        raise ValueError("主模型报告的卸载层数无效")
    if requested == "auto":
        return  # The historical comparison permits the engine to reduce offload.
    expected = total if requested == "all" else int(requested)
    if actual != expected or actual <= 0:
        raise ValueError(f"主模型卸载层数不符，要求 {requested}，实际 {layers}")


def preflight(executable, devices, values, free):
    """Avoid allocating all layers if the unadjustable model could crowd out the desktop."""
    build = vision_resources._version(executable, lambda: False)
    estimate = vision_resources._estimate(executable, build, devices, values, lambda: False)
    used = [sum(row[1:]) for row in estimate[:-1]]
    remaining = [size - required for size, required in zip(free, used, strict=True)]
    # The standalone estimate omits the projector, MTP and some runtime buffers.
    # Reserve an extra 2 GiB only in this test to protect the desktop.
    extra = 2048
    target = int(values["fit-target"])
    safe = min(remaining) >= target + extra
    emit(preflight=safe, free=free, estimated=used, remaining=remaining, target=target, testGuard=extra)
    return safe


@contextmanager
def baseline(home, args, target, meter, chart, values):
    ini = home / "models.ini"
    ini.write_text(f"version = 1\n\n[{CHAT}]\n" + "".join(f"{k} = {v}\n" for k, v in values.items()))
    key = home / "main.key"
    key.touch(mode=0o600, exist_ok=False)
    key.write_text(secrets.token_hex(32))
    port = port_number()
    argv = [str(args.exe), "--models-preset", str(ini), "--host", "127.0.0.1", "--port", str(port),
            "--models-max", "3", "--offline", "--no-ui", "--no-ui-mcp-proxy",
            "--metrics", "--verbosity", "4", "--api-key-file", str(key)]
    with server(home, CHAT, argv, key, meter, home / "chat-cache") as (client, proc, worker, layers, _):
        verify_primary_layers(layers, values["n-gpu-layers"])
        props = client.get("/props", params={"model": CHAT}).raise_for_status().json()
        model_presets.verify_props(props, CHAT, values)
        emit(allocatedBytes=vision_resources.allocation(worker, meter.pci))
        meter.phase = "warm"
        text = generate(client)
        vision = generate(client, chart)
        meter.phase = "chat"
        result = generate(client)
        emit(target=target, cards=meter.pci, layers=layers, text=text, vision=vision, chat=result,
             minima=meter.stages, MiB=meter.peaks[proc.pid], cpuSeconds=meter.cpu[proc.pid],
             meetsTarget=min(map(min, meter.stages.values())) >= target)
        yield client


def measure(client, settings, payload):
    start = time.monotonic()
    result = client.post("/v1/embeddings", json=payload).raise_for_status().json()
    elapsed = round(1000 * (time.monotonic() - start))
    vector = result["data"][0]["embedding"]
    norm = math.hypot(*vector)
    expected = 4096 if settings.model == QWEN else 768
    if len(vector) != expected or not math.isfinite(norm) or abs(1 - norm) >= .001:
        raise ValueError(f"原始向量异常 {len(vector)} {norm}")
    return elapsed, vector


def workload(client, chat, settings):
    query = query_prompt("显卡的显存容量是多少？", settings)
    document = next(document_prompts("显卡产品", "这款显卡配备三十二吉字节显存。" * 100, settings))
    query_ms, q = measure(client, settings, embeddings.text_payload(settings, [query]))
    image_ms, _ = measure(client, settings, embeddings.image_payload(settings, embeddings._warmup_png()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(generate, chat)
        doc_ms, d = measure(client, settings, embeddings.text_payload(settings, [document]))
        return dict(queryMs=query_ms, imageMs=image_ms, longMs=doc_ms, inputBytes=len(document.encode()),
                    similarity=round(math.sumprod(q, d), 4), concurrent=pending.result())


def choose(config, preset, home, case):
    """Faults affect this process's estimator calls only. Never change installed files."""
    original = vision_resources._run
    injected = False

    def run(argv, *args, **kwargs):
        nonlocal injected
        if Path(argv[0]).name == "llama-fit-params":
            if case == "T15":
                injected = True
                raise FileNotFoundError("controlled missing estimator")
            if case == "T14" and "--fit-target" in argv:
                injected = True
                return f"-c {preset.options['ctx-size']} -ngl 0"
        return original(argv, *args, **kwargs)

    with patch.object(vision_resources, "_run", run):
        try:
            placement = embedding_placement.choose_device(config, preset, lambda: False,
                                                         main_preset=home / "models.ini", workers={CHAT})
            reason = ""
        except ValueError as exc:
            placement, reason = None, str(exc)
    if case in {"T14", "T15"} and (not injected or placement or not reason):
        raise ValueError("未复现受控 CPU 回退")
    if case in {"T11", "T12", "T13", "T15-recovery"} and not placement:
        raise ValueError(f"{case} 未得到嵌入模型 GPU 正层分配，{reason or '已回退 CPU'}")
    return placement, reason


def verify_embedding_layers(case, layers, projector, placement):
    actual, total = map(int, layers.split("/"))
    expected = (total if placement.layers == -1 else placement.layers) if placement else 0
    if total <= 0 or not 0 <= actual <= total or (placement and actual == 0):
        raise ValueError(f"{case} 嵌入模型报告的卸载层数无效 {layers}")
    if actual != expected or projector != ((placement and placement.projector) or "CPU"):
        raise ValueError(f"{case} 引擎执行的层数或视觉投影与计划不符")
    if case == "T13" and not 0 < actual < total:
        raise ValueError("未复现部分卸载")


def embedding(home, args, chat, meter, name, mode, case):
    path = home / "vastarmorai.json"
    raw = json.loads((model_presets.reference(CHAT).parents[1] / path.name).read_bytes())
    raw["llamaServer"].update(installDirectory=str(args.llama_install.resolve()),
                              modelsRoot=str(args.models_root.resolve()), modelsPreset=str(model_presets.reference(CHAT)))
    raw["embeddingServer"].update(device=mode, modelsPreset=str(model_presets.reference(name)))
    path.write_text(json.dumps(raw))
    config = load_config(path, validate_mcp_files=False)
    preset = embedding_model.read_preset(config)
    tag = case + "-" + name
    meter.phase = tag + "-fit"
    started = time.monotonic()
    placement, reason = choose(config, preset, home, case)
    emit(case=case, model=name, mode=mode, device=placement.label if placement else "CPU",
         reason=reason, fitSeconds=round(time.monotonic() - started, 2))
    port = port_number()
    meter.phase = tag + "-load"
    with private_router(config, preset, port, home, placement) as (argv, key, cache):
        with server(home, name, argv + ["--verbosity", "4"], key, meter, cache) as info:
            client, proc, worker, layers, projector = info
            verify_embedding_layers(case, layers, projector, placement)
            settings = preset.settings(port, "f" * 64, proc.pid, psutil.Process(proc.pid).create_time(), key)
            meter.phase = tag + "-warm"
            settings = embeddings.probe_embeddings(settings, warmup=True)
            if placement:
                vision_resources.allocation(worker, meter.pci)
                placement.check_margin()
            meter.phase = tag + "-run"
            result = workload(client, chat, settings)
            peak = meter.peaks[proc.pid]
            if not placement and any(peak[bus] for bus in meter.pci):
                raise ValueError("纯 CPU 模式出现额外显存占用")
            emit(case=case, model=name, layers=layers, dim=settings.dimensions, **result,
                 minima={k: v for k, v in meter.stages.items() if k.startswith(tag)},
                 MiB=peak, cpuSeconds=meter.cpu[proc.pid])


def group(home, args, mask, target, tests, controlled=False):
    env = embedding_model.clean_environment(dict(os.environ, **profile_environment(home)))
    env.update(TMPDIR=str(home), HIP_VISIBLE_DEVICES=mask, NO_PROXY="127.0.0.1,localhost")
    with patch.dict(os.environ, env, clear=True):
        devices, pci, *_ = vision_resources._cards(args.exe, lambda: False)
        if len(pci) != len(mask.split(",")):
            raise RuntimeError("实际可见显卡数量不符")
        values = primary_options(args, target, controlled)
        emit(cards=pci, mask=mask, target=target, layers=values["n-gpu-layers"], controlled=controlled)
        meter = Meter(pci)
        if values["n-gpu-layers"] == "all" and not preflight(args.exe, devices, values, meter.free()):
            emit(skipped=sorted({case for case, _, _ in tests}), reason="全层加载预估空闲显存不足")
            return False
        chart = _chart()
        with meter, baseline(home, args, target, meter, chart, values) as chat:
            for case, name, mode in tests:
                if name:
                    embedding(home, args, chat, meter, name, mode, case)
                    if case == "T15":
                        embedding(home, args, chat, meter, name, mode, case + "-recovery")
        floor = min(map(min, meter.stages.values()))
        emit(target=target, minimum=floor, meetsTarget=floor >= target, meets2048=floor >= 2048)
        return floor >= target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--dual", default="0,2")
    parser.add_argument("--triple", default="0,1,2")
    parser.add_argument("--triple-target", type=int, choices=(2048, 3072, 4096), default=3072,
                        help="T11、T12 逐卡余量，单位 MiB")
    parser.add_argument("--main-layers", choices=("all", "auto"), default="all",
                        help="默认验证随包 all 预设。auto 仅用于复现历史对照")
    parser.add_argument("--controlled-layers", type=int, default=50, help="T13–T15 受控测试的主模型卸载层数")
    cases = [f"T{i:02d}" for i in range(1, 17)]
    parser.add_argument("--cases", nargs="+", choices=cases)
    args = parser.parse_args()
    historical = {"T13", "T14", "T15"}
    if not args.cases:
        args.cases = [case for case in cases if args.main_layers == "auto" or case not in historical]
    if args.main_layers == "all" and historical.intersection(args.cases):
        parser.error("T13–T15 仅用于 --main-layers auto 历史对照")
    if not 1 <= args.controlled_layers < 66:
        parser.error("--controlled-layers 应为 1 到 65")
    for mask, expected in ((args.dual, 2), (args.triple, 3)):
        tokens = mask.split(",")
        if len(tokens) != expected or len(set(tokens)) != expected or not all(v.isdecimal() for v in tokens):
            parser.error("可见设备需要按场景填入两个或三个不同的 HIP 序号")
    args.exe = args.llama_install.resolve() / "bin/llama-server"
    models = [(None, None), (QWEN, "cpu"), (QWEN, "gpu"), (GEMMA, "cpu"), (GEMMA, "gpu")]
    groups = [(args.dual, 2048, 1, models), (args.dual, 3072, 6, models),
              (args.triple, args.triple_target, 11, models[2::2]), (args.dual, 2048, 13, [(QWEN, "gpu")] * 3),
              (args.dual, 4096, 16, [(QWEN, "gpu"), (GEMMA, "gpu")])]
    passed = True
    for mask, target, start, workloads in groups:
        tests = [(cases[min(i, 15)], name, mode) for i, (name, mode) in enumerate(workloads, start - 1)
                 if cases[min(i, 15)] in args.cases]
        if tests:
            with temporary_workspace(Path(tempfile.gettempdir()), "vastarmorai-matrix-", strict=True) as directory:
                passed &= group(Path(directory), args, mask, target, tests, start == 13)
            emit(cases=sorted({test[0] for test in tests}), cleaned=not Path(directory).exists())
    if not passed:
        raise SystemExit("至少一组未通过全层预检或逐卡余量验收")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
