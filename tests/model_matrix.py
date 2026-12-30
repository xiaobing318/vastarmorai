"""Isolated ROCm acceptance matrix for Qwen3.8-27B and the two embedding presets.

.venv/bin/python -B -m tests.model_matrix --llama-install DIR --models-root DIR --cases T01 T06

Select R9700 ordinals using --dual and --triple. Use --managed separately
for a real two-card supervisor run. T13 through T15 raise the per-card targets
in a private copy after measuring the resident primary on the same two cards.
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
from statistics import median
import subprocess
import tempfile
import threading
import time
from unittest.mock import patch

import httpx
import psutil

from scripts.process_lock import stop_build_group
from scripts.temporary_workspace import temporary_workspace
from tests import model_presets
from tests.model_fit_check import DriftError, check_full
from tests.model_trials import _chart
from vastarmorai_mcp_materials import embedding_client as embeddings
from vastarmorai_mcp_materials.retrieval import document_prompts, query_prompt
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.materials_sync import embedding_model, embedding_placement, vision_resources
from vastarmorai_service_manager.materials_sync.embedding_runtime import private_router

CHAT = "Qwen3.8-27B"
QWEN = "Qwen3-VL-Embedding-8B"
GEMMA = "embeddinggemma-2"
MIB = 1024 * 1024
KFD = Path("/sys/class/kfd/kfd")
ROUNDS = 5
CONTROLLED = {"T13", "T14", "T15"}
GPU_REQUIRED = {"T03", "T05", "T08", "T10", "T11", "T12", "T13", "T15-recovery", "T16"}


def emit(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def meets_target(stages, targets):
    return bool(stages) and all(free >= target for row in stages.values()
                                for free, target in zip(row, targets, strict=True))


class Meter:
    """Observe exactly the spawned worker trees and all cards, including masked ones."""

    def __init__(self, pci, targets):
        self.targets = targets
        self.pci = pci
        self.buses = vision_resources.kfd_buses()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.lock = threading.Lock()
        self.owners = {}
        self.peaks = {}
        self.cpu = {}
        self.stages = {}
        self.phase = "load"
        self.error = None

    def _read_free(self):
        return tuple((int((Path("/sys/bus/pci/devices") / bus / "mem_info_vram_total").read_text())
                      - int((Path("/sys/bus/pci/devices") / bus / "mem_info_vram_used").read_text())) // MIB
                     for bus in self.pci)

    def free(self):
        # Include synchronous observations in the same minima as periodic ones.
        with self.lock:
            return self.sample()

    def observe(self, record):
        supervisor = psutil.Process(record["pid"])
        if supervisor.create_time() != record["createTime"]:
            raise RuntimeError("受管服务所属进程已更换")
        with self.lock:
            self.owners["supervisor"] = supervisor
            self.sample()

    def stage(self, phase):
        # Cover even a stage shorter than one sample interval.
        with self.lock:
            self.sample()
            self.phase = phase
            self.sample()

    def snapshot(self, pid, phases):
        with self.lock:
            self.sample()
            stages = {name: self.stages[name] for name in phases}
            return dict(minima=stages, MiB=self.peaks[pid].copy(), cpuSeconds=self.cpu[pid])

    def sample(self):
        free = self._read_free()
        phase = self.phase
        self.stages[phase] = list(map(min, free, self.stages.get(phase, free)))
        for parent in self.owners.values():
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
        return free

    def run(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    self.sample()
                self.stop.wait(.1)
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        if not set(self.pci) <= set(self.buses.values()):
            raise RuntimeError("无法核对全部选定设备的 KFD 身份")
        for path in (KFD / "proc").glob("*/vram_*"):
            with suppress(FileNotFoundError):
                if self.buses[path.name[5:]] in self.pci and int(path.read_text()):
                    raise RuntimeError("选定显卡已有 KFD 工作负载，请在空闲时重试")
        # The offline estimator runs alongside the routers, outside their trees.
        self.owners["matrix"] = psutil.Process()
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
def server(home, model, argv, key, meter, cache, placement=None):
    port = int(argv[argv.index("--port") + 1])
    path = home / f"{model}.log"
    start = time.monotonic()
    with path.open("wb") as log, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False,
                                             headers={"Authorization": "Bearer " + key.read_text()}) as client:
        if placement:
            embedding_placement.check_launch(placement)
        proc = subprocess.Popen(argv, env=dict(os.environ, LLAMA_CACHE=str(cache)), cwd=home,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        worker = None
        try:
            with meter.lock:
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
            yield client, proc, worker, layers[0], projector[0], buffers
        finally:
            with meter.lock:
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


def generate(client, chart=None, *, streaming=None):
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
                if streaming:
                    streaming.set()
            if "timings" in item:
                timings = item["timings"]
    if first is None or not timings:
        raise RuntimeError("生成未提供首字或有效耗时")
    return {"firstMs": first, "tokSec": round(timings["predicted_per_second"], 2)}


def primary_options(args, target):
    values = model_presets.expected(model_presets.reference(CHAT), args.models_root, CHAT)
    for key, value in {"ctx-size": "131072", "parallel": "8", "fit": "on", "n-gpu-layers": "auto",
                       "fit-target": "2048", "split-mode": "layer"}.items():
        if values[key] != value:
            raise ValueError(f"主模型参数不符合验收条件 {key}")
    if target is not None:
        values["fit-target"] = target
    if args.main_layers == "all":
        values["n-gpu-layers"] = "all"
    return values


def verify_primary_layers(layers: str, requested: str) -> None:
    actual, total = map(int, layers.split("/"))
    if not 0 < actual <= total:
        raise ValueError("主模型报告的卸载层数无效")
    if requested == "auto":
        return
    expected = total if requested == "all" else int(requested)
    if actual != expected or actual <= 0:
        raise ValueError(f"主模型卸载层数不符，要求 {requested}，实际 {layers}")


def verify_worker(worker, values):
    _, pid, created = worker
    process = psutil.Process(pid)
    if process.create_time() != created:
        raise ValueError("模型子进程已更换")
    model_presets.verify_args(process.cmdline(), values)
    if not process.is_running():
        raise ValueError("核验参数时模型进程已退出")


def verify_allocation(buffers, projector, usage, placement=None):
    visible = {f"ROCm{i}" for i, size in enumerate(usage) if size > 0}
    models = {card for card, size in buffers if float(size) > 0}
    if not models or not models <= visible or (projector != "CPU" and projector not in visible):
        raise ValueError("模型缓冲或视觉投影与 KFD 分配不符")
    if placement:
        weighted = {card for card, part in zip(placement.devices, placement.split, strict=True) if part}
        if not models <= weighted or not weighted <= visible:
            raise ValueError("模型所在显卡与计划切分不符")


def preflight(executable, devices, values, free):
    """Avoid allocating all layers if the unadjustable model could crowd out the desktop."""
    build = vision_resources._version(executable, lambda: False)
    estimate = vision_resources._estimate(executable, build, devices, values, lambda: False)
    used = [sum(row[1:]) for row in estimate[:-1]]
    remaining = [size - required for size, required in zip(free, used, strict=True)]
    # The standalone estimate omits the projector, MTP and some runtime buffers.
    # Reserve an extra 2 GiB only in this test to protect the desktop.
    extra = 2048
    target = vision_resources.fit_targets(values["fit-target"], len(devices))
    safe = all(room >= margin + extra for room, margin in zip(remaining, target, strict=True))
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
    with server(home, CHAT, argv, key, meter, home / "chat-cache") as info:
        client, proc, worker, layers, projector, buffers = info
        verify_primary_layers(layers, values["n-gpu-layers"])
        verify_worker(worker, values)
        props = client.get("/props", params={"model": CHAT}).raise_for_status().json()
        model_presets.verify_props(props, CHAT, values)
        usage = vision_resources.allocation(worker, meter.pci)
        verify_allocation(buffers, projector, usage)
        emit(allocatedBytes=usage)
        meter.stage("warm")
        text = generate(client)
        vision = generate(client, chart)
        meter.stage("chat")
        result = medians([generate(client) for _ in range(ROUNDS)])
        sample = meter.snapshot(proc.pid, ("load", "warm", "chat"))
        emit(target=target, cards=meter.pci, layers=layers, text=text, vision=vision, chat=result,
             **sample, rounds=ROUNDS, meetsTarget=meets_target(sample["minima"], target))
        if not meets_target(sample["minima"], target):
            raise RuntimeError("主模型独立运行低于逐卡预留目标")
        yield client


def medians(rows):
    return {key: median(row[key] for row in rows) for key in rows[0]}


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
    streaming = threading.Event()

    def concurrent_chat():
        try:
            result = generate(chat, streaming=streaming)
            return result, time.monotonic_ns()
        finally:
            streaming.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(concurrent_chat)
        if not streaming.wait(90):
            raise TimeoutError("并发聊天未开始输出")
        payload = embeddings.text_payload(settings, [document])
        start = time.monotonic_ns()
        doc_ms, d = measure(client, settings, payload)
        end = time.monotonic_ns()
        concurrent, finished = pending.result()
        overlap = min(end, finished) - start
        if overlap <= 0:
            raise RuntimeError("长文嵌入与聊天请求没有交叠")
        return dict(queryMs=query_ms, imageMs=image_ms, longMs=doc_ms, inputBytes=len(document.encode()),
                    similarity=round(math.sumprod(q, d), 4), overlapMs=overlap / 1e6, **concurrent)


class NoPartialFit(RuntimeError):
    """The controlled setup did not exercise a partial offload."""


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
            if case == "T13":
                if isinstance(exc, embedding_placement.NoOffload):
                    raise NoPartialFit(f"受限场景没有安全正层，{exc}") from exc
                raise
            if injected and case == "T14" and not isinstance(exc, embedding_placement.NoOffload):
                raise
            if injected and case == "T15" and not isinstance(exc.__cause__, FileNotFoundError):
                raise
            placement, reason = None, str(exc)
    if case in {"T14", "T15"} and (not injected or placement or not reason):
        raise ValueError("未复现受控 CPU 回退")
    if case in GPU_REQUIRED and not placement:
        raise ValueError(f"{case} 未得到嵌入模型 GPU 正层分配，{reason or '已回退 CPU'}")
    return placement, reason


def verify_plan(mode, placement, rendered, values):
    if mode == "cpu" and placement is not None:
        raise ValueError("显式 CPU 模式不允许 GPU 分配")
    model_presets.verify_placement(rendered, values, mode)
    if placement and rendered != values | placement.ini_options():
        raise ValueError("受管参数与固定分层计划不符")
    if not placement and rendered["device"] != "none":
        raise ValueError("CPU 方案的受管参数启用了 GPU")


def verify_embedding_layers(case, layers, projector, placement, full_possible=False):
    actual, total = map(int, layers.split("/"))
    expected = (total if placement.layers == -1 else placement.layers) if placement else 0
    if total <= 0 or not 0 <= actual <= total or ((placement or case in GPU_REQUIRED) and actual == 0):
        raise ValueError(f"{case} 嵌入模型报告的卸载层数无效 {layers}")
    if actual != expected or projector != ((placement and placement.projector) or "CPU"):
        raise ValueError(f"{case} 引擎执行的层数或视觉投影与计划不符")
    if case == "T13" and not 0 < actual < total:
        raise NoPartialFit("未复现部分卸载")
    if full_possible and actual < total:
        raise ValueError(f"{case} 独立复算可全层装载，实际仅卸载 {layers}")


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
    phases = [tag + "-" + stage for stage in ("fit", "load", "warm", "run")]
    meter.stage(phases[0])
    before = meter.free()
    started = time.monotonic()
    placement, reason = choose(config, preset, home, case)
    after = meter.free()
    emit(case=case, model=name, mode=mode, device=placement.label if placement else "CPU",
         split=placement.split if placement else (), before=before, after=after,
         reason=reason, fitSeconds=round(time.monotonic() - started, 2))
    full_possible = False
    if placement:
        if placement.pci != meter.pci or placement.targets != meter.targets:
            raise ValueError("拟合使用的显卡或显存目标与主模型不符")
        if len(meter.pci) == 2 and placement.layers > 0 and case not in CONTROLLED | {"T15-recovery"}:
            full_possible = check_full(config, preset, placement, before, after)
    port = port_number()
    meter.stage(phases[1])
    with private_router(config, preset, port, home, placement) as (argv, key, cache):
        rendered = model_presets.options((home / "materials-embedding.ini").read_text(), name)
        values = model_presets.expected(model_presets.reference(name), args.models_root.resolve(), name)
        verify_plan(mode, placement, rendered, values)
        with server(home, name, argv + ["--verbosity", "4"], key, meter, cache, placement) as info:
            client, proc, worker, layers, projector, buffers = info
            verify_embedding_layers(case, layers, projector, placement, full_possible)
            verify_worker(worker, rendered)
            settings = preset.settings(port, "f" * 64, proc.pid, psutil.Process(proc.pid).create_time(), key)
            meter.stage(phases[2])
            if placement:
                placement.check_margin("加载后")
            warmup = (lambda: placement.check_margin("预热前")) if placement else None
            settings = embeddings.probe_embeddings(settings, warmup=True, before_warmup=warmup)
            if placement:
                usage = vision_resources.allocation(worker, meter.pci)
                verify_allocation(buffers, projector, usage, placement)
                placement.check_margin()
            elif any(float(size) for _, size in buffers):
                raise ValueError("CPU 方案出现 GPU 模型缓冲")
            meter.stage(phases[3])
            rounds = 1 if case in {"T14", "T15"} else ROUNDS
            result = medians([workload(client, chat, settings) for _ in range(rounds)])
            sample = meter.snapshot(proc.pid, phases)
            if not placement and any(sample["MiB"][bus] for bus in meter.pci):
                raise ValueError("纯 CPU 模式出现额外显存占用")
            emit(case=case, model=name, layers=layers, dim=settings.dimensions, rounds=rounds, **result, **sample)


@contextmanager
def hardware(args, mask, expected=None):
    with temporary_workspace(Path(tempfile.gettempdir()), "vastarmorai-matrix-", strict=True) as directory:
        home = Path(directory)
        env = embedding_model.clean_environment(model_presets.environment(home / "profile"))
        for key in embedding_placement._VISIBILITY:
            env.pop(key, None)
        env.update(TMPDIR=directory, HIP_VISIBLE_DEVICES=mask, NO_PROXY="127.0.0.1,localhost",
                   VASTARMORAI_HOME=str(home / "user"), PYTHONDONTWRITEBYTECODE="1")
        with patch.dict(os.environ, env, clear=True):
            devices, pci, *_ = vision_resources._cards(args.exe, lambda: False)
            if len(pci) != len(mask.split(",")) or (expected is not None and pci != expected):
                raise RuntimeError("实际可见显卡数量、顺序或身份不符")
            listing = vision_resources._run([str(args.exe), "--list-devices"], lambda: False)
            cards = re.findall(r"^\s*(ROCm[0-9]+): .*\bR9700\b", listing, re.MULTILINE)
            if tuple(cards) != devices:
                raise RuntimeError("验收必须使用指定数量的 R9700")
            emit(cards=pci, mask=mask, devices=devices)
            yield home, devices, pci
    emit(cleaned=not home.exists())


def constrained(free):
    return ",".join(str(max(2048, size - 3072)) for size in free)


def group(args, mask, target, tests, expected=None):
    with hardware(args, mask, expected) as (home, devices, pci):
        values = primary_options(args, target)
        targets = vision_resources.fit_targets(values["fit-target"], len(devices))
        emit(cases=[case for case, _, _ in tests], target=targets, layers=values["n-gpu-layers"])
        meter = Meter(pci, targets)
        if values["n-gpu-layers"] == "all" and not preflight(args.exe, devices, values, meter.free()):
            raise RuntimeError("全层加载预估空闲显存不足，预检未通过")
        try:
            with meter, baseline(home, args, targets, meter, _chart(), values) as chat:
                free = meter.free()
                for case, name, mode in tests:
                    if name:
                        try:
                            embedding(home, args, chat, meter, name, mode, case)
                        except NoPartialFit as exc:
                            exc.free = free
                            raise
                        if case == "T15":
                            embedding(home, args, chat, meter, name, mode, case + "-recovery")
        finally:
            # Never mask a measured shortfall with a later drift or pressure retry.
            if meter.stages:
                passed = meets_target(meter.stages, targets)
                minimum = tuple(map(min, zip(*meter.stages.values(), strict=True)))
                emit(target=targets, minimum=minimum, meetsTarget=passed, sampleMs=100)
                if not passed:
                    raise RuntimeError("测试阶段逐卡最低空闲显存不足")
        return pci, free


def run_group(args, mask, target, tests):
    if any(case in CONTROLLED for case, _, _ in tests):
        # Always prove the partial path on this exact pair before injecting faults.
        pci, free = group(args, mask, None, [])
        if tests[0][0] != "T13":
            tests = [("T13", QWEN, "gpu"), *tests]
        try:
            group(args, mask, constrained(free), tests, pci)
        except NoPartialFit as exc:
            emit(retry=str(exc), free=exc.free)
            group(args, mask, constrained(exc.free), tests, pci)
    else:
        try:
            group(args, mask, target, tests)
        except DriftError as exc:
            emit(retry=str(exc), cards=exc.pci)
            group(args, mask, target, tests, exc.pci)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--dual", default="0,1")
    parser.add_argument("--triple", default="0,1,2")
    parser.add_argument("--triple-target", type=int, choices=(2048, 3072, 4096), default=3072,
                        help="T11、T12 逐卡余量，单位 MiB")
    parser.add_argument("--main-layers", choices=("all", "auto"), default="auto",
                        help="默认按随包 auto 运行，all 仅用于全层对照")
    cases = [f"T{i:02d}" for i in range(1, 17)]
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--cases", nargs="+", choices=cases)
    select.add_argument("--managed", action="store_true", help="单独验证真实监管器和双卡嵌入服务")
    args = parser.parse_args()
    args.exe = args.llama_install.resolve() / "bin/llama-server"
    for mask, expected in ((args.dual, 2), (args.triple, 3)):
        tokens = mask.split(",")
        if (len(tokens) != expected or not all(re.fullmatch(r"0|[1-9][0-9]*", v) for v in tokens)
                or len(set(tokens)) != expected):
            parser.error("可见设备需要按场景填入两个或三个不同的 HIP 序号")
    if args.managed:
        if args.main_layers != "auto":
            parser.error("监管器验收须使用随包 auto")
        from tests import model_managed
        with hardware(args, args.dual) as (_, _, pci):
            with Meter(pci, (2048, 2048)) as meter:
                model_managed.run(args.llama_install.resolve(), args.models_root.resolve(), pci, observe=meter.observe)
            emit(managedMinima=meter.stages, target=meter.targets, sampleMs=100)
            if not meets_target(meter.stages, meter.targets):
                raise RuntimeError("监管器验收逐卡余量未达标")
        return
    chosen = set(args.cases or cases)
    if args.main_layers == "all":
        if args.cases and CONTROLLED & chosen:
            parser.error("T13–T15 需要使用随包 auto")
        chosen -= CONTROLLED
    models = [(None, None), (QWEN, "cpu"), (QWEN, "gpu"), (GEMMA, "cpu"), (GEMMA, "gpu")]
    groups = [(args.dual, None, 1, models), (args.dual, "3072", 6, models),
              (args.triple, str(args.triple_target), 11, models[2::2]),
              (args.dual, None, 13, [(QWEN, "gpu")] * 3), (args.dual, "4096", 16, models[2::2])]
    for mask, target, start, workloads in groups:
        tests = [(cases[min(i, 15)], name, mode) for i, (name, mode) in enumerate(workloads, start - 1)
                 if cases[min(i, 15)] in chosen]
        if tests:
            run_group(args, mask, target, tests)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
