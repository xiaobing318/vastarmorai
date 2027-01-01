"""Static ROCm identity and nonblocking samples for the idle vision scheduler.

Only the initial profile launches children. Keep HIP and the estimate tool out of
the supervisor, and never interpret a fitted command as a launch configuration.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import psutil
from vastarmorai_mcp_runtime.paths import checked_path

from ..config import LauncherConfig
from ..preset import MODEL_PATH_KEYS, PRESET_LINE
from ..resource_capability import external_config
from . import embedding_model, vision_model

_PCI = Path("/sys/bus/pci/devices")
_KFD = Path("/sys/class/kfd/kfd")
_CPU = Path("/sys/devices/system/cpu")
_CGROUP = Path("/sys/fs/cgroup")
_MEMBERSHIP = Path("/proc/self/cgroup")
_PCI_ID = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
_VERSION = re.compile(r"^version: ([a-zA-Z0-9.+_-]+ \(build [0-9]+, commit [0-9a-f]{7,40}\))$", re.M)
_CAPACITY = ("ctx-size", "parallel", "batch-size", "ubatch-size")
_MIB = 1024 * 1024
_TIMEOUT = 10
_OUTPUT_LIMIT = 64 * 1024
type Estimate = tuple[tuple[str, int, int, int], ...]


@dataclass(frozen=True, slots=True)
class Profile:
    """Card tuples are in llama's device order. Only fit_mib uses MiB."""

    fingerprint: str
    build: str
    driver: str
    devices: tuple[str, ...]
    pci: tuple[str, ...]
    vram_total: tuple[int, ...]
    ctx_size: int
    parallel: int
    kv_unified: bool
    fit_mib: Estimate = ()
    card_fingerprint: str = ""
    reserve: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class WorkerUsage:
    """Only the verified llama worker's counters can teach the next batch its cost."""
    vram: tuple[int, ...]
    rss: int
    cpu_seconds: float


@dataclass(frozen=True, slots=True)
class Sample:
    sampled_ns: int
    vram_free: tuple[int, ...]
    ram_free: int
    cpu_cores: float
    cpu_free: float
    worker: WorkerUsage | None = None
    worker_cores: float = 0.0
    pool_cores: int = 0
    pool_free: float = 0.0

    def pool_room(self, cost: float, *, idle_singleton=False, accounted=0.0) -> bool:
        # The extra core for system work is reserved in the host budget.
        # No other model may lend this pool cores outside its verified mask.
        return (not self.pool_cores
                or self.pool_free >= 1 and self.pool_free + min(cost, accounted) >= max(1, cost)
                or idle_singleton and self.pool_free >= .75 * self.pool_cores)


def cpu_room(sample: Sample, cost: float, *, idle_singleton=False, accounted=0.0, pool_accounted=0.0,
             pool_cost=None) -> bool:
    """Retain one core. A logical-thread peak can exceed the physical core count.

    Only a single idle retry may use the live headroom in that case. Every
    concurrent or shared grant must still fit the full estimate.
    """
    return (sample.pool_room(cost if pool_cost is None else pool_cost,
                             idle_singleton=idle_singleton, accounted=pool_accounted)
            and (sample.cpu_free >= 1 and sample.cpu_free + min(cost, accounted) >= 1 + max(1, cost)
                 or idle_singleton and sample.cpu_free >= max(2, .75 * sample.cpu_cores)))


class WorkerPeak:
    """Measure the resident process only. The host's free counters include unrelated jobs."""

    def __init__(self, sample: Sample):
        self.sample = self.previous = sample
        self.vram = [0] * len(sample.vram_free)
        self.ram = 0
        self.cpu = 0.0
        self.pool_accounted = 0.0
        self._active_sample = None

    def account_pool(self, sample: Sample | None, active: bool):
        """Only a continuous background interval on this batch can explain local CPU use."""
        previous = self._active_sample
        self.pool_accounted = 0.0
        self._active_sample = sample if active and sample and sample.pool_cores and sample.worker else None
        if (previous and self._active_sample and previous is self.previous
                and 0 < sample.sampled_ns - previous.sampled_ns < 1_000_000_000):
            self.pool_accounted = min(sample.worker_cores, sample.pool_cores - sample.pool_free)

    def observe_worker(self, sample: Sample) -> None:
        before, latest = getattr(self.sample, "worker", None), getattr(sample, "worker", None)
        if before and latest:
            self.vram = [max(peak, now - initial) for peak, initial, now in
                         zip(self.vram, before.vram, latest.vram, strict=True)]
            self.ram = max(self.ram, latest.rss - before.rss)
            elapsed = (sample.sampled_ns - self.previous.sampled_ns) / 1e9
            if elapsed > 0 and self.previous.worker:
                self.cpu = max(self.cpu, (latest.cpu_seconds - self.previous.worker.cpu_seconds) / elapsed)
        self.previous = sample


class PeakCost:
    """Per-lane incremental peaks for one model, purpose and input channel."""

    def __init__(self, *, shared_pool=False):
        self.vram = ()
        self.ram = self.cpu = 0
        self._shared = {} if shared_pool else None
        self._sampled_widths = set()

    def observe(self, width: int, vram: list[int], ram: int, cpu: float, *, completed=True) -> None:
        # A short batch may finish between samples. Never lower a measured
        # peak or discard the floor because a particular delta was zero.
        previous = self.vram or (0,) * len(vram)
        self.vram = tuple(max(old, math.ceil(new / width)) for old, new in zip(previous, vram, strict=True))
        self.ram = max(self.ram, math.ceil(ram / width))
        self.cpu = max(self.cpu, cpu / width)
        if self._shared is not None:
            old_ram, old_cpu = self._shared.get(width, (0, 0))
            self._shared[width] = max(ram, old_ram), max(cpu, old_cpu)
            # Failed waves can raise a peak. Only a completed wave with a
            # positive worker delta can remove the reserve for untested lanes.
            if completed and cpu > 0:
                self._sampled_widths.add(width)

    def estimate(self, width: int, cards: int) -> dict:
        vram = [max(64 * _MIB, (v * 5 + 3) // 4) * width for v in self.vram or (0,) * cards]
        if self._shared and 1 in self._shared:
            # Prefill shares one native thread pool and one mapping of model pages.
            # Charge the singleton peak once. Only the observed extra cost scales.
            ram, cpu = self._shared[1]
            ram_step, cpu_step = 256 * _MIB, 1.0
            for n, (rss, cores) in self._shared.items():
                if n > 1:
                    ram_step = max(ram_step, math.ceil(1.25 * (rss - ram) / (n - 1)))
                    cpu_step = max(cpu_step, 1.25 * (cores - cpu) / (n - 1))
            return dict(vram=vram, ram=max(256 * _MIB, ram) + ram_step * (width - 1),
                        cpu=max(1.0, cpu) + cpu_step * (width - 1))
        return dict(vram=vram, ram=max(256 * _MIB, (self.ram * 5 + 3) // 4) * width,
                    cpu=max(1.0, self.cpu * 1.25) * width)

    def pool_cpu(self, width: int) -> float:
        """Bound a shared thread pool by measured total peaks, including narrower batches."""
        if not self._shared:
            return float(width)
        # Use the next measured width to fill sampling gaps. Beyond the
        # largest measured batch, reserve an extra core per untested lane.
        largest = max(self._sampled_widths, default=1)
        bound = min((n for n in self._sampled_widths if n >= width), default=width)
        peak = max((cpu for n, (_, cpu) in self._shared.items() if n <= bound), default=0)
        return max(float(width), peak + max(0, width - largest))

    def batch_estimate(self, width: int, cards: int) -> dict:
        """An embedding array shares one prefill pool, even without a singleton sample."""
        cost = self.estimate(width, cards)
        if self._shared:
            cost["cpu"] = self.pool_cpu(width)
        return cost


def hip_probe() -> int:
    """Private child role. Resolve HIP through the same ggml plugin as llama-server."""
    import ctypes

    backend = Path(os.environ.get("_VASTARMORAI_HIP_BACKEND", ""))
    if (sys.platform != "linux" or backend.name != "libggml-hip.so" or not backend.is_absolute()
            or backend.is_symlink() or not backend.with_name("llama-server").is_file()):
        return 1
    try:
        hip = ctypes.CDLL(str(backend))

        def integer(name: str) -> int:
            func = getattr(hip, name)
            func.argtypes = [ctypes.POINTER(ctypes.c_int)]
            value = ctypes.c_int()
            if func(ctypes.byref(value)) or value.value <= 0:
                raise ValueError
            return value.value

        count = integer("hipGetDeviceCount")
        if count > 64:
            return 1
        bus_id = hip.hipDeviceGetPCIBusId
        bus_id.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cards = []
        for i in range(count):
            buf = ctypes.create_string_buffer(32)
            if bus_id(buf, len(buf), i):
                return 1
            cards.append(buf.value.decode("ascii").lower())
        print(integer("hipDriverGetVersion"), integer("hipRuntimeGetVersion"), *cards)
        return 0
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        return 1


def _run(argv: list[str], cancelled: Callable[[], bool], *, backend: Path | None = None) -> str:
    """Bound output and time, including a child holding the pipe open after its parent exited."""
    if cancelled():
        raise CancelledError
    env = embedding_model.clean_environment(os.environ.copy())
    for key in tuple(env):
        if key.lstrip("_").startswith("VASTARMORAI_"):
            del env[key]
    if getattr(sys, "frozen", False):
        env.pop("LD_LIBRARY_PATH", None)
        if original := env.get("LD_LIBRARY_PATH_ORIG"):
            env["LD_LIBRARY_PATH"] = original
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if backend:
        env["_VASTARMORAI_HIP_BACKEND"] = str(backend)
    with tempfile.TemporaryDirectory(prefix="vastarmorai-probe-") as work:
        env.update(HOME=work, LLAMA_CACHE=work, XDG_CACHE_HOME=work, TMPDIR=work, PYTHONDONTWRITEBYTECODE="1")
        stderr = subprocess.STDOUT if "--version" in argv else subprocess.DEVNULL
        deadline = time.monotonic() + _TIMEOUT
        proc = subprocess.Popen(argv, cwd=work if backend else Path(argv[0]).parent, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr,
                                start_new_session=True)
        output = bytearray()
        try:
            with proc.stdout, selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if cancelled():
                        raise CancelledError
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError("本机设备探测超时")
                    if not selector.select(min(0.1, remaining)):
                        continue
                    chunk = os.read(proc.stdout.fileno(), 8192)
                    if not chunk:
                        try:
                            proc.wait(timeout=min(0.1, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    output.extend(chunk)
                    if len(output) > _OUTPUT_LIMIT:
                        raise ValueError("设备探测输出超限")
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=1)
        if proc.returncode:
            raise ValueError("无法运行本机设备探测工具")
        return output.decode("utf-8")


def local_tool(path: Path) -> bool:
    """GPU probes and diagnostics accept regular files but reject symbolic links."""
    return not path.is_symlink() and path.is_file()


def _version(tool: Path, cancelled: Callable[[], bool]) -> str:
    if not local_tool(tool):
        raise ValueError("缺少同目录本机工具")
    matches = _VERSION.findall(_run([str(tool), "--version"], cancelled))
    if len(matches) != 1:
        raise ValueError("无法识别推理工具构建版本")
    return matches[0]


def _number(value: str, limit: int = 2**63 - 1) -> int:
    if not re.fullmatch("[0-9]{1,20}", value) or int(value) > limit:
        raise ValueError("设备或系统资源数值无效")
    return int(value)


def fit_targets(value: str, count: int) -> tuple[int, ...]:
    """llama.cpp accepts comma or slash separators and broadcasts one MiB target."""
    parts = re.split(r"[,/]", value)
    if not 1 <= count <= 64 or len(parts) not in (1, count):
        raise ValueError("fit-target 数量与可见显卡数量不一致")
    targets = tuple(_number(part.strip(), 2**31 - 1) for part in parts)
    return targets * count if len(parts) == 1 else targets


def resource_arguments(arguments: list[str]) -> tuple[str | None, list[str]]:
    """Mirror the native router's option boundaries for known, capacity-safe arguments.

    common/arg.cpp parses separate tokens, including when a value resembles a
    flag. Unknown arity could hide a fit override, so it precludes admission.
    """
    switches = {"--metrics", "--slots", "--no-slots", "--offline", "--log-disable",
                "--models-autoload", "--no-models-autoload", "--reasoning-preserve", "--no-reasoning-preserve"}
    with_value = {"--models-max", "--models-memory-margin", "--sleep-idle-seconds", "--tags",
                  "--verbosity", "--log-verbosity", "-lv", "--threads", "-t", "--temp", "--temperature",
                  "--reasoning", "-rea", "--reasoning-format", "--reasoning-effort", "--reasoning-budget"}
    sensitive = {"--api-key", "--api-key-file", "--log-file"}
    target = None
    tuning = []
    options = iter(arguments)
    for item in options:
        flag = item.replace("_", "-") if item.startswith("--") else item
        if flag in switches:
            tuning.append(flag)
            continue
        if flag not in with_value | sensitive | {"-fitt", "--fit-target"}:
            raise ValueError("无法核对主模型启动参数及显存余量")
        value = next(options, None)
        if value is None:
            raise ValueError("主模型启动参数缺少值")
        if flag in {"-fitt", "--fit-target"}:
            if target is not None:
                raise ValueError("主模型启动参数重复指定 fit-target")
            target = value
        elif flag not in sensitive:
            tuning.extend((flag, value))
    return target, tuning


def _read(path: Path) -> str:
    return path.read_text(encoding="ascii").strip()


def _card_fingerprint(pci: tuple[str, ...]) -> str:
    identities = [(_read(_PCI / bus / "device"), _read(_PCI / bus / "unique_id")) for bus in pci]
    return hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def hip_backend(executable: Path) -> Path:
    if os.environ.get("GGML_CUDA_DEVICES") or os.environ.get("GGML_BACKEND_PATH"):
        raise ValueError("无法验证虚拟或外部设备的独占映射")
    backend = executable.with_name("libggml-hip.so")
    if not local_tool(backend):
        raise ValueError("缺少本机 HIP 后端")
    return backend


def _cards(executable: Path, cancelled: Callable[[], bool]):
    from ..supervisor import role_command

    backend = hip_backend(executable)
    command = role_command("_vision_hip")
    if not getattr(sys, "frozen", False):
        command[1:1] = ["-I", "-B"]
    report = _run(command, cancelled, backend=backend).split()
    if not 3 <= len(report) <= 66 or not all(_number(v, 2**31 - 1) for v in report[:2]):
        raise ValueError("HIP 设备报告无效")
    pci = tuple(report[2:])
    if len(set(pci)) != len(pci) or not all(_PCI_ID.fullmatch(bus) for bus in pci):
        raise ValueError("HIP 物理设备重复或地址无效")
    # GGML names ROCm devices by HIP ordinal. The sysfs enumeration order can be different.
    names = tuple(f"ROCm{i}" for i in range(len(pci)))
    totals = {}
    for line in _run([str(executable), "--list-devices"], cancelled).splitlines():
        if not line.strip() or line.strip() == "Available devices:":
            continue
        match = embedding_model._DEVICE.fullmatch(line.strip())
        if not match:
            raise ValueError("无法识别推理设备列表")
        name, total, free = match.groups()
        if name in totals or _number(free) > _number(total):
            raise ValueError("推理设备重复或显存无效")
        totals[name] = int(total)
    if totals.keys() != set(names):
        raise ValueError("推理设备与 HIP 映射不一致")
    capacities = []
    for name, bus in zip(names, pci, strict=True):
        card = _PCI / bus
        size = _number(_read(card / "mem_info_vram_total"))
        if (not size or size // _MIB != totals[name] or _read(card / "vendor") != "0x1002"
                or (card / "driver").resolve(strict=True).name != "amdgpu"):
            raise ValueError("无法按 PCI 地址核对显卡及容量")
        capacities.append(size)
    driver = "/".join([*report[:2], _read(_PCI / pci[0] / "driver/module/version")])
    return names, pci, tuple(capacities), driver, _card_fingerprint(pci)


def _settings(config: LauncherConfig, snapshot: Path | None = None) -> tuple[dict[str, str], list[str]]:
    # Only support pinned pool sizes. Ambiguous aliases, inherited presets or
    # overrides must not cause us to treat a requested size as measured capacity.
    values = {}
    section = ""
    settings = (checked_path(snapshot).read_text(encoding="utf-8-sig") if snapshot is not None
                else config.render_preset(validate_files=False))
    name = vision_model.preset_name(settings)
    for line in settings.splitlines():
        line = re.split(r"[#;]", line, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line
        elif section == f"[{name}]":
            entry = PRESET_LINE.fullmatch(line)
            if not entry or entry[1] in values:
                raise ValueError("模型参数无效或重复")
            values[entry[1]] = entry[3]
    if (not values.get("model") or values.get("split-mode", "layer") != "layer"
            or (values.get("fit"), values.get("n-gpu-layers")) not in {("on", "auto"), ("on", "all"), ("off", "all")}
            or values.get("kv-unified") not in {"true", "false"}
            or not all(_number(values.get(k, ""), 2**31 - 1) for k in _CAPACITY)):
        raise ValueError("无法确认模型的 GPU 分层方式或上下文容量")
    env_keys = {"LLAMA_ARG_CTX_SIZE", "LLAMA_ARG_N_PARALLEL", "LLAMA_ARG_KV_UNIFIED",
                "LLAMA_ARG_KV_UNIFIED_PER_SLOT", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_FIT",
                "LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_DEVICE", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_BATCH",
                "LLAMA_ARG_UBATCH", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_OVERRIDE_TENSOR", "LLAMA_ARG_RPC",
                "LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_OFFLOAD", "LLAMA_ARG_NO_MMPROJ_OFFLOAD"}
    if env_keys.intersection(os.environ) or external_config(os.environ):
        raise ValueError("无法核对环境覆盖的模型容量")
    if (env_keys | {"c", "np", "kvu", "no-kvu", "no-kv-unified", "ngl", "gpu-layers", "kv-unified-per-slot",
                    "sm", "dev", "device", "rpc", "fitt", "b", "ub"}).intersection(values):
        raise ValueError("模型容量参数有歧义")
    target, args = resource_arguments(config.raw["llamaServer"]["arguments"])
    if target is not None:
        values["fit-target"] = target
    return values, args


def _estimate(executable: Path, build: str, devices: tuple[str, ...], values: dict[str, str],
              cancelled: Callable[[], bool]) -> Estimate:
    tool = executable.with_name("llama-fit-params")
    if _version(tool, cancelled) != build:
        raise ValueError("推理工具与显存估算工具版本不一致")
    model = embedding_model._weights(Path(values["model"]))[0]
    split, flash = values.get("split-mode"), values.get("flash-attn")
    if (split != "layer" or flash not in {"on", "off", "auto"} or "tensor-split" in values
            or "device" in values):
        raise ValueError("当前设备分配不适用于显存估算")
    # Standalone fit does not accept mmproj, speculative decoding or unified KV.
    argv = [str(tool), "--offline", "--fit-print", "on", "--model", str(model),
            "--device", ",".join(devices), "--split-mode", split, "--n-gpu-layers", "all",
            "--flash-attn", flash]
    for key in _CAPACITY:
        argv.extend(["--" + key, str(_number(values[key], 2**31 - 1))])
    return parse_estimate(_run(argv, cancelled), devices)


def parse_estimate(output: str, devices: tuple[str, ...]) -> Estimate:
    """Decode --fit-print on rows as model, context and compute MiB, in device order."""
    rows = {}
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4 or fields[0] in rows:
            raise ValueError("设备估算结果不完整")
        rows[fields[0]] = tuple(_number(v, 2**31 - 1) for v in fields[1:])
    expected = (*devices, "Host")
    if set(rows) != set(expected) or not any(rows[d][0] for d in devices):
        raise ValueError("无法验证估算设备或模型大小")
    return tuple((name, *rows[name]) for name in expected)


def kfd_buses() -> dict[str, str]:
    """Join KFD process accounting to HIP by physical PCI address, never by ordinal."""
    result = {}
    for node in (_KFD / "topology/nodes").iterdir():
        gpu = _read(node / "gpu_id")
        if not _number(gpu):
            continue
        props = dict(line.split() for line in _read(node / "properties").splitlines())
        location = _number(props.get("location_id", ""), 0xffff)
        domain = _number(props.get("domain", ""), 0xffff)
        bus = f"{domain:04x}:{location >> 8:02x}:{(location >> 3) & 31:02x}.{location & 7}"
        if gpu in result or bus in result.values():
            raise ValueError("无法唯一确定 KFD 设备")
        result[gpu] = bus
    return result


def allocation(worker, pci: tuple[str, ...]) -> tuple[int, ...]:
    """Bind a resident worker's idle allocation, including layers and projector, in HIP order.

    Fit can choose a different split on every launch. Native estimates cannot stand in for
    the actual split. Keep exact byte counts so additional buffers invalidate old grants.
    """
    if not worker or not vision_model.alive(worker):
        raise ValueError("无法确认主模型进程")
    buses = kfd_buses()
    used = {}
    for entry in (_KFD / "proc" / str(worker[1])).glob("vram_*"):
        bus = buses.get(entry.name[5:])
        size = _number(_read(entry))
        if not bus or size and bus not in pci:
            raise ValueError("主模型进程的显卡与可见设备不一致")
        used[bus] = size
    if not set(pci).issubset(used) or not any(used.values()) or not vision_model.alive(worker):
        raise ValueError("无法核实主模型进程的逐卡显存分配")
    return tuple(used[bus] for bus in pci)


def profile(config: LauncherConfig, cancelled: Callable[[], bool], *, estimate: bool = False,
            snapshot: Path | None = None) -> Profile:
    """One-time probe, called off the event loop. Calibration alone requests the advisory fit."""
    if cancelled():
        raise CancelledError
    if sys.platform != "linux" or config.executable.name != "llama-server" or not config.executable.is_absolute():
        raise ValueError("当前平台缺少可核验的本机 ROCm 资源探测")
    try:
        values, args = _settings(config, snapshot)
        build = _version(config.executable, cancelled)
        names, pci, total, driver, cards = _cards(config.executable, cancelled)
        target = values.get("fit-target", "0" if values["fit"] == "off" else "")
        reserve = tuple(v * _MIB for v in fit_targets(target, len(names)))
        tuning = {k: v for k, v in values.items() if k not in MODEL_PATH_KEYS and k not in
                  {"api-key", "api-key-file", "log-file"}}
        data = [build, driver, names, pci, total, cards, tuning, args]
        fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        fit = ()
        if estimate:
            try:
                fit = _estimate(config.executable, build, names, values, cancelled)
            except (OSError, ValueError, subprocess.SubprocessError):
                # Absence of this approximate figure cannot grant any extra capacity.
                pass
        if cancelled():
            raise CancelledError
        return Profile(fingerprint, build, driver, names, pci, total, int(values["ctx-size"]),
                       int(values["parallel"]), values["kv-unified"] == "true", fit, cards, reserve)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError("无法核实本机设备、驱动或模型预设") from exc


def _cgroup_limits(ram: int) -> tuple[int, dict[Path, tuple[float, int]]]:
    """A child's own unlimited settings do not override a parent's cgroup v2 limits."""
    membership = _read(_MEMBERSHIP)
    if not membership.startswith("0::/") or "\n" in membership or ".." in membership.split("/"):
        raise ValueError("无法确认统一 cgroup 层级")
    group = _CGROUP / membership[4:]
    if not group.is_relative_to(_CGROUP) or not group.is_dir() or not (_CGROUP / "cgroup.controllers").is_file():
        raise ValueError("无法定位当前 cgroup")
    quotas = {}
    # In a container the visible root itself can be a constrained subgroup.
    while True:
        if group != _CGROUP or (group / "memory.max").is_file():
            limits = [_read(group / f"memory.{name}") for name in ("max", "high")]
            bounded = [_number(v) for v in limits if v != "max"]
            if bounded:
                ram = min(ram, max(0, min(bounded) - _number(_read(group / "memory.current"))))
        if group != _CGROUP or (group / "cpu.max").is_file():
            quota, period = _read(group / "cpu.max").split()
            if not _number(period):
                raise ValueError("无效的 CPU 配额周期")
            if quota != "max":
                usage = re.findall(r"^usage_usec ([0-9]+)$", _read(group / "cpu.stat"), re.M)
                if len(usage) != 1:
                    raise ValueError("缺少 CPU 配额计数")
                quotas[group] = (_number(quota) / int(period), _number(usage[0]))
        if group == _CGROUP:
            break
        group = group.parent
    return ram, quotas


@lru_cache(maxsize=1)
def _siblings(count: int) -> tuple[tuple[int, ...], ...]:
    """A busy SMT sibling consumes part of the same physical core, even outside our affinity."""
    groups = {}
    for i in range(count):
        key = _read(_CPU / f"cpu{i}/topology/thread_siblings_list")
        if not re.fullmatch(r"[0-9,-]+", key):
            raise ValueError("CPU 核心拓扑不可用")
        groups.setdefault(key, []).append(i)
    return tuple(tuple(group) for group in groups.values())


class DeviceChanged(ValueError):
    """The original GPU profile cannot authorize any more submissions."""


def _memory(bus: str, total: int) -> int:
    card = _PCI / bus
    if _number(_read(card / "mem_info_vram_total")) != total:
        raise DeviceChanged("显卡容量已变化")
    return total - _number(_read(card / "mem_info_vram_used"), total)


class Sampler:
    """One owner polls every 250 ms. CPU deltas belong to this instance, never to a thread pool."""

    def __init__(self, profile: Profile, worker: tuple[int, int, float] | None = None, *, cpus=()):
        self.profile = profile
        self.worker = worker
        self.cpus = frozenset(cpus)
        self._previous = None

    def _usage(self):
        if self.worker is None:
            return None
        _, pid, created = self.worker
        try:
            process = psutil.Process(pid)
            if process.create_time() != created:
                raise DeviceChanged("推理进程已变化")
            if self.cpus:
                if os.sched_getaffinity(pid) != self.cpus:
                    raise DeviceChanged("模型 CPU 分配已变化")
                for thread in process.threads():
                    try:
                        if not os.sched_getaffinity(thread.id) <= self.cpus:
                            raise DeviceChanged("模型线程已超出分配范围")
                    except ProcessLookupError:
                        continue
            with process.oneshot():
                cpu = process.cpu_times()
                rss = process.memory_info().rss
            if self.profile.pci:
                # allocation rechecks process identity on both sides of the KFD read.
                vram = allocation(self.worker, self.profile.pci)
            else:
                # A CPU-only embedding worker has no KFD allocation to verify.
                if not vision_model.alive(self.worker):
                    raise DeviceChanged("推理进程已变化")
                vram = ()
            return WorkerUsage(vram, rss, cpu.user + cpu.system)
        except DeviceChanged:
            raise
        except (psutil.Error, OSError, ValueError) as exc:
            raise DeviceChanged("无法核实推理进程资源计数") from exc

    def sample(self) -> Sample:
        previous, self._previous = self._previous, None
        now = time.monotonic_ns()
        try:
            try:
                if self.profile.pci and self.profile.card_fingerprint != _card_fingerprint(self.profile.pci):
                    raise DeviceChanged("显卡身份已变化，请重新验证资源配置")
            except (OSError, UnicodeError) as exc:
                raise DeviceChanged("无法核实显卡身份") from exc
            devices = zip(self.profile.pci, self.profile.vram_total, strict=True)
            vram = tuple(_memory(bus, size) for bus, size in devices)
            ram, quotas = _cgroup_limits(psutil.virtual_memory().available)
            times = psutil.cpu_times(percpu=True)
            affinity = os.sched_getaffinity(0)
            groups = [g for g in _siblings(len(times)) if not affinity.isdisjoint(g)]
            local = [i for i, group in enumerate(groups) if self.cpus.issuperset(group)]
            if self.cpus and (quotas or not self.cpus <= affinity
                              or sum(len(groups[i]) for i in local) != len(self.cpus)
                              or any(len(groups[i]) not in (1, 2) for i in local)):
                raise DeviceChanged("可用核心或 CPU 配额发生变化")
            if not groups or max(affinity) >= len(times) or ram < 0:
                raise ValueError("无法核对可用物理核和主存")
            # user includes guest on Linux. Count IO wait and steal time as unavailable.
            busy = tuple(t.user + t.system + t.nice + t.irq + t.softirq + t.steal + t.iowait for t in times)
            capacity = min([float(len(groups)), *(q for q, _ in quotas.values())])
            free = charged = pool_free = 0.0
            usage = self._usage()
            if previous is not None:
                stamp, old_busy, old_quotas, old_usage = previous
                elapsed = (now - stamp) / 1e9
                if (0 < elapsed <= 1 and len(busy) == len(old_busy) and quotas.keys() == old_quotas.keys()
                        and all(used >= old_quotas[g][1] for g, (_, used) in quotas.items())):
                    loads = [sum(max(0.0, busy[i] - old_busy[i]) for i in group) / elapsed for group in groups]
                    free = sum(max(0.0, 1 - load) for load in loads)
                    pool_free = sum(max(0.0, 1 - loads[i]) for i in local)
                    if usage and old_usage and not quotas and len(groups) == len(_siblings(len(times))):
                        # Only the part of this worker's CPU time already charged
                        # to a physical core can be reused by the next batch.
                        # Attribute all ambiguous SMT overlap to this worker.
                        logical = (usage.cpu_seconds - old_usage.cpu_seconds) / elapsed
                        overlap = sum(max(0.0, load - 1) for load in loads)
                        charged = min(capacity - free, max(0.0, logical - overlap))
                        if local:
                            charged = min(charged, len(local) - pool_free)
                    for group, (quota, used) in quotas.items():
                        free = min(free, max(0.0, quota - (used - old_quotas[group][1]) / (elapsed * 1e6)))
            self._previous = now, busy, quotas, usage
            return Sample(now, vram, ram, capacity, free, usage, charged, len(local), pool_free)
        except (OSError, psutil.Error, UnicodeError) as exc:
            raise ValueError("读取主机或显卡资源失败") from exc
