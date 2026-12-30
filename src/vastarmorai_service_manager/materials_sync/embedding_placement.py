"""Fit a private embedding worker against the resident main models, then pin the result."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Collection
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vastarmorai_mcp_runtime.paths import checked_path

from ..preset import PRESET_LINE
from ..resource_capability import external_config
from . import vision_resources as resources

if TYPE_CHECKING:
    from ..config import LauncherConfig
    from .embedding_model import Preset

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
_PROBE_SECONDS = 60
# fit-print truncates each of model, context and compute to whole MiB.
_ROUNDING = 3
# Isolated R9700 runs measured up to 530 MiB beyond fit-print on a non-projector card.
_RUNTIME = 576
_PROJECTION_RUNTIME = 1536
_CAPACITY = ("ctx-size", "parallel", "batch-size", "ubatch-size")
_OVERRIDES = {"LLAMA_ARG_FIT", "LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_DEVICE", "LLAMA_ARG_RPC"}
_VISIBILITY = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
               "GGML_CUDA_DEVICES", "GGML_BACKEND_PATH")


def main_targets(main_preset: Path, arguments: list[str], workers: Collection[str], count: int) -> tuple[int, ...]:
    """Use the router's launch snapshot, never a subsequently edited source INI."""
    if not workers or external_config(os.environ) or _OVERRIDES.intersection(os.environ):
        raise ValueError("主模型未驻留或有无法核对的环境配置")
    override, _ = resources.resource_arguments(arguments)

    sections = {}
    current = None
    for line in checked_path(main_preset).read_text(encoding="utf-8-sig").splitlines():
        line = re.split(r"[#;]", line, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            name = line[1:-1]
            if not line.endswith("]") or name in sections or name == "*":
                raise ValueError("主模型的设备配置继承或节名不明确")
            current = sections[name] = {}
            continue
        entry = PRESET_LINE.fullmatch(line)
        if not entry:
            raise ValueError("无法解析主模型参数")
        if current is None and entry[1] == "version":
            continue
        if current is None or entry[1] in current or entry[1] in _OVERRIDES | {"device", "dev", "rpc", "fitt"}:
            raise ValueError("主模型设备或显存余量设置有歧义")
        current[entry[1]] = entry[3]
    targets = []
    for name in workers:
        values = sections.get(name, {})
        if values.get("fit") != "on":
            raise ValueError("无法确认当前主模型已启用显存拟合")
        # Router CLI arguments take precedence over each section's options.
        value = override if override is not None else values.get("fit-target", "")
        targets.append(resources.fit_targets(value, count))
    return tuple(map(max, zip(*targets, strict=True)))


class LowMargin(ValueError):
    """All cards were verified, but at least one has insufficient free VRAM."""


def _visibility() -> tuple[str | None, ...]:
    return tuple(os.environ.get(key) for key in _VISIBILITY)


@dataclass(frozen=True, slots=True)
class Placement:
    """split is in selected device order. pci, totals and targets cover all visible cards."""

    devices: tuple[str, ...]
    layers: int
    split: tuple[int, ...]
    projector: str | None
    pci: tuple[str, ...]
    totals: tuple[int, ...]
    targets: tuple[int, ...]
    fingerprint: str
    remaining_seconds: float
    launch_mib: tuple[int, ...] = ()
    visibility: tuple[str | None, ...] = ()

    @property
    def label(self) -> str:
        layers = "全部" if self.layers == -1 else str(self.layers)
        return f"{','.join(self.devices)}（{layers}层，投影 {self.projector or 'CPU'}）"

    def ini_options(self) -> dict[str, str]:
        return {
            "fit": "off", "device": ",".join(self.devices),
            "n-gpu-layers": "all" if self.layers == -1 else str(self.layers),
            "split-mode": "layer" if len(self.devices) > 1 else "none",
            "tensor-split": ",".join(map(str, self.split)),
            "mmproj-device": self.projector or "none",
            "mmproj-offload": "true" if self.projector else "false",
            "kv-offload": "true", "op-offload": "true",
        }

    def check_margin(self) -> None:
        """Run after warm-up. The allocations are already reflected in actual free VRAM."""
        self._check("预热后", self.targets)

    def _check(self, stage: str, minima: tuple[int, ...]) -> None:
        if not self.pci or len(minima) != len(self.pci) or self.visibility != _visibility():
            raise ValueError(f"{stage}缺少显存预算或可见设备已变化")
        try:
            if self.fingerprint != resources._card_fingerprint(self.pci):
                raise ValueError(f"{stage}显卡身份已变化")
            # Read every card before deciding if a lower allocation may be tried.
            free = tuple(resources._memory(bus, total) // _MIB
                         for bus, total in zip(self.pci, self.totals, strict=True))
        except OSError as exc:
            raise ValueError(f"{stage}无法读取显存余量") from exc
        for bus, available, minimum in zip(self.pci, free, minima, strict=True):
            if available < minimum:
                raise LowMargin(f"{stage} {bus} 空闲显存 {available} MiB，低于所需 {minimum} MiB")


def check_launch(placement: Placement) -> None:
    """Immediately before spawn, require room for both the pinned plan and its reserve."""
    placement._check("启动前", placement.launch_mib)


def supports_gpu(executable: Path) -> bool:
    """Check the supported host and executable shape without probing hardware."""
    return sys.platform == "linux" and executable.is_absolute() and executable.name == "llama-server"


def _parse_fit(output: str, context: int, budgets: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    """Accept only the dense-layer CLI emitted by the sibling fit-params build."""
    match = re.fullmatch(r"-c ([0-9]+) -ngl (-1|-2|all|[0-9]+)(?: -ts ([0-9]+(?:,[0-9]+)*))?", output.strip())
    if not match or resources._number(match[1], 2**31 - 1) != context:
        raise ValueError("显存拟合返回了不同的上下文、未知参数或无效分层")
    layers = -1 if match[2] in {"-1", "-2", "all"} else resources._number(match[2], 2**31 - 1)
    if match[3]:
        split = tuple(resources._number(s, 2**31 - 1) for s in match[3].split(","))
        if len(split) > len(budgets) or not any(split):
            raise ValueError("显存拟合返回的多卡切分无效")
        split += (0,) * (len(budgets) - len(split))
    elif layers == -1:
        # No changes needed. Replace llama's free-memory dependent default with
        # explicit proportions. These are re-estimated before accepting them.
        split = budgets
    else:
        # fit-params omits -ts when only the first entry is nonzero.
        split = (layers,) + (0,) * (len(budgets) - 1)
    return layers, split


def choose_device(config: LauncherConfig, preset: Preset, cancelled: Callable[[], bool], *,
                  main_preset: Path, workers: Collection[str], previous: Placement | None = None) -> Placement | None:
    """Return a verified candidate or raise ValueError with a CPU fallback reason."""
    if config.raw["embeddingServer"]["device"] == "cpu":
        return None
    deadline = time.monotonic() + (previous.remaining_seconds if previous else _PROBE_SECONDS)

    def checkpoint() -> bool:
        if cancelled():
            raise CancelledError
        if time.monotonic() >= deadline:
            raise ValueError("嵌入显存估算总时限已用尽")
        return False

    checkpoint()
    executable = config.executable
    if not supports_gpu(executable):
        raise ValueError("无法核验本机 ROCm 设备")
    tool = executable.with_name("llama-fit-params")
    try:
        if resources._version(executable, checkpoint) != resources._version(tool, checkpoint):
            raise ValueError("llama-fit-params 与 llama-server 版本不一致")
        visibility = _visibility()
        names, pci, totals, _, fingerprint = resources._cards(executable, checkpoint)
        targets = main_targets(main_preset, config.raw["llamaServer"]["arguments"], workers, len(names))
        if previous and (previous.fingerprint != fingerprint or previous.targets != targets or previous.pci != pci
                         or previous.visibility != visibility):
            raise ValueError("降档前设备或主模型显存余量已变化")
        cards = dict(zip(names, zip(pci, totals, targets, strict=True), strict=True))
        # Reserve additional headroom after a failed launch without a GPU projector.
        retry = 512 if previous and not previous.projector else 0

        def budget(name: str, projector: str | None = None) -> int:
            bus, total, target = cards[name]
            free = resources._memory(bus, total) // _MIB
            if free < target:
                raise ValueError(f"主模型驻留后 {bus} 空闲显存 {free} MiB，低于预留 {target} MiB")
            return free - reserve(name, projector)

        projection = sum(p.stat().st_size for p in preset.projection_files)
        projector_cost = _PROJECTION_RUNTIME + (projection + _MIB - 1) // _MIB

        def reserve(name: str, projector: str | None) -> int:
            return cards[name][2] + _ROUNDING + retry + (projector_cost if name == projector else _RUNTIME)

        available = {name: budget(name) for name in names}
        ordered = sorted(names, key=available.get, reverse=True)
        projectors = ([name for name in ordered if available[name] + _RUNTIME >= projector_cost]
                      if projection and not previous else [])
        argv = [str(tool), "--offline", "--model", str(preset.model)]
        for key in _CAPACITY:
            argv.extend(["--" + key, preset.options[key]])

        def verify(args: list[str], devices: tuple[str, ...], projector: str | None,
                   layers: int, split: tuple[int, ...]) -> Placement | None:
            # fit-params does not accept embedding, kv-unified or mmproj. Pin
            # every supported launch parameter and budget the projector separately.
            fixed = [*args, "--fit-print", "on", "--n-gpu-layers", "all" if layers == -1 else str(layers)]
            for _ in range(3):
                command = [*fixed, "--tensor-split", ",".join(map(str, split))]
                rows = resources.parse_estimate(resources._run(command, checkpoint), devices)
                required = tuple(model + context + compute for _, model, context, compute in rows[:-1])
                rooms = {d: budget(d, projector) for d in names}
                checkpoint()
                if projector and rooms[projector] < 0:
                    return None
                pairs = tuple(zip((rooms[d] for d in devices), required, strict=True))
                if all(room >= need for room, need in pairs):
                    _LOG.info("嵌入显存复算 MiB %s，逐卡余量 %s", rows, targets)
                    estimates = dict(zip(devices, required, strict=True))
                    minimum = tuple(reserve(d, projector) + estimates.get(d, 0)
                                    if d in estimates or d == projector else cards[d][2] for d in names)
                    return Placement(devices, layers, split, projector, pci, totals, targets, fingerprint,
                                     max(0.0, deadline - time.monotonic()), minimum, visibility)
                # The final card also owns the output layer. A split proportional
                # to free memory can overload it despite sufficient total VRAM.
                # Reweight by measured headroom and verify the new split again.
                if sum(room - need for room, need in pairs) < 0 or not all(required):
                    return None
                adjusted = tuple(max(1, part * room // need) if part else 0
                                 for part, (room, need) in zip(split, pairs, strict=True))
                if adjusted == split:
                    return None
                split = adjusted
            return None

        def candidate(devices: tuple[str, ...], projector: str | None, *, full: bool) -> Placement | None:
            if not devices:
                return None
            budgets = tuple(budget(d, projector) for d in devices)
            if min(budgets) <= 0:
                return None
            args = [*argv, "--device", ",".join(devices), "--split-mode", "layer" if len(devices) > 1 else "none"]
            if full and len(devices) == 1:
                return verify(args, devices, projector, -1, (1,))
            # A full-fit marker has no numeric layer count. If its fixed plan
            # fails verification, ask HIP for a finite upper bound by increasing
            # only the probe margin. The original per-card checks still apply.
            downgrade = previous and not previous.projector
            for extra in (0, 256, 512, 1024, 2048, 4096):
                checkpoint()
                margins = ",".join(str(reserve(d, projector) + extra) for d in devices)
                fitted = resources._run([*args, "--fit-target", margins, "--n-gpu-layers", "auto"], checkpoint)
                layers, split = _parse_fit(fitted, int(preset.options["ctx-size"]), budgets)
                if not layers:
                    return None
                if full:
                    return verify(args, devices, projector, -1, split)
                if layers > 0:
                    break
                if not extra and not downgrade:
                    if result := verify(args, devices, projector, -1, split):
                        return result
            else:
                return None
            if downgrade and previous.layers > 0:
                layers = min(layers, previous.layers - 1)
            # HIP can report more memory than sysfs on a card driving the desktop.
            # Search down from the native fit, rechecking each possible layer count.
            for count in range(layers, 0, -1):
                if result := verify(args, devices, projector, count, split):
                    return result
            return None

        active = tuple(name for name in ordered if available[name] > 0)
        # Prefer a single full copy, allowing a different card to run the projector.
        if not previous or previous.projector:
            for name in active:
                projector = next((p for p in projectors if p != name), next(iter(projectors), None))
                if (not projection or projector) and (result := candidate((name,), projector, full=True)):
                    return result
            if len(active) > 1:
                for projector in projectors:
                    devices = tuple(d for d in active if budget(d, projector) > 0)
                    if result := candidate(devices, projector, full=True):
                        return result
            if projection:
                for name in active:
                    if result := candidate((name,), None, full=True):
                        return result
        if result := candidate(active, None, full=False):
            return result
        raise ValueError("保留主模型显存余量后，没有可安全卸载的嵌入层")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("无法读取设备信息或运行 llama-fit-params") from exc
