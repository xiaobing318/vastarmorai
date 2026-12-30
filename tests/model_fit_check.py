"""Independent full-offload checks for the two-card acceptance matrix."""
from __future__ import annotations

from functools import cache
import json

from vastarmorai_service_manager.materials_sync import embedding_placement as policy, vision_resources


class DriftError(RuntimeError):
    """The free-memory snapshots disagree about whether full offload fits."""

    def __init__(self, pci: tuple[str, ...]):
        super().__init__("选择前后空闲显存变化影响全层装载判断")
        self.pci = pci


def check_full(config, preset, placement, before: tuple[int, ...], after: tuple[int, ...]) -> bool:
    """Test both device orders against the original HIP budgets, before launching the worker."""
    targets = placement.targets
    if any(len(values) != 2 for values in (targets, placement.pci, before, after)):
        raise ValueError("全层对照需要两张显卡的完整预算")
    snapshots = (before, after)
    if any(free[i] < targets[i] for free in snapshots for i in range(2)):
        raise ValueError("全层对照期间主模型显存余量不足")

    tool = config.executable.with_name("llama-fit-params")
    argv = [str(tool), "--offline", "--model", str(preset.model), "--fit-print", "on", "--n-gpu-layers", "all"]
    for key in policy._CAPACITY:
        argv.extend(["--" + key, preset.options[key]])

    @cache
    def estimate(cards, split):
        # fit-print excludes the projector. A fixed (device, split) probe can be
        # shared across projector choices and snapshots within this one check.
        devices = tuple(f"ROCm{i}" for i in cards)
        args = [*argv, "--device", ",".join(devices), "--split-mode", "layer" if len(cards) > 1 else "none",
                "--tensor-split", ",".join(map(str, split))]
        rows = vision_resources.parse_estimate(vision_resources._run(args, lambda: False), devices)
        return {card: sum(row[1:]) for card, row in zip(cards, rows[:-1], strict=True)}

    size = sum(path.stat().st_size for path in preset.projection_files)
    projection = policy._PROJECTION_RUNTIME + (size + policy._MIB - 1) // policy._MIB
    evidence = []
    for projector in ((0, 1, None) if size else (None,)):
        for cards in ((0,), (1,), (0, 1), (1, 0)):
            # An unused card needs only its configured reserve. A separate
            # projector card needs its own runtime guard even without layers.
            reserve = list(targets)
            for i in range(2):
                if i == projector or i in cards:
                    reserve[i] += policy._ROUNDING + (projection if i == projector else policy._RUNTIME)
            splits = set()
            for free in snapshots:
                rooms = tuple(free[i] - reserve[i] for i in cards)
                if min(rooms) > 0 and (projector is None or free[projector] >= reserve[projector]):
                    splits.add(rooms if len(cards) > 1 else (1,))
            for split in sorted(splits):
                used = estimate(cards, split)
                need = tuple(reserve[i] + used.get(i, 0) for i in range(2))
                fits = [all(free[i] >= need[i] for i in range(2)) for free in snapshots]
                evidence.append(dict(cards=cards, projector=projector, split=split, needMiB=need, fits=fits))

    print(json.dumps(dict(fullCheck=preset.name, pci=placement.pci, targetsMiB=targets,
                          beforeMiB=before, afterMiB=after, candidates=evidence)), flush=True)
    if any(all(item["fits"]) for item in evidence):
        return True
    if any(any(item["fits"]) for item in evidence):
        raise DriftError(placement.pci)
    return False
