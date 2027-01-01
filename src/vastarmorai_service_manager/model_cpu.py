"""Partition complete physical cores between two managed Linux model pools."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import stat
import sys

from .config import LauncherConfig
from .materials_sync import vision_resources as resources
from .materials_sync.vision_model import preset_name
from .preset import PRESET_LINE
from .resource_capability import allow_at_launch, background_check

_PRESET_LIMIT = 64 * 1024
_OVERRIDES = ("LLAMA_ARG_", "OMP_", "GOMP_", "KMP_", "MKL_", "OPENBLAS_NUM_THREADS",
              "HSA_OVERRIDE_CPU_AFFINITY_DEBUG")
# Limit automatic placement to familiar preset options. An unrecognized alias
# or a model-specific environment override could change the worker's CPU mask.
_OPTIONS = frozenset("""
    version model mmproj load-on-startup sleep-idle-seconds n-gpu-layers split-mode fit fit-target
    spec-type spec-draft-model spec-draft-n-max spec-draft-ngl parallel kv-unified ctx-size cache-ram
    batch-size ubatch-size flash-attn jinja embedding pooling embd-normalize
""".split())


@dataclass(frozen=True, slots=True)
class Partition:
    llama: tuple[tuple[int, ...], ...]
    embedding: tuple[tuple[int, ...], ...]

    def cores(self, role: str) -> tuple[tuple[int, ...], ...]:
        return {"llama": self.llama, "embedding": self.embedding}[role]

    def cpus(self, role: str) -> tuple[int, ...]:
        return tuple(sorted(cpu for core in self.cores(role) for cpu in core))

    @property
    def binding(self) -> tuple:
        return ("cpu-v2", self.llama, self.embedding, "HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0")


def binding(manager) -> tuple | None:
    partition = getattr(manager, "cpu_partition", None)
    return partition.binding if isinstance(partition, Partition) else None


def assigned(manager, role: str) -> tuple[int, ...]:
    partition = getattr(manager, "cpu_partition", None)
    return partition.cpus(role) if isinstance(partition, Partition) else ()


def _automatic(path: Path, *, embedding=False) -> bool:
    if not path.is_absolute():
        return False
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= _PRESET_LIMIT:
        return False

    # Also reject a FIFO or symlink swapped in between lstat and open.
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))

    with open(path, "rb", opener=opener) as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            return False
        data = stream.read(_PRESET_LIMIT + 1)
    after = path.lstat()
    if (len(data) != before.st_size or not os.path.samestat(before, after)
            or after.st_ctime_ns != before.st_ctime_ns):
        return False
    text = data.decode("utf-8-sig")
    preset_name(text)
    values = {}
    for line in text.splitlines():
        line = re.split(r"[#;]", line, maxsplit=1)[0].strip()
        if not line or line.startswith("["):
            continue
        option = PRESET_LINE.fullmatch(line)
        if not option or option[1] not in _OPTIONS or option[1] in values or not option[3]:
            return False
        values[option[1]] = option[3]
    layers = values.get("n-gpu-layers")
    return "model" in values and layers in ((None, "all") if embedding else ("auto", "all"))


def _layout() -> Partition | None:
    allowed = os.sched_getaffinity(0)
    count = len(allowed)
    if (count < 3 or allowed != set(range(count))
            or any(resources._read(resources._CPU / name) != f"0-{count - 1}" for name in ("online", "present"))
            or resources._cgroup_limits(0)[1]):
        return None
    # Require reciprocal sibling lists, including single-threaded cores.
    # Insertion order sorts physical cores by their lowest logical CPU ID.
    groups = {}
    for cpu in range(count):
        key = resources._read(resources._CPU / f"cpu{cpu}/topology/thread_siblings_list")
        groups.setdefault(key, []).append(cpu)
    for key, members in groups.items():
        if len(members) == 1 and key == str(members[0]):
            continue
        if len(members) != 2:
            return None
        left, right = members
        if key != f"{left},{right}" and not (right == left + 1 and key == f"{left}-{right}"):
            return None
    cores = tuple(map(tuple, groups.values()))
    if len(cores) < 3:
        return None
    # Round the two shares down so at least 20% is left outside both masks.
    main, index = len(cores) // 2, max(1, len(cores) * 3 // 10)
    return Partition(cores[:main], cores[main:main + index])


def select(config: LauncherConfig, preset: Path, environment: dict) -> Partition | None:
    """Preserve existing launch settings whenever automatic placement is uncertain."""
    try:
        llama = config.raw["llamaServer"]
        if (sys.platform != "linux" or platform.machine() != "x86_64"
                or llama.get("partitionCpu", True) is not True
                or config.raw.get("materialsSync", {}).get("hybrid", True) is not True
                or config.raw["embeddingServer"]["device"] != "gpu"
                or any(key.startswith(_OVERRIDES) for key in environment)):
            return None
        _, tuning = resources.resource_arguments(llama["arguments"])
        if {"-t", "--threads"}.intersection(tuning) or not allow_at_launch(dict(environment)):
            return None
        # A late result must never modify the launch decision or hold on to mutable settings.
        embedding = config.embedding_preset

        def probe():
            if _automatic(preset) and _automatic(embedding, embedding=True):
                return _layout()
            return None

        return background_check(probe).result(timeout=.1)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        return None
