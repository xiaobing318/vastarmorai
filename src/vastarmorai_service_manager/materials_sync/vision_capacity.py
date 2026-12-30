"""Admission against a measured GPU profile. No model loading or placement changes."""
from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import os
import time

from vastarmorai_mcp_runtime.paths import checked_path

from ..resource_models import slot_usage
from . import reasoning_policy
from . import vision_calibration as cache
from . import vision_resources as resources
from .vision_execution import digest

_MIB = 1024**2
_PURPOSES = (*reasoning_policy.FIELDS, "ocr", "align", "confirm", "synthesize", "diff")
_RECALIBRATE = (
    '.venv/bin/python -B -m tests.knowledge_live --package "$DEB" --sha256 "$SHA256" '
    '--llama-install "$LLAMA" --models-root "$MODELS" '
    '--hybrid --browser --calibrate 1 --calibration-target "$CONFIG"'
)
_REASONS = {
    "checking": "等待核对模型和设备",
    "missing": "尚无本机校准记录，使用单路",
    "invalid": "校准记录失效，使用单路",
    "unsupported": "无法核实 GPU 容量或槽位配置，使用单路",
    "testing": "隔离测量中",
    "ready": "按已验证的最高可用并发调度",
    "telemetry_stale": "资源遥测已过期，使用单路",
    "stabilizing": "等待连续三次稳定采样",
    "resource_pressure": "按显存、主存和可用处理器余量降档",
    "stage_limit": "按当前阶段和实际档位的校准结果限制并发",
    "batch_pressure": "按本批实测开销和上下文余量降档",
    "context_exceeded": "当前片段超过模型上下文容量，单独记录失败",
    "context_wait": "等待共享上下文释放，保留前台余量",
}


def _supports_calibration(vision) -> bool:
    """Only offer the canned command if it can reproduce all selected native efforts."""
    from ..config import read_json
    from ..installation import default_root
    from ..preset import render_preset

    policy = vision.reasoning()
    levels = policy["levels"]
    if (not policy["ready"] or not policy["multimodal"]
            or policy["effective"] != (levels[-1] if levels else "")
            or policy["effectiveByStage"] and policy["effectiveByStage"] != reasoning_policy.effective({}, levels)):
        return False
    try:
        config = vision.manager.config
        root = default_root()
        defaults = read_json(root / "vastarmorai.json")
        expected = render_preset(root / defaults["llamaServer"]["modelsPreset"], config.models_root,
                                 validate_files=False)
        running = checked_path(vision.manager.directory / "models.ini").read_text(encoding="utf-8-sig")
        if (running.splitlines() != expected.splitlines()
                or config.raw["llamaServer"]["arguments"] != defaults["llamaServer"]["arguments"]):
            return False
        if not vision.scheduler.embedding.enabled:
            return True
        embedding = defaults["embeddingServer"]
        bundled = root / embedding["modelsPreset"]
        return (config.raw["embeddingServer"]["device"] == embedding["device"]
                and read_json(config.embedding_preset.with_suffix(".embedding.json"))
                == read_json(bundled.with_suffix(".embedding.json"))
                and render_preset(config.embedding_preset, config.models_root, validate_files=False).splitlines()
                == render_preset(bundled, config.models_root, validate_files=False).splitlines())
    except (OSError, ValueError, RuntimeError, KeyError):
        return False


def _binding(profile, identities, embedding, allocation=()):
    # A single cache holds per-purpose grants for this exact pool and embedding placement.
    values = ["vision-3", profile.fingerprint, allocation, identities["text"], identities["visual"], embedding]
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def fits(profile, rows, costs, growth):
    """Reserve the input, future growth and one foreground turn in the shared KV pool."""
    if len(rows) != profile.parallel or len(costs) >= len(rows):
        return False
    total = 0
    for i, slot in enumerate(sorted(rows, reverse=True)):
        row = rows[slot]
        if row.get("n_ctx", 0) <= 0 or row["is_processing"] and "n_prompt_tokens" not in row:
            return False
        used = slot_usage(row)
        if i < len(costs):
            used = max(used + 4096, costs[i] + growth)
            if used > row["n_ctx"]:
                return False
        total += used
    return not profile.kv_unified or total + max(32768, profile.ctx_size // profile.parallel) <= profile.ctx_size


class Measurement:
    def __init__(self, sample, width, binding=""):
        self.binding = binding
        self.start = time.monotonic()
        self.sample = sample
        self.vram = [0] * len(sample.vram_free)
        self.ram = self.tokens = self.peak = 0
        self.cpu = 0.0
        self.width = width
        self.tail = None
        self.purposes = set()

    def update(self, sample, requests):
        self.vram = [max(peak, before - free) for peak, before, free in
                     zip(self.vram, self.sample.vram_free, sample.vram_free, strict=True)]
        self.ram = max(self.ram, self.sample.ram_free - sample.ram_free)
        self.cpu = max(self.cpu, self.sample.cpu_free - sample.cpu_free)
        self.purposes.update(r["purpose"] for r in requests)
        active = sum(r["streaming"] for r in requests)
        self.peak = max(active, self.peak)
        if self.tail is None and self.peak == self.width and active < self.width:
            self.tail = time.monotonic()

    def finish(self, success):
        end = time.monotonic()
        return dict(width=self.width, binding=self.binding, elapsedMs=(end - self.start) * 1000, success=success,
                    vram=self.vram, ram=self.ram, cpu=self.cpu, tokens=self.tokens, peak=self.peak,
                    tailMs=(end - self.tail) * 1000 if self.tail else 0.0, purposes=sorted(self.purposes))


class Capacity:
    """Owned by the vision loop. Index workers only read the published immutable limits."""

    def __init__(self, vision):
        self.vision = vision
        self.limit = self.target = self.index = 1
        self.overlap = False
        self.status = "checking"
        self._reproducible = False
        self.testing = False
        self.measurement = self.latest = self.profile = self.root = self.task = None
        self.tiers = {}
        self.key = ""
        self._bindings = {}
        self._streaks = None
        self._foreground = None
        self.embedding = self._worker = None
        self._invalidated = False
        self._index_grant = (0, frozenset(), False)

    def binding(self, purpose):
        return self._bindings.get(purpose, "")

    def _bind_purposes(self):
        for purpose in _PURPOSES:
            execution = self.vision.execution_for(purpose)
            self._bindings[purpose] = digest(self.key, purpose, self.vision.effort(purpose),
                                             execution.get("text", ""), execution.get("visual", ""),
                                             execution.get("transcription", "") if purpose == "ocr" else "")

    def index_grant(self, limit=None):
        deadline, widths, overlap = self._index_grant
        # A concrete batch can race the next sample after an embedding restart.
        # Overlap queries omit the limit and already hold the embedding lock.
        if time.monotonic_ns() >= deadline or limit is not None and self.changed():
            return 1, False
        return max((n for n in widths if limit is None or n <= limit), default=1), overlap

    @staticmethod
    def reason(code):
        # Keep the original diagnostic for older clients and pair it with the actual scheduling decision.
        return {"parallelReasonCode": code if code in _REASONS else "", "parallelReason": _REASONS.get(code, code)}

    def publish(self, reason=""):
        command = ""
        if self.status in ("invalid", "missing") and self._reproducible:
            command = _RECALIBRATE
            if not self.vision.scheduler.embedding.enabled:
                command = command.replace(" --hybrid", "")
        with self.vision._lock:
            self.vision._progress.update(parallelLimit=self.limit, parallelTarget=self.target,
                                         calibration=self.status, recalibrate=command,
                                         **self.reason(reason or self.status))

    def placement(self):
        return self.vision.scheduler.embedding.capacity_identity()

    def changed(self):
        return self._invalidated or self.embedding is not None and (
            self.placement() != self.embedding or self._worker != self.vision._resident)

    async def close(self):
        self._index_grant = (0, frozenset(), False)
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.__init__(self.vision)
        self.publish()

    async def start(self):
        await self.close()
        config = self.vision.manager.config
        try:
            self.root = cache.testing(config.path)
            # Keep the legacy calibration workload isolated even if telemetry fails.
            self.testing = self.root is not None
            directory = getattr(self.vision.manager, "directory", None)
            profile = await asyncio.to_thread(resources.profile, config, self.vision._stop.is_set,
                                              estimate=self.root is not None,
                                              snapshot=directory and directory / "models.ini")
            self.profile = profile
            if profile.parallel < 3 or not self.vision.identities.get("visual"):
                raise ValueError
            self.embedding = self.placement()
            self._worker = self.vision._resident
            if not getattr(self.vision.manager, "_allow_live", False):
                raise ValueError("主模型有无法核实的隐式配置")
            if self.vision.scheduler.embedding.enabled and not self.embedding[-1]:
                raise ValueError("嵌入模型尚未核实分配")
            allocation = await asyncio.to_thread(resources.allocation, self._worker, profile.pci)
            self.key = _binding(profile, self.vision._inputs or self.vision.execution, self.embedding, allocation)
            self._bind_purposes()
            if self.root:
                self.status = "testing"
                self.set_test_limit()
                self.vision.scheduler.log.info("资料并发隔离校准 GPU=%s PCI=%s 驻留字节=%s 全层参考估算MiB=%s",
                                               profile.devices, profile.pci, allocation, profile.fit_mib)
            else:
                self.status, tiers = cache.read(config.path, self.key)
                supported = set(self._bindings.values())
                self.tiers = {t["width"]: t for t in tiers if supported.intersection(t["bindings"])}
                if tiers and (not self.tiers or max(self.tiers) >= profile.parallel
                              or any(len(t["vram"]) != len(profile.pci) for t in tiers)):
                    self.status, self.tiers = "invalid", {}
                self.limit = max(self.tiers, default=1)
                if self.status in ("invalid", "missing"):
                    self._reproducible = await asyncio.to_thread(_supports_calibration, self.vision)
            if self.root or self.limit > 1:
                sampler = resources.Sampler(profile)
                await asyncio.to_thread(sampler.sample)
                await asyncio.sleep(0.25)
                sample = await asyncio.to_thread(sampler.sample)
                if self.changed() or not self.vision.current():
                    self._invalidated = True
                    raise ValueError("模型已换代")
                self.refresh(sample)
                self.task = asyncio.create_task(self.poll(sampler))
        except (OSError, ValueError, RuntimeError):
            self.status = "unsupported"
            self.root = None
            self.limit = 1
        # The first successful sample has already published its actual resource constraints.
        if self.task is None:
            self.publish()
        self.vision.scheduler.log.info("资料并发校准状态=%s 上限=%d", self.status, self.limit)

    def set_test_limit(self):
        self.limit = min(cache.width(self.root), self.profile.parallel - 1)
        # Admission during isolated measurements uses conservative starting
        # margins. These are never accepted as a production calibration.
        self.tiers = {
            n: dict(vram=[64 * _MIB * n] * len(self.profile.pci), ram=n * 256 * _MIB, cpu=float(n),
                    foreground=[256 * _MIB] * len(self.profile.pci), tokens=8192, embedding=n, overlap=False)
            for n in range(2, self.limit + 1)
        }

    def record(self, **data):
        if not self.root:
            return
        path = checked_path(self.root / "vision-measurements.jsonl")
        with open(path, "a", encoding="ascii", opener=lambda p, flags: os.open(
                p, flags | os.O_NOFOLLOW, 0o600)) as stream:
            stream.write(json.dumps(dict(key=self.key, **data), allow_nan=False) + "\n")

    def allowed(self, sample, tier, *, running=False):
        # The sample already excludes resident weights. While a wave is running,
        # only reserve the portion of the measured peak not yet reflected in free memory.
        base = self.measurement.sample if running else sample
        reserve = getattr(self.profile, "reserve", ()) or (0,) * len(sample.vram_free)
        if any(min(now, start - extra) < max(target, 256 * _MIB + max(256 * _MIB, foreground))
               for now, start, extra, foreground, target in
               zip(sample.vram_free, base.vram_free, tier["vram"], tier["foreground"], reserve, strict=True)):
            return False
        if min(sample.ram_free, base.ram_free - tier["ram"]) < 2 * 1024 * _MIB:
            return False
        return (sample.cpu_free >= 1 if running else sample.cpu_free >= 1 + max(1, tier["cpu"]))

    def refresh(self, sample):
        if self.latest and sample and sample.sampled_ns - self.latest.sampled_ns >= 10**9:
            # A blocked sampler cannot publish an explicit failure during the gap.
            self.refresh(None)
        self.latest = sample
        if sample is None:
            self._index_grant = (0, frozenset(), False)
            self._streaks = {}
            self.target = self.index = 1
            self.overlap = False
            self.publish("telemetry_stale")
            return
        if self.measurement:
            self.measurement.update(sample, self.vision._progress.get("requests", []))
        # Per-tier resource peaks are independent. A different width passing a
        # probe cannot count toward recovery of a previously ineligible tier.
        safe = {n for n, tier in self.tiers.items() if self.allowed(sample, tier)}
        old = self._streaks
        self._streaks = {n: 3 if old is None else min(3, old.get(n, 0) + 1) for n in safe}
        eligible = {n for n, count in self._streaks.items() if count == 3}
        self.target = max(eligible, default=1)
        indexes = {self.tiers[n].get("embedding", 1) for n in eligible}
        widths = frozenset(indexes & eligible)
        self.index = max(widths, default=1)
        self.overlap = self.tiers.get(self.target, {}).get("overlap", False)
        self._index_grant = (sample.sampled_ns + 10**9, widths, self.overlap)
        self.publish("" if self.target == self.limit else
                     "stabilizing" if self.target < max(safe, default=1) else "resource_pressure")

    async def poll(self, sampler):
        check = 0
        while True:
            await asyncio.sleep(0.25)
            try:
                if self.root and not self.measurement and time.monotonic() >= check:
                    self.set_test_limit()
                    check = time.monotonic() + 1
                sample = await asyncio.to_thread(sampler.sample)
                if self.changed() or not self.vision.current():
                    # Even a quick return to the same placement needs a fresh binding.
                    self._invalidated = True
                    self.refresh(None)
                    self.status = "invalid"
                    self.limit = 1
                    self.tiers.clear()
                    self.publish()
                    return
                self.refresh(sample if time.monotonic_ns() - sample.sampled_ns <= 10**9 else None)
                if self.root and self._foreground:
                    self._foreground.update(sample, [])
                    if time.monotonic() - self._foreground.start >= 4:
                        self.record(foreground=self._foreground.vram, binding=self._foreground.binding)
                        self._foreground = None
            except (OSError, ValueError, RuntimeError):
                self.refresh(None)

    def stale(self):
        return self.latest is None or time.monotonic_ns() - self.latest.sampled_ns >= 10**9

    def width(self, purpose=None):
        if self.stale():
            return 1
        limit = min(self.limit, self.target)
        if not purpose or self.testing:
            return limit
        binding = self.binding(purpose)
        if not binding:
            return 1
        return max((n for n, tier in self.tiers.items() if n <= limit and binding in tier["bindings"]), default=1)

    def _fits(self, rows, costs):
        # Lack of a verified pool allows the compatibility path. A known
        # exhausted pool must not silently admit even a singleton.
        if len(costs) == 1 and (not self.profile or self.profile.parallel == 1):
            return True
        growth = self.tiers.get(len(costs), {}).get("tokens", 8192)
        return fits(self.profile, rows, costs, growth)

    def exceeds_empty_pool(self, rows, cost):
        if (not self.profile or self.profile.parallel != len(rows)
                or not all(r.get("n_ctx", 0) > 0 for r in rows.values())):
            return False
        empty = {slot: {"n_ctx": row["n_ctx"], "is_processing": False} for slot, row in rows.items()}
        return not self._fits(empty, [cost])

    def begin(self, rows, costs, *, purpose=None):
        candidate = min(len(costs), self.width(purpose))
        for width in range(candidate, 0, -1):
            # Independent measurements need not have monotonically rising peaks.
            if width > 1 and (self.changed() or self._streaks is not None and self._streaks.get(width) != 3
                              or not self.allowed(self.latest, self.tiers[width])):
                continue
            if not self._fits(rows, costs[:width]):
                continue
            if width < candidate:
                self.publish("batch_pressure")
            elif self.target == self.limit:
                # Serial profiles have no polling task to clear an earlier KV wait.
                self.publish()
            if self.latest:
                self.measurement = Measurement(self.latest, width, self.binding(purpose))
            return width
        if costs and self.exceeds_empty_pool(rows, costs[0]):
            self.publish("context_exceeded")
        else:
            self.publish("context_wait")
        return 0

    def guard(self, rows, costs):
        if self.measurement:
            active = [slot_usage(row) for row in rows.values() if row["is_processing"]]
            self.measurement.tokens = max(self.measurement.tokens, max(active, default=0))
        if len(costs) == 1:
            return self._fits(rows, costs)
        if not self.measurement or self.stale() or self.changed() or len(costs) not in self.tiers:
            return False
        return self.allowed(self.latest, self.tiers[len(costs)], running=True) and self._fits(rows, costs)

    def end(self, success):
        wave, self.measurement = self.measurement, None
        if wave and self.latest:
            wave.update(self.latest, self.vision._progress.get("requests", []))
            report = wave.finish(success)
            self.vision.scheduler.log.debug("materials-vision width=%s peak=%s elapsedMs=%.1f tailMs=%.1f",
                                            wave.width, wave.peak, report["elapsedMs"], report["tailMs"])
            if self.root:
                self.record(**report)
                if not success:
                    self._foreground = Measurement(wave.sample, 0, wave.binding)
