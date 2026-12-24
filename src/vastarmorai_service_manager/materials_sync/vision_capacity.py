"""Admission against a measured GPU profile. No model loading or placement changes."""
from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import os
import time

from vastarmorai_mcp_runtime.paths import checked_path

from . import vision_calibration as cache
from . import vision_resources as resources

_MIB = 1024**2
_RECALIBRATE = (
    '.venv/bin/python -B -m tests.knowledge_live --package "$DEB" --sha256 "$SHA256" '
    '--llama-install "$LLAMA" --models-root "$MODELS" --samples "$SAMPLES" '
    '--small --hybrid --browser --calibrate 1 --calibration-target "$CONFIG"'
)
_REASONS = {
    "checking": "等待核对模型和设备",
    "missing": "尚无本机校准记录，使用单路",
    "invalid": "校准记录失效，请重新校准",
    "unsupported": "无法核实 GPU 容量或槽位配置，使用单路",
    "testing": "隔离测量中",
    "ready": "按已验证的最高可用并发调度",
}


def _binding(profile, identities, embedding):
    # Transcription includes temporary preset paths and unrelated model sections.
    values = ["vision-1", profile.fingerprint, identities["text"], identities["visual"], embedding]
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _usage(row):
    # n_prompt_tokens is the current token buffer, which may already include
    # decoded text. Never add the buffer and the generated count twice.
    decoded = row.get("next_token", [{}])[0].get("n_decoded", 0)
    return max(row.get("n_prompt_tokens", 0),
               row.get("n_prompt_tokens_processed", 0) + row.get("n_prompt_tokens_cache", 0) + decoded)


def fits(profile, rows, costs, growth):
    """Reserve the input, future growth and one foreground turn in the shared KV pool."""
    if len(rows) != profile.parallel or len(costs) >= len(rows):
        return False
    total = 0
    for i, slot in enumerate(sorted(rows, reverse=True)):
        row = rows[slot]
        if row.get("n_ctx", 0) <= 0 or row["is_processing"] and "n_prompt_tokens" not in row:
            return False
        used = _usage(row)
        if i < len(costs):
            used = max(used + 4096, costs[i] + growth)
            if used > row["n_ctx"]:
                return False
        total += used
    return not profile.kv_unified or total + max(32768, profile.ctx_size // profile.parallel) <= profile.ctx_size


class Measurement:
    def __init__(self, sample, width):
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
        return dict(width=self.width, elapsedMs=(end - self.start) * 1000, success=success,
                    vram=self.vram, ram=self.ram, cpu=self.cpu, tokens=self.tokens, peak=self.peak,
                    tailMs=(end - self.tail) * 1000 if self.tail else 0.0, purposes=sorted(self.purposes))


class Capacity:
    """Owned by the vision loop. Index workers only read the published immutable limits."""

    def __init__(self, vision):
        self.vision = vision
        self.limit = self.target = self.index = 1
        self.overlap = False
        self.status = "checking"
        self.testing = False
        self.measurement = self.latest = self.profile = self.root = self.task = None
        self.tiers = {}
        self.key = ""
        self._streaks = None
        self._foreground = None
        self._index_grant = (0, frozenset(), False)

    def index_grant(self, limit=None):
        deadline, widths, overlap = self._index_grant
        if time.monotonic_ns() >= deadline:
            return 1, False
        return max((n for n in widths if limit is None or n <= limit), default=1), overlap

    def publish(self, reason=""):
        command = ""
        if self.status in ("invalid", "missing"):
            command = _RECALIBRATE
            if not self.vision.scheduler.embedding.enabled:
                command = command.replace(" --hybrid", "")
        with self.vision._lock:
            self.vision._progress.update(parallelLimit=self.limit, parallelTarget=self.target,
                                         parallelReason=reason or _REASONS[self.status], calibration=self.status,
                                         recalibrate=command)

    def placement(self):
        return self.vision.scheduler.embedding.capacity_identity()

    async def close(self):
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
            profile = await asyncio.to_thread(resources.profile, config, self.vision._stop.is_set,
                                              estimate=self.root is not None)
            self.profile = profile
            if profile.parallel < 3 or not self.vision.identities.get("visual"):
                raise ValueError
            self.embedding = self.placement()
            self.key = _binding(profile, self.vision.identities, self.embedding)
            if self.root:
                self.status = "testing"
                self.set_test_limit()
                self.vision.scheduler.log.info("资料并发隔离校准 GPU=%s PCI=%s 估算MiB=%s",
                                               profile.devices, profile.pci, profile.fit_mib)
            else:
                self.status, tiers = cache.read(config.path, self.key)
                self.tiers = {t["width"]: t for t in tiers}
                if tiers and (max(self.tiers) >= profile.parallel
                              or any(len(t["vram"]) != len(profile.pci) for t in tiers)):
                    self.status, self.tiers = "invalid", {}
                self.limit = max(self.tiers, default=1)
            if self.root or self.limit > 1:
                sampler = resources.Sampler(profile)
                await asyncio.to_thread(sampler.sample)
                await asyncio.sleep(0.25)
                self.refresh(await asyncio.to_thread(sampler.sample))
                self.task = asyncio.create_task(self.poll(sampler))
        except (OSError, ValueError, RuntimeError):
            self.status = "unsupported"
            self.root = None
            self.limit = 1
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
        if any(min(now, start - extra) < 256 * _MIB + max(256 * _MIB, foreground)
               for now, start, extra, foreground in
               zip(sample.vram_free, base.vram_free, tier["vram"], tier["foreground"], strict=True)):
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
            self.publish("资源遥测已过期，使用单路")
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
                     "等待连续三次稳定采样" if self.target < max(safe, default=1) else "按显存、主存和可用处理器余量降档")

    async def poll(self, sampler):
        check = 0
        while True:
            await asyncio.sleep(0.25)
            try:
                if self.root and not self.measurement and time.monotonic() >= check:
                    self.set_test_limit()
                    check = time.monotonic() + 1
                sample = await asyncio.to_thread(sampler.sample)
                if self.placement() != self.embedding:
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
                        self.record(foreground=self._foreground.vram)
                        self._foreground = None
            except (OSError, ValueError, RuntimeError):
                self.refresh(None)

    def stale(self):
        return self.latest is None or time.monotonic_ns() - self.latest.sampled_ns >= 10**9

    def width(self):
        if self.stale():
            return 1
        return min(self.limit, self.target)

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

    def begin(self, rows, costs):
        candidate = min(len(costs), self.width())
        for width in range(candidate, 0, -1):
            # Independent measurements need not have monotonically rising peaks.
            if width > 1 and (self._streaks is not None and self._streaks.get(width) != 3
                              or not self.allowed(self.latest, self.tiers[width])):
                continue
            if not self._fits(rows, costs[:width]):
                continue
            if width < candidate:
                self.publish("按本批实测开销和上下文余量降档")
            elif self.target == self.limit:
                # Serial profiles have no polling task to clear an earlier KV wait.
                self.publish()
            if self.latest:
                self.measurement = Measurement(self.latest, width)
            return width
        if costs and self.exceeds_empty_pool(rows, costs[0]):
            self.publish("当前片段超过模型上下文容量，单独记录失败")
        else:
            self.publish("等待共享上下文释放，保留前台余量")
        return 0

    def guard(self, rows, costs):
        if self.measurement:
            active = [_usage(row) for row in rows.values() if row["is_processing"]]
            self.measurement.tokens = max(self.measurement.tokens, max(active, default=0))
        if len(costs) == 1:
            return self._fits(rows, costs)
        if not self.measurement or self.stale() or len(costs) not in self.tiers:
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
                    self._foreground = Measurement(wave.sample, 0)
