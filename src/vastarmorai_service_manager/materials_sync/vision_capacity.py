"""Per-channel admission against live resource samples and optional calibration. No model loading or placement changes."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
import time

from vastarmorai_mcp_runtime.paths import checked_path

from ..resource_models import slot_usage
from . import reasoning_policy
from . import vision_calibration as cache
from . import vision_resources as resources
from .slot_policy import background_limit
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
    "missing": "尚无本机校准记录，从单路自动评估并发容量",
    "invalid": "校准记录失效，从单路自动评估并发容量",
    "automatic": "按实测资源自动评估并发容量",
    "device_changed": "显卡或模型实例已变化，等待重新核实",
    "foreground_pressure": "按前台需求调整后台额度",
    "failure_backoff": "模型处理失败，降低并发重试",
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


def _binding(profile, identities, allocation=()):
    # Co-resident workloads affect live telemetry, never the identity of this model.
    values = ["generation-4", profile.fingerprint, allocation, identities["text"], identities.get("visual", "")]
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def fits(profile, rows, costs, growth, *, slots=None, foreground=0):
    """Count each physical slot exactly once, including idle KV left in the pool."""
    if len(rows) != profile.parallel or len(costs) > len(rows) or len(rows) > 1 and len(costs) == len(rows):
        return False
    selected = list(slots if slots is not None else sorted(rows, reverse=True))[:len(costs)]
    if len(set(selected)) != len(costs) or not rows.keys() >= set(selected):
        return False
    assigned = dict(zip(selected, costs, strict=True))
    total = other_busy = 0
    for slot, row in rows.items():
        if row.get("n_ctx", 0) <= 0 or row["is_processing"] and "n_prompt_tokens" not in row:
            return False
        used = slot_usage(row)
        if slot in assigned:
            used = max(used + 4096, assigned[slot] + growth)
        elif row["is_processing"]:
            other_busy += 1
        if used > row["n_ctx"]:
            return False
        total += used
    if not profile.kv_unified or len(rows) == 1:
        return True
    # Already dispatched work may outlive a quota cut. Queued foreground
    # prompts cannot grow KV until an occupied background slot is returned.
    available = len(rows) - len(assigned)
    reserved = max(other_busy, min(available, len(rows) - background_limit(len(rows), foreground)))
    # In-flight prompts are in total. Hold only their future growth and spare headroom.
    return total + max(8192 * reserved, profile.ctx_size // profile.parallel) <= profile.ctx_size


@dataclass
class _Track:
    """Only work completed at this binding advances its next width."""
    ceiling: int
    width: int = 1
    completed: int = 0
    stable: int = 0
    qualified: int = 1
    peak: resources.PeakCost = field(default_factory=lambda: resources.PeakCost(shared_pool=True))
    trials: dict[int, dict] = field(default_factory=dict)

    def reset(self, width=1, *, failed=False):
        # Completed short batches belong to the highest earned tier. A delayed
        # sample invalidates stability but does not undo successful work.
        if failed or width > self.qualified:
            self.completed = 0
        self.width = width
        self.stable = 0


class Measurement:
    def __init__(self, sample, width, binding=""):
        self.binding = binding
        self.shared = False
        self.assigned = set()
        self.foreground_start = None
        self.foreground_busy = False
        self.foreground_peak = None
        self.start = time.monotonic()
        self.sample = sample
        self.previous = sample
        self.vram = [0] * len(sample.vram_free)
        self.ram = self.tokens = self.peak = 0
        self.cpu = 0.0
        self.width = width
        self.tail = None
        self.purposes = set()

    def observe_foreground(self, sample):
        """Count only a verified worker sample during a shared calibration wave."""
        if not self.foreground_start or not self.foreground_busy or not sample or not sample.worker:
            return
        start, baseline = self.foreground_start
        if sample.sampled_ns <= start:
            return
        peak = self.foreground_peak or [0] * len(baseline)
        self.foreground_peak = [max(old, now - before) for old, before, now in
                                zip(peak, baseline, sample.worker.vram, strict=True)]

    def update(self, sample, requests):
        # A host free-memory or CPU delta also includes unrelated processes.
        # Use it to reject unsafe dispatches now, never as permanent per-lane cost.
        before, latest = getattr(self.sample, "worker", None), getattr(sample, "worker", None)
        if before and latest:
            self.observe_foreground(sample)
            self.vram = [max(peak, now - initial) for peak, initial, now in
                         zip(self.vram, before.vram, latest.vram, strict=True)]
            self.ram = max(self.ram, latest.rss - before.rss)
            elapsed = (sample.sampled_ns - self.previous.sampled_ns) / 1e9
            if elapsed > 0 and self.previous.worker:
                self.cpu = max(self.cpu, (latest.cpu_seconds - self.previous.worker.cpu_seconds) / elapsed)
        self.previous = sample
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
    """Owned by the main model loop, with a separate ramp per execution binding."""

    def __init__(self, vision):
        self.vision = vision
        self.limit = self.target = 1
        self._budget = None
        self._demand = 0
        self._waiting = 0
        self._tracks = {}
        self._unmeasured = None
        self._reason = ""
        self.status = "checking"
        self._reproducible = False
        self.testing = False
        self.measurement = self.latest = self.profile = self.root = self.task = None
        self.tiers = {}
        self.key = ""
        self._bindings = {}
        self._streaks = None
        self._worker = None
        self._invalidated = False
        self._resource_wait = False

    @property
    def parallel(self):
        return self.profile.parallel if self.profile else getattr(self.vision, "_verified_parallel", 1) or 1

    def set_pressure(self, limit: int, foreground: int, waiting: int = 0):
        """A zero-token grant blocks even singleton fallbacks and pre-claimed work."""
        budget = max(0, min(limit, background_limit(self.parallel, foreground)))
        if (self._budget, self._demand, self._waiting) == (budget, foreground, waiting):
            return
        self._budget, self._demand, self._waiting = budget, foreground, waiting
        self._share()
        if not budget:
            for track in self._tracks.values():
                track.reset()
            if self._tracks:
                self.target = 1
        self.publish(self._reason)

    def _share(self):
        wave = self.measurement
        if not wave:
            return
        # A short burst can lower the budget and finish between two polls.
        # An observed cut excludes background-only evidence even then.
        wave.shared |= bool(self._demand or self._budget is not None
                            and self._budget < background_limit(self.parallel, 0))
        if not self.root:
            return
        if self._demand <= self._waiting:
            wave.foreground_start = None
            wave.foreground_busy = False
        elif not wave.foreground_start and not self.stale() and getattr(self.latest, "worker", None):
            # A new burst must establish its own overlap with this exact wave.
            wave.foreground_start = time.monotonic_ns(), self.latest.worker.vram

    def binding(self, purpose, channel=None):
        if channel is None:
            channel = "transcription" if purpose == "ocr" else "text"
        return self._bindings.get((purpose, channel), "")

    def _bind_purposes(self):
        for purpose in _PURPOSES:
            execution = self.vision.execution_for(purpose)
            channels = ("transcription",) if purpose == "ocr" else ("text", "visual")
            for channel in channels:
                self._bindings[purpose, channel] = digest(
                    self.key, purpose, self.vision.effort(purpose), channel, execution.get(channel, ""))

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
        self._reason = reason
        budget = background_limit(self.parallel, 0) if self._budget is None else self._budget
        if self._invalidated:
            reason = "device_changed"
        elif self._budget is not None and budget < self.target:
            reason = "foreground_pressure"
        elif self._resource_wait:
            reason = "resource_pressure"
        with self.vision._lock:
            self.vision._progress.update(parallelLimit=self.limit, parallelTarget=self.width(),
                                         parallelBudget=budget, parallelForeground=self._demand,
                                         parallelForegroundWaiting=self._waiting,
                                         calibration=self.status, recalibrate=command,
                                         **self.reason(reason or self.status))

    def changed(self):
        return self._invalidated or self._worker is not None and self._worker != self.vision._resident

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
            directory = getattr(self.vision.manager, "directory", None)
            profile = await asyncio.to_thread(resources.profile, config, self.vision._stop.is_set,
                                              estimate=self.root is not None,
                                              snapshot=directory and directory / "models.ini")
            self.profile = profile
            if not 1 <= profile.parallel <= cache.MAX_WIDTH:
                raise ValueError
            self._worker = self.vision._resident
            if not getattr(self.vision.manager, "_allow_live", False):
                raise ValueError("主模型有无法核实的隐式配置")
            allocation = await asyncio.to_thread(resources.allocation, self._worker, profile.pci)
            self.key = _binding(profile, self.vision._inputs or self.vision.execution, allocation)
            self._bind_purposes()
            if self.root:
                self.status = "testing"
                self.set_test_limit()
                self.vision.scheduler.log.info("资料并发隔离校准 GPU=%s PCI=%s 驻留字节=%s 全层参考估算MiB=%s",
                                               profile.devices, profile.pci, allocation, profile.fit_mib)
            else:
                self.status, tiers = cache.read(config.path, self.key)
                supported = set(self._bindings.values())
                self.limit = background_limit(profile.parallel, 0)
                matched = [t for t in tiers if t["binding"] in supported]
                if tiers and (not matched or any(t["width"] > self.limit or len(t["vram"]) != len(profile.pci)
                                                 for t in matched)):
                    self.status, matched = "invalid", []
                for binding in supported:
                    trials = {t["width"]: t for t in matched if t["binding"] == binding}
                    self._tracks[binding] = _Track(max(trials, default=self.limit), trials=trials)
                if self.status in ("invalid", "missing"):
                    self._reproducible = await asyncio.to_thread(_supports_calibration, self.vision)
            sampler = resources.Sampler(profile, worker=self._worker)
            try:
                await asyncio.to_thread(sampler.sample)
                await asyncio.sleep(0.25)
                sample = await asyncio.to_thread(sampler.sample)
            except resources.DeviceChanged:
                self._invalidated = True
                raise
            except (OSError, ValueError, RuntimeError):
                # A temporary host counter failure must not permanently disable the sampler.
                sample = None
            if self.changed() or not self.vision.current():
                self._invalidated = True
                raise ValueError("模型已换代")
            self.refresh(sample)
            self.task = asyncio.create_task(self.poll(sampler))
        except (OSError, ValueError, RuntimeError) as exc:
            self.vision.scheduler.log.debug("主模型容量探测未完成 (%s)", type(exc).__name__)
            self.status = "unsupported"
            self.root = None
            self.limit = 1
        # The first successful sample has already published its actual resource constraints.
        if self.task is None:
            self.publish()
        self.vision.scheduler.log.info("资料并发校准状态=%s 上限=%d", self.status, self.limit)

    def set_test_limit(self):
        self.limit = min(cache.width(self.root), background_limit(self.parallel, 0))
        # Admission during isolated measurements uses conservative starting
        # margins. These are never accepted as a production calibration.
        self.tiers = {
            n: dict(vram=[64 * _MIB * n] * len(self.profile.pci), ram=n * 256 * _MIB, cpu=float(n),
                    foreground=[256 * _MIB] * len(self.profile.pci), tokens=8192, overlap=False)
            for n in range(2, self.limit + 1)
        }

    def record(self, **data):
        if not self.root:
            return
        path = checked_path(self.root / "vision-measurements.jsonl")
        with open(path, "a", encoding="ascii", opener=lambda p, flags: os.open(
                p, flags | os.O_NOFOLLOW, 0o600)) as stream:
            stream.write(json.dumps(dict(key=self.key, **data), allow_nan=False) + "\n")

    def allowed(self, sample, tier, *, running=False, expanding=False):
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
        return sample.cpu_free >= 1 and (running and not expanding or base.cpu_free >= 1 + max(1, tier["cpu"]))

    def _tier(self, binding, width):
        """Use measured peaks as minima, including those from optional manual trials."""
        track = self._tracks.get(binding)
        if not track:
            return self.tiers.get(width)
        cards = len(self.profile.pci)
        tier = track.peak.estimate(width, cards)
        tier.update(foreground=[256 * _MIB] * cards, tokens=8192)
        if measured := track.trials.get(width):
            for k in ("ram", "cpu", "tokens"):
                tier[k] = max(tier[k], measured[k])
            for k in ("vram", "foreground"):
                tier[k] = list(map(max, tier[k], measured[k]))
        return tier

    def _advance(self, binding, track):
        # Publication and index work may briefly consume CPU or delay a sample.
        # Recover a previously earned tier one step at a time without redoing
        # inference. A new execution binding starts with no such credit.
        if (track.stable >= 3 and (track.completed >= track.width or track.width < track.qualified)
                and track.width < track.ceiling):
            if (self.width() and track.width < (self.limit if self._budget is None else self._budget)
                    and self.allowed(self.latest, self._tier(binding, track.width + 1),
                                     running=self.measurement is not None, expanding=True)):
                track.reset(track.width + 1)
                track.qualified = max(track.qualified, track.width)

    def _sample_tracks(self, sample):
        limited = False
        reserve = self.profile.reserve or (0,) * len(sample.vram_free)
        self._resource_wait = (sample.ram_free < 2 * 1024 * _MIB or any(
            available < max(floor, 512 * _MIB)
            for available, floor in zip(sample.vram_free, reserve, strict=True)))
        for binding, track in self._tracks.items():
            live = self.measurement is not None
            if live and self.measurement.binding != binding and track.width >= track.qualified:
                continue
            while track.width > 1 and not self.allowed(sample, self._tier(binding, track.width), running=live):
                track.reset(track.width - 1)
                limited = True
            if track.width < track.ceiling:
                if self.allowed(sample, self._tier(binding, track.width + 1), running=live, expanding=True):
                    track.stable = min(3, track.stable + 1)
                    if not live or track.width < track.qualified:
                        self._advance(binding, track)
                else:
                    track.stable = 0
                    limited = True
        self.target = max(t.width for t in self._tracks.values())
        self.publish("resource_pressure" if limited and self.target == 1 else
                     "automatic" if self.target > 1 else "")

    def refresh(self, sample):
        if self.latest and sample and sample.sampled_ns - self.latest.sampled_ns >= 10**9:
            # A blocked sampler cannot publish an explicit failure during the gap.
            self.refresh(None)
        self.latest = sample
        if sample is None:
            self._streaks = {}
            self.target = 1
            for track in self._tracks.values():
                track.reset()
            self.publish("telemetry_stale")
            return
        if self.measurement:
            self.measurement.update(sample, self.vision._progress.get("requests", []))
        if self._tracks:
            self._sample_tracks(sample)
            return
        # Isolated calibration asks for an explicit trial width. A smaller batch
        # still has to pass the resource checks for its own tier.
        safe = {n for n, tier in self.tiers.items() if self.allowed(sample, tier)}
        old = self._streaks
        self._streaks = {n: 3 if old is None else min(3, old.get(n, 0) + 1) for n in safe}
        self.target = max((n for n, count in self._streaks.items() if count == 3), default=1)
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
            except resources.DeviceChanged:
                self._invalidated = True
                self.refresh(None)
                return
            except (OSError, ValueError, RuntimeError):
                self.refresh(None)

    def stale(self):
        return self.latest is None or time.monotonic_ns() - self.latest.sampled_ns >= 10**9

    def width(self, purpose=None, channel=None):
        if self._budget == 0 or self._invalidated or self._resource_wait:
            return 0
        if self.stale():
            return 1
        limit = min(self.limit, self.target)
        if self._budget is not None:
            limit = min(limit, self._budget)
        if not purpose or self.testing:
            return limit
        if self._tracks:
            if channel is not None:
                track = self._tracks.get(self.binding(purpose, channel))
                return min(limit, track.width) if track else 1
            return min(limit, max((self._tracks[b].width for (name, _), b in self._bindings.items()
                                   if name == purpose and b in self._tracks), default=1))
        binding = self.binding(purpose, channel)
        return max((n for n, tier in self.tiers.items() if n <= limit and binding in tier["bindings"]), default=1)

    def _fits(self, rows, costs, slots=None, tier=None, *, empty=False):
        if not self.profile:
            return len(costs) == 1
        growth = (tier or {}).get("tokens", 8192)
        return fits(self.profile, rows, costs, growth, slots=slots, foreground=0 if empty else self._demand)

    def exceeds_empty_pool(self, rows, cost):
        if (not self.profile or self.profile.parallel != len(rows)
                or not all(r.get("n_ctx", 0) > 0 for r in rows.values())):
            return False
        empty = {slot: {"n_ctx": row["n_ctx"], "is_processing": False} for slot, row in rows.items()}
        return not self._fits(empty, [cost], empty=True)

    def begin(self, rows, costs, *, purpose=None, slots=None, channel=None):
        if self.changed() or not costs:
            return 0
        binding = self.binding(purpose, channel)
        candidate = min(len(costs), self.width(purpose, channel))
        if not candidate:
            return 0
        for width in range(candidate, 0, -1):
            tier = self._tier(binding, width)
            if width > 1 and (not tier or not self.allowed(self.latest, tier)
                              or not self._tracks and self._streaks is not None and self._streaks.get(width) != 3):
                continue
            if width == 1 and self._tracks and tier and not self.stale() and not self.allowed(self.latest, tier):
                self.publish("resource_pressure")
                return 0
            if not self._fits(rows, costs[:width], slots, tier):
                continue
            if width < candidate:
                self.publish("batch_pressure")
            elif self.target == self.limit:
                self.publish()
            if self.stale():
                # A safe singleton without a baseline can fail, but cannot
                # contribute a resource measurement or promotion credit.
                self._unmeasured = binding
            else:
                self.measurement = Measurement(self.latest, width, binding)
                if self.root:
                    self.measurement.assigned = set((slots if slots is not None else sorted(rows, reverse=True))[:width])
                self._share()
            return width
        self.publish("context_exceeded" if self.exceeds_empty_pool(rows, costs[0]) else "context_wait")
        return 0

    def guard(self, rows, costs, slots=None):
        if self.changed() or self._resource_wait:
            return False
        if not costs:
            return True
        wave = self.measurement
        if wave:
            own = set(slots[:len(costs)] if slots is not None else sorted(rows, reverse=True)[:len(costs)])
            active = [slot_usage(row) for i, row in rows.items() if i in own and row["is_processing"]]
            if wave.foreground_start:
                # A cached read of a just-finished sibling is not evidence of
                # foreground work, even once that slot leaves the held set.
                wave.foreground_busy = bool(active) and any(
                    row["is_processing"] for i, row in rows.items() if i not in wave.assigned)
                wave.observe_foreground(self.latest)
            wave.tokens = max(wave.tokens, max(active, default=0))
        # The live wave keeps the resource and growth estimates it passed at
        # admission. Finishing a lane does not turn it into a different trial.
        tier = self._tier(wave.binding, wave.width) if wave else None
        if len(costs) > 1 and (not tier or self.stale() or not self.allowed(self.latest, tier, running=True)):
            return False
        return self._fits(rows, costs, slots, tier)

    def end(self, success, *, failure=False):
        wave = self.measurement
        track = self._tracks.get(wave.binding if wave else self._unmeasured)
        self._unmeasured = None
        if failure and track:
            # A confirmed inference failure invalidates previously learned capacity
            # even when the sampler is unavailable. Never learn from stale peaks.
            width = wave.width if wave else 1
            track.reset(max(1, min(track.width, width) // 2), failed=True)
            track.qualified = track.width
            if not wave or self.stale():
                self.target = max(t.width for t in self._tracks.values())
                self.publish("failure_backoff")
        if wave and self.latest:
            wave.update(self.latest, self.vision._progress.get("requests", []))
            report = wave.finish(success)
            self.vision.scheduler.log.debug("materials-vision width=%s peak=%s elapsedMs=%.1f tailMs=%.1f",
                                            wave.width, wave.peak, report["elapsedMs"], report["tailMs"])
            if track and not self.stale():
                if not wave.shared and (success or failure):
                    track.peak.observe(wave.width, wave.vram, wave.ram, wave.cpu)
                if success and not failure and self._budget != 0 and track.width >= track.qualified:
                    track.completed = min(track.width, track.completed + wave.width)
                    self._advance(wave.binding, track)
                self.target = max(t.width for t in self._tracks.values())
                next_tier = self._tier(wave.binding, min(track.ceiling, track.width + 1))
                self.vision.scheduler.log.debug(
                    "materials-vision-capacity binding=%s success=%s width=%d target=%d stable=%d "
                    "cpuFree=%.2f workerCpu=%.2f nextCpu=%.2f ramFree=%d workerRam=%d nextRam=%d "
                    "vramFree=%s workerVram=%s nextVram=%s",
                    wave.binding, success, wave.width, track.width, track.stable,
                    self.latest.cpu_free, wave.cpu, next_tier["cpu"], self.latest.ram_free, wave.ram,
                    next_tier["ram"], self.latest.vram_free, wave.vram, next_tier["vram"])
                self.publish("failure_backoff" if failure else "automatic")
            self.measurement = None
            if self.root:
                if not wave.shared:
                    self.record(**report)
                elif success and not failure and wave.foreground_peak is not None and not self.stale():
                    # Shared CPU, RAM and VRAM peaks cannot qualify a background cost.
                    self.record(foreground=wave.foreground_peak, binding=wave.binding, width=wave.width)
        else:
            self.measurement = None
