"""Admission and backoff independent of the host's installed accelerator."""

from contextlib import nullcontext
from dataclasses import replace
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager.materials_sync import vision_capacity as capacity
from vastarmorai_service_manager.materials_sync.vision_resources import Profile, Sample, WorkerUsage


M = 1024**2


def runtime(tmp_path):
    profile = Profile("hw", "build", "driver", ("a", "b"), ("first", "second"), (32768*M,) * 2, 524288, 8, True)
    vision = SimpleNamespace(_lock=threading.Lock(), _progress={})
    control = capacity.Capacity(vision)
    control.profile = profile
    control.limit = 3
    control.tiers = {
        i: dict(vram=[128*M*i, 128*M*i], ram=512*M*i, cpu=i, foreground=[256*M, 256*M], tokens=8192,
                overlap=False)
        for i in (2, 3)
    }
    control.status = "ready"
    return control


def sample(**changes):
    return replace(Sample(time.monotonic_ns(), (2048*M, 1500*M), 8*1024*M, 12, 10), **changes)


def slots():
    return {i: {"id": i, "is_processing": False, "n_ctx": 524288} for i in range(8)}


def resident(vision, monkeypatch):
    vision.manager._allow_live = True
    vision._resident = (5215, 33, 5.0)
    if vision.scheduler.embedding.enabled:
        vision.scheduler.embedding._placement("embedding", "CPU", 4096, "", "d" * 64)
    monkeypatch.setattr(vision, "current", lambda: True)
    monkeypatch.setattr(capacity.resources, "allocation", lambda worker, pci: (100, 200))


@pytest.mark.parametrize("bad", [dict(vram_free=(730*M, 2048*M)), dict(vram_free=(2048*M, 730*M)),
                                 dict(ram_free=3000*M), dict(cpu_free=1.9),
                                 dict(pool_cores=12, pool_free=1.9)])
def test_highest_supported_width_and_pressure_recovery(tmp_path, bad):
    control = runtime(tmp_path)
    progress = control.vision._progress
    control.refresh(sample())
    assert control.width() == 3
    assert progress["parallelReasonCode"] == "ready"
    control.refresh(sample(vram_free=(819*M, 2000*M)))
    assert control.width() == 2
    control.refresh(sample(**bad))
    assert control.width() == 1
    assert progress["parallelReasonCode"] == "resource_pressure"
    for n in (1, 1, 3):
        control.refresh(sample())
        assert control.width() == n
        assert progress["parallelReasonCode"] == ("ready" if n == 3 else "stabilizing")
    control.refresh(None)
    assert progress["parallelReasonCode"] == "telemetry_stale" and progress["calibration"] == "ready"
    assert control.width() == 1
    control.latest = sample(sampled_ns=time.monotonic_ns() - 10**9 - 1)
    assert control.width() == 1


def test_custom_scheduler_diagnostic_has_no_inferred_code(tmp_path):
    control = runtime(tmp_path)
    control.publish()
    assert control.vision._progress["parallelReasonCode"] == "ready"
    control.publish(reason="其他调度诊断")
    assert control.vision._progress["parallelReason"] == "其他调度诊断"
    assert not control.vision._progress["parallelReasonCode"]


def test_idle_cache_and_shared_kv_growth(tmp_path):
    control = runtime(tmp_path)
    profile = control.profile
    rows = slots()
    assert capacity.fits(profile, rows, [20000]*3, 8192)
    rows[0].update(n_prompt_tokens=390000)
    assert not capacity.fits(profile, rows, [20000]*3, 8192)
    control.refresh(sample())
    assert control.begin(rows, [20000]*3) == 2
    assert control.vision._progress["parallelReasonCode"] == "batch_pressure"
    rows[7].update(is_processing=True, n_prompt_tokens=20000, n_prompt_tokens_cache=19000,
                   n_prompt_tokens_processed=1000, next_token=[{"n_decoded": 1000}])
    assert control.guard(rows, [20000]*2)
    rows[7]["next_token"][0]["n_decoded"] = 22000
    assert not control.guard(rows, [20000]*2)
    assert not capacity.fits(profile, {0: rows[0]}, [100], 8192)
    assert not capacity.fits(profile, slots(), [2**31], 8192)


def test_inflight_peak_reserved_once(tmp_path):
    control = runtime(tmp_path)
    rows = slots()
    control.refresh(sample(vram_free=(1024*M,)*2))
    assert control.begin(rows, [16384]*3) == 3
    control.refresh(sample(vram_free=(655*M,)*2))
    assert control.guard(rows, [16384]*3)
    control.refresh(sample(vram_free=(480*M,)*2))
    assert not control.guard(rows, [16384]*3)
    control.refresh(None)
    assert not control.guard(rows, [16384]*3)


def test_per_card_reserve_corrects_wave_admission(tmp_path):
    control = runtime(tmp_path)
    control.profile = replace(control.profile, reserve=(2048*M, 3072*M))
    control.refresh(sample(vram_free=(2432*M, 3328*M)))
    assert control.width() == 2
    assert control.begin(slots(), [1000]*3) == 2
    control.refresh(sample(vram_free=(2176*M, 3072*M)))
    assert control.width() == 1
    assert control.guard(slots(), [1000]*2)
    control.refresh(sample(vram_free=(2176*M, 3072*M - 1)))
    assert not control.guard(slots(), [1000]*2)


def test_calibration_binding_and_aggregates(tmp_path, monkeypatch):
    # This test explicitly enables the Linux-only measurement stream.
    if not hasattr(capacity.os, "O_NOFOLLOW"):
        nofollow = 1 << 40

        def linux_open(path, flags, mode):
            assert flags & nofollow and mode == 0o600
            return os.open(path, flags & ~nofollow, mode)

        monkeypatch.setattr(capacity, "os", SimpleNamespace(O_NOFOLLOW=nofollow, open=linux_open))

    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control.root = tmp_path
    identities = {"text": "source", "visual": "model", "transcription": "temporary"}
    key = capacity._binding(control.profile, identities)
    assert key != capacity._binding(control.profile, identities, cpu=("partition", 12, 7))
    assert key == capacity._binding(control.profile, dict(identities, transcription="other"))
    assert key != capacity._binding(control.profile, dict(identities, visual="new"))
    assert key != capacity._binding(replace(control.profile, fingerprint="other"), identities)
    assert (capacity._binding(control.profile, identities, (11, 22))
            != capacity._binding(control.profile, identities, (22, 11)))
    control.key = key
    control.refresh(sample(worker=WorkerUsage((0, 0), 0, 0)))
    control.begin(slots(), [20000]*2)
    control.vision._progress["requests"] = [dict(purpose="verify", streaming=True)] * 2
    control.refresh(sample(vram_free=(1920*M, 1400*M), worker=WorkerUsage((128*M, 100*M), 0, 0)))
    control.vision._progress["requests"] = []
    control.end(True)
    path = tmp_path / "vision-measurements.jsonl"
    result = json.loads(path.read_bytes())
    assert result["peak"] == result["width"] == 2
    assert result["vram"] == [128*M, 100*M] and result["success"]
    assert result["purposes"] == ["verify"]
    assert path.stat().st_nlink == 1
    if os.name != "nt":
        assert not path.stat().st_mode & 0o077


@pytest.mark.parametrize("case", ["mixed", "already-active", "waiting", "no-overlap", "no-sample",
                                   "no-counter", "finished-slot", "missed-burst", "failure"])
def test_shared_calibration_records_only_observed_foreground_worker_peak(tmp_path, monkeypatch, case):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control.root = tmp_path
    binding = "f" * 64
    control._bindings["verify", "text"] = binding
    control._tracks[binding] = track = capacity._Track(3, width=2, qualified=2)
    now = time.monotonic_ns()
    monkeypatch.setattr(capacity, "time", SimpleNamespace(monotonic_ns=lambda: now, monotonic=lambda: now / 1e9))
    records = []
    monkeypatch.setattr(control, "record", lambda **row: records.append(row))

    def measure(first, second, cpu):
        nonlocal now
        now += 250_000_000
        usage = WorkerUsage((first*M, second*M), (first + second)*M, cpu)
        control.refresh(sample(sampled_ns=now, worker=None if case == "no-counter" else usage))

    rows = slots()
    measure(1000, 2000, 1)
    if case == "already-active":
        control.set_pressure(6, 1)
    assert control.begin(rows, [1000, 1000], purpose="verify", slots=[7, 3]) == 2
    if case != "already-active":
        measure(1200, 2200, 3)
    if case == "missed-burst":
        control.set_pressure(0, 0)
    else:
        control.set_pressure(3, 5, 5 if case == "waiting" else 1)
    for i in (7, 3):
        rows[i].update(is_processing=True, n_prompt_tokens=1000)
    if case not in ("no-overlap", "finished-slot"):
        rows[0].update(is_processing=True, n_prompt_tokens=2000)
    kept = [7] if case == "finished-slot" else [7, 3]
    assert control.guard(rows, [1000] * len(kept), slots=kept)
    if case != "no-sample":
        measure(1500, 2210, 9)
        measure(1300, 2480, 17)
    control.set_pressure(6, 0)
    # Later work must not inflate a settled foreground peak.
    measure(4000, 5000, 25)
    control.end(case != "failure", failure=case == "failure")
    if case in ("mixed", "already-active"):
        extra = 200 if case == "already-active" else 0
        assert records == [dict(binding=binding, width=2, foreground=[(300+extra)*M, (280+extra)*M])]
    else:
        assert not records
    assert not track.peak.cpu and not track.peak.ram and not track.peak.vram


async def test_initial_resource_pressure_is_not_replaced_by_the_calibration_label(tmp_path, monkeypatch):
    from tests.fixtures.vision import _runtime

    vision = _runtime()
    resident(vision, monkeypatch)
    vision.manager.config = SimpleNamespace(path=tmp_path / "config")
    vision.identities = vision.execution = {"visual": "picture", "text": "reader"}
    measured = runtime(tmp_path)
    tiers = [dict(tier, width=n) for n, tier in measured.tiers.items()]
    monkeypatch.setattr(capacity.cache, "testing", lambda _: None)

    def measured_tiers(*_):
        binding = vision.capacity.binding("understand")
        return "ready", [dict(t, binding=binding) for t in tiers]

    monkeypatch.setattr(capacity.cache, "read", measured_tiers)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: measured.profile)
    monkeypatch.setattr(capacity.resources, "Sampler", lambda _, **kw: SimpleNamespace(sample=lambda: sample(cpu_free=1)))
    try:
        await vision.capacity.start()
        state = vision.snapshot()["visionProgress"]
        assert state["calibration"] == "ready" and state["parallelTarget"] == 1
        assert state["parallelReasonCode"] == "resource_pressure" and "降档" in state["parallelReason"]
    finally:
        await vision.capacity.close()


def test_stalled_sampler_revokes_capacity_and_ui_until_three_valid_samples(tmp_path, monkeypatch):
    from tests.fixtures.vision import _runtime

    vision = _runtime()
    control = runtime(tmp_path)
    vision.capacity, control.vision = control, vision
    first = sample()
    control.refresh(first)
    assert vision.parallelism == 3
    now = first.sampled_ns + 1_100_000_000
    monkeypatch.setattr(capacity, "time", SimpleNamespace(monotonic_ns=lambda: now))
    assert vision.parallelism == 1
    expired = vision.snapshot()["visionProgress"]
    assert expired["parallelTarget"] == 1 and expired["parallelReasonCode"] == "telemetry_stale"
    assert "已过期" in expired["parallelReason"] and vision._progress["parallelReasonCode"] == "ready"
    for width in [1, 1, 3]:
        control.refresh(replace(first, sampled_ns=now))
        assert vision.parallelism == width
        assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == ("ready" if width == 3 else "stabilizing")
        now += 250_000_000


def test_invalid_placement_revokes_the_entire_grant(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())
    assert control.begin(slots(), [4000, 4000]) == 2
    control.refresh(None)
    assert not control.guard(slots(), [4000, 4000])
    assert control.width() == 1


async def test_replacement_loses_current_grants_before_next_poll(tmp_path, monkeypatch):
    from tests.fixtures.vision import _runtime

    control = runtime(tmp_path)
    control.vision = _runtime(hybrid=True)
    resident(control.vision, monkeypatch)
    control._worker = control.vision._resident
    control.refresh(sample())
    assert control.begin(slots(), [5000, 5000]) == 2
    control.vision.scheduler.embedding._placement("embedding", "CPU", 0, "")
    assert control.guard(slots(), [5000, 5000])
    control.vision._resident = (5215, 33, 7.0)
    assert not control.guard(slots(), [5000, 5000])
    control.end(False)
    assert not control.begin(slots(), [5000, 5000])
    await control.poll(SimpleNamespace(sample=sample))
    control.vision._resident = control._worker
    assert control.changed() and control.status == "invalid"


@pytest.mark.parametrize("missing", ["implicit", "worker"])
async def test_missing_allocation_keeps_known_pool_but_grants_no_parallelism(tmp_path, monkeypatch, missing):
    from tests.fixtures.vision import _runtime

    vision = _runtime(hybrid=True)
    resident(vision, monkeypatch)
    vision.manager.config = SimpleNamespace(path=tmp_path / "config")
    vision.identities = vision.execution = {"visual": "picture", "text": "reader"}
    profile = runtime(tmp_path).profile
    monkeypatch.setattr(capacity.cache, "testing", lambda _: None)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: profile)
    monkeypatch.setattr(capacity.cache, "read", lambda *_: pytest.fail("unverified cache access"))
    if missing == "implicit":
        vision.manager._allow_live = False
    elif missing == "worker":
        def unavailable(*args):
            raise ValueError
        monkeypatch.setattr(capacity.resources, "allocation", unavailable)
    control = vision.capacity
    await control.start()
    assert control.status == "unsupported" and control.profile is profile
    assert control.width() == 1
    assert not control.changed()
    vision._resident = (5215, 33, 7.0)
    assert control.changed()
    await control.close()


@pytest.mark.parametrize("higher_peak", [
    {"cpu": 10}, {"ram": 7*1024*M}, {"vram": [1000*M, 1010*M]},
])
def test_admission_rechecks_actual_tier_on_short_batch_or_kv_pressure(tmp_path, higher_peak):
    control = runtime(tmp_path)
    control.tiers[2].update(higher_peak)
    control.refresh(sample())
    assert control.width() == 3
    assert control.begin(slots(), [20000]*2) == 1
    rows = slots()
    rows[0]["n_prompt_tokens"] = 390000
    assert control.begin(rows, [20000]*3) == 1


def test_known_full_kv_pauses_even_one_request_and_stops_growth(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())
    rows = slots()
    rows[0]["n_prompt_tokens"] = 480000
    assert not control.begin(rows, [20000])
    assert control.begin(slots(), [20000]) == 1
    assert not control.guard(rows, [20000])
    control.profile = None
    assert control.begin(rows, [20000]) == 1


@pytest.mark.parametrize("hybrid", [True, False])
@pytest.mark.parametrize("change", ["default", "manual", "other", "custom", "arguments", "device", "timeout"])
async def test_recalibration_command_uses_active_index_policy(tmp_path, monkeypatch, hybrid, change):
    from tests.fixtures.vision import _runtime
    from vastarmorai_service_manager.installation import default_root
    from vastarmorai_service_manager.preset import render_preset

    vision = _runtime(hybrid)
    resident(vision, monkeypatch)
    root = default_root()
    raw = json.loads((root / "vastarmorai.json").read_bytes())
    vision.manager.directory = tmp_path
    vision.manager.config = SimpleNamespace(path=tmp_path / "config", raw=raw, models_root=tmp_path,
                                            embedding_preset=root / raw["embeddingServer"]["modelsPreset"])
    vision._alias = "Ornith-1.5-35B-A3B" if change == "other" else "SmartXH"
    rendered = render_preset(root / "configure" / (vision._alias + ".ini"), tmp_path, validate_files=False)
    if change == "custom":
        rendered += "\nparallel = 12\n"
    if change == "arguments":
        raw["llamaServer"]["arguments"].append("--no-mmap")
    if change == "device":
        raw["embeddingServer"]["device"] = "cpu"
    if change == "timeout":
        source = vision.manager.config.embedding_preset
        destination = tmp_path / source.name
        destination.write_bytes(source.read_bytes())
        profile = json.loads(source.with_suffix(".embedding.json").read_bytes())
        profile["backgroundTimeoutSeconds"] += 1
        destination.with_suffix(".embedding.json").write_text(json.dumps(profile))
        vision.manager.config.embedding_preset = destination
    (tmp_path / "models.ini").write_text(rendered, encoding="utf-8", newline="\n")
    vision.levels = ("brief", "full")
    vision.level = "brief" if change == "manual" else "full"
    vision.identities = vision.execution = {"visual": "visual", "text": "text"}
    monkeypatch.setattr(capacity.cache, "testing", lambda _: None)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: runtime(tmp_path).profile)
    monkeypatch.setattr(capacity.resources, "Sampler", lambda _, **kw: SimpleNamespace(sample=sample))
    for status in ("missing", "invalid"):
        monkeypatch.setattr(capacity.cache, "read", lambda *_: (status, []))
        await vision.capacity.start()
        state = vision.snapshot()["visionProgress"]
        assert state["parallelTarget"] == 1 and "单路" in state["parallelReason"]
        assert state["parallelReasonCode"] == status
        command = state["recalibrate"]
        if change == "default" or change in ("device", "timeout") and not hybrid:
            assert command and (" --hybrid" in command) == hybrid
            assert "--samples" not in command and "--calibrate 1" in command
        else:
            assert not command
    monkeypatch.setattr(vision, "current", lambda: False)
    assert not vision.snapshot()["visionProgress"]["recalibrate"]
    await vision.capacity.close()


def test_recovery_does_not_interchange_tiers(tmp_path):
    control = runtime(tmp_path)
    control.tiers[2].update(cpu=8)
    control.tiers[3].update(cpu=3)
    control.refresh(sample())
    assert control.width() == 3
    control.refresh(sample(cpu_free=1))
    for _ in range(2):
        control.refresh(sample(vram_free=(820*M, 2000*M)))
        assert control.width() == 1
    for expected in (1, 1, 3):
        control.refresh(sample(cpu_free=6))
        assert control.width() == expected
        assert control.begin(slots(), [2000]*2) == 1
    control.refresh(sample(vram_free=(820*M, 2000*M)))
    assert control.width() == 1


@pytest.mark.parametrize("parallel,visual", [(2, "vision"), (8, "")])
async def test_serial_profile_keeps_known_kv_limit(tmp_path, monkeypatch, parallel, visual):
    from tests.fixtures.vision import _runtime

    vision = _runtime()
    vision.manager.config = SimpleNamespace(path=tmp_path / "config")
    vision.identities = {"visual": visual, "text": "reader"}
    profile = replace(runtime(tmp_path).profile, parallel=parallel)
    monkeypatch.setattr(capacity.cache, "testing", lambda _: None)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: profile)
    control = vision.capacity
    await control.start()
    rows = {k: v for k, v in slots().items() if k < parallel}
    rows[0]["n_prompt_tokens"] = 480000
    assert not control.begin(rows, [20000])
    assert not control.guard(rows, [20000])
    assert not control.exceeds_empty_pool(rows, 20000)
    assert "等待" in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "context_wait"
    rows[0]["n_prompt_tokens"] = 0
    assert control.begin(rows, [20000]) == 1
    assert "等待" not in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "unsupported"
    assert control.guard(rows, [20000])
    control.end(True)
    assert control.exceeds_empty_pool(rows, 524288)
    assert not control.begin(rows, [524288])
    assert "单独记录失败" in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "context_exceeded"
    assert control.begin(rows, [20000]) == 1
    assert "单独记录失败" not in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "unsupported"
    control.end(True)
    await control.close()
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "checking"


def test_unknown_request_shape_cannot_claim_verified_multislot_capacity(tmp_path):
    from vastarmorai_service_manager.materials_sync.vision_dispatch import _cost

    control = runtime(tmp_path)
    control.refresh(sample())
    cost = _cost(SimpleNamespace(image=None, generate=lambda: None))
    assert control.exceeds_empty_pool(slots(), cost)
    assert not control.begin(slots(), [cost])


def test_actual_slot_order_and_shared_foreground_growth(tmp_path):
    profile = replace(runtime(tmp_path).profile, ctx_size=131072)
    rows = slots()
    rows[6].update(n_ctx=15000)
    assert capacity.fits(profile, rows, [12000, 2500], 8192, slots=[4, 6])
    assert not capacity.fits(profile, rows, [12000, 2500], 8192, slots=[6, 4])
    assert not capacity.fits(profile, rows, [12000, 2500], 8192, slots=[2, 2])
    rows[0].update(is_processing=True, n_prompt_tokens=68_000)
    assert capacity.fits(profile, rows, [12000, 2500], 8192, slots=[4, 6], foreground=2)
    assert not capacity.fits(profile, rows, [12000, 2500], 8192, slots=[4, 6], foreground=5)


@pytest.mark.parametrize("demand,limit", [(3, 3), (5, 3), (6, 0), (8, 0), (20, 0)])
def test_queued_foreground_cannot_reserve_kv_twice_for_busy_slots(tmp_path, demand, limit):
    control = runtime(tmp_path)
    control.profile = replace(control.profile, ctx_size=131072)
    control.limit = 6
    control.tiers.update({i: control.tiers[3] for i in (4, 5, 6)})
    control.refresh(sample())
    rows = slots()
    assigned = [7, 2, 6, 4, 3, 5]
    costs = [8192] * 6
    assert control.begin(rows, costs, slots=assigned) == 6
    for row in rows.values():
        row.update(is_processing=True, n_prompt_tokens=8192)
    control.set_pressure(limit, demand, demand - 2)
    assert control.width() == limit
    assert control.guard(rows, costs, slots=assigned)
    # Two active foreground prompts and their growth exactly fill the pool.
    # Foreground demand affects future admission but actual growth still matters.
    rows[0]["n_prompt_tokens"] += 1
    assert not control.guard(rows, costs, slots=assigned)


@pytest.mark.parametrize("fresh", [False, True])
def test_new_queue_pressure_alone_cannot_cancel_a_live_lane(tmp_path, fresh):
    control = runtime(tmp_path)
    control.profile = replace(control.profile, ctx_size=262144)
    if fresh:
        control.refresh(sample())
    rows = slots()
    rows[0]["n_prompt_tokens"] = 196000
    assert control.begin(rows, [8192], slots=[7]) == 1
    assert control.can_submit(rows, [8192], [7])
    control.set_pressure(1, 7)
    assert not control.can_submit(rows, [8192], [7])
    assert control.guard(rows, [8192], slots=[7])
    rows[1].update(is_processing=True, n_prompt_tokens=20000)
    assert not control.guard(rows, [8192], slots=[7])


def test_finishing_a_lane_keeps_the_original_calibrated_growth_budget(tmp_path):
    control = runtime(tmp_path)
    control.tiers[2].update(ram=9*1024*M, tokens=128000)
    control.refresh(sample())
    rows = slots()
    assert control.begin(rows, [2000]*3, slots=[7, 5, 3]) == 3
    control.set_pressure(0, 6, 1)
    rows[5].update(is_processing=True, n_prompt_tokens=12000)
    assert control.guard(rows, [2000]*2, slots=[7, 3])
    control.refresh(sample(ram_free=1024*M))
    assert not control.guard(rows, [2000]*2, slots=[7, 3])


def test_zero_pressure_disallows_singleton_and_stale_fallback(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())
    control.set_pressure(0, 6)
    assert control.width() == 0
    assert not control.begin(slots(), [10])
    control.refresh(None)
    assert control.width() == 0
    assert not control.begin(slots(), [10])
    control.set_pressure(3, 4)
    assert control.width() == 1
    assert control.begin(slots(), [10]) == 1


def test_shared_capacity_race_and_suspension_preserve_a_learned_width(tmp_path):
    from unittest.mock import Mock

    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=Mock())
    control._bindings["verify", "text"] = "verify"
    control._tracks["verify"] = track = capacity._Track(6, width=3, qualified=3)
    control.joint = Mock()
    control.joint.limit.return_value = 2
    control.joint.reserve.return_value = grant = SimpleNamespace(revoked=False)
    control.joint.valid.return_value = control.joint.release.return_value = True
    control.refresh(sample(worker=WorkerUsage((M, M), M, 1)))
    assert control.width() == 2
    assert control.begin(slots(), [512] * 3, purpose="verify") == 2
    assert not control.begin(slots(), [512] * 3, purpose="verify")
    control.joint.reserve.assert_called_once()
    assert control.authorized()
    control.joint.valid.return_value = False
    assert not control.authorized()
    control.refresh(sample(worker=WorkerUsage((2*M, 2*M), 10*M, 1.25)))
    control.end(True)
    control.joint.release.assert_called_once_with(grant, True)
    assert not track.peak.cpu and not track.peak.ram and not track.peak.vram
    assert track.completed == 2
    control.set_pressure(0, 3, 1, suspended=True)
    assert control.width() == 0 and not control.authorized()
    assert control.vision._progress["parallelReasonCode"] == "foreground_suspended"
    assert track.width == 3
    control.joint.limit.return_value = None
    control.set_pressure(5, 3)
    assert control.width() == 3
    control.set_pressure(0, 3, 1, suspended=True)
    control.set_pressure(0, 3, 1)
    assert track.width == 1


def test_joint_denial_fences_unmeasured_singletons(tmp_path):
    from unittest.mock import Mock

    control = runtime(tmp_path)
    control.joint = Mock()
    control.joint.limit.return_value = None
    control.joint.reserve.return_value = None
    assert not control.begin(slots(), [256])
    control.joint.reserve.assert_called_once_with("vision", 1, None)
    assert not control.measurement and not control.authorized()
    assert control.vision._progress["parallelReasonCode"] == "joint_capacity"


def test_changed_joint_generation_fences_even_a_completed_main_result(tmp_path):
    from vastarmorai_service_manager.materials_sync.joint_capacity import JointCapacity
    from vastarmorai_service_manager.materials_sync.vision import _Pause

    control = runtime(tmp_path)
    control.joint = joint = JointCapacity()
    joint.pin("vision", "a")
    assert control.begin(slots(), [256]) == 1
    joint.pin("vision", "b")
    assert control.changed() and not control.authorized()
    with pytest.raises(_Pause):
        control.end(True)
    assert not control.changed() and not joint.snapshot()["vision"]


def test_high_smt_cost_allows_only_an_idle_standalone_retry(tmp_path):
    control = runtime(tmp_path)
    control._bindings["verify", "text"] = "verify"
    track = control._tracks["verify"] = capacity._Track(6)
    track.peak.observe(1, [M, M], M, 22)
    control.refresh(sample())
    control.set_pressure(6, 1)
    assert control.begin(slots(), [256], purpose="verify") == 0
    control.set_pressure(6, 0)
    control.refresh(sample(cpu_free=3))
    assert control.begin(slots(), [256], purpose="verify") == 0
    control.refresh(sample())
    assert control.begin(slots(), [256, 256], purpose="verify") == 1


@pytest.mark.parametrize("manual", [True, False])
async def test_unattended_per_channel_ramp_and_independent_calibration(tmp_path, monkeypatch, manual):
    from tests.fixtures.vision import _runtime

    vision = _runtime(hybrid=True)
    resident(vision, monkeypatch)
    vision.scheduler.embedding._placement("embedding", "CPU", 0, "")
    vision.manager.config = SimpleNamespace(path=tmp_path / "config")
    vision.identities = vision.execution = {"visual": "", "text": "reader"}
    measured = runtime(tmp_path)
    control = vision.capacity

    def tiers(*_):
        if not manual:
            return "missing", []
        binding = control.binding("understand", "text")
        return "ready", [dict(t, width=n, binding=binding) for n, t in measured.tiers.items()]

    monkeypatch.setattr(capacity.cache, "testing", lambda _: None)
    monkeypatch.setattr(capacity.cache, "read", tiers)
    monkeypatch.setattr(capacity, "_supports_calibration", lambda _: False)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: measured.profile)
    monkeypatch.setattr(capacity.resources, "Sampler", lambda _, **kw: SimpleNamespace(sample=sample))
    try:
        await control.start()
        control.set_pressure(6, 0)
        assert control.parallel == 8 and control.limit == 6
        assert control.binding("understand", "text") != control.binding("understand", "visual")
        for step in range(1, 7):
            width = min(step, 3 if manual else 6)
            assert control.width("understand", "text") == width
            for _ in range(3):
                control.refresh(sample())
            assert control.width("understand", "text") == width
            assert control.begin(slots(), [250] * 6, purpose="understand", channel="text") == width
            control.end(True)
            assert control.width("understand", "visual") == control.width("verify") == 1
        vision._progress.update(purpose="understand", requests=[{"channel": "visual"}])
        assert vision._progress_locked()["parallelTarget"] == 1
        vision._progress["requests"][0]["channel"] = "text"
        assert vision._progress_locked()["parallelTarget"] == width
        vision._progress.pop("requests")
        control.set_pressure(3, 5)
        assert control.width() == 3
        assert control.begin(slots(), [250] * 6, purpose="understand", channel="text") == 3
        control.end(False, failure=True)
        assert control.width() == 1
        assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "failure_backoff"
        assert control.begin(slots(), [250], purpose="understand", channel="text") == 1
        control.end(True)
        for expected in [1, 1, 2]:
            control.refresh(sample())
            assert control.width() == expected
        control.set_pressure(0, 6)
        assert control.width() == 0
        control.set_pressure(6, 0)
        assert control.width() == 1
    finally:
        await control.close()


def test_measured_increment_is_conservative_across_short_batches():
    peak = capacity.resources.PeakCost()
    assert peak.estimate(3, 2) == dict(vram=[192*M, 192*M], ram=768*M, cpu=3)
    peak.observe(2, [256*M, 12*M], 800*M, 4)
    peak.observe(1, [0, 0], 0, 0)
    assert peak.estimate(3, 2) == dict(vram=[480*M, 192*M], ram=1500*M, cpu=7.5)


def test_native_pool_and_initial_mapping_are_charged_once(tmp_path):
    control = runtime(tmp_path)
    peak = capacity.resources.PeakCost(shared_pool=True)
    peak.observe(1, [150*M, 144*M], 1180*M, 11.22)
    six = peak.estimate(6, 2)
    assert six == dict(vram=[1125*M, 1080*M], ram=2460*M, cpu=pytest.approx(16.22))
    control._tracks["verify"] = capacity._Track(6, peak=peak)
    six = control._tier("verify", 6)
    assert control.allowed(sample(cpu_cores=24, cpu_free=19, vram_free=(8192*M,)*2), six)
    assert not control.allowed(sample(cpu_cores=24, cpu_free=17, vram_free=(8192*M,)*2), six)
    peak.observe(2, [128*M, 160*M], 1500*M, 13.22)
    peak.observe(2, [0, 0], 0, 0)
    assert peak.estimate(3, 2) == dict(vram=[562.5*M, 540*M], ram=1980*M, cpu=pytest.approx(16.22))


def test_pinned_pool_accounts_for_the_measured_total_without_reducing_host_reserve(tmp_path):
    control = runtime(tmp_path)
    control.latest = sample(cpu_cores=24, cpu_free=18, pool_cores=12, pool_free=8.3,
                            vram_free=(8192*M,)*2)
    track = control._tracks["verify"] = capacity._Track(6)
    track.peak.observe(1, [0, 0], 0, 6)
    assert not control.allowed(control.latest, control._tier("verify", 6))
    track.peak.observe(4, [0, 0], 0, 6.25)
    six = control._tier("verify", 6)
    assert six["cpu"] == 11 and six["poolCpu"] == 8.25
    assert control.allowed(control.latest, six)
    assert not control.allowed(replace(control.latest, cpu_free=11.9), six)
    assert not control.allowed(replace(control.latest, pool_free=8.2), six)
    track.trials[6] = dict(six, cpu=9)
    assert not control.allowed(control.latest, control._tier("verify", 6))


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("delta", [None, 0, 1.5])
def test_only_sampled_success_advances_the_pool_cost_boundary(tmp_path, success, delta):
    from unittest.mock import Mock

    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=Mock())
    track = control._tracks["verify"] = capacity._Track(6, width=5, qualified=5)
    track.peak.observe(1, [0, 0], 0, 6)
    track.peak.observe(4, [0, 0], 0, 6.25)
    start = sample(sampled_ns=time.monotonic_ns() - 250_000_000, worker=WorkerUsage((0, 0), M, 1),
                   pool_cores=12, pool_free=9)
    control.measurement = capacity.Measurement(start, 5, "verify")
    control.latest = start if delta is None else replace(
        start, sampled_ns=start.sampled_ns + 250_000_000, worker=WorkerUsage((0, 0), M, 1 + delta))
    control.end(success, failure=not success)
    assert track.completed == (5 if success else 0)
    assert control._tier("verify", 6)["poolCpu"] == (7.25 if success and delta else 8.25)
    track.peak.observe(5, [0, 0], 0, 6.5)
    assert control._tier("verify", 6)["poolCpu"] == 7.5


def test_worker_usage_rejects_pid_reuse(tmp_path, monkeypatch):
    resources = capacity.resources
    worker = (8020, 123, 12.25)
    profile = runtime(tmp_path).profile
    sampler = resources.Sampler(profile, worker)
    assert resources.Sampler(profile)._usage() is None
    process = SimpleNamespace(create_time=lambda: worker[2], oneshot=nullcontext,
                              cpu_times=lambda: SimpleNamespace(user=3, system=2.5),
                              memory_info=lambda: SimpleNamespace(rss=16*M))
    monkeypatch.setattr(resources.psutil, "Process", lambda pid: process)
    monkeypatch.setattr(resources, "allocation", lambda checked, pci: (2*M, 3*M))
    assert sampler._usage() == WorkerUsage((2*M, 3*M), 16*M, 5.5)
    process.create_time = lambda: 16.0
    with pytest.raises(resources.DeviceChanged):
        sampler._usage()


def test_local_credit_requires_a_continuous_measured_background_batch():
    worker = WorkerUsage((0, 0), 1024, 1)
    initial = sample(sampled_ns=0, worker=worker, worker_cores=4, pool_cores=7, pool_free=4)
    peak = capacity.resources.WorkerPeak(initial)
    for n, (active, expected) in enumerate([(True, 0), (True, 3), (False, 0), (True, 0), (True, 3)], 1):
        current = replace(initial, sampled_ns=n * 250_000_000)
        peak.account_pool(current, active)
        peak.observe_worker(current)
        assert peak.pool_accounted == expected
    peak.account_pool(replace(initial, sampled_ns=3_000_000_000), True)
    assert not peak.pool_accounted


def test_cpu_only_worker_sampler_uses_verified_process_without_kfd(tmp_path, monkeypatch):
    resources = capacity.resources
    worker = (8020, 123, 12.25)
    profile = replace(runtime(tmp_path).profile, pci=(), devices=(), vram_total=())
    process = SimpleNamespace(create_time=lambda: worker[2], oneshot=nullcontext,
                              cpu_times=lambda: SimpleNamespace(user=3, system=2.5),
                              memory_info=lambda: SimpleNamespace(rss=16*M))
    monkeypatch.setattr(resources.psutil, "Process", lambda pid: process)
    monkeypatch.setattr(resources.vision_model, "alive", lambda current: current == worker)
    monkeypatch.setattr(resources, "allocation", lambda *_: pytest.fail("unexpected KFD lookup"))
    sampler = resources.Sampler(profile, worker)
    assert sampler._usage() == WorkerUsage((), 16*M, 5.5)
    bound = resources.Sampler(profile, worker, cpus=(0, 2))
    process.threads = lambda: [SimpleNamespace(id=124)]
    masks = {123: {0, 2}, 124: {0}}
    monkeypatch.setattr(resources.os, "sched_getaffinity", masks.__getitem__, raising=False)
    assert bound._usage() == sampler._usage()
    masks[124].add(1)
    with pytest.raises(resources.DeviceChanged):
        bound._usage()
    masks[123] = {2}
    with pytest.raises(resources.DeviceChanged):
        bound._usage()
    monkeypatch.setattr(resources.vision_model, "alive", lambda current: False)
    with pytest.raises(resources.DeviceChanged):
        sampler._usage()


def test_publication_pressure_recovers_only_previously_earned_tiers(tmp_path):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control._bindings["verify", "text"] = "verify"
    track = control._tracks["verify"] = capacity._Track(3)
    for width in (1, 2):
        for _ in range(3):
            control.refresh(sample())
        assert control.begin(slots(), [250] * 3, purpose="verify", channel="text") == width
        control.end(True)
    assert track.qualified == track.width == 3
    control.refresh(sample(cpu_free=1))
    assert control.width() == 1
    control.refresh(None)
    for expected in [1, 1, 2, 2, 2, 3]:
        control.refresh(sample())
        assert control.width() == expected
    assert control.begin(slots(), [250] * 3, purpose="verify", channel="text") == 3
    control.end(False, failure=True)
    for _ in range(6):
        control.refresh(sample())
    assert track.qualified == control.width() == 1


def test_process_peaks_exclude_system_noise_but_live_pressure_still_applies(tmp_path, monkeypatch):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control._bindings["verify", "text"] = "verify"
    control._tracks["verify"] = track = capacity._Track(3)
    control._tracks["understand"] = other = capacity._Track(3, width=3)
    now = time.monotonic_ns()
    monkeypatch.setattr(capacity, "time", SimpleNamespace(monotonic_ns=lambda: now, monotonic=lambda: now / 1e9))

    def counters(cpu, ram, gpu, used):
        return sample(sampled_ns=now, cpu_free=cpu, cpu_cores=24, ram_free=ram * M,
                      vram_free=(gpu * M,) * 2, worker=used)

    base = WorkerUsage((12000*M, 12000*M), 4000*M, 100)
    observed = WorkerUsage((12020*M, 12010*M), 4050*M, 100.25)
    control.refresh(counters(23, 32000, 8192, base))
    assert control.begin(slots(), [500], purpose="verify") == 1
    now += 250_000_000
    control.refresh(counters(2, 3000, 1024, observed))
    assert other.width == 3  # Inactive stages do not pay for the live wave.
    control.end(True)
    assert track.peak.cpu == 1 and track.peak.ram == 50 * M
    assert track.peak.vram == (20 * M, 10 * M)
    assert not control.allowed(control.latest, control._tier("verify", 2))
    for _ in range(3):
        now += 250_000_000
        control.refresh(counters(22, 31000, 8100, observed))
    assert control.width("verify") == 2
    now += 250_000_000
    control.refresh(counters(1, 1800, 400, observed))
    assert control.width("verify") == 0


def test_known_exhaustion_inhibits_even_a_single_request_until_recovery(tmp_path):
    control = runtime(tmp_path)
    control.tiers.clear()
    control.profile = replace(control.profile, reserve=(1024*M, 1024*M))
    control._bindings[("verify", "text")] = "verify"
    control._tracks["verify"] = capacity._Track(3)
    control.refresh(sample(vram_free=(1024*M-1, 2048*M)))
    assert control.width() == 0 and not control.begin(slots(), [100], purpose="verify")
    control.refresh(None)
    assert control.width() == 0
    control.refresh(sample())
    assert control.begin(slots(), [100], purpose="verify") == 1
    control.refresh(sample(ram_free=1024*M))
    assert not control.guard(slots(), [100])


async def test_identity_failure_retires_profile_until_another_start(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())

    def replaced():
        raise capacity.resources.DeviceChanged

    await control.poll(SimpleNamespace(sample=replaced))
    assert control.changed() and control.width("understand") == 0
    assert not control.begin(slots(), [100])
    assert control.vision._progress["parallelReasonCode"] == "device_changed"


def test_short_batch_credit_survives_a_sample_gap_only_at_its_earned_tier(tmp_path):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control._bindings["verify", "text"] = "verify"
    track = control._tracks["verify"] = capacity._Track(4, width=3, qualified=3)
    control.limit = 4

    def complete(width, *, failed=False):
        assert control.begin(slots(), [250] * width, purpose="verify", channel="text") == width
        control.end(not failed, failure=failed)

    control.refresh(sample())
    complete(2)
    control.refresh(None)
    control.refresh(sample())
    complete(1)
    assert track.completed == 2
    for _ in range(5):
        control.refresh(sample())
    assert track.width == 3
    complete(1)
    for expected in (3, 3, 4):
        control.refresh(sample())
        assert track.width == expected
    assert track.completed == 0
    complete(1)
    complete(2, failed=True)
    assert (track.qualified, track.width, track.completed) == (1, 1, 0)


@pytest.mark.parametrize("missing", [True, False])
def test_failed_inference_invalidates_credit_even_after_telemetry_loss(tmp_path, missing):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control._bindings["verify", "text"] = "verify"
    track = control._tracks["verify"] = capacity._Track(3, width=3, qualified=3, completed=2)
    control.refresh(sample())
    assert control.begin(slots(), [250] * 3, purpose="verify", channel="text") == 3
    if missing:
        control.refresh(None)
    else:
        control.latest = replace(control.latest, sampled_ns=time.monotonic_ns() - 10**9)
    control.end(False, failure=True)
    for _ in range(9):
        control.refresh(sample())
    assert (track.qualified, control.width(), track.completed) == (1, 1, 0)


@pytest.mark.parametrize("restored", [False, True])
def test_unmeasured_singleton_failure_cannot_reuse_earlier_success(tmp_path, restored):
    control = runtime(tmp_path)
    control._bindings["verify", "text"] = "verify"
    track = control._tracks["verify"] = capacity._Track(3, width=3, qualified=3, completed=2)
    control.refresh(None)
    assert control.begin(slots(), [250] * 3, purpose="verify", channel="text") == 1
    assert control.measurement is None
    if restored:
        for _ in range(6):
            control.refresh(sample())
    control.end(False, failure=True)
    for _ in range(9):
        control.refresh(sample())
    assert (track.qualified, control.width(), track.completed) == (1, 1, 0)
