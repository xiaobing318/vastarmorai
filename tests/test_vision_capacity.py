"""Admission and backoff independent of the host's installed accelerator."""

from dataclasses import replace
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager.materials_sync import vision_capacity as capacity
from vastarmorai_service_manager.materials_sync.vision_resources import Profile, Sample


M = 1024**2


def runtime(tmp_path):
    profile = Profile("hw", "build", "driver", ("a", "b"), ("first", "second"), (32768*M,) * 2, 524288, 8, True)
    vision = SimpleNamespace(_lock=threading.Lock(), _progress={})
    control = capacity.Capacity(vision)
    control.profile = profile
    control.limit = 3
    control.tiers = {
        i: dict(vram=[128*M*i, 128*M*i], ram=512*M*i, cpu=i, foreground=[256*M, 256*M], tokens=8192,
                embedding=1, overlap=False)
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
                                 dict(ram_free=3000*M), dict(cpu_free=1.9)])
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
    assert control.width() == control.index == 1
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


def test_per_card_reserve_corrects_wave_and_index_admission(tmp_path):
    control = runtime(tmp_path)
    control.profile = replace(control.profile, reserve=(2048*M, 3072*M))
    for n, tier in control.tiers.items():
        tier.update(embedding=n)
    control.refresh(sample(vram_free=(2432*M, 3328*M)))
    assert control.width() == control.index_grant()[0] == 2
    assert control.begin(slots(), [1000]*3) == 2
    control.refresh(sample(vram_free=(2176*M, 3072*M)))
    assert control.width() == control.index_grant()[0] == 1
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
    key = capacity._binding(control.profile, identities, ["ROCm0"])
    assert key == capacity._binding(control.profile, dict(identities, transcription="other"), ["ROCm0"])
    assert key != capacity._binding(control.profile, dict(identities, visual="new"), ["ROCm0"])
    assert key != capacity._binding(control.profile, identities, ["CPU"])
    assert (capacity._binding(control.profile, identities, ["CPU"], (11, 22))
            != capacity._binding(control.profile, identities, ["CPU"], (22, 11)))
    control.key = key
    control.refresh(sample())
    control.begin(slots(), [20000]*2)
    control.vision._progress["requests"] = [dict(purpose="verify", streaming=True)] * 2
    control.refresh(sample(vram_free=(1920*M, 1400*M)))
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
        return "ready", [dict(t, bindings=[binding]) for t in tiers]

    monkeypatch.setattr(capacity.cache, "read", measured_tiers)
    monkeypatch.setattr(capacity.resources, "profile", lambda *_, **kw: measured.profile)
    monkeypatch.setattr(capacity.resources, "Sampler", lambda _: SimpleNamespace(sample=lambda: sample(cpu_free=1)))
    try:
        await vision.capacity.start()
        state = vision.snapshot()["visionProgress"]
        assert state["calibration"] == "ready" and state["parallelTarget"] == 1
        assert state["parallelReasonCode"] == "resource_pressure" and "降档" in state["parallelReason"]
    finally:
        await vision.capacity.close()


def test_stalled_sampler_revokes_index_and_ui_until_three_valid_samples(tmp_path, monkeypatch):
    from tests.fixtures.vision import _runtime

    vision = _runtime()
    control = runtime(tmp_path)
    vision.capacity, control.vision = control, vision
    control.tiers[3].update(embedding=3, overlap=True)
    first = sample()
    control.refresh(first)
    assert vision.embedding_parallelism == 3 and vision.allow_embedding_overlap
    now = first.sampled_ns + 1_100_000_000
    monkeypatch.setattr(capacity, "time", SimpleNamespace(monotonic_ns=lambda: now))
    assert vision.embedding_parallelism == vision.parallelism == 1 and not vision.allow_embedding_overlap
    expired = vision.snapshot()["visionProgress"]
    assert expired["parallelTarget"] == 1 and expired["parallelReasonCode"] == "telemetry_stale"
    assert "已过期" in expired["parallelReason"] and vision._progress["parallelReasonCode"] == "ready"
    for width in [1, 1, 3]:
        control.refresh(replace(first, sampled_ns=now))
        assert vision.parallelism == vision.embedding_parallelism == width
        assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == ("ready" if width == 3 else "stabilizing")
        now += 250_000_000


def test_invalid_placement_revokes_the_entire_grant(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())
    assert control.begin(slots(), [4000, 4000]) == 2
    control.refresh(None)
    assert not control.guard(slots(), [4000, 4000])
    assert control.index_grant() == (1, False)


async def test_replacement_loses_current_grants_before_next_poll(tmp_path, monkeypatch):
    from tests.fixtures.vision import _runtime

    control = runtime(tmp_path)
    control.vision = _runtime(hybrid=True)
    resident(control.vision, monkeypatch)
    control._worker = control.vision._resident
    control.embedding = control.placement()
    control.tiers[2].update(embedding=2)
    control.refresh(sample())
    assert control.begin(slots(), [5000, 5000]) == 2
    assert control.index_grant(2) == (2, False)
    control.vision.scheduler.embedding._placement("embedding", "CPU", 4096, "", "e" * 64)
    assert control.index_grant(2) == (1, False)
    assert not control.guard(slots(), [5000, 5000])
    control.end(False)
    assert control.begin(slots(), [5000, 5000]) == 1
    await control.poll(SimpleNamespace(sample=sample))
    control.vision.scheduler.embedding._placement("embedding", "CPU", 4096, "", "d" * 64)
    assert control.changed() and control.status == "invalid"


@pytest.mark.parametrize("missing", ["implicit", "worker", "embedding"])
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
    else:
        vision.scheduler.embedding._placement("embedding", "CPU", 0, "")
    control = vision.capacity
    await control.start()
    assert control.status == "unsupported" and control.profile is profile
    assert control.width() == control.index_grant()[0] == 1
    assert not control.changed()
    if missing == "embedding":
        vision.scheduler.embedding._placement("embedding", "CPU", 4096, "", "c" * 64)
    else:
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
        raw["embeddingServer"]["device"] = "gpu"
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


def test_recovery_does_not_interchange_tiers(tmp_path):
    control = runtime(tmp_path)
    control.tiers[2].update(cpu=8, embedding=2)
    control.tiers[3].update(cpu=3, embedding=3)
    control.refresh(sample())
    assert control.index_grant() == (3, False)
    control.refresh(sample(cpu_free=1))
    for _ in range(2):
        control.refresh(sample(vram_free=(820*M, 2000*M)))
        assert control.width() == 1
    for expected in (1, 1, 3):
        control.refresh(sample(cpu_free=6))
        assert control.width() == control.index_grant()[0] == expected
        assert control.begin(slots(), [2000]*2) == 1
    control.refresh(sample(vram_free=(820*M, 2000*M)))
    assert control.width() == control.index_grant()[0] == 1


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
    assert control.exceeds_empty_pool(rows, 524288)
    assert not control.begin(rows, [524288])
    assert "单独记录失败" in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "context_exceeded"
    assert control.begin(rows, [20000]) == 1
    assert "单独记录失败" not in vision.snapshot()["visionProgress"]["parallelReason"]
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "unsupported"
    await control.close()
    assert vision.snapshot()["visionProgress"]["parallelReasonCode"] == "checking"


def test_unknown_request_shape_cannot_claim_verified_multislot_capacity(tmp_path):
    from vastarmorai_service_manager.materials_sync.vision_dispatch import _cost

    control = runtime(tmp_path)
    control.refresh(sample())
    cost = _cost(SimpleNamespace(image=None, generate=lambda: None))
    assert control.exceeds_empty_pool(slots(), cost)
    assert not control.begin(slots(), [cost])


def test_index_only_selects_eligible_measured_widths_at_or_below_limit(tmp_path):
    from tests.fixtures.vision import _runtime

    vision = _runtime()
    control = runtime(tmp_path)
    vision.capacity, control.vision = control, vision
    control.tiers[2].update(cpu=8, embedding=2)
    control.tiers[3].update(cpu=3, embedding=3)
    control.refresh(sample(cpu_free=6))
    assert [vision.embedding_width(n) for n in (1, 2, 3, 4)] == [1, 1, 3, 3]
    for expected in (1, 1, 2):
        control.refresh(sample())
        assert vision.embedding_width(2) == expected
    control.tiers[2]["embedding"] = 1
    control.refresh(sample())
    assert vision.embedding_width(2) == 1
    control.refresh(None)
    assert vision.embedding_width(3) == 1
