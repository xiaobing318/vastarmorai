"""Admission and backoff independent of the host's installed accelerator."""

from dataclasses import replace
import json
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


@pytest.mark.parametrize("bad", [dict(vram_free=(730*M, 2048*M)), dict(vram_free=(2048*M, 730*M)),
                                 dict(ram_free=3000*M), dict(cpu_free=1.9)])
def test_highest_supported_width_and_pressure_recovery(tmp_path, bad):
    control = runtime(tmp_path)
    control.refresh(sample())
    assert control.width() == 3
    control.refresh(sample(vram_free=(819*M, 2000*M)))
    assert control.width() == 2
    control.refresh(sample(**bad))
    assert control.width() == 1
    for n in (1, 1, 3):
        control.refresh(sample())
        assert control.width() == n
    control.refresh(None)
    assert control.width() == control.index == 1
    control.latest = sample(sampled_ns=time.monotonic_ns() - 10**9 - 1)
    assert control.width() == 1


def test_idle_cache_and_shared_kv_growth(tmp_path):
    control = runtime(tmp_path)
    profile = control.profile
    rows = slots()
    assert capacity.fits(profile, rows, [20000]*3, 8192)
    rows[0].update(n_prompt_tokens=390000)
    assert not capacity.fits(profile, rows, [20000]*3, 8192)
    control.refresh(sample())
    assert control.begin(rows, [20000]*3) == 2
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


def test_calibration_binding_and_aggregates(tmp_path):
    control = runtime(tmp_path)
    control.vision.scheduler = SimpleNamespace(log=SimpleNamespace(debug=lambda *args: None))
    control.root = tmp_path
    identities = {"text": "source", "visual": "model", "transcription": "temporary"}
    key = capacity._binding(control.profile, identities, ["ROCm0"])
    assert key == capacity._binding(control.profile, dict(identities, transcription="other"), ["ROCm0"])
    assert key != capacity._binding(control.profile, dict(identities, visual="new"), ["ROCm0"])
    assert key != capacity._binding(control.profile, identities, ["CPU"])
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
    assert not path.stat().st_mode & 0o077


def test_stalled_sampler_revokes_index_and_ui_until_three_valid_samples(tmp_path, monkeypatch):
    from tests.test_materials_vision import _runtime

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
    assert vision.snapshot()["visionProgress"]["parallelTarget"] == 1
    for width in [1, 1, 3]:
        control.refresh(replace(first, sampled_ns=now))
        assert vision.parallelism == vision.embedding_parallelism == width
        now += 250_000_000


def test_invalid_placement_revokes_the_entire_grant(tmp_path):
    control = runtime(tmp_path)
    control.refresh(sample())
    assert control.begin(slots(), [4000, 4000]) == 2
    control.refresh(None)
    assert not control.guard(slots(), [4000, 4000])
    assert control.index_grant() == (1, False)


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
def test_recalibration_command_uses_active_index_policy(hybrid):
    from tests.test_materials_vision import _runtime

    vision = _runtime(hybrid)
    vision.capacity.status = "missing"
    vision.capacity.publish()
    command = vision.snapshot()["visionProgress"]["recalibrate"]
    assert command and (" --hybrid" in command) == hybrid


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
    from tests.test_materials_vision import _runtime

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
    rows[0]["n_prompt_tokens"] = 0
    assert control.begin(rows, [20000]) == 1
    assert "等待" not in vision.snapshot()["visionProgress"]["parallelReason"]
    assert control.guard(rows, [20000])
    assert control.exceeds_empty_pool(rows, 524288)
    assert not control.begin(rows, [524288])
    assert "单独记录失败" in vision.snapshot()["visionProgress"]["parallelReason"]
    assert control.begin(rows, [20000]) == 1
    assert "单独记录失败" not in vision.snapshot()["visionProgress"]["parallelReason"]
    await control.close()


def test_unknown_request_shape_cannot_claim_verified_multislot_capacity(tmp_path):
    from vastarmorai_service_manager.materials_sync.vision_dispatch import _cost

    control = runtime(tmp_path)
    control.refresh(sample())
    cost = _cost(SimpleNamespace(image=None, generate=lambda: None))
    assert control.exceeds_empty_pool(slots(), cost)
    assert not control.begin(slots(), [cost])


def test_index_only_selects_eligible_measured_widths_at_or_below_limit(tmp_path):
    from tests.test_materials_vision import _runtime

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
