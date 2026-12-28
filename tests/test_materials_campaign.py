"""Exercise the campaign coordinator with isolated profiles and a monotonic test clock."""

from argparse import Namespace
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from tests import materials_campaign as matrix
from tests import materials_resources


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    models = ("first", "second", "third")
    preset = tmp_path / "profile.ini"
    preset.write_bytes(b"ordinary")
    monkeypatch.setattr(matrix.model_presets, "reference", lambda name: preset)
    monkeypatch.setattr(matrix.capture, "inventory", lambda path: matrix.capture.Inventory(
        matrix.digest_file(path), 2, 2, 2, 0))
    clock = [0.]
    monkeypatch.setattr(matrix, "time", SimpleNamespace(monotonic=lambda: clock[0],
                                                       sleep=lambda n: clock.__setitem__(0, clock[0] + n)))
    monkeypatch.setattr(matrix.materials_live, "_runtime", lambda *a: (tmp_path, dict(runId="run", status="running")))
    monkeypatch.setattr(matrix.materials_versions, "status", lambda client: {
        "hybridStatus": "ready", "visionProgress": {"unreleased": 0}})
    profiles, keys, events = set(), set(), []

    @contextmanager
    def deployment(cli, profile, args, snapshot, *, key):
        assert key and key not in keys and profile not in profiles and profile.parent == tmp_path
        profiles.add(profile)
        keys.add(key)
        if profile.name.startswith("calibration-"):
            assert args.hybrid and args.dual_mcp and snapshot.read_bytes() == b"synthetic"
            assert not getattr(args, "comparison_effort", None)
        elif args.hybrid:
            assert args.dual_mcp and not args.capture_originals and snapshot.read_bytes() == b"subset"
            assert not args.frozen_complete and args.frozen_sha256 == matrix.digest_file(snapshot)
            if getattr(args, "effort", None) == "minimum":
                assert events[-1] == (args.model, "stop")
                assert args.comparison_effort == {"model": args.model}
        else:
            assert args.capture_originals and not args.dual_mcp
            if snapshot:
                assert args.frozen_complete and snapshot.read_bytes() == b"frozen"
                assert args.frozen_sha256 == matrix.digest_file(snapshot)
        events.append((args.model, "start"))
        try:
            yield None, None, None, None
        finally:
            events.append((args.model, "stop"))
        if args.record_peaks:
            args.record_peaks(materials_resources.Peaks(samples=1, rss=7, checks=1801, max_gap=1., last_check=1800.,
                                                       aggregate_vram={"first": 10, "second": 15, "third": 5}[args.model],
                                                       vram={"1": 10, "2": 5}))

    def acquire(client, gateway, db, model, target, report):
        target.write_bytes(b"frozen")
        return matrix.capture.inventory(target)

    def select(source, destination, *, seed, expected, run):
        assert source.read_bytes() == b"frozen" and matrix.digest_file(source) == expected and seed == 791
        destination.write_bytes(b"subset")
        return ["eligible"]

    def sustain(client, gateway, db, model, key, *, minutes, run):
        assert minutes == 480 and run.info["model"] == model == "second" and run.digests["corpus"]
        events.append((model, "scheduled"))

    monkeypatch.setattr(matrix.installed, "deployment", deployment)
    monkeypatch.setattr(matrix.capture, "acquire", acquire)
    monkeypatch.setattr(matrix.cohort, "create", select)
    monkeypatch.setattr(matrix.schedule, "sustain", sustain)
    return matrix.Campaign(Namespace(models=models, seed=791, sha256="c" * 64, reports=tmp_path),
                           tmp_path / "cli", tmp_path), events, clock


def _official(client, gateway, db, model, key, *, run, selected):
    assert selected == ("eligible",) and run.info["model"] == model and run.digests["embedding"]


@pytest.mark.parametrize("fault", ["none", "no-level", "switched", "revision", "idle", "effective", "identity", "saved"])
def test_minimum_native_profile_is_pinned_before_first_dispatch(monkeypatch, fault):
    from tests import materials_latency, materials_scenarios, materials_stages as stages

    info = dict(identity="a" * 64, levels=[] if fault == "no-level" else ["low", "xhigh"],
                model="model", ready=True, savedByStage=stages.selections("auto"))
    requested = dict.fromkeys(stages.FIELDS, "low")
    settings = dict(enabled=False, hybrid=True, idleSeconds=materials_latency.IDLE_SECONDS,
                    **stages.settings("auto", info["identity"]))
    active = dict(info, savedByStage=requested, effectiveByStage=requested)
    events = []

    def probe(client, model):
        assert model == info["model"]
        if client == "control":
            return info
        assert client == "cohort" and "selected-low" in events
        return dict(active, identity="d" * 64 if fault == "identity" else info["identity"],
                    savedByStage=info["savedByStage"] if fault == "saved" else requested)

    def config(client):
        if not events:
            return dict(settings=settings, revision=1)
        selected = settings | stages.settings(requested, info["identity"])
        if fault == "idle":
            selected["idleSeconds"] = matrix.capture.IDLE_SECONDS
        return dict(settings=selected, revision=1 if fault == "revision" else 2)

    def save(client, source, chosen):
        assert client == "control" and source == info and chosen == requested
        events.append("save")
        return dict(active, effectiveByStage={} if fault == "effective" else requested,
                    identity="b" * 64 if fault == "switched" else source["identity"])

    monkeypatch.setattr(materials_scenarios, "_capabilities", probe)
    monkeypatch.setattr(matrix.installed, "sync_settings", config)
    monkeypatch.setattr(materials_scenarios, "_save", save)
    report = SimpleNamespace(event=lambda step, **kw: events.append(step))

    def compare():
        selected = matrix._select_minimum("control", "model", report)
        matrix._verify_minimum("cohort", "model", selected, report)

    if fault == "none":
        compare()
        assert events == ["save", "selected-low", "minimum-low"]
    else:
        with pytest.raises(ValueError):
            compare()
        assert ("selected-low" in events) == (fault in ("saved", "identity"))
        assert "minimum-low" not in events


def _synthetic(client, gateway, db, model, key, *, run, seed, converters, attribute):
    assert attribute is True
    assert seed == 791 and run.info["model"] == model and run.digests["file"]
    assert converters == run.path.parent.parent / "converters"


def test_calibration_stops_before_a_fresh_profile_loads_the_sealed_subset(campaign, monkeypatch):
    from tests import deep_samples

    def synthetic(path, *, export):
        assert export
        path.write_bytes(b"synthetic")
        return path

    batch, events, clock = campaign
    batch.args.effort = "minimum"
    monkeypatch.setattr(deep_samples, "snapshot", synthetic)
    monkeypatch.setattr(matrix, "_select_minimum", lambda client, model, report: {"model": model})
    monkeypatch.setattr(matrix, "_verify_minimum", lambda *args: events.append((args[1], "verify")))
    batch.acquire()
    batch.select()
    batch.evaluate("first", official=_official, synthetic=_synthetic)
    assert events[-5:] == [("first", action) for action in ("start", "stop", "start", "verify", "stop")]
    assert clock[0] == 1800 and batch.peaks == {"first": 10}


@pytest.mark.parametrize("effort", ["auto", "minimum"])
def test_public_controls_need_no_website_and_have_their_own_lifetimes(campaign, monkeypatch, effort):
    from tests import deep_samples, materials_scenarios, materials_synthetic

    batch, events, clock = campaign
    batch.args.effort = effort

    def synthetic(path, *, export):
        assert export
        path.write_bytes(b"synthetic")
        return path

    def exercise(client, gateway, db, model, key, *, run, seed, converters, attribute, public_controls):
        assert seed == 791 and key and attribute and public_controls
        assert run.info["case"] == ("public-controls-minimum" if effort == "minimum" else "public-controls")
        events.append((model, "controls"))

    def ready(client, model, requested):
        assert requested == "auto"
        events.append((model, "auto"))
        return {"identity": "5" * 64, "levels": ["low", "high"]}

    monkeypatch.setattr(materials_scenarios, "_capabilities", ready)
    monkeypatch.setattr(deep_samples, "snapshot", synthetic)
    monkeypatch.setattr(matrix, "_select_minimum", lambda client, model, report: events.append((model, "select")))
    monkeypatch.setattr(materials_synthetic, "exercise", exercise)
    for model in batch.models:
        batch.public_controls(model)
    sequence = ["start", "select" if effort == "minimum" else "auto", "controls", "stop"]
    assert events == [(model, step) for model in batch.models for step in sequence]
    assert not batch.source and not batch.sample and not batch.peaks and not batch.sustained
    with pytest.raises(ValueError):
        batch.public_controls("fourth")


@pytest.mark.parametrize("fault", ["slow", "unavailable", "wrong-effort", "switched"])
def test_auto_controls_require_ready_stage_selections_before_upload(campaign, monkeypatch, fault):
    from tests import deep_samples, materials_scenarios, materials_stages as stages, materials_synthetic

    batch, events, clock = campaign
    batch.args.effort = "auto"
    model = batch.models[0]

    def synthetic(path, *, export):
        path.write_bytes(b"synthetic")
        return path

    def status(client):
        levels = ["low", "high"]
        saved = stages.selections("low" if fault == "wrong-effort" else "auto")
        effective = stages.effective(levels, saved)
        served = batch.models[1] if fault == "switched" else model
        return dict(reasoning=dict(ready=clock[0] >= 4 and fault != "unavailable", model=served,
                                   identity="5" * 64, multimodal=True, levels=levels, savedByStage=saved,
                                   effectiveByStage=effective, effective=effective["understand"]))

    monkeypatch.setattr(deep_samples, "snapshot", synthetic)
    monkeypatch.setattr(materials_scenarios, "time", matrix.time)
    monkeypatch.setattr(materials_scenarios, "status", status)
    monkeypatch.setattr(materials_synthetic, "exercise", lambda *a, **kw: events.append((model, "upload")))
    if fault == "slow":
        batch.public_controls(model)
        assert clock[0] == 4
        assert events == [(model, s) for s in ("start", "upload", "stop")]
    else:
        with pytest.raises(AssertionError if fault == "switched" else TimeoutError):
            batch.public_controls(model)
        assert clock[0] == (4 if fault == "switched" else 240)
        assert events == [(model, s) for s in ("start", "stop")]


def test_whole_set_only_one_capture_and_peak_model_gets_scheduled_soak(campaign):
    batch, events, clock = campaign
    batch.acquire()
    with pytest.raises(RuntimeError):
        batch.acquire()
    batch.select()
    with pytest.raises(RuntimeError):
        batch.select()
    for name in batch.models:
        with pytest.raises(ValueError):
            batch.sustain()
        batch.evaluate(name, official=_official, synthetic=_synthetic)
    assert clock[0] == 3 * 1800
    batch.sustain()
    assert events[-3:] == [("second", "start"), ("second", "scheduled"), ("second", "stop")]
    assert sum(step == "stop" for name, step in events) == 5
    with pytest.raises(RuntimeError):
        batch.sustain()
    for path in batch.root.glob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows[-1]["step"] == "passed" and rows[0]["retryOf"] == "none"


def test_completed_quality_gaps_are_reported_without_skipping_independent_exercises(campaign):
    from tests import materials_official_matrix, materials_synthetic

    batch, events, _ = campaign
    batch.acquire()
    batch.select()

    def partial(*args, **kwargs):
        raise materials_official_matrix.CoverageGap

    def switched(*args, **kwargs):
        raise materials_official_matrix.MatrixIncomplete("switched")

    def incomplete(*args, **kwargs):
        _synthetic(*args, **kwargs)
        raise materials_synthetic.CoverageGap

    with pytest.raises(matrix.IncompleteComparison, match="official、synthetic"):
        batch.evaluate("first", official=partial, synthetic=incomplete)
    path = batch.root / (batch.attempts["comparison", "first"] + ".jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["step"] == "failed" and rows[-2]["step"] == "workload"
    assert set(batch.peaks) == {"first"} and events[-1] == ("first", "stop")
    with pytest.raises(materials_official_matrix.MatrixIncomplete):
        batch.evaluate("first", official=switched,
                       synthetic=lambda *a, **kw: pytest.fail("should stop before scoring"))
    assert not batch.peaks


def test_failed_workload_retries_with_the_original_snapshot_and_fresh_profile(campaign):
    batch, events, _ = campaign
    batch.acquire()
    batch.select()

    def fail(*args, **kwargs):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        batch.evaluate("first", official=fail, synthetic=_synthetic)
    assert not batch.peaks and events[-1] == ("first", "stop")
    prior = batch.attempts["comparison", "first"]
    batch.evaluate("first", official=_official, synthetic=_synthetic)
    path = batch.root / (batch.attempts["comparison", "first"] + ".jsonl")
    assert json.loads(path.read_text().splitlines()[0])["retryOf"] == prior
    batch.sample.path.write_bytes(b"different")
    with pytest.raises(ValueError):
        batch.evaluate("first", official=_official, synthetic=_synthetic)
    assert not batch.peaks


def test_failed_comparison_still_checks_original_snapshot(campaign):
    batch, _, _ = campaign
    batch.acquire()
    batch.select()

    def fail(*args, **kwargs):
        batch.sample.path.write_bytes(b"changed")
        raise TimeoutError

    with pytest.raises(ValueError, match="冻结原件"):
        batch.evaluate("first", official=fail, synthetic=_synthetic)
    assert not batch.peaks


@pytest.mark.parametrize("names,peaks", [
    (("a", "b"), dict(a=1, b=2)), (("a", "a", "b"), dict(a=1, b=2)),
    (("a", "b", "c"), dict(a=1, b=2, c=None)), (("a", "b", "c"), dict(a=1, b=2, c=0)),
    (("a", "b", "c"), dict(a=1, b=2, c=True)), (("a", "b", "c"), dict(a=1, b=2, c=3, d=4)),
])
def test_cannot_select_an_unmeasured_or_incomplete_peak(names, peaks):
    with pytest.raises(ValueError):
        matrix._highest(names, peaks)


def test_residency_cannot_add_time_across_a_crash(campaign, monkeypatch):
    batch, events, _ = campaign
    batch.acquire()
    batch.select()
    states = iter(("first-run", "first-run", "another-run"))
    monkeypatch.setattr(matrix.materials_live, "_runtime", lambda *a: (None, dict(runId=next(states), status="running")))
    with pytest.raises(RuntimeError):
        batch.evaluate("first", official=_official, synthetic=_synthetic)
    assert not batch.peaks and events[-1] == ("first", "stop")


@pytest.mark.parametrize("failure", [{"worker_lost": True}, {"max_gap": 60.1}, {"checks": 0}, {"last_check": 1799.}])
def test_long_workload_must_observe_one_worker_throughout(campaign, monkeypatch, failure):
    batch, events, clock = campaign
    batch.acquire()
    batch.select()
    peaks = materials_resources.Peaks
    monkeypatch.setattr(materials_resources, "Peaks", lambda **kw: peaks(**(kw | failure)))

    def long_job(*a, **kw):
        clock[0] += 1850

    with pytest.raises(RuntimeError, match="驻留"):
        batch.evaluate("first", official=long_job, synthetic=_synthetic)
    assert not batch.peaks and events[-1] == ("first", "stop")
