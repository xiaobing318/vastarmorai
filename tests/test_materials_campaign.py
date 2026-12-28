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
        if args.hybrid:
            assert args.dual_mcp and not args.capture_originals and snapshot.read_bytes() == b"subset"
            assert not args.frozen_complete and args.frozen_sha256 == matrix.digest_file(snapshot)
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


@pytest.mark.parametrize("fault", ["none", "no-level", "switched", "dispatched", "revision", "idle"])
def test_minimum_native_profile_is_pinned_before_first_dispatch(tmp_path, monkeypatch, fault):
    from tests import materials_latency, materials_scenarios, materials_stages as stages

    db = tmp_path / "home" / "data" / "profile" / "materials.sqlite3"
    log = tmp_path / "home/state/logs/run/supervisor.log"
    log.parent.mkdir(parents=True)
    log.write_text("materials-vision dispatch monotonic_ns=64 purpose=understand" if fault == "dispatched" else "")
    info = dict(identity="a" * 64, levels=[] if fault == "no-level" else ["low", "xhigh"],
                savedByStage=stages.selections("auto"))
    requested = dict.fromkeys(stages.FIELDS, "low")
    settings = dict(enabled=False, hybrid=True, idleSeconds=matrix.capture.IDLE_SECONDS,
                    **stages.settings(requested, info["identity"]))
    events = []
    monkeypatch.setattr(materials_scenarios, "_capabilities", lambda client, model: info)
    monkeypatch.setattr(matrix.installed, "sync_settings", lambda client: dict(revision=1, settings=settings))
    monkeypatch.setattr(matrix.materials_versions, "status", lambda client: {"visionProgress": {}})

    def save(client, source, chosen):
        assert source == info and chosen == requested
        events.append("save")
        return dict(info, savedByStage=chosen, effectiveByStage=chosen,
                    identity="b" * 64 if fault == "switched" else source["identity"])

    def put(path, *, json):
        assert path == matrix.materials_versions.API + "/settings"
        assert json == dict(revision=1, settings={"idleSeconds": materials_latency.IDLE_SECONDS})
        events.append("resume")
        result = dict(settings=settings if fault == "idle" else settings | json["settings"],
                      revision=1 if fault == "revision" else 2)
        return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: result))

    monkeypatch.setattr(materials_scenarios, "_save", save)
    args = SimpleNamespace(put=put), "model", db, "run", SimpleNamespace(event=lambda step, **kw: events.append(step))
    if fault == "none":
        matrix._select_minimum(*args)
        assert events == ["save", "resume", "minimum-low"]
    else:
        with pytest.raises(ValueError):
            matrix._select_minimum(*args)
        assert ("resume" in events) == (fault in ("revision", "idle"))
        assert "minimum-low" not in events


def _synthetic(client, gateway, db, model, key, *, run, seed, converters, attribute):
    assert attribute is True
    assert seed == 791 and run.info["model"] == model and run.digests["file"]
    assert converters == run.path.parent.parent / "converters"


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
