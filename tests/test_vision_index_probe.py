"""Fake local traces only. No running model or profile is needed."""
from copy import deepcopy
import json
from threading import Event
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from tests import vision_index_probe as index
from tests.fixtures import vision_calibration as fixtures
from tests.vision_calibrate import Calibration


RUN = "sample-run"
PID = 914
ROWS = [(0, True, 913), (1, False, 111), (2, True, 912)]
SAMPLE = (100, 120, 130, ROWS)


def event(kind, wave, stamp, lane, pid=PID):
    return (f"DEBUG materials-embedding {kind} monotonic_ns={stamp} pid={pid} "
            f"wave={wave} request={lane} count=2\n")


def log_dir(root):
    folder = root / "stack/home/state/logs" / RUN
    folder.mkdir(parents=True)
    return folder


def traces(root):
    folder = log_dir(root)
    first = [event("sent", 100, 110 + i, i) for i in range(2)]
    last = [event(k, 100, t + i, i) for k, t in (("headers", 140), ("complete", 150)) for i in range(2)]
    (folder / "supervisor.log.1").write_text("".join(first))
    log = folder / "supervisor.log"
    log.write_text("".join(last))
    data = dict(run=RUN, pid=PID, start=90, samples=[deepcopy(SAMPLE)], timeoutSeconds=2)
    return data, log


def test_observation_does_not_block_foreground_and_rechecks_identity(tmp_path, monkeypatch):
    folder = log_dir(tmp_path)
    db = tmp_path / "stack/home/data/profile/db"
    log = folder / "supervisor.log"
    contacted = Event()
    release = Event()
    settings = SimpleNamespace(pid=PID, background_timeout_seconds=5)
    monkeypatch.setattr(index, "_instance", lambda *_: (RUN, settings))

    def slots(peer):
        assert peer is settings
        contacted.set()
        assert release.wait(2)
        return [dict(id=i, is_processing=active, id_task=task) for i, active, task in ROWS]

    monkeypatch.setattr(index.embedding_client, "request_slots", slots)
    session = Calibration(None)
    with session.observe_index(db, "fake"):
        wave = monotonic_ns()
        log.write_text("".join(event("sent", wave, monotonic_ns(), i) for i in range(2)))
        assert contacted.wait(2)
        release.set()
    assert len(session._index["samples"]) == 1
    assert session._index["timeoutSeconds"] == 5
    assert "settings" not in session._index
    with log.open("a") as stream:
        for kind in ("headers", "complete"):
            for i in range(2):
                stream.write(event(kind, wave, monotonic_ns(), i))
    fixtures.probe(session, 2, 3)
    fixtures.write(tmp_path, fixtures.wave(2), fixtures.wave(3), fixtures.FOREGROUND)
    report = session.collect(tmp_path)
    assert [r["embedding"] for r in report["tiers"]] == [2, 2]
    assert all(r["overlap"] is False for r in report["tiers"])
    assert all(v not in json.dumps(session._document) for v in (RUN, str(tmp_path), '"pid"', 'id_task'))


def test_changed_instance_loses_all_samples(tmp_path, monkeypatch):
    ready = Event()

    def instance(*_):
        if ready.is_set():
            return RUN, SimpleNamespace(pid=PID + 1, background_timeout_seconds=5)
        ready.set()
        return RUN, SimpleNamespace(pid=PID, background_timeout_seconds=5)

    log_dir(tmp_path)
    monkeypatch.setattr(index, "_instance", instance)
    with index.observe(tmp_path / "stack/home/data/profile/db", "fake") as data:
        assert ready.wait(2)
    assert not data


@pytest.mark.parametrize("fault", ["pid", "timestamp", "count", "duplicate", "partial", "interrupted",
                                   "slot", "task", "no-spare", "foreign", "no-sample", "stale"])
def test_bad_trace_cannot_qualify(tmp_path, fault):
    data, log = traces(tmp_path)
    assert index.confirmed(index.evidence(data, tmp_path)) == {2}
    rows = data["samples"][0][3]
    if fault == "pid":
        data["pid"] += 1
    elif fault == "timestamp":
        data["samples"] = [(100, 120, 141, rows)]
    elif fault == "count":
        log.write_text(log.read_text().replace("count=2", "count=3"))
    elif fault == "duplicate":
        log.write_text(log.read_text() + event("sent", 100, 112, 1))
    elif fault == "partial":
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))
    elif fault == "interrupted":
        log.write_text(log.read_text() + event("interrupted", 165, 170, 0))
    elif fault == "slot":
        rows[2] = (0, True, 912)
    elif fault == "task":
        rows[2] = (2, True, 913)
    elif fault == "no-spare":
        rows[:] = [(0, True, 16), (1, True, 20)]
    elif fault == "foreign":
        rows[1] = (1, True, 163)
    elif fault == "no-sample":
        data["samples"].clear()
    elif fault == "stale":
        data["start"] = 101
    assert index.evidence(data, tmp_path) == []


@pytest.mark.parametrize("changes", [
    {"width": True}, {"wave": False}, {"sample": [100, 130]}, {"sample": [120, 142]},
    {"busy": [0, 0]}, {"total": 2}, {"times": [[110, 140, 150], [111, 141, 2_000_000_200]]},
    {"extra": 1}, {"busy": [False, 1]},
    {"timeoutSeconds": False}, {"timeoutSeconds": 61}, {"timeoutSeconds": 0},
])
def test_handoff_revalidates_timing_and_slot_evidence(tmp_path, changes):
    data, _ = traces(tmp_path)
    row, = index.evidence(data, tmp_path)
    with pytest.raises(ValueError):
        index.confirmed([{**row, **changes}])
    with pytest.raises(ValueError):
        index.confirmed([row, row])


def test_profile_limit_applies_to_entire_image_wave(tmp_path):
    data, _ = traces(tmp_path)
    row, = index.evidence(data, tmp_path)
    row["times"][1][-1] = row["wave"] + 5_000_000_000
    with pytest.raises(ValueError):
        index.confirmed([row])
    row["timeoutSeconds"] = 5
    assert index.confirmed([row]) == {2}
    row["times"][1][-1] += 1
    with pytest.raises(ValueError):
        index.confirmed([row])


def test_foreign_probe_run_and_missing_trials_cannot_promote_index(tmp_path):
    data, _ = traces(tmp_path)
    session = Calibration(None)
    fixtures.probe(session, 2)
    fixtures.write(tmp_path, fixtures.wave(2), fixtures.FOREGROUND)
    session._index = {**data, "run": "other"}
    assert session.collect(tmp_path)["tiers"][0]["embedding"] == 1
