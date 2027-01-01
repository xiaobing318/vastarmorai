"""Offline fixtures only. Neither an installed profile nor a model is opened."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from tests import vision_calibrate as tool
from tests.fixtures.vision_calibration import KEY, BINDING, FOREGROUND as _FOREGROUND, wave, sample, probe, write


FOREGROUND = dict(_FOREGROUND, width=2)
TOKEN = "c" * 64


@pytest.fixture(autouse=True)
def managed(monkeypatch):
    token, apply = Mock(return_value=TOKEN), Mock()
    monkeypatch.setattr(tool.vision_calibration, "token", token)
    monkeypatch.setattr(tool.vision_calibration, "apply", apply)
    return token, apply


def collect(session, tmp_path, *rows):
    with TemporaryDirectory(dir=tmp_path) as work:
        write(Path(work), *rows)
        return session.collect(Path(work))


def test_dispatch_only_after_cleanup_and_recompute_peaks(tmp_path, managed, capsys):
    token, apply = managed
    target = tmp_path / "target"
    session = tool.Calibration(target)
    token.assert_called_once_with(target)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda width: probe(session, width), (1, 2, 4)))
    with TemporaryDirectory(dir=tmp_path) as work:
        write(Path(work), wave(1), wave(2), wave(2, tokens=10001, vram=[9, 4], ram=7, cpu=2.5), wave(4),
              wave(2, success=False, tokens=20000), FOREGROUND, {**FOREGROUND, "foreground": [13, 11]},
              dict(FOREGROUND, width=4))
        report = session.collect(Path(work))
        assert report["limit"] == 2 and report["foregroundSamples"] == 3
        assert report["widths"][1] == dict(width=2, binding=BINDING, completed=2, interrupted=1, peak=2, elapsedMs=40,
                                            tailMs=2.4, trials=20, prefill=True, failed=False, qualified=True)
        assert report["widths"][2]["qualified"]  # width three has no observations
        assert json.loads(capsys.readouterr().out) == {"visionCalibration": report}
        with pytest.raises(ValueError):
            session.apply()
        apply.assert_not_called()
    report["tiers"][0]["vram"][0] = 0
    session.apply()
    apply.assert_called_once_with(target, KEY, [
        dict(width=2, binding=BINDING, vram=[9, 9], foreground=[13, 15], cpu=2.5, ram=10, tokens=12502, p95=300,
             trials=20, prefill=True, overlap=False, slots=8, demand=8, retained=2, completed=2, queued=2,
             backgroundLimit=0, excessDispatches=0, maxGatewayWaitMs=12, maxNativeAdmissionMs=15)
    ], TOKEN, embedding={})
    with pytest.raises(ValueError):
        session.apply()
    with pytest.raises(ValueError):
        probe(session, 3)


def test_only_report_with_no_target(tmp_path, managed, capsys):
    session = tool.Calibration(None)
    probe(session, 2)
    report = collect(session, tmp_path, wave(2), FOREGROUND)
    assert report["tiers"][0]["tokens"] == 8192
    session.apply()
    with pytest.raises(ValueError):
        session.export(tmp_path / "unused")
    for mock in managed:
        mock.assert_not_called()
    contents = capsys.readouterr().out
    assert all(s not in contents for s in ("sample-run", "workerPid", KEY, str(tmp_path)))
    assert not list(tmp_path.iterdir())


def test_index_only_trial_does_not_require_a_main_wave(tmp_path, managed, monkeypatch):
    from tests import vision_index_probe

    target = tmp_path / "target"
    session = tool.Calibration(target)
    session._index = {"run": "3" * 32}
    row = dict(key=KEY, channel="text", width=2, wave=100, total=8, timeoutSeconds=8,
               times=[[101, 110, 112]], sample=[102, 105], busy=[1, 2])
    monkeypatch.setattr(vision_index_probe, "evidence", lambda *_: [row])
    with TemporaryDirectory(dir=tmp_path) as work:
        report = session.collect(Path(work))
    assert report["embedding"] == {"key": KEY, "limits": {"text": 2}}
    assert not report["tiers"]
    session.apply()
    managed[1].assert_called_once_with(target, None, [], TOKEN, embedding=report["embedding"])


@pytest.mark.parametrize("missing", ["foreground", "normal", "prefill", "overlap", "success", "tokens", "failed"])
def test_no_partial_pass(missing, tmp_path, managed):
    session = tool.Calibration(tmp_path / "config")
    if missing != "normal":
        session.record(2, False, sample(2))
    if missing != "prefill":
        session.record(2, True, sample(2, True))
    if missing == "failed":
        session.failed(2, bindings={BINDING}, purpose="understand")
    rows = [wave(2, peak=1 if missing == "overlap" else 2, success=missing != "success",
                 tokens=0 if missing == "tokens" else 1000)]
    if missing != "foreground":
        rows.append(FOREGROUND)
    assert collect(session, tmp_path, *rows)["limit"] == 1
    with pytest.raises(ValueError):
        session.apply()
    with pytest.raises(ValueError):
        session.export(tmp_path / "unused")
    managed[1].assert_not_called()


@pytest.mark.parametrize("change", [
    {"workerPid": 124}, {"workerStarted": 101.5}, {"workerPort": 19001}, {"routerPid": 101},
    {"routerPid": 123}, {"runId": "restarted"}, {"unreleased": 1}, {"resumed": -1},
    {"prefill": True}, {"early": True}, {"generation": True}, {"slots": None}, {"slots": 2}, {"foreground": 5},
    {"incrementP95": 1}, {"baseline": [100] * 19}, {"preempting": [401] * 20, "preemptingP95": 401,
     "incrementP95": 302}, {"waves": [1] * 20}, {"queued": [False] * 20}, {"queued": [1] * 20},
    {"retained": [2] * 19 + [1]}, {"completed": [2] * 19}, {"excessDispatches": [1] * 20},
    {"backgroundLimit": [3] * 20}, {"gatewayWaitMs": [401] * 20}, {"nativeAdmissionMs": [402] * 20},
    {"nativeAdmissionMs": [float("inf")] * 20},
    {"purposesByWave": [["understand"]] * 20}, {"purposesByWave": [["verify", "understand"]] * 20,
     "purposes": ["understand", "verify"]}, {"calibrationByWave": [[KEY, BINDING]] * 20},
    {"baseline": [float("nan")] * 20},
])
def test_probes_require_complete_consistent_samples(change):
    session = tool.Calibration(None)
    session.record(2, True, sample(2, True))
    with pytest.raises(ValueError):
        session.record(2, False, {**sample(2), **change})


def test_queued_foreground_allows_long_prefill_and_no_background_restarts(tmp_path):
    session = tool.Calibration(None)
    probe(session, 2)
    normal, prefill = sample(3), sample(3, True)
    assert normal["resumed"] == 0 and normal["queued"] == [3] * 20
    normal.update(preempting=[549] * 20, preemptingP95=549, incrementP95=449)
    prefill.update(preempting=[6200], nativeAdmissionMs=[6000], gatewayWaitMs=[30])
    session.record(3, False, normal)
    session.record(3, True, prefill)
    report = collect(session, tmp_path, wave(2), FOREGROUND, wave(3), dict(FOREGROUND, width=3))
    assert report["limit"] == 3
    tier = report["tiers"][-1]
    assert tier["retained"] == tier["completed"] == tier["queued"] == 3
    assert tier["maxNativeAdmissionMs"] == 6000 and tier["maxGatewayWaitMs"] == 30
    assert tier["p95"] == 449 and not {"recoveries", "release"} & tier.keys()


def test_prefill_and_generation_must_share_the_execution_epoch(tmp_path):
    session = tool.Calibration(None)
    session.record(2, False, sample(2))
    session.record(2, True, dict(sample(2, True), generation=1))
    with pytest.raises(ValueError, match="执行代次"):
        collect(session, tmp_path, wave(2), FOREGROUND)


def test_preemption_only_evidence_cannot_grant_a_tier():
    old = sample(2)
    for key in ("completed", "retained", "queued", "backgroundLimit", "excessDispatches", "nativeAdmissionMs"):
        del old[key]
    old.update(cancel=[30] * 20, slotRelease=[100] * 20, entryToRelease=[130] * 20, resumed=20)
    with pytest.raises(ValueError):
        tool.Calibration(None).record(2, False, old)


@pytest.mark.parametrize("changes", [
    {"key": "d" * 64}, {"vram": [1]}, {"ram": -1}, {"peak": True}, {"width": 65537}, {"cpu": float("inf")},
    {"tokens": 524289}, {"tailMs": 21}, {"success": 1}, {"text": "excluded"},
])
def test_reject_invalid_measurements(changes, tmp_path):
    session = tool.Calibration(None)
    with pytest.raises(ValueError):
        collect(session, tmp_path, {**wave(2), **changes}, FOREGROUND)


def test_reject_partial_write_duplicate_keys_or_duplicate_wave(tmp_path):
    session = tool.Calibration(None)
    path = write(tmp_path, FOREGROUND)
    for invalid in (b"{}", b'{"key": 1, "key": 2}\n'):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            session.collect(tmp_path)
    probe(session, 2)
    session.record(2, False, sample(2))
    with pytest.raises(ValueError, match="重复"):
        collect(session, tmp_path, wave(2), FOREGROUND)


def test_higher_tier_failure_preserves_lower_verified_tier(tmp_path):
    session = tool.Calibration(None)
    probe(session, 2, 3)
    session.failed(3, bindings={BINDING}, purpose="understand")
    report = collect(session, tmp_path, wave(2), wave(3), FOREGROUND)
    assert report["limit"] == 2 and report["widths"][1]["failed"]


@pytest.mark.parametrize("failure", ["none", "known", "warmup"])
def test_same_width_distinct_bindings_never_share_failures_or_peak_costs(tmp_path, failure):
    session = tool.Calibration(None)
    probe(session, 2)
    other = "3" * 64
    for prefill in (False, True):
        row = sample(2, prefill)
        waves = [w + 1000 for w in row["waves"]]
        row.update(waves=waves, purposes=["verify"], purposesByWave=[["verify"] * 2 for _ in waves],
                   calibrationByWave=[[other] * 2 for _ in waves])
        session.record(2, prefill, row)
    if failure != "none":
        session.failed(2, bindings={other} if failure == "known" else set(), purpose="verify")
    report = collect(session, tmp_path, wave(2), FOREGROUND,
                     wave(2, binding=other, purposes=["verify"], cpu=16, vram=[46, 47], ram=100),
                     dict(FOREGROUND, binding=other, foreground=[100, 100]))
    tiers = {row["binding"]: row for row in report["tiers"]}
    assert report["limit"] == 2
    assert tiers[BINDING]["cpu"] == 1.5 and tiers[BINDING]["ram"] == 10
    assert tiers[BINDING]["foreground"] == [12, 15] and tiers[BINDING]["vram"] == [8, 9]
    if failure == "none":
        assert tiers[other]["cpu"] == 16 and tiers[other]["ram"] == 100
        assert tiers[other]["foreground"] == [100, 100] and tiers[other]["vram"] == [46, 47]
    else:
        assert other not in tiers
        assert {r["binding"] for r in report["widths"] if r["failed"]} == {other}


def test_reject_nonfinite_aggregate_before_export(tmp_path):
    session = tool.Calibration(tmp_path / "target")
    probe(session, 2)
    with pytest.raises(ValueError):
        collect(session, tmp_path, wave(2, elapsedMs=1e308), wave(2, elapsedMs=1e308), FOREGROUND)
    with pytest.raises(ValueError):
        session.export(tmp_path / "invalid")


def ticket(tmp_path, width=2, key=KEY):
    session = tool.Calibration(tmp_path / "config")
    probe(session, width)
    collect(session, tmp_path, wave(width, key=key), {**FOREGROUND, "key": key, "width": width})
    path = tmp_path / f"handoff-{width}"
    session.export(path)
    return path


def test_merge_same_installation_sessions_and_remove_after_success(tmp_path, managed, capsys):
    files = [ticket(tmp_path, width) for width in (3, 2)]
    token, apply = managed
    target = tmp_path / "config"
    token.assert_called_with(target)
    for path in files:
        assert os.name == "nt" or path.stat().st_mode & 0o777 == 0o600
        assert "sample-run" not in path.read_text(encoding="utf-8")
    command = ["--apply", *map(str, files), "--target", str(target)]
    apply.side_effect = RuntimeError("target changed")
    with pytest.raises(SystemExit):
        tool.main(command)
    assert all(path.is_file() for path in files)
    apply.side_effect = None
    tool.main(command)
    assert not list(tmp_path.iterdir())
    report = json.loads(capsys.readouterr().out.splitlines()[-1])["appliedVisionCalibration"]
    assert report["limit"] == 3
    assert apply.call_args.args == (target, KEY, report["tiers"], TOKEN)


@pytest.mark.parametrize("problem", [
    "overwrite", "permissions", "checksum", "evidence", "token", "key", "replay", "old-format", "upgrade-token",
])
def test_refuse_invalid_handoff_without_cleanup(problem, tmp_path, managed):
    path = ticket(tmp_path)
    files = [path]
    if problem == "overwrite":
        with pytest.raises(FileExistsError):
            ticket(tmp_path)
        assert list(tmp_path.iterdir()) == files
        return
    if problem == "replay":
        copied = tmp_path / "copy"
        copied.write_bytes(path.read_bytes())
        copied.chmod(0o600)
        files.append(copied)
    elif problem == "permissions":
        if os.name == "nt":
            pytest.skip("POSIX permissions only")
        path.chmod(0o644)
    elif problem in ("token", "key"):
        if problem == "token":
            managed[0].return_value = "d" * 64
        files.append(ticket(tmp_path, 3, "d" * 64 if problem == "key" else KEY))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if problem == "old-format":
            data["evidence"]["format"] = f"vision-trials-v5/{tool.__version__}"
        elif problem == "upgrade-token":
            data["evidence"]["token"] = "0.22.0/" + "b" * 32 + "/" + TOKEN
        else:
            data["evidence"]["probes"][0]["completed"][0] = 1
        if problem != "checksum":
            data["checksum"] = tool._checksum(data["evidence"])
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        tool._apply(files, tmp_path / "config")
    managed[1].assert_not_called()
    assert all(p.is_file() for p in files)


def test_apply_does_not_remove_replacement_file(tmp_path, managed, capsys):
    path = ticket(tmp_path)
    managed[1].side_effect = lambda *_, **kw: path.write_bytes(b"replacement")
    with pytest.raises(SystemExit):
        tool.main(["--apply", str(path), "--target", str(tmp_path / "config")])
    assert "校准已应用" in capsys.readouterr().err
    assert path.read_bytes() == b"replacement"


@pytest.mark.parametrize("mismatch", ["stage", "effort", "mixed", "foreground"])
def test_mismatched_stage_or_effective_level_cannot_grant_parallelism(tmp_path, mismatch):
    session = tool.Calibration(None)
    normal = sample(2)
    if mismatch in ("effort", "mixed"):
        count = 1 if mismatch == "mixed" else 20
        normal["calibrationByWave"][-count:] = [[KEY] * 2] * count
    if mismatch == "stage":
        normal.update(purposesByWave=[["verify"] * 2] * 20, purposes=["verify"])
    session.record(2, False, normal)
    session.record(2, True, sample(2, True))
    foreground = {**FOREGROUND, "binding": KEY} if mismatch == "foreground" else FOREGROUND
    assert collect(session, tmp_path, wave(2), foreground)["limit"] == 1
