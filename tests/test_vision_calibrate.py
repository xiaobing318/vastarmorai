"""Offline fixtures only. Neither an installed profile nor a model is opened."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from tests import vision_calibrate as tool


KEY = "a" * 64
TOKEN = "c" * 64
BINDING = "e" * 64
FOREGROUND = {"key": KEY, "binding": BINDING, "foreground": [12, 15]}


@pytest.fixture(autouse=True)
def managed(monkeypatch):
    token, apply = Mock(return_value=TOKEN), Mock()
    monkeypatch.setattr(tool.vision_calibration, "token", token)
    monkeypatch.setattr(tool.vision_calibration, "apply", apply)
    return token, apply


def wave(width, **changes):
    row = dict(key=KEY, binding=BINDING, width=width, vram=[8, 9], ram=10, cpu=1.5, peak=width, elapsedMs=20,
               tailMs=1.2, success=True, tokens=4096, purposes=["understand"])
    return {**row, **changes}


def sample(width, prefill=False):
    count = 1 if prefill else 20
    groups = [["understand"] * width for _ in range(count)]
    start = 100 * width + (50 if prefill else 0)
    total = 5000 if prefill else 200
    row = dict(runId="sample-run", workerPid=123, model="SmartXH", width=width, prefill=prefill,
               waves=list(range(start, start + count)), lastSlots=[0] * count, purposesByWave=groups,
               calibrationByWave=[[BINDING] * width for _ in range(count)],
               purposes=sorted(set(sum(groups, []))), resumed=count - 1, unreleased=0, cancel=[30] * count,
               slotRelease=[total - 25] * count, entryToRelease=[total] * count, maxEntryToReleaseMs=total,
               baseline=[], preempting=[400] * count)
    if not prefill:
        row.update(baseline=[100] * 20, preempting=[800, *([400] * 19)], baselineP95=100,
                   preemptingP95=400, incrementP95=300)
    return row


def probe(session, *widths):
    for width in widths:
        for prefill in (False, True):
            session.record(width, prefill, sample(width, prefill))


def write(root, *rows):
    path = root / "vision-measurements.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path.chmod(0o600)
    return path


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
              wave(2, success=False, tokens=20000), FOREGROUND, {**FOREGROUND, "foreground": [13, 11]})
        report = session.collect(Path(work))
        assert report["limit"] == 2 and report["foregroundSamples"] == 2
        assert report["widths"][1] == dict(width=2, completed=2, interrupted=1, peak=2, elapsedMs=40,
                                            tailMs=2.4, trials=20, prefill=True, failed=False, qualified=True)
        assert report["widths"][2]["qualified"]  # width three has no observations
        assert json.loads(capsys.readouterr().out) == {"visionCalibration": report}
        with pytest.raises(ValueError):
            session.apply()
        apply.assert_not_called()
    report["tiers"][0]["vram"][0] = 0
    session.apply()
    apply.assert_called_once_with(target, KEY, [
        dict(width=2, bindings=[BINDING], vram=[9, 9], foreground=[13, 15], cpu=2.5, ram=10, tokens=12502, p95=300,
             release=5000, trials=20, recoveries=19, prefill=True, embedding=1, overlap=False)
    ], TOKEN)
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


@pytest.mark.parametrize("missing", ["foreground", "normal", "prefill", "overlap", "success", "tokens", "failed"])
def test_no_partial_pass(missing, tmp_path, managed):
    session = tool.Calibration(tmp_path / "config")
    if missing != "normal":
        session.record(2, False, sample(2))
    if missing != "prefill":
        session.record(2, True, sample(2, True))
    if missing == "failed":
        session.failed(2)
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
    {"workerPid": 124}, {"runId": "restarted"}, {"unreleased": 1}, {"resumed": 18}, {"prefill": True},
    {"incrementP95": 1}, {"baseline": [100] * 19}, {"preempting": [401] * 20, "preemptingP95": 401,
     "incrementP95": 301}, {"entryToRelease": [5001] * 20}, {"lastSlots": [False] * 20},
    {"waves": [1] * 20}, {"cancel": [0] * 20}, {"slotRelease": [1] * 20},
    {"purposesByWave": [["understand"]] * 20}, {"purposesByWave": [["verify", "understand"]] * 20,
     "purposes": ["understand", "verify"]}, {"calibrationByWave": [[KEY, BINDING]] * 20},
    {"baseline": [float("nan")] * 20},
])
def test_probes_require_complete_consistent_samples(change):
    session = tool.Calibration(None)
    session.record(2, True, sample(2, True))
    with pytest.raises(ValueError):
        session.record(2, False, {**sample(2), **change})


@pytest.mark.parametrize("changes", [
    {"key": "d" * 64}, {"vram": [1]}, {"ram": -1}, {"peak": True}, {"width": 8}, {"cpu": float("inf")},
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
    session.failed(3)
    report = collect(session, tmp_path, wave(2), wave(3), FOREGROUND)
    assert report["limit"] == 2 and report["widths"][1]["failed"]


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
    collect(session, tmp_path, wave(width, key=key), {**FOREGROUND, "key": key})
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
            data["evidence"]["format"] = "vision-trials-v2"
        elif problem == "upgrade-token":
            data["evidence"]["token"] = "0.22.0/" + "b" * 32 + "/" + TOKEN
        else:
            data["evidence"]["probes"][0]["resumed"] = 18
        if problem != "checksum":
            data["checksum"] = tool._checksum(data["evidence"])
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        tool._apply(files, tmp_path / "config")
    managed[1].assert_not_called()
    assert all(p.is_file() for p in files)


def test_apply_does_not_remove_replacement_file(tmp_path, managed, capsys):
    path = ticket(tmp_path)
    managed[1].side_effect = lambda *_: path.write_bytes(b"replacement")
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
