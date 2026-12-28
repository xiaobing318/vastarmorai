"""Offline public review traces. All logs live under the pytest disposable workspace."""
import json
from types import SimpleNamespace

import pytest

from tests import preview_latency as preview
from tests.preview_latency import latency
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


def test_fresh_chart_pixels_and_matching_embedded_records():
    images = []
    for batch in ("111AAA", "222BBB"):
        image, = iter_fragments("flow.png", preview._sample(batch)["flow.png"])
        assert image["image"] and not image["text"]
        assert [(r["gpu"], r["cards"], r["median"]) for r in image["records"]] == [
            (f"P{batch}", 1, 126.4), (f"P{batch}", 2, 158.2),
        ]
        images.append(image["image"])
    assert images[0] != images[1]


def test_isolated_workspace_required(monkeypatch, tmp_path):
    db = tmp_path / "stack/home/data/instance/materials.sqlite3"
    with pytest.raises(FileNotFoundError):
        preview.run(None, "", db, "")
    monkeypatch.setattr(preview.knowledge_formats, "_isolated", lambda *_: None)
    (tmp_path / "calibration-width").write_text("1")
    with pytest.raises(ValueError, match="校准"):
        preview.run(None, "", db, "")


@pytest.mark.parametrize("exception", [TimeoutError, KeyboardInterrupt])
def test_interrupted_probe_closes_only_its_own_client(exception, monkeypatch, tmp_path):
    db = tmp_path / "stack/home/data/instance/materials.sqlite3"
    monkeypatch.setattr(preview.knowledge_formats, "_isolated", lambda *_: None)
    monkeypatch.setattr(preview.materials_live, "_runtime", lambda *_: (None, {"runId": "test"}))
    monkeypatch.setattr(latency, "status", lambda _: _status("ready", {"unreleased": 0}))
    clients = []

    def interrupt(chat, model):
        clients.append(chat)
        raise exception

    monkeypatch.setattr(latency, "_request", interrupt)
    with preview.httpx.Client(trust_env=False) as admin:
        with pytest.raises(exception):
            preview.run(admin, "http://127.0.0.1", db, "")
        assert not admin.is_closed and clients[0].is_closed
    assert not list(tmp_path.iterdir())


def _active(wave):
    rows = [dict(request=wave * 10 + i, slot=7 - i, purpose="public_review", streaming=True, accepted=True)
            for i in range(2)]
    return dict(wave=wave, requests=rows, active=2, width=2, cancelled=wave - 1, resumed=wave - 1, unreleased=0)


def _status(phase, progress):
    return dict(running=False, hybridStatus="ready", visionStatus=phase, visionProgress=progress)


def test_skip_previous_partial_unconfirmed_or_mixed_waves(monkeypatch):
    pending = [_active(wave) for wave in range(1, 7)]
    pending[1]["active"] = 1
    pending[2]["requests"][0]["purpose"] = "verify"
    pending[3]["requests"][1]["accepted"] = False
    pending[4]["requests"][0]["streaming"] = False
    responses = iter(pending)
    monkeypatch.setattr(latency, "status", lambda _: _status("processing", next(responses)))
    monkeypatch.setattr(preview, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    assert preview._next_review(None, 1) == pending[-1]
    monkeypatch.setattr(latency, "status", lambda _: _status("paused", {"unreleased": 1}))
    with pytest.raises(RuntimeError, match="无法继续"):
        preview._next_review(None, 6)


@pytest.mark.parametrize(("extra", "last_ms", "stalled", "failure"), [
    (300, 5000, False, ""), (301, 5000, False, "验收未通过"),
    (300, 5001, False, "最迟槽释放"), (300, 5000, True, "未确认后台恢复"),
])
def test_observed_public_waves_use_gateway_entry_and_nearest_rank_p95(
        monkeypatch, tmp_path, capsys, extra, last_ms, stalled, failure):
    db = tmp_path / "stack/home/data/instance/materials.sqlite3"
    logs = db.parents[2] / "state/logs/test"
    logs.mkdir(parents=True)
    runtime = {"runId": "test", "supervisor": {"pid": 10}, "processes": {"llama": {"pid": 11}}}
    calls, wave, released = 0, 0, False
    start = latency.time.monotonic_ns() + 10_000_000_000

    def observe(_):
        nonlocal released
        if released or wave == 20:
            released = False
            return _status("paused", dict(unreleased=0, active=0, cancelled=wave))
        if calls <= 21 and not wave and not submitted:
            return _status("ready", dict(unreleased=0))
        active = _active(wave + 1)
        if stalled and wave == 1:
            active["resumed"] = 0
        return _status("processing", active)

    def request(_, model):
        nonlocal calls, wave, released
        assert model == "Qwen3.8-27B"
        calls += 1
        if calls <= 21:
            assert not submitted
            return str(calls), 9000 if calls in (1, 21) else 100
        wave += 1
        released = True
        entered = start + wave * 6_000_000_000
        with (logs / "supervisor.log").open("a") as stream:
            for i, row in enumerate(_active(wave)["requests"]):
                for kind, delta in (("dispatch", -8 + 3 * i), ("streaming", -7 + 3 * i),
                                    ("cancel", 20), ("released", last_ms - 1 + i)):
                    stream.write(f"materials-vision {kind} monotonic_ns={entered + delta * 1_000_000} "
                                 f"purpose=public_review wave={wave} request={row['request']} slot={row['slot']}\n")
        with (logs / "gateway.log").open("a") as stream:
            entry = dict(event="http_request", route="llama_completion", requestId=str(calls), activityStartNs=entered,
                         activityEndNs=entered + 1, activityStartSequence=wave * 2, activityEndSequence=wave * 2 + 1)
            stream.write(json.dumps(entry, separators=(",", ":")) + "\n")
        return str(calls), 9000 if wave == 20 else 100 + extra

    submitted = []
    monkeypatch.setattr(preview.knowledge_formats, "_isolated", lambda *_: None)
    monkeypatch.setattr(preview.materials_live, "_runtime", lambda *_: (None, runtime))
    monkeypatch.setattr(preview.knowledge_live, "_model", lambda *args, **kwargs: {"workerPid": 12})
    monkeypatch.setattr(preview, "_enqueue", lambda *_: submitted.append(calls) or "test")
    monkeypatch.setattr(latency, "processes", SimpleNamespace(is_alive=lambda _: True, identity=lambda pid: pid))
    monkeypatch.setattr(latency, "status", observe)
    monkeypatch.setattr(latency, "supervisor_peak", lambda _: 400 + wave)
    monkeypatch.setattr(latency, "_request", request)
    if failure:
        with pytest.raises(AssertionError, match=failure):
            preview.run(None, "http://127.0.0.1", db, "", model="Qwen3.8-27B")
        return
    result = preview.run(None, "http://127.0.0.1", db, "", model="Qwen3.8-27B")
    assert calls == 41 and submitted == [21] and result["purpose"] == "public_review"
    assert len(result["baseline"]) == len(result["preempting"]) == len(result["trials"]) == 20
    assert result["baselineP95"] == 100 and result["incrementP95"] == 300
    assert result["resumed"] == 19 and result["unreleased"] == 0 and result["maxEntryToReleaseMs"] == 5000
    assert result["supervisorPeakBytesBeforeReview"] == 400 and result["supervisorPeakBytes"] == 420
    assert [json.loads(line)["publicReviewTrial"] for line in capsys.readouterr().out.splitlines()] == result["trials"]
    for n, row in enumerate(result["trials"], 1):
        assert row["wave"] == n and row["lastSlot"] == 6 and row["slotReleaseMs"] == 4980
        assert all(r["purpose"] == "public_review" and r["accepted"] for r in row["lanes"])
