"""Offline evidence checks use only synthetic stream timings and isolated report files."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from uuid import uuid4

import pytest

from tests import materials_telemetry as telemetry, validation_report


_SECRET = "private-prompt-or-path"
_PACKAGE = "a" * 64


@pytest.fixture(autouse=True)
def committed(monkeypatch):
    monkeypatch.setattr(validation_report, "_source", lambda: "7" * 40 + "-dirty")


def _log(tmp_path, *, status="passed", model="Another.v2-XL", retry="none", increment=300, released=5000):
    folder = tmp_path / "不同 目录" / _SECRET
    report = validation_report.Report(folder, "S0", "deep", model=model, retry=retry,
                                      digests={"preset": "d" * 64, "package": _PACKAGE})
    if status == "failed":
        with pytest.raises(SystemExit), report.recording():
            report.event("exit", code=1)
            raise SystemExit(1)
    else:
        with report.recording():
            report.event("exit", code=0)
        if status == "incomplete":
            report.path.write_bytes(report.path.read_bytes().splitlines(keepends=True)[0])
    runtime = uuid4().hex
    base = dict(model=model, scenario="deep", runId=runtime)
    rows = [dict(deployment="verifiedFrozenPackage", systemInstallation=False, contextOverride=None,
                 packageSha256=_PACKAGE, model=model),
            dict(run=runtime, model=model, preset=model + ".ini", workerPid=777, files={"model": [_SECRET]}),
            dict(run=runtime, model=model, outbound={"private": _SECRET})]

    def sample(phase, i, ms):
        start = (100 + len(rows) * 10) * 10**9
        result = dict(base, event="latencySample", phase=phase, trial=i, planned=20, sawDone=True, sawReasoning=True,
                      outcome="ok", budgetExhausted=False, startedNs=start, firstTokenMs=ms, firstReasoningMs=i,
                      firstTokenNs=start + round(ms * 10**6), reasoningChars=456, answerBudget=2048,
                      timings=dict(cache_n=0 if phase == "preempting" else 10, prompt_n=20, predicted_n=30))
        if phase != "baseline":
            entered = start + 1_000
            ns = round(released * 10**6)
            result.update(width=1, cancelled=i - 1, resumed=i - 1, unreleased=0, cancelMs=10,
                          entryToReleaseMs=released, slotReleaseMs=released - 10, enteredNs=entered,
                          gateway=[entered, start + 1_000_000_000, 80 + 2 * i, 81 + 2 * i],
                          entryToReleaseNs=ns, releasedNs=entered + ns,
                          after=dict(resumed=i - 1, cancelled=i, unreleased=0, active=0))
        return result

    plain = list(range(101, 121))
    busy = [n + increment for n in plain]
    rows.extend(sample("baseline", i, ms) for i, ms in enumerate(plain, 1))
    rows.append(dict(base, event="gatewayBaseline", planned=20, outcome="ok", traces=[dict(trial=i) for i in range(1, 21)]))
    rows.extend(sample("preempting", i, ms) for i, ms in enumerate(busy, 1))
    rows.append(dict(base, event="latencySummary", warmups=1, baseline=plain, preempting=busy, baselineP95=119,
                     preemptingP95=119 + increment, incrementP95=increment, cancel=[10] * 20, resumed=19,
                     unreleased=0, acceptedStreams=20, entryToRelease=[released] * 20, maxEntryToReleaseMs=released,
                     slotRelease=[released - 10] * 20, purposes=["understand", "verify"] * 10))
    rows.append(dict(sample("prefill", 21, 999), trial="prefill", attempt=1, planned=1, outcome="prefill"))
    rows.extend([dict(run=runtime, samples=20, skipped=1, sampleIntervalSeconds=1, secondsObserved=21.0,
                      peakTreeRssMiB=100, peakTreeVramMiB=160, peakTreeVramMiBByGpu={"471": 123.4, "302": 50.1}),
                 dict(run=runtime, integrity="ok", foreignKeyErrors=0, version=2, epoch=1,
                      vision={"verify": {"released": 19, "cancel": 19}, "understand": {"released": 2, "cancel": 2}})])
    return folder / (report.run + ".log"), report.path, rows


def _write(log, report, rows):
    data = [f"Validation run {report.stem}", f"debug /somewhere/{_SECRET}"]
    data.extend(json.dumps(r) for r in rows)
    log.write_text("\n".join(data) + "\n", encoding="utf-8")
    return log, report


def _cli(folder, *runs):
    args = ["--output", str(folder)]
    for log, report in runs:
        args.extend(["--pair", str(log), str(report)])
    return telemetry.main(args)


def test_comparison_separates_retries_and_never_copies_diagnostics(tmp_path):
    original = _write(*_log(tmp_path, status="failed", increment=301))
    retry = _write(*_log(tmp_path, retry=original[1].stem))
    another = _write(*_log(tmp_path, model="Small-12B", increment=-50))
    before = {p: p.read_bytes() for pair in (original, retry, another) for p in pair}
    folder = tmp_path / "横向 对比"
    assert _cli(folder, original, retry, another) == 1
    metrics = (folder / "metrics.jsonl").read_text(encoding="utf-8")
    page = (folder / "comparison.md").read_text(encoding="utf-8")
    for secret in (_SECRET, str(tmp_path), "workerPid", "outbound", "verifiedParameters"):
        assert secret not in metrics + page
    rows = [json.loads(line) for line in metrics.splitlines()]
    first, second, third = [r for r in rows if r["event"] == "comparison"]
    assert first["status"] == "failed" and "首字增量超限" in first["reasons"]
    assert second["retryOf"] == first["run"] and second["runtime"] != first["runtime"]
    assert second["status"] == third["status"] == "passed" and third["incrementP95"] == -50
    assert second["baselineP95"] == 119 and second["preemptingP95"] == 419 and second["maxEntryToReleaseMs"] == 5000
    assert second["resumed"] == 19 and second["unreleased"] == 0 and second["preemptingReasoningP95"] == 19
    assert second["audit_released"] == 21 and second["integrityOk"] and second["maxPrefillReleaseMs"] == 5000
    assert second["baseline_cache_n"] == 200 and second["preempting_cache_n"] == 0
    assert second["preempting_predicted_n"] == 600 and second["peakTreeVramMiBByGpu"]["471"] == 123.4
    assert second["peakTreeVramMiB"] == 160
    assert second["digests"]["log"] == validation_report.digest_file(retry[0])
    assert second["digests"]["report"] == validation_report.digest_file(retry[1])
    subset = [r for r in rows if r["run"] == second["run"] and r["event"] == "sample"]
    assert len(subset) == 41 and subset[-1]["phase"] == "prefill"
    assert subset[20]["firstReasoningMs"] == 1 and subset[20]["cache_n"] == 0
    assert subset[20]["predicted_n"] == 30 and subset[20]["slotReleaseMs"] == 4990
    assert "20/20" in page and "失败" in page and "通过" in page and "123.4" in page
    assert _cli(tmp_path / "单轮", retry) == 0 and _cli(folder, retry) == 2
    assert all(p.read_bytes() == data for p, data in before.items())


def test_nearest_rank_rejects_missing_invalid_or_boolean_samples():
    assert telemetry.p95(list(range(20, 0, -1))) == 19
    assert telemetry.p95(list(range(1, 22))) == 20
    for bad in ([], [1] * 19, *([1] * 19 + [v] for v in (0, -1, True, None, math.nan, math.inf))):
        with pytest.raises(ValueError):
            telemetry.p95(bad)


@pytest.mark.parametrize(("status", "expected"), [("failed", "failed"), ("incomplete", "incomplete"),
                                                 ("passed", "incomplete")])
def test_no_result_during_warmup_or_interrupted_run(tmp_path, status, expected):
    log, report, rows = _log(tmp_path, status=status)
    result, = telemetry.collect(*_write(log, report, rows[:3] + rows[-2:]))
    assert result["status"] == expected and result["baseline"] == result["preempting"] == 0
    assert "incrementP95" not in result and "通过" not in telemetry.markdown([result])


@pytest.mark.parametrize("fault", [
    "incomplete", "failed", "short", "stream", "legacy", "no_gpu", "no_resource", "no_cleanup",
    "late", "resumed", "unreleased", "release", "slot", "prefill", "audit", "gateway", "token_budget",
    "late_unreleased", "lost_audit_events",
])
def test_even_an_emitted_summary_is_not_a_pass(tmp_path, fault):
    log, report, rows = _log(tmp_path, status=fault, released=5000.000001 if fault == "late" else 35)
    last = rows[-5]
    if fault == "short":
        rows = rows[:-7] + rows[-2:]
    elif fault == "stream":
        last["outcome"] = "failed"
    elif fault == "legacy":
        for r in rows:
            r.pop("firstReasoningMs", None)
            r.pop("timings", None)
    elif fault == "no_gpu":
        rows[-2]["peakTreeVramMiBByGpu"] = None
    elif fault == "no_resource":
        rows.pop(-2)
    elif fault == "no_cleanup":
        rows.pop()
    elif fault == "resumed":
        last["resumed"] = last["after"]["resumed"] = rows[-4]["resumed"] = 18
    elif fault == "unreleased":
        last["after"]["unreleased"] = 1
    elif fault == "release":
        last.pop("after")
    elif fault == "slot":
        last["after"]["active"] = 1
    elif fault == "prefill":
        rows[-3]["outcome"] = "missedWindow"
    elif fault == "audit":
        rows[-1]["foreignKeyErrors"] = 1
    elif fault == "late_unreleased":
        rows[-1]["vision"]["verify"]["unreleased"] = 1
    elif fault == "lost_audit_events":
        rows[-1]["vision"]["verify"]["released"] -= 1
    elif fault == "gateway":
        rows[23]["outcome"] = "failed"
    elif fault == "token_budget":
        last["budgetExhausted"] = True
    result = telemetry.collect(*_write(log, report, rows))[-1]
    assert result["status"] in ("incomplete", "failed") and result["reasons"]
    if fault == "late":
        assert "5000.000001" in telemetry.markdown([result])
    if fault == "legacy":
        assert "baseline_cache_n" not in result and "—" in telemetry.markdown([result])


@pytest.mark.parametrize("fault", [
    "report", "runtime", "package", "model", "multiple", "summary", "duplicate", "trial", "nan", "boolean",
    "gpu", "unknown", "system", "release", "delta", "p95", "series", "exit", "invalid_json",
])
def test_inconsistent_or_malformed_input_cannot_create_a_comparison(tmp_path, fault, capsys):
    log, report, rows = _log(tmp_path)
    first = rows[3]
    summary = rows[-4]
    if fault == "runtime":
        first["runId"] = uuid4().hex
    elif fault == "package":
        rows[0]["packageSha256"] = "c" * 64
    elif fault == "model":
        summary["model"] = "../" + _SECRET
    elif fault == "summary":
        rows.append(summary)
    elif fault == "duplicate":
        rows.insert(3, first)
    elif fault == "trial":
        first["trial"] = True
    elif fault == "nan":
        first["firstReasoningMs"] = math.nan
    elif fault == "boolean":
        first["timings"]["cache_n"] = False
    elif fault == "gpu":
        rows[-2]["peakTreeVramMiBByGpu"] = {_SECRET: 100}
    elif fault == "unknown":
        first["timings"]["answer"] = _SECRET
    elif fault == "system":
        rows[0]["systemInstallation"] = True
    elif fault == "release":
        rows[-5]["entryToReleaseNs"] += 1
    elif fault == "delta":
        summary["incrementP95"] = 0
    elif fault == "p95":
        summary["preemptingP95"] += 1
    elif fault == "series":
        summary["baseline"].reverse()
    elif fault == "exit":
        report.write_text(report.read_text().replace('"code": 0', '"code": 1'), encoding="utf-8")
    _write(log, report, rows)
    if fault == "multiple":
        log.write_bytes(log.read_bytes() * 2)
    elif fault == "report":
        report = _log(tmp_path)[1]
    elif fault == "invalid_json":
        with log.open("a", encoding="utf-8") as f:
            f.write('{"event":"latencySample"')
    folder = tmp_path / "拒绝"
    assert _cli(folder, (log, report)) == 2 and not folder.exists()
    captured = capsys.readouterr()
    assert not captured.out and _SECRET not in captured.err


def test_missed_prefill_and_non_reasoning_samples_remain_separate(tmp_path):
    log, report, rows = _log(tmp_path)
    missed = deepcopy(rows[-3])
    missed["outcome"] = "missedWindow"
    rows[-3]["attempt"] = 2
    rows.insert(-3, missed)
    rows[-1]["vision"]["understand"] = {"released": 3, "cancel": 3}
    for r in rows:
        if r.pop("firstReasoningMs", None) is not None:
            r.update(sawReasoning=False, reasoningChars=0)
    pair = _write(log, report, rows)
    result = telemetry.collect(*pair)[-1]
    assert result["status"] == "passed" and result["prefill"] == 2
    assert "baselineReasoningP95" not in result and result["baselineP95"] == 119
    assert _cli(tmp_path / "same", pair, pair) == 2
    alias = tmp_path / "linked.log"
    try:
        alias.symlink_to(log)
    except OSError:
        pytest.skip("不能在此主机创建符号链接")
    assert _cli(tmp_path / "linked", (alias, report)) == 2
