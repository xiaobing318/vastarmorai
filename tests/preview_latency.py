"""Measure public review on the isolated live stack without writing calibration samples."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import time

import httpx

from tests import knowledge_formats, knowledge_live, materials_latency as latency, materials_live, model_presets, preview_samples


def _sample(batch: str) -> dict[str, bytes]:
    """Give each wave test fresh pixels and matching records so OCR uncertainty cannot block review."""
    return {"flow.png": preview_samples.chart(f"P{batch}")}


def _enqueue(client: httpx.Client, gateway: str, db: Path) -> str:
    from tests.preview_live import upload

    knowledge_formats._isolated(client, gateway, db)
    batch = secrets.token_hex(3).upper()
    dataset = "隔离抢占验收-" + batch
    upload(client, _sample(batch), dataset)
    return dataset


def _next_review(client: httpx.Client, last: int) -> dict:
    """Let the new original finish normal understanding and indexing before sampling."""
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        current = latency.status(client)
        phase, progress = current["visionStatus"], current["visionProgress"]
        if phase == "unavailable" or progress["unreleased"] or current["hybridStatus"] == "unavailable":
            raise RuntimeError(f"公开审查无法继续，视觉状态 {phase}，索引状态 {current['hybridStatus']}")
        rows = progress.get("requests", [])
        if (phase == "processing" and not current["running"] and current["hybridStatus"] in ("disabled", "ready")
                and rows and progress["wave"] > last and progress["width"] == progress["active"] == len(rows)
                and all(r["purpose"] == "public_review" and r["accepted"] and r["streaming"] for r in rows)):
            assert len({r["slot"] for r in rows}) == len({r["request"] for r in rows}) == len(rows)
            assert all(r["slot"] >= 0 and r["request"] > 0 for r in rows)
            return progress
        time.sleep(.05)
    raise TimeoutError("未观察到新一批已接单并开始输出的 public_review 请求")


def run(client: httpx.Client, gateway: str, db: Path, key: str, *,
        model: str = model_presets.DEFAULT) -> dict:
    """The caller owns the disposable deployment and removes it even after an interrupt."""
    knowledge_formats._isolated(client, gateway, db)
    marker = db.parents[4] / "calibration-width"
    if marker.exists() or marker.is_symlink():
        raise ValueError("公开审查抢占测试不能与视觉校准共用实例")
    _, runtime = materials_live._runtime(db, gateway)
    run_id, logs = runtime["runId"], db.parents[2] / "state/logs"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=60,
                      limits=httpx.Limits(keepalive_expiry=30)) as chat:
        latency._crawl_point(latency.status(client), None)
        latency._request(chat, model)
        progress = latency.status(client)["visionProgress"]
        detail = knowledge_live._model(runtime, logs, progress, diagnostic=True, key=key, model=model)
        worker = latency.processes.identity(detail["workerPid"])
        start = time.monotonic_ns()
        baseline = [latency._request(chat, model)[1] for _ in range(latency.TRIALS)]
        previous = time.monotonic_ns()
        latency._crawl_point(latency.status(client), None)
        latency._check_quiet(logs, run_id, start, previous)
        before = latency.supervisor_peak(runtime)

        dataset = _enqueue(client, gateway, db)
        rows = []
        for number in range(latency.TRIALS):
            active = _next_review(client, rows[-1]["wave"] if rows else 0)
            request_id, elapsed = latency._request(chat, model)
            trial = latency._wave_release(client, logs, run_id, active, request_id, previous, prefill=False)
            accepted = {row["request"]: row["accepted"] for row in active["requests"]}
            for lane in trial["lanes"]:
                lane["accepted"] = accepted[lane["request"]]
            trial.update(trial=number + 1, requestId=request_id, firstTokenMs=elapsed, resumed=active["resumed"],
                         supervisorPeakBytes=latency.supervisor_peak(runtime))
            print(json.dumps({"publicReviewTrial": trial}), flush=True)
            assert trial["entryToReleaseMs"] <= 5000, "公开审查最迟槽释放超过 5 秒"
            assert not rows or trial["resumed"] > rows[-1]["resumed"], "两次前台请求之间未确认后台恢复"
            previous = trial["releasedNs"]
            rows.append(trial)

    final = latency.status(client)["visionProgress"]
    assert all(latency.processes.is_alive(p) for p in (worker, runtime["supervisor"], runtime["processes"]["llama"]))
    assert detail["workerPid"] == knowledge_live._model(runtime, logs, final, key=key, model=model)["workerPid"]
    assert materials_live._runtime(db, gateway)[1]["runId"] == run_id
    measured = [row["firstTokenMs"] for row in rows]
    plain, busy = sorted(baseline)[18], sorted(measured)[18]
    report = {"runId": run_id, "model": model, "dataset": dataset, "purpose": "public_review", "workerPid": detail["workerPid"],
              "warmups": 1, "baseline": baseline, "preempting": measured, "baselineP95": plain,
              "preemptingP95": busy, "incrementP95": round(busy - plain, 6), "unreleased": final["unreleased"],
              "resumed": rows[-1]["resumed"] - rows[0]["resumed"], "trials": rows,
              "maxEntryToReleaseMs": max(row["entryToReleaseMs"] for row in rows),
              "supervisorPeakBytesBeforeReview": before, "supervisorPeakBytes": latency.supervisor_peak(runtime)}
    if report["incrementP95"] > 300 or report["resumed"] < latency.TRIALS - 1 or report["unreleased"]:
        print(json.dumps({"failed": "public_review", **report}), flush=True)
        raise AssertionError("公开审查抢占验收未通过")
    return report
