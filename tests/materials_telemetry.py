"""Compare explicit isolated --latency logs offline. Never copy arbitrary log or report fields.

python -m tests.materials_telemetry --pair RUN.log UUID.jsonl [--pair ...] --output NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

from tests import validation_report
from vastarmorai_mcp_runtime.paths import checked_path


_RUN = re.compile("[a-f0-9]{32}")
_N = 20
_LIMIT = 8 << 20
_COUNTS = ("cache_n", "prompt_n", "predicted_n", "draft_n", "draft_n_accepted")
_TIMES = ("prompt_ms", "predicted_ms", "predicted_per_second")
_RELEASE = ("entryToReleaseMs", "cancelMs", "slotReleaseMs")
_PHASES = ("baseline", "preempting", "prefill")
_STATUS = {"passed": "通过", "failed": "失败", "incomplete": "未完成"}
_SAMPLE_KEYS = {
    "event", "model", "runId", "scenario", "phase", "trial", "planned", "observedNs", "outcome", "startedNs",
    "sawDone", "answerBudget", "sawReasoning", "reasoningChars", "budgetExhausted", "firstReasoningMs",
    "firstTokenNs", "firstTokenMs", "timings", "doneNs", "drainedNs", "latest", "wave", "width", "resumed",
    "cancelled", "unreleased", "observedLanes", "after", "gateway", "events", "enteredNs", "lanes", "lastSlot",
    "releasedNs", "entryToReleaseNs", *_RELEASE, "request", "slot", "attempt", "accepted", "streaming",
}


def _require(ok):
    if not ok:
        raise ValueError("验收记录的格式、数值或运行归属不一致")


def _number(value, *, integer=False):
    _require(type(value) is int or not integer and type(value) is float and math.isfinite(value))
    _require(0 <= value <= 2**63 - 1)
    return value


def p95(values):
    """Nearest rank, independently of the live scorer. Never score a short series."""
    _require(len(values) >= _N and all(_number(v) > 0 for v in values))
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _local(path):
    path = Path(path).absolute()
    _require(not path.as_posix().startswith("//"))
    return checked_path(path)


def _read(path, suffix):
    path = _local(path)
    _require(path.suffix == suffix and path.is_file())
    with path.open("rb") as f:
        data = f.read(_LIMIT + 1)
    _require(len(data) <= _LIMIT)
    return sha256(data).hexdigest(), data.decode("utf-8").splitlines()


def _identity(report):
    digest, lines = _read(report, ".jsonl")
    run = Path(report).stem
    _require(_RUN.fullmatch(run) and lines)
    events = [json.loads(line, object_pairs_hook=_object) for line in lines]
    first = events[0]
    keys = ("stage", "case", "model", "run", "retryOf", "commit", "digests")
    _require(first["run"] == run and first["step"] == "started")
    _require(all(all(e[k] == first[k] for k in keys) for e in events))
    _require(first["retryOf"] == "none" or _RUN.fullmatch(first["retryOf"]) and first["retryOf"] != run)
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", first["model"]) and first["model"] != "none")
    _require(re.fullmatch(r"(?:[0-9a-f]{40}(?:-dirty)?|unknown)", first["commit"]))
    steps = tuple(e["step"] for e in events)
    _require(steps in {("started",), ("started", "exit"), ("started", "failed"),
                       ("started", "exit", "failed"), ("started", "exit", "passed")})
    code = events[1]["metrics"]["code"] if "exit" in steps else None
    _require("exit" not in steps or type(code) is int)
    status = steps[-1] if steps[-1] in ("passed", "failed") else "incomplete"
    if status == "passed":
        _require(code == 0)
    digests = {k: first["digests"][k] for k in ("preset", "package") if k in first["digests"]}
    _require(all(validation_report._DIGEST.fullmatch(d) for d in digests.values()))
    return dict(run=run, model=first["model"], stage=validation_report._label(first["stage"]),
                case=validation_report._label(first["case"]), commit=first["commit"], retryOf=first["retryOf"],
                validation=status, exitCode=code, elapsedSeconds=_number(events[-1]["elapsed"]),
                digests=dict(digests, report=digest))


def _sample(row):
    _require(row.keys() <= _SAMPLE_KEYS)
    phase = row["phase"]
    early = phase == "prefill"
    _require(phase in _PHASES and _number(row["planned"], integer=True) == (1 if early else _N))
    if early:
        _require(row["trial"] == "prefill")
    trial = _number(row["attempt" if early else "trial"], integer=True)
    _require(1 <= trial <= (3 if early else _N))
    _require(row["outcome"] in (("prefill", "missedWindow", "failed") if early else ("ok", "failed")))
    out = dict(phase=phase, trial=trial, outcome=row["outcome"])
    for key in ("sawDone", "sawReasoning", "budgetExhausted"):
        if key in row:
            _require(type(row[key]) is bool)
            out[key] = row[key]
    for key in ("firstTokenMs", "firstReasoningMs", *_RELEASE):
        if key in row:
            out[key] = _number(row[key])
    for key in ("answerBudget", "reasoningChars", "resumed", "unreleased", "cancelled"):
        if key in row:
            out[key] = _number(row[key], integer=True)
    timing = row.get("timings", {})
    _require(isinstance(timing, dict) and timing.keys() <= {*_COUNTS, *_TIMES})
    for key in (*_COUNTS, *_TIMES):
        if key in timing:
            out[key] = _number(timing[key], integer=key in _COUNTS)
    if "reasoningChars" in out:
        _require(bool(out["reasoningChars"]) == out["sawReasoning"])
    if "firstTokenMs" in out:
        start = _number(row["startedNs"], integer=True)
        first = _number(row["firstTokenNs"], integer=True)
        _require(start < first and (first - start) / 1e6 == out["firstTokenMs"])
    if "after" in row:
        for key in ("resumed", "cancelled", "unreleased", "active"):
            if key in row["after"]:
                out[key + "After"] = _number(row["after"][key], integer=True)
    if "entryToReleaseMs" in out:
        _require("firstTokenMs" in out and phase != "baseline" and _number(row["width"], integer=True) == 1)
        entered, released, delta = (_number(row[k], integer=True)
                                    for k in ("enteredNs", "releasedNs", "entryToReleaseNs"))
        _require(entered == _number(row["gateway"][0], integer=True) and start <= entered <= first)
        _require(released - entered == delta > 0 and delta / 1e6 == out["entryToReleaseMs"])
        _require(round(out["cancelMs"] + out["slotReleaseMs"], 6) == out["entryToReleaseMs"])
    return out


def _peaks(row):
    if not row:
        return {}
    result = {k: _number(row[k], integer=k in ("samples", "skipped"))
              for k in ("samples", "skipped", "secondsObserved", "sampleIntervalSeconds")}
    rss, gpu = row["peakTreeRssMiB"], row["peakTreeVramMiBByGpu"]
    if rss is not None:
        result["peakTreeRssMiB"] = _number(rss)
    if gpu is not None:
        _require(isinstance(gpu, dict) and all(re.fullmatch("[0-9]{1,10}", k) for k in gpu))
        result["peakTreeVramMiBByGpu"] = {k: _number(v) for k, v in gpu.items()}
        if row.get("peakTreeVramMiB") is not None:
            peak = _number(row["peakTreeVramMiB"])
            totals = result["peakTreeVramMiBByGpu"].values()
            _require(max(totals, default=0) <= peak <= sum(totals) + .05 * (len(gpu) + 1))
            result["peakTreeVramMiB"] = peak
    return result


def _collect(lines, info):
    markers, runtimes, samples, records = [], set(), [], {}
    for line in lines:
        if line.startswith(("Validation run ", "Run ")):
            markers.append(line)
        if not line.startswith("{"):
            continue
        row = json.loads(line, object_pairs_hook=_object)
        if "model" in row:
            _require(row["model"] == info["model"])
        for field in ("runId", "run"):
            if field in row:
                _require(_RUN.fullmatch(row[field]))
                runtimes.add(row[field])
        event = row.get("event")
        if event is not None:
            _require(event in ("latencySample", "gatewayBaseline", "latencySummary"))
            _require(row["model"] == info["model"] and row["scenario"] == "deep" and "runId" in row)
            if event == "latencySample":
                samples.append(_sample(row))
                continue
        elif "deployment" in row:
            event = "deployment"
            _require(row["systemInstallation"] is False and row["model"] == info["model"])
            package = info["digests"].get("package")
            _require(row["deployment"] == ("verifiedFrozenPackage" if package else "checkout"))
            _require(row["packageSha256"] == package and row["contextOverride"] is None)
        elif "preset" in row and "run" in row:
            event = "preset"
            _require(row["preset"] == info["model"] + ".ini" and row["model"] == info["model"])
        elif "secondsObserved" in row or "integrity" in row:
            event = "peaks" if "secondsObserved" in row else "audit"
            _require("run" in row)
        else:
            continue
        _require(event not in records)
        records[event] = row
    _require(markers == ["Validation run " + info["run"]] and len(runtimes) <= 1)
    info["runtime"] = next(iter(runtimes), None)
    return samples, records


def _scores(groups, summary):
    scores = {}
    for phase in _PHASES[:2]:
        rows = groups[phase]
        values = [r.get("firstTokenMs") for r in rows]
        if len(values) == _N and None not in values:
            scores[phase + "P95"] = p95(values)
        if summary:
            _require(values == [_number(v) for v in summary[phase]])
        for key in ("cache_n", "predicted_n"):
            if rows and all(key in r for r in rows):
                scores[phase + "_" + key] = sum(r[key] for r in rows)
        if len(rows) == _N and all("firstReasoningMs" in r for r in rows):
            scores[phase + "ReasoningP95"] = p95([r["firstReasoningMs"] for r in rows])
    busy = groups["preempting"]
    times = [r["entryToReleaseMs"] for r in busy if "entryToReleaseMs" in r]
    if times:
        scores["maxEntryToReleaseMs"] = max(times)
    if early := [r["entryToReleaseMs"] for r in groups["prefill"] if "entryToReleaseMs" in r]:
        scores["maxPrefillReleaseMs"] = max(early)
    if busy and all("resumed" in r for r in busy):
        scores["resumed"] = busy[-1]["resumed"] - busy[0]["resumed"]
    if summary:
        for key in _RELEASE:
            _require([r.get(key) for r in busy] == [_number(v) for v in summary[key[:-2]]])
        scores["unreleased"] = _number(summary["unreleased"], integer=True)
        _require(_number(summary["resumed"], integer=True) == scores.get("resumed"))
        _require(_number(summary["maxEntryToReleaseMs"]) == scores.get("maxEntryToReleaseMs"))
    if "baselineP95" in scores and "preemptingP95" in scores:
        scores["incrementP95"] = round(scores["preemptingP95"] - scores["baselineP95"], 6)
        if summary:
            for key in ("baselineP95", "preemptingP95", "incrementP95"):
                _require(type(summary[key]) in (int, float) and summary[key] == scores[key])
    return scores


def _audit(row):
    """Count post-stop cancellations across purposes, including warmups and prefill probes."""
    if not row:
        return {}
    data = dict(integrityOk=row["integrity"] == "ok", foreignKeyErrors=_number(row["foreignKeyErrors"], integer=True),
                version=_number(row["version"], integer=True), epoch=_number(row["epoch"], integer=True))
    for field in ("cancel", "released", "unreleased"):
        data["audit_" + field] = sum(_number(r.get(field, 0), integer=True) for r in row["vision"].values())
    return data


def _assess(info, samples, records):
    groups = {phase: [r for r in samples if r["phase"] == phase] for phase in _PHASES}
    plain, busy, early = groups.values()
    _require(samples == plain + busy + early)
    for rows in groups.values():
        trials = [r["trial"] for r in rows]
        _require(trials == sorted(set(trials)))
    summary = records.get("latencySummary")
    scores = _scores(groups, summary)
    peaks = _peaks(records.get("peaks"))
    audit = _audit(records.get("audit"))
    gateway = records.get("gatewayBaseline")
    reasons = []
    if info["validation"] == "failed" or info["exitCode"] or any(r["outcome"] == "failed" for r in samples):
        reasons.append("运行失败")
    if audit and (not audit["integrityOk"] or audit["foreignKeyErrors"]):
        reasons.append("停服检查失败")
    if any(r.get("budgetExhausted") or r.get("sawDone") is False for r in samples):
        reasons.append("前台流不完整")
    if scores.get("incrementP95", 0) > 300:
        reasons.append("首字增量超限")
    if any(r.get("entryToReleaseMs", 0) > 5000 for r in samples):
        reasons.append("释放超时")
    if (scores.get("unreleased") or audit.get("audit_unreleased")
            or any(r.get("unreleased") or r.get("unreleasedAfter") for r in samples)):
        reasons.append("存在未释放槽")
    if len(busy) == _N and "resumed" in scores and any(a["resumed"] >= b["resumed"] for a, b in zip(busy, busy[1:])):
        reasons.append("恢复不足")
    failed = bool(reasons)
    if (info["validation"] == "incomplete" or "preset" not in info["digests"]
            or not {"preset", "deployment", "audit"} <= records.keys()):
        reasons.append("运行凭据不全")
    if (len(plain) != _N or len(busy) != _N or "incrementP95" not in scores or not summary
            or not gateway or gateway["outcome"] != "ok" or gateway["planned"] != _N
            or [_number(r["trial"], integer=True) for r in gateway["traces"]] != list(range(1, _N + 1))
            or _number(summary["acceptedStreams"], integer=True) != _N or _number(summary["warmups"], integer=True) != 1
            or len(summary["purposes"]) != _N or set(summary["purposes"]) != {"understand", "verify"}):
        reasons.append("采样或汇总不全")
    if (not early or early[-1]["trial"] != len(early)
            or [r["outcome"] for r in early] != ["missedWindow"] * (len(early) - 1) + ["prefill"]):
        reasons.append("预填未确认")
    if any(not r.get("sawDone") or "firstTokenMs" not in r or "sawReasoning" not in r or "budgetExhausted" not in r
           or r["sawReasoning"] != ("firstReasoningMs" in r)
           or "cache_n" not in r or not r.get("predicted_n") for r in samples):
        reasons.append("前台指标缺失")
    if any(not {*_RELEASE, "resumed", "cancelled", "unreleased", "unreleasedAfter"} <= r.keys()
           or r.get("activeAfter") != 0 or r.get("cancelledAfter") != r["cancelled"] + 1
           or r.get("resumedAfter") != r["resumed"] for r in busy + early):
        reasons.append("释放记录不全")
    if audit and min(audit["audit_cancel"], audit["audit_released"]) < sum("entryToReleaseMs" in r for r in samples):
        reasons.append("停服审计记录不足")
    if not peaks.get("samples") or not peaks.get("peakTreeRssMiB") or not peaks.get("peakTreeVramMiBByGpu"):
        reasons.append("资源指标缺失")
    return dict(event="comparison", status="failed" if failed else "incomplete" if reasons else "passed",
                reasons=reasons, baseline=len(plain), preempting=len(busy), prefill=len(early), **scores, **peaks, **audit)


def collect(log: Path, report: Path) -> list[dict]:
    """Read exactly one validation wrapper and one supervisor run. No global report discovery."""
    try:
        info = _identity(report)
        info["digests"]["log"], lines = _read(log, ".log")
        samples, records = _collect(lines, info)
        rows = [dict(event="sample", **r) for r in samples]
        rows.append(_assess(info, samples, records))
        return [info | row for row in rows]
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError):
        raise ValueError("无法核对单轮隔离日志及验收记录") from None


def markdown(rows):
    def show(value):
        if isinstance(value, float):
            return f"{value:.6f}".rstrip("0").rstrip(".")
        return "—" if value is None else str(value)

    text = ["# 抢占性能对比", "", "每行独立核对一轮。时间单位为毫秒，容量单位为 MiB。— 表示缺少观测或不适用。",
            "首字 P95 增量上限 300，入口至释放上限 5000。至少恢复 19 次，未释放槽须为 0。预填另测。",
            "", "| 模型 | 运行编号 | 重跑来源 | 基线/抢占 | 基线 P95 | 抢占 P95 | 增量 | 最慢释放 | 预填最慢释放 | 恢复 | 未释放 | 结果 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        result = "，".join([_STATUS[row["status"]], *row["reasons"]])
        keys = ("baselineP95", "preemptingP95", "incrementP95", "maxEntryToReleaseMs", "maxPrefillReleaseMs",
                "resumed", "unreleased")
        values = [row["model"], row["run"], row["retryOf"] if row["retryOf"] != "none" else None,
                  f"{row['baseline']}/{row['preempting']}", *(row.get(k) for k in keys), result]
        text.append("| " + " | ".join(map(show, values)) + " |")
    text.extend(["", "两组指标按基线、抢占排列。缓存命中和解码均按实际记录的 token 总数统计。",
                 "", "| 运行编号 | 首推理 P95 | 缓存命中 | 解码 | 采样/跳过 | 进程树 RSS 峰值 | 各 GPU 显存峰值 |",
                 "|---|---:|---:|---:|---:|---:|---|"])
    for row in rows:
        pairs = [" / ".join(show(row.get(p + k)) for p in _PHASES[:2])
                 for k in ("ReasoningP95", "_cache_n", "_predicted_n")]
        gpu = "，".join(f"{k} 为 {v}" for k, v in sorted(row.get("peakTreeVramMiBByGpu", {}).items()))
        counts = f"{show(row.get('samples'))}/{show(row.get('skipped'))}"
        text.append("| " + " | ".join([row["run"], *pairs, counts, show(row.get("peakTreeRssMiB")), gpu or "—"]) + " |")
    return "\n".join(text) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, type=Path, metavar=("LOG", "REPORT"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        batches = [collect(*pair) for pair in args.pair]
        rows = [batch[-1] for batch in batches]
        for field in ("run", "runtime"):
            ids = [row[field] for row in rows if row[field]]
            _require(len(set(ids)) == len(ids))
        data = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for batch in batches for r in batch)
        folder = _local(args.output)
        folder.mkdir(mode=0o700)
        for name, content in (("metrics.jsonl", data), ("comparison.md", markdown(rows))):
            with open(folder / name, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                f.write(content)
        return 0 if all(r["status"] == "passed" for r in rows) else 1
    except (OSError, ValueError):
        print("无法生成对比，请核对单轮本地记录和全新输出目录。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
