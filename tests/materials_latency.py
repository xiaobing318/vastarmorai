"""Measure live streaming latency against the worker's monotonic slot trace."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import http.client
import json
from itertools import chain, pairwise
import math
from pathlib import Path
import re
import time
import threading
from typing import Literal, NamedTuple

import httpx
import psutil

from tests import materials_stages as stages, model_presets
from tests.materials_rebuild import Rebuild
from tests.materials_versions import status
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import request_slots
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.materials_sync.slot_policy import background_limit
from vastarmorai_service_manager.materials_sync.vision_calibration import MAX_WIDTH


TRIALS = 20
_PREFILL_ATTEMPTS = 3
_WAVE_WAIT = 900
IDLE_SECONDS = 5
SHORT_PROMPT = "请只回答一个汉字，好。"
# Some templates use reasoning tokens even when enable_thinking is false.
# Allow the same answer budget for every model and time only visible text.
ANSWER_BUDGET = 2048
_TIMINGS = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
            "predicted_per_second", "draft_n", "draft_n_accepted")
_OBSERVATION: ContextVar[dict | None] = ContextVar("foreground_observation", default=None)
_SAFE_WORDS = {
    "latencySample", "latencySummary", "gatewayBaseline", "vision", "deep", "index", "wave", "crawl",
    "baseline", "preempting", "prefill", "missedWindow", "ok", "failed", "dispatch", "streaming",
    "cancel", "released", "unreleased", "complete", "waiting", "processing", "paused", "ready",
    "early", "text", "transcription", "visual", "authorized", "submitted", "outbound", "delivered",
    "disabled", "unavailable", "pages", "assets", "external", "ocr", "align", "diff", "synthesize",
    "confirm", *stages.FIELDS, "auto", "webui-max", "none", "minimal", "low", "medium", "high", "xhigh", "max",
}


def _public(value, field=""):
    """Emit only probe metadata. Request IDs, content digests and location bindings stay local."""
    if isinstance(value, dict):
        return {k: _public(v, k) for k, v in value.items()
                if k not in ("requestId", "input", "position", "execution", "calibration", "calibrationByWave")}
    if isinstance(value, (list, tuple)):
        return [_public(v) for v in value]
    if isinstance(value, str):
        if field in ("model", "runId") and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,159}", value):
            return value
        return value if value in _SAFE_WORDS else "unknown"
    if type(value) in (int, bool, type(None)) or type(value) is float and math.isfinite(value):
        return value
    return None


def _emit(report):
    print(json.dumps(_public(report), allow_nan=False, separators=(",", ":")), flush=True)


@contextmanager
def _sample(model: str, run_id: str, scenario: str, phase: str, trial: int | str):
    """Flush one attempt even when a stream, status check, trace or release fails."""
    row = dict(event="latencySample", model=model, runId=run_id, scenario=scenario, phase=phase, trial=trial,
               planned=1 if phase in ("prefill", "early") else TRIALS, observedNs=time.monotonic_ns(), outcome="failed")
    token = _OBSERVATION.set(row)
    try:
        yield row
        if row["outcome"] == "failed":
            row["outcome"] = "ok"
    finally:
        _OBSERVATION.reset(token)
        _emit(row)


def _p95(values) -> float:
    count = len(values)
    if count < 20 or any(type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0 for ms in values):
        raise ValueError("首字延迟必须至少有 20 个有效样本")
    return sorted(values)[(95 * count + 99) // 100 - 1]


def _scores(baseline, measured):
    if len(baseline) != TRIALS or len(measured) != TRIALS:
        raise ValueError("未完成全部基准和抢占采样")
    plain, busy = _p95(baseline), _p95(measured)
    return dict(baselineP95=plain, preemptingP95=busy, incrementP95=round(busy - plain, 6))


def _request(chat: httpx.Client, model: str = model_presets.DEFAULT, *, prompt=SHORT_PROMPT,
             budget=ANSWER_BUDGET) -> tuple[str, float]:
    """Time the first visible token. Drain the stream to avoid overlapping trials."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "temperature": 0, "max_tokens": budget,
            "chat_template_kwargs": {"enable_thinking": False}}
    first = None
    done = False
    record = _OBSERVATION.get()
    started = time.monotonic_ns()
    if record is not None:
        record.update(startedNs=started, sawDone=False, answerBudget=budget,
                      sawReasoning=False, reasoningChars=0, budgetExhausted=False)
    with chat.stream("POST", "/v1/chat/completions", json=body) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            assert not (line.startswith("event:") and line[6:].strip() == "error"), "前台流报告错误"
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            assert not done, "Unexpected SSE data after completion"
            if data == "[DONE]":
                # Returning here can close a live HTTP stream before the gateway records completion.
                done = True
                if record is not None:
                    record.update(sawDone=True, doneNs=time.monotonic_ns())
                continue
            frame = json.loads(data)
            assert not frame.get("error") and frame.get("type") != "error", "前台流报告错误"
            if record is not None and isinstance(timings := frame.get("timings"), dict):
                record["timings"] = {k: timings[k] for k in _TIMINGS if type(timings.get(k)) in (float, int)
                                     and math.isfinite(timings[k]) and timings[k] >= 0}
            for choice in frame["choices"]:
                delta = choice.get("delta", {})
                if record is not None:
                    if thought := delta.get("reasoning_content"):
                        if not record["sawReasoning"]:
                            record["firstReasoningMs"] = (time.monotonic_ns() - started) / 1_000_000
                            record["sawReasoning"] = True
                        record["reasoningChars"] += len(thought)
                    if (reason := choice.get("finish_reason")) is not None:
                        assert "normalFinish" not in record, "重复的前台终态"
                        record["budgetExhausted"] = reason == "length"
                        record["normalFinish"] = reason == "stop"
                content = delta.get("content")
                if first is None and content and content.strip():
                    first = time.monotonic_ns()
                    if record is not None:
                        record.update(firstTokenNs=first, firstTokenMs=(first - started) / 1_000_000)
        if record is not None:
            record["drainedNs"] = time.monotonic_ns()
        assert done, f"Incomplete {model} stream"
        assert first is not None, "No visible answer token"
        return stream.headers["x-request-id"], (first - started) / 1_000_000


_TEXT_EVENT = re.compile(
    rb"materials-index (dispatch|sent|headers|complete|interrupted) monotonic_ns=(\d+) pid=(\d+) batch=(\d+) kind=text"
)


def _sent(log: Path, worker: int) -> bool:
    """Start a scored trial only after the current worker has received a request body."""
    try:
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - 32768))
            events = _TEXT_EVENT.findall(source.read(65536))
    except FileNotFoundError:
        return False
    return bool(events and events[-1][0] == b"sent" and int(events[-1][2]) == worker)


def _wait_for_chunk(client: httpx.Client, previous: int, idle_seconds: int,
                    active: tuple[Path, int] | None = None) -> int:
    """A new persisted chunk separates trials. Wait for the next actual transfer before timing."""
    deadline = time.monotonic() + idle_seconds + 90
    while time.monotonic() < deadline:
        current = status(client)
        phase, progress = current["hybridStatus"], current["indexProgress"]
        if (phase == "building" and previous < progress["done"] < progress["total"]
                and (not active or _sent(*active))):
            return progress["done"]
        if phase == "unavailable":
            raise RuntimeError(progress["reason"])
        time.sleep(0.08)
    raise TimeoutError(f"No new in-progress chunk after {previous}, phase {phase}, progress {progress}")


def probe_model_start(gateway: str, key: str, home: Path, stop: threading.Event,
                      model: str = model_presets.DEFAULT) -> str | None:
    """Observe this disposable profile as early as the launcher process starts."""
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=60) as chat:
        while not stop.wait(.05):
            runtime = state.read_state(directory) or {}
            child = runtime.get("processes", {}).get("embedding")
            if not child or runtime.get("endpoints", {}).get("gateway") != gateway:
                continue
            events = [kind for _, kind, pid in _events(home / "state/logs") if pid == child["pid"]]
            if "loaded" in events:
                break
            if "loading" in events:
                model_presets.owned_runtime(home / "config/vastarmorai.json", runtime, home.parent / "profile")
                identifier, first = _request(chat, model)
                print(f"{model} startup probe, run {runtime['runId']}, PID {child['pid']}, first token {first:.1f} ms",
                      flush=True)
                return identifier
    return None


def _busy_stream(chat: httpx.Client, client: httpx.Client, model: str, idle_seconds: int) -> tuple[int, str]:
    """Hold real generation past an idle window, then disconnect without draining."""
    body = {"model": model, "messages": [{"role": "user", "content": "依次逐个写出从1到3000的整数。"}],
            "stream": True, "temperature": 0, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}}
    deadline = time.monotonic() + idle_seconds + 1
    paused = None
    last_check = 0
    with chat.stream("POST", "/v1/chat/completions", json=body) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            now = time.monotonic()
            if now - last_check >= 0.25 or now >= deadline:
                current = status(client)
                if current["hybridStatus"] == "paused" and paused is None:
                    paused = current["indexProgress"]["done"]
                if paused is not None:
                    assert current["hybridStatus"] == "paused" and current["indexProgress"]["done"] == paused
                last_check = now
            if now >= deadline:
                assert paused is not None, "No pause under sustained generation"
                print(f"Sustained {model} activity, disconnect at chunk {paused}", flush=True)
                return paused, stream.headers["x-request-id"]
    raise RuntimeError(f"{model} stream finished before the sustained-activity check")


def _entries(logs: Path, *, run_id: str | None = None,
             unique: str | set[str] | None = None, demand=False) -> dict[str, tuple]:
    entries = {}
    selected = unique if isinstance(unique, set) else {unique} if unique else set()
    for path in logs.glob("*/gateway.log*"):
        if run_id is not None and path.parent.name != run_id:
            continue
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                offset = line.find('{"event":"http_request"')
                if offset < 0:
                    continue
                try:
                    record, _ = json.JSONDecoder().raw_decode(line[offset:])
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        continue  # The logger may still be writing the record.
                    raise
                if record["route"] == "llama_completion" and "activityStartNs" in record:
                    if record["requestId"] in selected:
                        assert record["requestId"] not in entries, "同一前台请求出现重复入口"
                        if isinstance(unique, set) or "outcome" in record or "status" in record:
                            assert record.get("status") == 200 and record.get("outcome") == "complete", "网关未确认正常结束"
                    if demand:
                        if record["requestId"] in selected:
                            entries[record["requestId"]] = tuple(record[k] for k in
                                ("mainStartNs", "mainEndNs", "mainDemand", "activityStartNs",
                                 "mainForwardNs", "mainPinned", "mainNativeQueue"))
                        continue
                    entries[record["requestId"]] = (
                        record["activityStartNs"], record["activityEndNs"],
                        record["activityStartSequence"], record["activityEndSequence"],
                    )
    return entries


def _timed(chat, model, row, seen):
    request_id, elapsed = _request(chat, model)
    row["firstTokenMs"] = elapsed
    assert type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0, "首字延迟无效"
    label = "基线" if row["phase"] == "baseline" else "前台"
    assert request_id and request_id not in seen, f"{label}采样请求标识缺失或重复"
    seen.add(request_id)
    return request_id, elapsed


def _burst(chat, model, row, seen, logs, run_id, count, *, extended=False, sustain=False):
    """Time an equal-size burst on each side of the comparison, excluding thread startup."""
    ready = threading.Barrier(count, timeout=10)
    samples = [{} for _ in range(count)]
    if extended:
        row["streamSamples"] = samples

    def run(number):
        sample = samples[number]
        with _OBSERVATION.set(sample):
            ready.wait()
            if extended:
                # Leave time for an independent second wave during the refill trial.
                last, budget = (512, 4096) if sustain else (60, 512)
                request, elapsed = _request(chat, model, prompt=f"测试单 {number}，请依次输出 1 到 {last} 的整数，用空格分隔。",
                                            budget=budget)
                assert sample.get("normalFinish") is True, "前台回答未正常结束"
            else:
                request, elapsed = _request(chat, model)
        return request, elapsed, sample

    with ThreadPoolExecutor(count, thread_name_prefix="latency-chat") as pool:
        futures = [pool.submit(run, number) for number in range(count)]
        results = [f.result() for f in futures]
    ids = {request for request, _, _ in results}
    assert len(ids) == count and all(ids) and seen.isdisjoint(ids), "并发请求标识缺失或重复"
    seen.update(ids)
    deadline = time.monotonic() + 2
    while len(entries := _entries(logs, run_id=run_id, unique=ids, demand=True)) != count:
        if time.monotonic() >= deadline:
            raise TimeoutError("并发前台缺少网关需求记录")
        time.sleep(.02)
    traces = []
    for index, (request, elapsed, sample) in enumerate(results):
        start, end, demand, entered, forwarded, pinned, queued = entries[request]
        assert all(type(t) is int for t in entries[request][:5]) and forwarded < end, "前台需求时序无效"
        assert type(pinned) is type(queued) is bool and not (pinned and queued), "网关槽位状态无效"
        assert sample["startedNs"] <= entered <= start <= forwarded <= sample["firstTokenNs"], "需求时间与首字不一致"
        assert 0 < elapsed < math.inf
        traces.append(dict(startNs=start, endNs=end, demand=demand, firstTokenMs=elapsed,
                           firstTokenNs=sample["firstTokenNs"], mainForwardNs=forwarded,
                           mainPinned=pinned, mainNativeQueue=queued, gatewayWaitMs=(forwarded - start) / 1e6,
                           forwardToFirstMs=(sample["firstTokenNs"] - forwarded) / 1e6))
        if extended:
            traces[-1].update(sampleIndex=index, sawDone=sample["sawDone"], normalFinish=sample["normalFinish"])
    traces.sort(key=lambda r: r["startNs"])
    row["foregroundRequests"] = traces
    assert (traces[-1]["startNs"] < min(t["endNs"] for t in traces)
            and [t["demand"] for t in traces] == list(range(1, count + 1))), "前台需求未同时达到指定档位"
    # Compare the slowest visible first token in each burst on both sides. Keep
    # each individual measurement too, so a passing mean cannot hide a regression.
    row["firstTokenMs"] = max(t["firstTokenMs"] for t in traces)
    return traces


def _baseline(chat, model, run_id, scenario, seen, *, logs: Path | None = None):
    """Gather timings without interleaving log reads. Verify one ordered batch before scoring."""
    if TRIALS < 20:
        raise ValueError("至少需要 20 次基准和 20 次抢占")
    measurements = {}
    for number in range(1, TRIALS + 1):
        with _sample(model, run_id, scenario, "baseline", number) as row:
            request_id, _ = _timed(chat, model, row, seen)
            measurements[request_id] = row
    if logs is not None:
        report = dict(event="gatewayBaseline", model=model, runId=run_id, scenario=scenario,
                      outcome="failed", planned=TRIALS, traces=[])
        try:
            deadline = time.monotonic() + 2
            while True:
                entries = _entries(logs, run_id=run_id, unique=set(measurements))
                if measurements.keys() <= entries.keys() or time.monotonic() >= deadline:
                    break
                time.sleep(.05)
            previous = 0
            for number, (identifier, sample) in enumerate(measurements.items(), 1):
                trace = entries.get(identifier)
                assert trace and all(type(n) is int for n in trace), "基线网关记录不完整"
                start, end, begin, last = trace
                assert start < end and previous < begin < last, "基线网关时序无效"
                if "startedNs" in sample:
                    assert sample["startedNs"] <= start <= sample["firstTokenNs"], "基线网关入口与首字时间不一致"
                report["traces"].append(dict(trial=number, enteredNs=start, leftNs=end, sequence=[begin, last]))
                previous = last
            report["outcome"] = "ok"
        finally:
            _emit(report)
    return [r["firstTokenMs"] for r in measurements.values()]


def _parse_events(source: str, source_name: str = "index") -> list[tuple[int, str, int | str]]:
    pattern = rf"materials-{source_name} (\w+) monotonic_ns=(\d+)(?: pid=(\d+))?(?: purpose=(\w+))?"
    return [(int(stamp), kind, purpose or int(pid or 0)) for kind, stamp, pid, purpose in re.findall(pattern, source)]


def _events(logs: Path, source_name: str = "index", *, run_id: str | None = None) -> list[tuple[int, str, int | str]]:
    result = []
    for path in logs.glob("*/supervisor.log*"):
        if run_id is not None and path.parent.name != run_id:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        result.extend(_parse_events(source, source_name))
    return sorted(result)


class _VisionEvent(NamedTuple):
    stamp: int
    kind: str
    purpose: str
    wave: int
    request: int
    slot: int
    channel: str = ""
    accepted_ns: int = 0
    pressure_ns: int = 0
    native_task: int = -1
    worker_pid: int = 0
    worker_started: float = 0


def _vision_events(logs: Path, run_id: str) -> list[_VisionEvent]:
    """Keep old single-stream traces for diagnostics, never count them as wave overlap."""
    pattern = re.compile(r"materials-vision (\w+) monotonic_ns=(\d+) purpose=(\w+)"
                         r"(?: wave=(\d+) request=(\d+) slot=(\d+))?"
                         r"(?: elapsedMs=[0-9.]+ channel=(\w+) acceptedNs=(\d+) pressureNs=(\d+))?"
                         r"(?: authorizedNs=\d+ submittedNs=\d+ nativeTask=(-?\d+) "
                         r"workerPid=(\d+) workerStarted=(\d+(?:\.\d+)?))?")
    result = []
    for path in logs.glob("*/supervisor.log*"):
        if path.parent.name == run_id:
            source = path.read_text(encoding="utf-8", errors="replace")
            for (kind, stamp, purpose, wave, request, slot, channel, accepted, pressure,
                 task, pid, started) in pattern.findall(source):
                if kind in ("selection", "authorized", "submitted", "outbound", "delivered", "returned"):
                    continue
                result.append(_VisionEvent(int(stamp), kind, purpose, int(wave or 0), int(request or 0),
                                           int(slot or 0), channel, int(accepted or 0), int(pressure or 0),
                                           int(task or -1), int(pid or 0), float(started or 0)))
    return sorted(result)


def _vision_handoffs(logs: Path, run_id: str) -> list[_VisionEvent]:
    """Keep the grant, wire submission and caller acceptance separate from the stream trace."""
    outbound = re.compile(r"materials-vision outbound model=\S+ purpose=(\w+) reasoning=\S+ monotonic_ns=(\d+) "
                          r"wave=(\d+) request=(\d+) slot=(\d+)\b")
    milestones = re.compile(r"materials-vision (authorized|submitted|delivered) monotonic_ns=(\d+) purpose=(\w+) "
                            r"wave=(\d+) request=(\d+) slot=(\d+)\b")
    result = []
    for path in (logs / run_id).glob("supervisor.log*"):
        source = path.read_text(encoding="utf-8", errors="replace")
        for purpose, stamp, wave, request, slot in outbound.findall(source):
            result.append(_VisionEvent(int(stamp), "outbound", purpose, int(wave), int(request), int(slot)))
        for kind, stamp, purpose, wave, request, slot in milestones.findall(source):
            result.append(_VisionEvent(int(stamp), kind, purpose, int(wave), int(request), int(slot)))
    return sorted(result)


def stream_durations(logs: Path, run_id: str) -> dict[str, float]:
    started, longest = {}, {}
    for event in _vision_events(logs, run_id):
        key = event.wave, event.request, event.slot, event.purpose
        if event.kind == "streaming":
            started[key] = event.stamp
        elif event.kind in ("dispatch", "cancel", "complete"):
            begin = started.pop(key, None)
            if event.kind == "complete" and begin is not None:
                seconds = round((event.stamp - begin) / 1e9, 3)
                longest[event.purpose] = max(longest.get(event.purpose, 0), seconds)
    return longest


def supervisor_peak(runtime: dict) -> int:
    """Linux VmHWM covers this supervisor's lifetime, excluding model and MCP children."""
    supervisor = runtime["supervisor"]
    assert processes.is_alive(supervisor), "管理进程已更换"
    path = Path("/proc") / str(supervisor["pid"]) / "status"
    for line in path.read_text().splitlines():
        if line.startswith("VmHWM:"):
            _, value, unit = line.split()
            assert unit == "kB"
            return int(value) * 1024
    raise RuntimeError("无法读取管理进程 RSS 峰值")


def _crawl_point(current: dict, task: str | None, *, warmup: bool = False) -> dict:
    if task is None:
        if current["running"]:
            raise ValueError("空闲基线期间有资料任务")
    elif (not task or not current["running"] or current["taskId"] != task or current["action"] != "update"
          or current["progress"].get("phase") not in ("pages", "assets", "external")):
        raise ValueError("需要同一更新任务持续处于 pages、assets 或 external 采集阶段")
    index = current["hybridStatus"]
    if index not in ("disabled", "ready") and not (task and index == "paused"):
        raise ValueError("索引尚未就绪，请先执行 index")
    # The unscored request can preempt an existing visual stream.
    if (not warmup and current.get("visionStatus") == "processing"
            or current.get("visionProgress", {}).get("unreleased")):
        raise ValueError("视觉推理尚未释放")
    return {k: current["progress"][k] for k in ("phase", "done", "bytes")} if task else {}


def _check_quiet(logs: Path, run_id: str, started: int, finished: int) -> None:
    # Status samples can miss a whole dispatch or an in-flight cancellation.
    for worker in ("index", "vision"):
        events = _events(logs, worker, run_id=run_id)
        previous = next((kind for stamp, kind, _ in reversed(events) if stamp < started), None)
        if (previous in ("loading", "dispatch", "prefill", "streaming", "cancel", "unreleased")
                or any(started <= stamp <= finished and kind not in ("suspended", "selection")
                       for stamp, kind, _ in events)):
            raise ValueError(f"采样期间存在 {worker} 后台推理，请重新测量")
    # The most recent completion can belong to a different slot.
    pending = set()
    for event in _vision_events(logs, run_id):
        if event.stamp >= started:
            break
        key = event.wave, event.request, event.slot
        if event.kind in ("dispatch", "prefill", "streaming", "cancel", "unreleased"):
            pending.add(key)
        elif event.kind in ("complete", "released"):
            pending.discard(key)
    if pending:
        raise ValueError("空闲基线开始时仍有未结束的后台槽位")


def crawl_latency(client: httpx.Client, gateway: str, key: str, runtime: dict, logs: Path,
                  task: str | None, *, model: str = model_presets.DEFAULT) -> dict:
    """None selects idle. An empty task ID pins the current update before warmup."""
    current = status(client)
    if task == "":
        task = current.get("taskId") or ""
    _crawl_point(current, task, warmup=True)
    supervisor = runtime["supervisor"]
    router = runtime["processes"]["llama"]
    assert processes.is_alive(supervisor) and processes.is_alive(router), "请检查管理进程和模型进程"
    process = psutil.Process(supervisor["pid"])
    with httpx.Client(base_url=gateway, headers={"Authorization": f"Bearer {key}"} if key else {}, trust_env=False,
                      timeout=60, limits=httpx.Limits(keepalive_expiry=30)) as chat:
        _request(chat, model)
        points = [_crawl_point(status(client), task)]
        peak = process.memory_info().rss
        samples = []
        started = time.monotonic_ns()
        for number in range(1, TRIALS + 1):
            phase = "preempting" if task else "baseline"
            with _sample(model, runtime["runId"], "crawl", phase, number) as row:
                row["firstTokenMs"] = _request(chat, model)[1]
                samples.append(row["firstTokenMs"])
                points.append(_crawl_point(status(client), task))
                row.update({k: v for k, v in points[-1].items() if k in ("done", "bytes")})
                peak = max(peak, process.memory_info().rss)
        finished = time.monotonic_ns()
    assert processes.is_alive(supervisor) and processes.is_alive(router), "采样期间管理进程或模型进程已更换"
    _check_quiet(logs, runtime["runId"], started, finished)
    if task and not any(b["bytes"] > a["bytes"] or (b["phase"] == a["phase"] and b["done"] > a["done"])
                        for a, b in pairwise(points)):
        raise ValueError(f"任务 {task} 在采样期间没有采集进展，无法验证重叠")
    return {"runId": runtime["runId"], "model": model, "modelPid": router["pid"],
            "taskId": task, "phases": list(dict.fromkeys(p["phase"] for p in points)) if task else [],
            "start": points[0], "end": points[-1], "supervisorSamplePeakRssBytes": peak,
            "warmups": 1, "firstTokenMs": samples, "p95Ms": _p95(samples)}


def startup_verified(logs: Path, request_id: str | None, expected_pid: int) -> bool:
    if request_id:
        entered = _entries(logs)[request_id][0]
        started = {}
        for stamp, kind, pid in _events(logs):
            if kind == "loading" and pid == expected_pid:
                started[pid] = stamp
            if kind == "loaded" and pid in started and started[pid] <= entered < stamp:
                print(f"Startup overlap verified (ns) {started[pid]} <= {entered} < {stamp}", flush=True)
                return True
    print("NOT VERIFIED: no foreground request captured inside model loading", flush=True)
    return False


def _check_trace(logs: Path, ids: list[str], *, run_id: str, worker: int, timeout_seconds: int,
                 idle_seconds: int = IDLE_SECONDS, stream_id: str | None = None, model=model_presets.DEFAULT,
                 coexist=False) -> bool:
    # The continuous stream is intentionally disconnected after the idle window.
    entries = _entries(logs, run_id=run_id, unique=set(ids))
    events = _events(logs, run_id=run_id)
    batches = {}
    for log in (logs / run_id).glob("supervisor.log*"):
        for kind, stamp, pid, batch in _TEXT_EVENT.findall(log.read_bytes()):
            if int(pid) == worker:
                batches.setdefault(int(batch), []).append((int(stamp), kind))
    dispatches = [stamp for stamp, kind, _ in events if kind == "dispatch"]
    suspensions = [stamp for stamp, kind, _ in events if kind == "suspended"]
    completions = [stamp for stamp, kind, _ in events if kind == "complete"]
    requests = [*ids, stream_id] if stream_id else ids
    assert len(set(requests)) == len(requests) and set(requests) <= entries.keys(), "Missing gateway activity traces"
    last_pause = last_sequence = overlaps = 0
    for number, request_id in enumerate(requests, 1):
        entered, left, begin, end = entries[request_id]
        assert entered < left and last_sequence < begin < end
        last_sequence = end
        if coexist:
            # A chat is not an embedding request. Check a distinct active HTTP
            # transfer at each gateway entry, without requiring the index to stop.
            assert not any(entered <= t < left for t in suspensions), "聊天错误暂停了嵌入阶段"
            matched = []
            for batch, rows in batches.items():
                times, kinds = zip(*sorted(rows), strict=True)
                if (batch > last_pause and kinds == (b"dispatch", b"sent", b"headers", b"complete")
                        and times[0] == batch and times[1] <= entered < times[2]):
                    assert 0 < times[-1] - batch <= timeout_seconds * 10**9
                    matched.append(batch)
            assert len(matched) <= 1, "无法确定本次聊天与哪一批向量化重叠"
            if matched:
                last_pause, = matched
                overlaps += 1
            continue
        resumed = left + idle_seconds * 1_000_000_000
        observed = next((t for t in suspensions if entered <= t < resumed), None)
        assert observed is not None, "Worker did not observe foreground activity within idle window"
        before = [t for t in dispatches if last_pause < t < entered]
        assert before, "No worker dispatch between trials"
        racing = [t for t in dispatches if entered <= t < observed]
        assert len(racing) <= 1, "Multiple chunks dispatched while detecting a foreground request"
        assert not any(observed <= t < resumed for t in dispatches), "Chunk dispatched while paused"
        started = before + racing
        ended = [t for t in completions if last_pause < t <= observed]
        assert len(ended) == len(started), "Worker suspended with an unaccounted inference"
        for index, (start, finish) in enumerate(zip(started, ended, strict=True)):
            assert 0 <= finish - start <= timeout_seconds * 1_000_000_000, "Background request exceeded profile timeout"
            assert not index or ended[index - 1] <= start, "Concurrent background requests"
        sent = headers = None
        for start, finish in zip(started, ended, strict=True):
            if not start <= entered < finish:
                continue
            trace = sorted(batches.get(start, []), key=lambda event: event[0])
            if ([k for _, k in trace] == [b"dispatch", b"sent", b"headers", b"complete"]
                    and trace[0][0] == start and trace[-1][0] == finish):
                assert sent is None, "More than one in-flight chunk before observation"
                sent, headers = trace[1][0], trace[2][0]
        # llama.cpp sends headers with the completed embedding. Reading and
        # decoding the response body is not concurrent model inference.
        inflight = int(sent is not None and sent <= entered < headers)
        sustained = request_id == stream_id
        if not sustained:
            overlaps += inflight
        last_pause = resumed
        _emit(dict(event="index", runId=run_id, model=model, trial=number, enteredNs=entered, observedNs=observed,
                   leftNs=left, sequence=[begin, end], lastDispatch=started[-1], lastCompletion=ended[-1],
                   sentNs=sent, headersNs=headers, racing=len(racing), inFlight=inflight, sustained=sustained))
    print(f"Observed in-flight background work on {overlaps}/{len(ids)} scored requests", flush=True)
    return overlaps == len(ids) > 0


def _server_idle(settings: EmbeddingSettings) -> bool:
    """Check server slots independently of the worker's client-side timestamps."""
    try:
        slots = request_slots(settings, timeout=1)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"NOT VERIFIED: embedding slot telemetry unavailable ({type(exc).__name__})", flush=True)
        return False
    assert isinstance(slots, list) and slots and all(slot["is_processing"] is False for slot in slots)
    print(f"Embedding server idle during preemption, {len(slots)} slots", flush=True)
    return True


def preemption(client: httpx.Client, gateway: str, key: str, window: Rebuild, logs: Path, *,
               model: str = model_presets.DEFAULT, idle_seconds: int = IDLE_SECONDS) -> tuple[float, bool]:
    """The target was captured before warmup. Check it again after the final idle sample."""
    settings = window.target.settings
    coexist = settings.parallel is not None
    run_id = window.runtime["runId"]
    active = logs / run_id / "supervisor.log", settings.pid
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=60,
                      limits=httpx.Limits(keepalive_expiry=30)) as chat:
        seen = {_request(chat, model)[0]}
        baseline = _baseline(chat, model, run_id, "index", seen, logs=logs)
        window.remove()
        probes = []
        completed = 0
        for number in range(1, TRIALS + 1):
            with _sample(model, run_id, "index", "preempting", number) as row:
                completed = row["chunk"] = _wait_for_chunk(client, completed, idle_seconds, active)
                probes.append(_timed(chat, model, row, seen))
                if coexist:
                    continue
                # A racing chunk can finish during the foreground call. Require a
                # pause before another completed chunk qualifies as a resumed trial.
                deadline = time.monotonic() + idle_seconds
                while time.monotonic() < deadline:
                    current = status(client)
                    if current["hybridStatus"] == "paused":
                        completed = row["pausedAtChunk"] = current["indexProgress"]["done"]
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError("Worker did not pause on foreground traffic")
                if number == 1:
                    idle_verified = _server_idle(settings)
        _wait_for_chunk(client, completed, idle_seconds)
        if coexist:
            stream_id = None
        else:
            completed, stream_id = _busy_stream(chat, client, model, idle_seconds)
    ids, measured = zip(*probes, strict=True)
    if coexist:
        overlap = _check_trace(logs, list(ids), worker=settings.pid, run_id=run_id, model=model,
                               timeout_seconds=settings.background_timeout_seconds, coexist=True)
    else:
        # Legacy deployments paused indexing for any activity.
        _wait_for_chunk(client, completed, idle_seconds)
        overlap = idle_verified and _check_trace(
            logs, list(ids), stream_id=stream_id, worker=settings.pid, run_id=run_id, model=model,
            timeout_seconds=settings.background_timeout_seconds, idle_seconds=idle_seconds)
        entered, left, *_ = _entries(logs, run_id=run_id)[stream_id]
        assert left - entered >= idle_seconds * 1_000_000_000, "No continuous busy interval"
    scores = _scores(baseline, measured)
    _emit(dict(event="latencySummary", model=model, runId=run_id, scenario="index", baseline=baseline,
               preempting=measured, **scores))
    return scores["incrementP95"], overlap


def _vision_state(client: httpx.Client, *, purposes: tuple[str, ...] = ()) -> dict:
    # Wait for a specific stable stream only in the deep reading test.
    deadline = time.monotonic() + (900 if purposes else 120)
    samples = 0
    seen = set()
    while time.monotonic() < deadline:
        current = status(client)
        phase, progress = current.get("visionStatus"), current.get("visionProgress", {})
        _remember_status(phase, progress)
        if not phase or phase == "unavailable" or progress.get("unreleased", 0):
            raise RuntimeError(f"Vision {phase}, unreleased={progress.get('unreleased', 0)}")
        samples += 1
        if phase == "processing":
            purpose = progress.get("purpose")
            if purpose:
                seen.add(purpose)
            if not purposes or (progress.get("streaming") and purpose in purposes
                                and progress.get("requests") and all(r["accepted"] for r in progress["requests"])):
                return progress
        time.sleep(.25 if purposes else .05)
    raise TimeoutError(f"Waiting for {purposes or 'any'} after {samples} samples, last {phase}, "
                       f"purpose={progress.get('purpose')}, streaming={progress.get('streaming')}, seen={sorted(seen)}")


def _capture_wave(report, active):
    report.update({k: active[k] for k in ("wave", "width", "resumed", "cancelled", "unreleased") if k in active})
    report["observedLanes"] = [
        {k: row[k] for k in ("request", "slot", "purpose", "accepted", "streaming", "stage", "effort", "generation",
                             "channel", "acceptedNs", "submitted")
         if k in row} for row in active.get("requests", [])
    ]


def _remember_status(phase, progress):
    if (observation := _OBSERVATION.get()) is not None:
        observation["latest"] = dict(phase=phase, **{k: progress[k] for k in
            ("wave", "active", "resumed", "cancelled", "unreleased", "purpose") if k in progress})


def _early_preemption(client, chat, model, logs, run_id, previous, paused):
    """Only a confirmed release inside the hard limit can qualify as a missed prefill window."""
    deadline = time.monotonic() + _WAVE_WAIT
    for attempt in range(1, _PREFILL_ATTEMPTS + 1):
        with _sample(model, run_id, "deep", "prefill", "prefill") as report:
            report["attempt"] = attempt
            active = _next_wave(client, 1, previous, True, set(), deadline=deadline)
            _capture_wave(report, active)
            row, = active["requests"]
            report.update(request=row["request"], slot=row["slot"], accepted=row["accepted"], streaming=row["streaming"])
            assert not active["unreleased"] and row["accepted"] is True and row["streaming"] is False
            assert active["cancelled"] == paused["cancelled"], "预填采样间发生额外取消"
            assert active["resumed"] == paused["resumed"] + 1, "未确认上一波取消后恢复"
            if time.monotonic() >= deadline:
                raise TimeoutError("预填抢占采样总时限已到")
            request_id, report["firstTokenMs"] = _request(chat, model)
            # Defer only the stage verdict. Verify the entire wave and keep the raw times first.
            result = _wave_release(client, logs, run_id, active, request_id, previous, prefill=True, early=report)
            report.update(result)
            assert result["entryToReleaseNs"] <= 5_000_000_000, "预填抢占从前台请求进入到后台槽释放超过 5 秒"
            if time.monotonic() >= deadline:
                raise TimeoutError("预填抢占采样总时限已到")
            lane, = result["lanes"]
            if lane["stage"] == "prefill":
                report["outcome"] = "prefill"
                return
            assert lane["stage"] == "streaming" and lane["streamingNs"] <= result["enteredNs"]
            report["outcome"] = "missedWindow"
            previous = result["releasedNs"]
            paused = report["after"]
    raise AssertionError("前台请求到达时均已开始流式输出，未命中预填窗口")


def vision_preemption(client: httpx.Client, gateway: str, key: str, logs: Path, *,
                      run_id: str, deep: bool = False, model: str = model_presets.DEFAULT,
                      early: bool = False, runtime=None) -> None:
    """Use the managed worker and backlog from this live test. Do not inject fake visual tasks."""
    if not run_id:
        raise ValueError("抢占测试需要当前运行标识")
    if early and not deep:
        raise ValueError("预填抢占要求深度推理和当前运行标识")
    current = status(client)
    if current["hybridStatus"] not in ("disabled", "ready"):
        raise ValueError("Wait for a ready index or use a lexical profile before measuring vision")
    if runtime and "parallelBudget" in current.get("visionProgress", {}):
        assert runtime["runId"] == run_id
        live = _vision_state(client)
        wave_preemption(client, gateway, key, runtime, logs, live["width"], purpose=live["purpose"], model=model,
                        early=early)
        return
    with httpx.Client(base_url=gateway, headers={"Authorization": f"Bearer {key}"} if key else {},
                      trust_env=False, timeout=60, limits=httpx.Limits(keepalive_expiry=30)) as chat:
        if early:
            _warmup_ready(client)
        seen_ids = {_request(chat, model)[0]}
        scenario = "deep" if deep else "vision"
        deadline = time.monotonic() + 6
        while status(client).get("visionProgress", {}).get("active"):
            if time.monotonic() >= deadline:
                raise TimeoutError("预热请求结束后仍有未释放的后台推理槽")
            time.sleep(.05)
        started = time.monotonic_ns()
        baseline = _baseline(chat, model, run_id, scenario, seen_ids, logs=logs if deep else None)
        assert status(client)["visionStatus"] != "processing", "Vision active during baseline"
        previous = time.monotonic_ns()
        _check_quiet(logs, run_id, started, previous)
        probes, releases, purposes, cancellations, totals = [], [], [], [], []
        stable = 0
        for number in range(TRIALS):
            with _sample(model, run_id, scenario, "preempting", number + 1) as observation:
                if deep:
                    wanted = ("understand", "verify")
                    active = _vision_state(client, purposes=(wanted[number],) if number < 2 else wanted)
                    purposes.append(active["purpose"])
                else:
                    active = _vision_state(client)
                _capture_wave(observation, active)
                assert active.get("width", 1) == 1, "并发波次请用 latency wave 检查所有槽位"
                if not number:
                    resumed = active["resumed"]
                else:
                    assert active["resumed"] > last_resumed, "两次抢占间未观察到后台恢复"
                last_resumed = active["resumed"]
                # Preserve early stream races in the original 20 trials.
                row, = active["requests"]
                confirmed = row["accepted"] and row["streaming"]
                stable += int(confirmed)
                assert row["purpose"] == active["purpose"], "单路采样用途不一致"
                if deep:
                    assert confirmed, "当前单路未确认受理或未开始流式输出"
                request_id, elapsed = _timed(chat, model, observation, seen_ids)
                trial = _wave_release(client, logs, run_id, active, request_id, previous,
                                      prefill=False if deep else "any")
                observation.update(trial)
                assert trial["entryToReleaseNs"] <= 5_000_000_000, "从前台请求进入到后台槽释放超过 5 秒"
                paused = status(client)["visionProgress"]
                assert paused["cancelled"] == active["cancelled"] + 1 and not paused["unreleased"]
                previous = trial["releasedNs"]
                probes.append(elapsed)
                releases.append(trial["slotReleaseMs"])
                cancellations.append(trial["cancelMs"])
                totals.append(trial["entryToReleaseMs"])
        scores = _scores(baseline, probes)
        _emit(dict(event="latencySummary", scenario=scenario, runId=run_id, model=model, warmups=1,
                   baseline=baseline, preempting=probes, **scores, slotRelease=releases, cancel=cancellations,
                   purposes=purposes, entryToRelease=totals, maxEntryToReleaseMs=max(totals), acceptedStreams=stable,
                   resumed=paused["resumed"] - resumed, unreleased=paused["unreleased"]))
        assert paused["resumed"] - resumed >= TRIALS - 1, "Vision did not resume between requests"
        if deep:
            assert set(purposes) == {"understand", "verify"}
        assert not paused["unreleased"], "后台槽位未释放"
        if early:
            assert stable, "未覆盖已确认归属的稳定流"
            _early_preemption(client, chat, model, logs, run_id, previous, paused)


def _overlap(progress: dict, width: int, prefill: bool | Literal["early"], required: set[str], *, purpose=None) -> bool:
    """All lanes of the fixed wave must be live together, not merely dispatched in order."""
    rows = progress.get("requests", [])
    if not (progress.get("width") == progress.get("active") == len(rows) == width):
        return False
    assert len({r["slot"] for r in rows}) == len({r["request"] for r in rows}) == width
    assert all(r["slot"] >= 0 and r["request"] > 0 for r in rows)
    purposes = {r["purpose"] for r in rows}
    eligible = {purpose} if purpose else {"understand", "verify"}
    if not (purposes <= eligible and required <= purposes):
        return False
    if prefill == "early":
        return (width > 1 and all(r["accepted"] for r in rows[:-1])
                and rows[-1].get("submitted") is True and not rows[-1]["accepted"])
    return all(r["accepted"] for r in rows) and any(not r["streaming"] for r in rows) == prefill


def _next_wave(client, width: int, last: int, prefill: bool | Literal["early"], required: set[str], *, deadline=None,
               purpose=None) -> dict:
    if deadline is None:
        deadline = time.monotonic() + _WAVE_WAIT
    notice = time.monotonic() + 10
    while time.monotonic() < deadline:
        current = status(client)
        phase, p = current.get("visionStatus"), current.get("visionProgress", {})
        _remember_status(phase, p)
        if not phase or phase == "unavailable" or p.get("unreleased"):
            raise RuntimeError(f"后台推理不能继续，状态 {phase}，原因 {p.get('reason')}")
        if phase == "processing" and p.get("wave", 0) > last and _overlap(
                p, width, prefill, required, purpose=purpose):
            return p
        if time.monotonic() >= notice:
            _emit({"waitingForWidth": width, "need": sorted(required), "phase": phase,
                   **{k: p.get(k) for k in ("wave", "active", "width", "done", "total", "purpose")}})
            notice = time.monotonic() + 15
        time.sleep(.005 if prefill == "early" else .02 if prefill else .05)
    raise TimeoutError(f"未等到 {width} 路重叠，请检查宽度设置及扫描图队列，缺少 {sorted(required)}")


def _lane_details(row: dict) -> dict:
    if "stage" in row:
        assert row["stage"] == stages.stage(row["purpose"]), "槽位用途与实际档位阶段不符"
    return {k: row[k] for k in ("stage", "effort", "generation", "calibration", "input", "execution", "position")
            if k in row}


def _measure_wave(active: dict, events: list[_VisionEvent], entered: int, previous: int, *,
                  prefill: bool | Literal["any", "early"] | None, shared=False) -> dict:
    """Independently verify the status sample at the gateway's own monotonic entry time."""
    wave = active["wave"]
    records = [e for e in events if e.wave == wave]
    if prefill == "any":
        assert active["width"] == 1, "仅普通单路允许在首个进度信号之前抢占"
    if prefill == "early":
        assert shared and active["width"] > 1, "提前到达样本需要最后一个已提交未确权槽"
    lanes = []
    assert len([e for e in records if e.kind == "dispatch"]) == active["width"], "波次派发数量与宽度不符"
    assert {e.request for e in records} == {r["request"] for r in active["requests"]}, "波次请求标识不一致"
    assert active["width"] == len(active["requests"])
    for i, row in enumerate(active["requests"]):
        trace = [e for e in records if e.request == row["request"]]
        assert all((e.slot, e.purpose) == (row["slot"], row["purpose"]) for e in trace), "槽位或任务类型已改变"
        kinds = [e.kind for e in trace]
        if shared:
            assert kinds[-1] == "complete" and trace[-1].stamp > entered, "保留任务未在前台到达后自然完成"
            signals = kinds[1:-1]
        else:
            assert kinds[-2:] == ["cancel", "released"], f"未确认槽 {row['slot']} 的完整取消与释放事件 {kinds}"
            cancel, release = trace[-2].stamp, trace[-1].stamp
            assert entered < cancel <= release, "撤出任务未在前台越档后释放"
            signals = kinds[1:-2]
        assert kinds[0] == "dispatch" and signals in (["prefill"], ["streaming"], ["prefill", "streaming"]), (
            f"槽位派发或流式事件不完整 {kinds}")
        if prefill is None:
            assert row["accepted"] and kinds[1] == "prefill", "未找到同槽受理前的预填事件"
        channel = row.get("channel", "")
        assert all(e.channel == channel for e in trace), "任务通道在波次中改变"
        stamps = {e.accepted_ns for e in trace if e.accepted_ns}
        if row.get("acceptedNs"):
            stamps.add(row["acceptedNs"])
        assert len(stamps) <= 1, "同槽出现不同的确权时间"
        accepted = next(iter(stamps), 0)
        pending = prefill == "early" and i == active["width"] - 1
        if (channel or shared) and not pending:
            assert accepted, "缺少已提交请求的确权时间"
        if accepted:
            assert trace[1].stamp <= accepted, "自有流信号之前无法确权"
            assert accepted <= (trace[-1].stamp if shared else cancel), "请求终止后无法确权"
        if shared and i:
            assert lanes[-1]["dispatchedNs"] < trace[0].stamp, "槽位顺序与实际派发顺序不符"
        if pending:
            assert row.get("submitted") is True and not row["accepted"], "最后一槽未处于已提交未确权状态"
            if accepted:
                assert entered < accepted <= trace[-1].stamp, "最后一槽未在前台到达后确权"
            else:
                assert entered < trace[1].stamp and "streaming" in signals, "末槽缺少前台进入后的完整流证据"
        elif prefill == "early":
            assert row["accepted"] and 0 < accepted <= entered, "仅允许最后一条请求等待确权"
        assert all(a.stamp < b.stamp for a, b in pairwise(trace if shared else trace[:-1])), "预填事件时序无效"
        assert previous < trace[0].stamp <= entered, "前台入口与后台波次未重叠"
        # A regular single request can enter while the worker still awaits its
        # first signal. It must still prove ownership before cancellation.
        if not pending and (prefill != "any" or row["accepted"]):
            assert trace[1].stamp <= entered, "前台入口与后台波次未重叠"
        first = next((e.stamp for e in trace if e.kind == "streaming"), None)
        streaming = first is not None and first <= entered
        assert not row["streaming"] or streaming, "未找到与后台状态一致的流式增量"
        details = _lane_details(row)
        if "stage" in details:
            details["reasoningStage"] = details.pop("stage")
        lanes.append({**details, "slot": row["slot"], "request": row["request"], "purpose": row["purpose"],
                      "stage": "streaming" if streaming else "prefill" if trace[1].stamp <= entered else "dispatch",
                      "dispatchedNs": trace[0].stamp, "prefillNs": trace[1].stamp if kinds[1] == "prefill" else None,
                      "streamingNs": first, "retained": False, "channel": channel,
                      "acceptedNs": accepted, "submitted": row.get("submitted"),
                      "acceptedAtSample": row["accepted"]})
        if shared:
            lanes[-1]["completedNs"] = trace[-1].stamp
        else:
            # Older single-pressure traces have only the gateway entry stamp.
            trigger = trace[-2].pressure_ns or entered
            lanes[-1].update(cancelNs=cancel, cancelMs=(cancel - trigger) / 1e6,
                             slotReleaseMs=(release - cancel) / 1e6, entryToReleaseNs=release - trigger,
                             entryToReleaseMs=(release - trigger) / 1e6, releasedNs=release)
    for prior, following in pairwise(sorted(lanes, key=lambda r: r["dispatchedNs"])):
        if prior["channel"] == "text":
            assert 0 < prior["acceptedNs"] < following["dispatchedNs"], "上一槽文本未确权即派发下一槽"
        else:
            assert prior["streamingNs"] and prior["streamingNs"] < following["dispatchedNs"], "上一槽未开始输出即派发下一槽"
    if prefill in (True, False):
        assert any(r["stage"] == "prefill" for r in lanes) == prefill, "前台请求到达时的预填状态不符合要求"
    result = {"wave": wave, "enteredNs": entered, "lanes": lanes}
    if not shared:
        tail = max(lanes, key=lambda r: r["releasedNs"])
        slowest = max(lanes, key=lambda r: r["entryToReleaseNs"])
        span = tail["releasedNs"] - entered
        result.update(lastSlot=tail["slot"], releasedNs=tail["releasedNs"], waveToReleaseNs=span,
                      waveToReleaseMs=span / 1e6, slowestSlot=slowest["slot"],
                      entryToReleaseNs=slowest["entryToReleaseNs"], entryToReleaseMs=slowest["entryToReleaseMs"],
                      cancelMs=max(r["cancelMs"] for r in lanes),
                      slotReleaseMs=max(r["slotReleaseMs"] for r in lanes))
    return result


def _handoff_complete(trial, handoffs):
    """A successful model stream may still be discarded during the caller's final checks."""
    rows = [e for e in handoffs if e.wave == trial["wave"]]
    lanes = {(r["request"], r["slot"], r["purpose"]): r for r in trial["lanes"]}
    for event in rows:
        assert (event.request, event.slot, event.purpose) in lanes, "后台交接与波次归属不一致"
    for key, lane in lanes.items():
        events = [e for e in rows if (e.request, e.slot, e.purpose) == key]
        if not any(e.kind == "delivered" for e in events):
            return False
        assert [e.kind for e in events] == ["authorized", "submitted", "outbound", "delivered"], (
            "后台授权、提交或交付记录缺失或重复")
        grant, submit, sent, delivered = events
        first = lane["prefillNs"] or lane["streamingNs"]
        assert (lane["dispatchedNs"] <= grant.stamp <= submit.stamp <= sent.stamp < first
                and sent.stamp < trial["enteredNs"]), "后台授权或交付时序无效"
        assert lane["completedNs"] <= delivered.stamp, "后台交付早于流式终态"
        lane.update(authorizedNs=grant.stamp, submittedNs=submit.stamp,
                    outboundNs=sent.stamp, deliveredNs=delivered.stamp)
    return True


def _admission(logs, run_id, router_pid, worker_port, offset, lanes, traces, *,
               original=None, foreground_ids=None):
    """Compare the whole burst because the native log has no gateway request identifiers."""
    from tests.slot_live import _check_clock, native_intervals

    # The supervisor captures the router PID. The router prefixes each line
    # with its resident child's port, whose owner is checked around the trial.
    events = [r for r in native_intervals(logs, run_id, "llama")
              if (r["pid"], r["port"]) == (router_pid, worker_port)]
    _check_clock(offset)
    entered = traces[0]["startNs"]
    queued = [t for t in traces if t["mainNativeQueue"]]
    background = []
    for lane in lanes:
        latest = lane["acceptedNs"]
        finished_after = entered
        if not latest:
            # A queued request seals this wave before another live confirmation can
            # run. Require retrospective proof without changing the accepted flag.
            latest = lane["prefillNs"] or lane["streamingNs"]
            assert (lane is lanes[-1] and lane["submitted"] and not lane["acceptedAtSample"]
                    and queued and min(t["mainForwardNs"] for t in queued) < latest
                    and lane["streamingNs"] and lane["submittedNs"] < entered), "末槽缺少排队与流式交叉证据"
            finished_after = lane["streamingNs"]
        matches = [r for r in events if r["slot"] == lane["slot"]
                   and lane["submittedNs"] - 1_000_000 <= r["startNs"] - offset <= latest
                   and finished_after - 1_000_000 <= r["endNs"] - offset <= lane["completedNs"] + 1_000_000]
        assert len(matches) == 1, "后台任务与同槽原生记录无法一一对应"
        task, = matches
        assert type(task["task"]) is int and task["task"] >= 0 and task["start"] < task["end"], "后台原生任务无终态"
        lane["nativeTask"] = task["task"]
        background.extend(matches)
    if original is not None:
        assert original == {(r["slot"], r["task"]) for r in background}, "原后台任务号已改变"
    first = min(r["mainForwardNs"] for r in traces)
    last = max(r["firstTokenNs"] for r in traces)
    front = [r for r in events if first - 1_000_000 <= r["startNs"] - offset <= last and r not in background]
    if foreground_ids is not None:
        # Pin the same foreground tasks to both proofs. A second background
        # wave can start before the last visible foreground token arrives.
        assert not queued and len(foreground_ids) == len(traces)
        assert {r["slot"] for r in background}.isdisjoint(s for s, _ in foreground_ids), "前后台原生槽位冲突"
        front = [r for r in front if (r["slot"], r["task"]) in foreground_ids]
        assert {(r["slot"], r["task"]) for r in front} == foreground_ids, "前台快照与原生任务身份不符"
    all_tasks = background + front
    assert (len(front) == len(traces) and all(type(r["task"]) is int and r["task"] >= 0
                                               and r["start"] < r["end"] for r in front)
            and len({r["task"] for r in all_tasks}) == len(all_tasks)), "同代前台原生任务缺失或多余"
    if queued:
        # The initial free slots must actually fill while the original work
        # remains live. A gateway routing decision alone cannot prove saturation.
        full = background + sorted(front, key=lambda r: r["start"])[:len(traces) - len(queued)]
        assert (len({r["slot"] for r in full}) == len(full)
                and max(r["start"] for r in full) < min(r["end"] for r in full)
                and max(t["mainForwardNs"] for t in queued) < min(r["endNs"] for r in full) - offset
                ), "前台排队时未确认原生满槽"
    # A native admission must fit a distinct request's forward-to-first-token interval.
    # Use an aggregate difference so ambiguous pairings cannot change the measurement.
    pending = sorted(traces, key=lambda t: t["firstTokenNs"])
    for row in sorted(front, key=lambda r: r["start"]):
        stamp = row["startNs"] - offset
        match = next((t for t in pending if t["mainForwardNs"] - 1_000_000 <= stamp <= t["firstTokenNs"]), None)
        assert match is not None, "前台原生启动时间不在转发与首字之间"
        pending.remove(match)
    delta = sum(r["startNs"] - offset for r in front) - sum(t["mainForwardNs"] for t in traces)
    upper = (delta / len(front) + 1_000_000) / 1e6
    return dict(nativeAdmissionMs=upper, nativeAdmissionLowerMs=max(0, upper - 1),
                nativeForeground=front, nativeBackground=background, offsetNs=offset)


def _dispatch_limits(events, traces, slots):
    """Enforce pressure at the gateway decision and report arrivals racing the actual send."""
    first, last = traces[0]["startNs"], max(t["endNs"] for t in traces)
    live, submitted, races = {}, set(), []
    for event in events:
        if event.stamp > last:
            break
        lane = event.wave, event.request, event.slot
        if event.kind in ("complete", "released"):
            live.pop(lane, None)
        elif event.kind == "authorized":
            assert lane not in live and lane not in submitted, "同一后台任务重复授权"
            live[lane] = event.stamp
            if event.stamp >= first:
                active = [t for t in traces if t["startNs"] <= event.stamp < t["endNs"]]
                assert all(t["mainPinned"] and not t["mainNativeQueue"] for t in active), (
                    "前台排队或归属未确认时超额授权后台请求")
                assert len(live) <= background_limit(slots, len(active)), "降档后超额授权后台请求"
        elif event.kind == "outbound":
            assert lane in live and lane not in submitted, "后台提交缺少单次授权"
            submitted.add(lane)
            if any(live[lane] < t["startNs"] <= event.stamp for t in traces):
                races.append(dict(wave=event.wave, slot=event.slot, authorizedNs=live[lane], outboundNs=event.stamp))
    return races


def _pressure_release(client, logs, run_id, active, traces, previous, *, prefill, slots,
                      router_pid, worker_port, offset, original=None, deadline=None, refill_ns=None, foreground_ids=None):
    """Preserve every submitted task until normal completion, including during queueing."""
    width = active["width"]
    entered = traces[0]["startNs"] if refill_ns is None else refill_ns
    queued = sum(t["mainNativeQueue"] for t in traces)
    assert queued == max(0, width + len(traces) - slots), "原生排队数量与空槽数不符"
    assert all(t["mainPinned"] == (i < slots - width) and t["mainNativeQueue"] != t["mainPinned"]
               for i, t in enumerate(traces)), "前台请求未优先使用已确认的空槽"
    tiers = []
    for trace in traces:
        limit = background_limit(slots, trace["demand"])
        if not tiers or tiers[-1]["limit"] != limit:
            tiers.append(dict(triggerNs=trace["startNs"], demand=trace["demand"], limit=limit))
    if deadline is None:
        deadline = time.monotonic() + _WAVE_WAIT
    while time.monotonic() < deadline:
        current = status(client)
        progress = current["visionProgress"]
        assert not progress["unreleased"] and current.get("visionStatus") != "unavailable", "后台推理不可用"
        if progress.get("wave") == active["wave"] and progress.get("active"):
            time.sleep(.1)
            continue
        events = _vision_events(logs, run_id)
        records = [e for e in events if e.wave == active["wave"]]
        assert not any(e.kind in ("cancel", "released", "unreleased") for e in records), "已发后台任务被取消"
        completed = sum(e.kind == "complete" for e in records)
        if completed == width:
            trial = _measure_wave(active, records, entered, previous, prefill=prefill, shared=True)
            handoffs = _vision_handoffs(logs, run_id)
            if not _handoff_complete(trial, handoffs):
                time.sleep(.05)
                continue
            if refill_ns is not None:
                trial["sampleNs"] = trial.pop("enteredNs")
            if foreground_ids is None:
                # For native queues no simultaneous snapshot can contain all
                # foreground IDs. Reject an ambiguous assignment over the
                # full forward-to-first-token window, including log rounding.
                first = min(t["mainForwardNs"] for t in traces) - 1_000_000
                last = max(t["firstTokenNs"] for t in traces)
                assert not any(e.kind == "outbound" and e.wave != active["wave"] and first <= e.stamp <= last
                               for e in handoffs), "前台原生任务窗口出现其他后台波次"
            timeline = sorted(e for e in (*events, *handoffs) if e.stamp >= records[0].stamp)
            trial["authorizationRaces"] = _dispatch_limits(timeline, traces, slots)
            admission = _admission(logs, run_id, router_pid, worker_port, offset, trial["lanes"], traces,
                                   original=original, foreground_ids=foreground_ids)
            for lane in trial["lanes"]:
                lane["retained"] = True
            trial.update(retained=len(trial["lanes"]), completed=completed, queued=queued, backgroundLimit=tiers[-1]["limit"],
                         excessDispatches=0, tiers=tiers, gatewayWaitMs=max(t["gatewayWaitMs"] for t in traces),
                         completedNs=max(r["completedNs"] for r in trial["lanes"]), **admission)
            return trial
        assert completed < width and progress.get("wave", active["wave"]) <= active["wave"], "后台任务未全部自然完成"
        time.sleep(.05)
    raise TimeoutError(f"未确认波次 {active['wave']} 的 {width} 路后台请求自然完成并交付")


@contextmanager
def _foreground_evidence(run, model):
    row = dict(runId=run, model=model)
    try:
        yield row
    except Exception as exc:
        exc.foreground_evidence = _public(row)
        raise


def _main_target(runtime, gateway):
    origin = runtime["endpoints"]["llama"]
    router = runtime["processes"]["llama"]
    if (gateway != runtime["endpoints"]["gateway"]
            or not all(re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", url) for url in (origin, gateway))):
        raise ValueError("需要本次运行的回环服务")
    port = int(origin.rsplit(":", 1)[-1])
    if processes.listener_ownership("127.0.0.1", port, router, expected_pid=router["pid"]) != "owned":
        raise ValueError("模型路由服务归属不符")
    return origin, router, port


def _resident(native, router, port, model):
    from vastarmorai_service_manager.analytics_sampler import loaded_workers

    models = native.get("/models").raise_for_status().json()
    return loaded_workers(router, port, models).get(model)


def _main_slots(native, model):
    from vastarmorai_service_manager.resource_slots import index_slots, slot_counters

    slots = native.get("/slots", params=dict(model=model, autoload="false")).raise_for_status().json()
    rows = slot_counters(index_slots(slots), live=True)
    return len(rows), {(slot, r["id_task"]) for slot, r in rows.items() if r["is_processing"]}


def _native_queue(native, model, row, burst, original, count, deadline):
    """Queued streams need not have response headers. Sample native demand before checking IDs."""
    from vastarmorai_service_manager.resource_models import _gauges

    queued = count + len(original) - 8
    samples = row["queueProbes"] = []
    while not burst.done() and time.monotonic() < deadline:
        start = time.monotonic_ns()
        response = native.get("/metrics", params=dict(model=model, autoload="false")).raise_for_status()
        end = time.monotonic_ns()
        gauges = _gauges(response.text)
        sample = dict(processing=gauges.get("active"), queued=gauges.get("queued"), sampleNs=[start, end])
        samples.append(sample)
        if (sample["processing"], sample["queued"]) == (8, queued):
            total, busy = _main_slots(native, model)
            if total != 8 or len(busy) != 8 or not original <= busy:
                raise ValueError("排队时未观察到原保留槽与前台共同占满八槽")
            row["nativeQueueSample"] = sample
            return end, time.monotonic_ns(), busy
        time.sleep(.05)
    if burst.done():
        burst.result()
    raise AssertionError(f"未观测到八个原生忙槽和 {queued} 个原生排队请求")


def _check_native_queue(row, busy):
    """Bind the queue gauge and slot snapshot to the first eight actual native tasks."""
    start, end = row["nativeQueueSample"]["sampleNs"]
    tasks = sorted(row["nativeBackground"] + row["nativeForeground"], key=lambda r: r["start"])
    first = tasks[:8]
    assert (len(tasks) == 8 + row["nativeQueueSample"]["queued"]
            and busy == {(r["slot"], r["task"]) for r in first}
            and max(r["start"] for r in first) < min(r["end"] for r in first) <= tasks[8]["start"]), (
        "原生排队与实际任务交接不符")
    # The final forward can race the GET. The gauge must overlap all gateway
    # lifetimes and all eight native tasks, accounting for log rounding.
    lower = max(start, max(t["mainForwardNs"] for t in row["foregroundRequests"]),
                max(r["startNs"] for r in first) - row["offsetNs"] - 1_000_000)
    upper = min(end, min(t["endNs"] for t in row["foregroundRequests"]),
                min(r["endNs"] for r in first) - row["offsetNs"] + 1_000_000)
    assert lower <= upper, "原生排队与网关请求未同时在途"


def foreground_overflow(gateway, runtime, logs, *, model, timeout=120, key=""):
    """Send the seventeenth request with eight running and eight deferred at the model."""
    from tests.slot_live import _clock_offset

    run = runtime["runId"]
    origin, router, port = _main_target(runtime, gateway)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    options = dict(base_url=gateway, trust_env=False, timeout=timeout, headers=headers)
    body = {"model": model, "messages": [{"role": "user", "content": SHORT_PROMPT}], "max_tokens": 1}
    with (_foreground_evidence(run, model) as row, httpx.Client(**options) as chat,
          httpx.Client(base_url=origin, headers=headers, trust_env=False, timeout=5) as native,
          httpx.Client(**options) as probe, ThreadPoolExecutor(1, thread_name_prefix="gateway-burst") as pool):
        seen = set()
        worker = _resident(native, router, port, model)
        if worker is None:
            request, row["warmupMs"] = _request(chat, model)
            seen.add(request)
            worker = _resident(native, router, port, model)
        assert worker and _main_slots(native, model) == (8, set()), "纯前台测试需要八个空闲原生槽"
        row.update(routerPid=router["pid"], workerPort=worker[0], workerPid=worker[1], workerStarted=worker[2])
        offset = _clock_offset()
        burst = pool.submit(_burst, chat, model, row, seen, logs, run, 16, extended=True)
        first, last, busy = _native_queue(native, model, row, burst, set(), 16, time.monotonic() + timeout)
        row.update(sampleNs=[first, last], busy=sorted(busy))
        start = time.monotonic_ns()
        refusal = probe.post("/v1/chat/completions", json=body)
        end = time.monotonic_ns()
        row.update(overflowStatus=refusal.status_code, overflowNs=[start, end])
        traces = burst.result()
        assert (refusal.status_code == 429 and refusal.headers.get("retry-after") == "1"
                and refusal.json() == {"error": "model_concurrency_limit"}), "第十七条请求未由网关受控拒绝"
        assert all(t["mainForwardNs"] <= first < last <= start <= end <= t["endNs"] for t in traces), (
            "拒绝时十六条前台请求未同时在途")
        _check_quiet(logs, run, traces[0]["startNs"], max(t["endNs"] for t in traces))
        assert _resident(native, router, port, model) == worker and processes.is_alive(runtime["supervisor"]), (
            "主模型或管理实例已切换")
        row.update(_admission(logs, run, router["pid"], worker[0], offset, [], traces))
        _check_native_queue(row, busy)
        return _public(row)


def _pressure_state(progress):
    state = dict(budget=progress["parallelBudget"], foreground=progress["parallelForeground"],
                 waiting=progress["parallelForegroundWaiting"])
    if not all(type(n) is int and n >= 0 for n in state.values()):
        raise ValueError("前台压力状态无效")
    return state


def _observe_refill(client, burst, snapshot, initial, foreground, width, deadline):
    """Use the first complete new wave seen at sustained pressure. Never resubmit a burst."""
    while not burst.done() and time.monotonic() < deadline:
        current = status(client)
        p = current["visionProgress"]
        assert not p.get("unreleased") and current["visionStatus"] != "unavailable", "补位期间模型不可用"
        if (current["visionStatus"] == "processing" and p.get("purpose") and p.get("wave", 0) > initial
                and _pressure_state(p) == dict(budget=width, foreground=foreground, waiting=0)
                and _overlap(p, width, False, set(), purpose=p["purpose"])):
            start = time.monotonic_ns()
            total, busy = snapshot()
            end = time.monotonic_ns()
            slots = {r["slot"] for r in p["requests"]}
            background = {(slot, task) for slot, task in busy if slot in slots}
            assert total == len(busy) == 8 and len(background) == width, "补位快照缺少八个原生忙槽"
            return p, start, end, busy, background
        time.sleep(.05)
    return None


def _record_recovery(row, progress, now):
    """Keep recent transitions even if the burst or the later recovery check fails."""
    sample = dict(**_pressure_state(progress), wave=progress.get("wave", 0),
                  lanes=[(r["request"], r["slot"], r.get("submitted"), r.get("acceptedNs"))
                         for r in progress.get("requests", [])[:8]])
    recent = row.setdefault("recoverySamples", [])
    if not recent or recent[-1]["state"] != sample:
        recent.append(dict(firstNs=now, state=sample))
        del recent[:-8]
    recent[-1]["lastNs"] = now


def _recovery_events(logs, row):
    events = [*_vision_events(logs, row["runId"]), *_vision_handoffs(logs, row["runId"])]
    if pause := row.get("suspended"):
        events = [e for e in events if e.wave > pause["wave"]]
        row["recoveryEvents"] = [(e.kind, e.stamp, e.wave, e.request, e.slot, e.accepted_ns)
                                 for e in sorted(events)[-24:]]
    return events


def _completed_recovery(row, events, clear, cutoff, now):
    """A short wave can leave visionProgress entirely before the last pinned chat ends."""
    for end in events:
        if (end.kind != "complete" or end.wave <= row["suspended"]["wave"]
                or not clear < end.request < cutoff or not end.accepted_ns or end.stamp > now):
            continue
        trace = [e for e in events if (e.wave, e.request) == (end.wave, end.request)]
        assert all((e.slot, e.purpose) == (end.slot, end.purpose) for e in trace), "恢复任务槽位或类型不符"
        assert all(not e.accepted_ns or e.accepted_ns == end.accepted_ns for e in trace), "恢复任务确权时间不一致"
        assert (end.native_task >= 0 and (end.worker_pid, end.worker_started) ==
                (row["workerPid"], row["workerStarted"])), "恢复任务缺少同代原生确权"
        terminals = [e for e in trace if e.kind in ("cancel", "released", "unreleased", "complete")]
        assert terminals == [end], "恢复任务终态不唯一"
        signals = [e for e in trace if e.kind in ("prefill", "streaming")]
        assert ([e.kind for e in signals] in (["prefill"], ["streaming"], ["prefill", "streaming"])
                and signals[0].stamp <= end.accepted_ns and signals[-1].stamp < end.stamp
                and all(a.stamp < b.stamp for a, b in pairwise(signals))), "恢复任务流信号不完整或时序无效"
        delivered = [e.stamp for e in trace if e.kind == "delivered"]
        if not delivered or delivered[0] > now:
            continue
        assert len(delivered) == 1 and end.accepted_ns <= end.stamp <= delivered[0], "恢复任务交付时序无效"
        yield dict(wave=end.wave, request=end.request, slot=end.slot, purpose=end.purpose, acceptedNs=end.accepted_ns,
                   nativeTask=end.native_task, signalNs=signals[0].stamp, completedNs=end.stamp, deliveredNs=delivered[0])


def _observe_recovery(client, row, ended, idle, deadline, logs):
    """Distinguish an early quota recovery from a full idle restart and verify new actual work."""
    cutoff = ended + idle * 10**9
    first_budget = None
    clear = ended
    pause = row.get("suspended")
    if pause:
        # An unpinned request blocks grants until it drains. Remaining pinned
        # chats may share the pool. _pressure_release checks every grant.
        clear = max(t["endNs"] for t in row["foregroundRequests"] if t["mainNativeQueue"] or not t["mainPinned"])
        assert pause["observedNs"] < clear <= ended, "临时停发与原生排队时序无效"
        row["queueClearedNs"] = clear
    next_scan = 0
    while time.monotonic() < deadline:
        current = status(client)
        p = current["visionProgress"]
        now = time.monotonic_ns()
        assert not p.get("unreleased") and current["visionStatus"] != "unavailable", "恢复期间模型不可用"
        pressure = _pressure_state(p)
        if pause:
            _record_recovery(row, p, now)
            if now >= cutoff and first_budget is None:
                _recovery_events(logs, row)
        sent = False
        if pressure == dict(budget=6, foreground=0, waiting=0):
            if first_budget is None:
                row["budgetObservedNs"] = first_budget = now
            assert ended <= first_budget < cutoff, "未在完整空闲周期前观察到六槽额度恢复"
            submitted = [r for r in p.get("requests", []) if r["submitted"] and r["request"] > clear
                         and (not pause or r["request"] < cutoff and p["wave"] > pause["wave"])]
            sent = any(not r["accepted"] and r["request"] < cutoff for r in submitted)
            lanes = [dict(r, wave=p["wave"]) for r in submitted if r["accepted"]]
            if lanes or pause and (now >= next_scan or not sent and now >= cutoff):
                next_scan = now + 250_000_000
                events = _recovery_events(logs, row)
                if pause:
                    lanes = chain(lanes, _completed_recovery(row, events, clear, cutoff, now))
            for lane in lanes:
                key = lane["wave"], lane["request"], lane["slot"], lane["purpose"]
                milestones = [e for e in events if (e.wave, e.request, e.slot, e.purpose) == key
                              and e.kind in ("dispatch", "authorized", "submitted", "outbound")]
                assert [e.kind for e in milestones] == ["dispatch", "authorized", "submitted", "outbound"], (
                    "恢复派发缺少唯一的请求、授权或实发记录")
                dispatch, grant, submit, outbound = (e.stamp for e in milestones)
                # A request created before the cutoff can still leave too late.
                # Keep looking for an earlier, already delivered wave.
                if pause and outbound >= cutoff:
                    continue
                recovery = row["recovery"] = dict(**pressure, endedNs=ended, budgetObservedNs=first_budget,
                                                  observedNs=now, idleSeconds=idle, wave=lane["wave"], slot=lane["slot"],
                                                  request=lane["request"], dispatchedNs=dispatch, authorizedNs=grant,
                                                  submittedNs=submit, outboundNs=outbound, acceptedNs=lane["acceptedNs"],
                                                  beforeIdle=outbound < cutoff)
                if "completedNs" in lane:
                    assert outbound < lane["signalNs"], "恢复请求实发晚于流信号"
                    recovery.update({k: lane[k] for k in ("nativeTask", "signalNs", "completedNs", "deliveredNs")})
                assert clear < lane["request"] <= dispatch <= grant <= submit <= outbound < lane["acceptedNs"] <= now, (
                    "恢复请求、授权、发送、受理时序无效")
                assert recovery["beforeIdle"], "未在完整空闲周期前实际发送新的后台请求"
                return
        if not sent and now >= cutoff:
            raise TimeoutError("完整空闲周期内未确认新的后台派发")
        time.sleep(.05)
    raise TimeoutError("未观察到压力解除后重新受理的后台请求")


def mixed_chat(client, gateway, runtime, logs, *, model, foreground=2, width=6, timeout=120, key=""):
    """Sample actual native IDs before and during a sustained API burst. Never retain slot text."""
    from tests.slot_live import _clock_offset

    run = runtime["runId"]
    if (not 1 <= foreground <= 8 and foreground != 16) or not 1 <= width <= MAX_WIDTH:
        raise ValueError("无效的混合档位")
    origin, router, port = _main_target(runtime, gateway)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    refill = foreground in (3, 5, 7)
    suspend = foreground == width == 6
    queue = foreground in (8, 16)
    if refill or suspend:
        from tests.materials_installed import sync_settings

        idle = sync_settings(client)["settings"]["idleSeconds"]
        if refill:
            # Start during the natural ramp so the gateway can pin every chat.
            # A six-lane initial wave would force native queueing instead.
            width = background_limit(8, foreground)
    deadline = time.monotonic() + timeout
    with (_foreground_evidence(run, model) as row,
          httpx.Client(base_url=origin, headers=headers, trust_env=False, timeout=5) as native,
          httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=timeout) as chat,
          ThreadPoolExecutor(1, thread_name_prefix="main-observe") as pool):
        def identity():
            worker = _resident(native, router, port, model)
            if worker is None:
                raise ValueError("主模型未驻留")
            return worker

        def snapshot():
            return _main_slots(native, model)

        while time.monotonic() < deadline:
            current = status(client)
            active = current["visionProgress"]
            if active.get("unreleased"):
                raise RuntimeError("已有未释放的槽位")
            if (current["visionStatus"] == "processing" and active.get("purpose")
                    and _overlap(active, width, False, set(), purpose=active["purpose"])):
                worker = identity()
                before = time.monotonic_ns()
                total, original = snapshot()
                ordered = [r["slot"] for r in active["requests"]]
                if {s for s, _ in original} == set(ordered):
                    break
            time.sleep(.05)
        else:
            raise TimeoutError(f"未找到 {width} 个同批原生忙槽")
        offset = _clock_offset()
        row.update(routerPid=router["pid"], workerPort=worker[0], workerPid=worker[1], workerStarted=worker[2],
                   total=total, background=sorted(original), initialNs=before)
        if (refill or suspend or queue) and total != 8:
            raise ValueError("前台压力验收需要八个原生槽")
        burst = pool.submit(_burst, chat, model, row, set(), logs, run, foreground,
                            extended=True, sustain=refill or suspend)
        witnesses = []
        if refill:
            observed = _observe_refill(client, burst, snapshot, active["wave"], foreground, width, deadline)
        elif queue:
            witnesses.append(_native_queue(native, model, row, burst, original, foreground, deadline))
        next_sample = 0
        while not (refill or queue) and not burst.done() and time.monotonic() < deadline:
            if suspend and time.monotonic() >= next_sample:
                p = status(client)["visionProgress"]
                if ("suspended" not in row and p.get("parallelReasonCode") == "foreground_suspended"
                        and p.get("parallelBudget") == 0 and p.get("parallelForeground") == foreground):
                    row["suspended"] = dict(**_pressure_state(p), wave=active["wave"], observedNs=time.monotonic_ns())
                if "suspended" in row:
                    _record_recovery(row, p, time.monotonic_ns())
                    next_sample = time.monotonic() + .25
            start = time.monotonic_ns()
            size, busy = snapshot()
            if size == total and original <= busy and len(busy) == min(total, width + foreground):
                witnesses.append((start, time.monotonic_ns(), busy))
            time.sleep(.05)
        traces = burst.result()
        foreground_ids = None
        if refill:
            assert observed is not None, "未在前台持续运行期间观察到独立的补位波次"
            fresh, start, end, busy, background = observed
            foreground_ids = busy - background
            row.update(refillPressure=_pressure_state(fresh), refillBackground=sorted(background))
            assert all(t["mainPinned"] and not t["mainNativeQueue"] and t["mainForwardNs"] <= start < end <= t["endNs"]
                       for t in traces), "补位时前台未全部受理或出现原生排队"
            witnesses.append((start, end, busy))
        row.update(foregroundRequests=traces, witnesses=len(witnesses))
        if suspend:
            assert ("suspended" in row
                    and all(t["mainForwardNs"] <= row["suspended"]["observedNs"] < t["endNs"] for t in traces)), (
                "未在六条前台请求同时在途时观察到后台临时停发")
        if refill or suspend:
            _observe_recovery(client, row, max(t["endNs"] for t in traces), idle, deadline, logs)
        if identity() != worker or not processes.is_alive(runtime["supervisor"]):
            raise ValueError("观测期间主模型或管理实例已变化")
        release = _pressure_release(client, logs, run, active, traces, 0, prefill=False, slots=total,
                                    router_pid=router["pid"], worker_port=worker[0], offset=offset,
                                    original=original, deadline=deadline, foreground_ids=foreground_ids)
        if suspend:
            # The gateway wait gauge drops on forwarding. Native queueing is
            # proved separately by the routing decisions and occupied slots.
            row["suspended"]["nativeQueued"] = release["queued"]
        if refill:
            latest = max(t["mainForwardNs"] for t in traces)
            row["refill"] = _pressure_release(client, logs, run, fresh, traces, latest, prefill=False, slots=total,
                                               router_pid=router["pid"], worker_port=worker[0], offset=offset,
                                               original=background, deadline=deadline, refill_ns=end,
                                               foreground_ids=foreground_ids)
            assert not {task for _, task in background} & {task for _, task in original}, "补位复用了原波次的原生任务"
            original = background
        if identity() != worker or not processes.is_alive(runtime["supervisor"]):
            raise ValueError("后台任务完成前主模型或管理实例已变化")
        row.update(release)
        if queue:
            _check_native_queue(row, witnesses[0][2])
        foreground_ids = {(r["slot"], r["task"]) for r in release["nativeForeground"]}
        for start, end, busy in witnesses:
            if (busy - original <= foreground_ids
                    and all(t["mainForwardNs"] <= start < end <= t["endNs"] for t in traces)):
                return _public(dict(row, sampleNs=[start, end], busy=sorted(busy)))
        raise ValueError("没有取得前台在途与原保留槽同时忙碌的原生快照")


def _wave_release(client, logs: Path, run_id: str, active: dict, request_id: str, previous: int,
                  *, prefill: bool | Literal["any"], early: dict | None = None) -> dict:
    deadline = time.monotonic() + 6
    observation = _OBSERVATION.get()
    while time.monotonic() < deadline:
        current = status(client)
        progress = current["visionProgress"]
        if observation is not None:
            observation["after"] = {k: progress[k] for k in ("resumed", "cancelled", "active", "unreleased")
                                    if k in progress}
            if progress["unreleased"]:
                observation["events"] = [(e.stamp, e.kind, e.request, e.slot) for e in _vision_events(logs, run_id)
                                         if e.wave == active["wave"]]
        assert not progress["unreleased"], "后台推理槽释放失败"
        if early is not None:
            assert prefill and active["width"] == 1
            early["after"] = {k: progress[k] for k in ("resumed", "cancelled", "active", "unreleased")}
            assert current["visionStatus"] != "unavailable" and progress["wave"] == active["wave"], "预填波次已改变"
            assert progress["resumed"] == active["resumed"], "确认释放前已派发新波"
            assert progress["cancelled"] >= active["cancelled"], "预填状态回退"
        if progress["cancelled"] > active["cancelled"] and not progress.get("active"):
            assert progress["cancelled"] == active["cancelled"] + 1, "同一前台请求触发多波取消"
            entry = _entries(logs, run_id=run_id, unique=request_id).get(request_id)
            events = _vision_events(logs, run_id)
            if observation is not None:
                assert entry is None or all(type(t) is int for t in entry), "网关时序必须为整数"
                observation["gateway"] = entry
                observation["events"] = [(e.stamp, e.kind, e.request, e.slot) for e in events if e.wave == active["wave"]]
                if entry and "startedNs" in observation:
                    assert observation["startedNs"] <= entry[0] <= observation["firstTokenNs"], "网关入口与首字时间不一致"
            if entry and sum(e.wave == active["wave"] and e.kind == "released" for e in events) >= active["width"]:
                assert all(type(t) is int for t in entry) and entry[0] < entry[1] and entry[2] < entry[3], "前台请求时序无效"
                return _measure_wave(active, events, entry[0], previous, prefill=None if early is not None else prefill)
        time.sleep(.05)
    raise TimeoutError(f"未确认波次 {active['wave']} 全部槽位释放及网关请求")


def _warmup_ready(client) -> dict:
    """Do not induce an unconfirmed cancellation while a slot awaits server acknowledgement."""
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        current = status(client)
        _crawl_point(current, None, warmup=True)
        progress = current.get("visionProgress", {})
        rows = progress.get("requests", [])
        if not progress.get("active") and current.get("visionStatus") != "processing":
            return progress
        if (rows and current.get("visionStatus") == "processing"
                and len(rows) == progress.get("active") == progress.get("width")
                and all(r["accepted"] and r["streaming"] for r in rows)):
            return progress
        time.sleep(.05)
    raise TimeoutError("等待预热时后台槽位尚未确认受理")


def wave_preemption(client: httpx.Client, gateway: str, key: str, runtime: dict, logs: Path, width: int, *,
                    prefill: bool = False, purpose: str | None = None, model: str = model_presets.DEFAULT,
                    foreground: int | None = None, early: bool = False, requested="auto",
                    attempt_bindings: set[str] | None = None) -> dict:
    """Measure equal foreground loads with and without independently completing background work."""
    from tests.knowledge_live import _model
    from tests.slot_live import _clock_offset

    if type(width) is not int or not 1 <= width <= MAX_WIDTH:
        raise ValueError(f"验收宽度必须为 1 到 {MAX_WIDTH}")
    if early and (prefill or width < 2):
        raise ValueError("提前到达测试必须独立于已确权预填试验")
    sample_stage = "early" if early else prefill
    if purpose is not None:
        stages.stage(purpose)
    targets = {purpose} if purpose else {"understand", "verify"}
    run_id = runtime["runId"]
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=_WAVE_WAIT,
                      limits=httpx.Limits(keepalive_expiry=30)) as chat:
        progress = _warmup_ready(client)
        seen_ids = {_request(chat, model)[0]}
        info = _model(runtime, logs, progress, diagnostic=True, key=key, model=model, requested=requested)
        worker = info["workerPid"]
        identity = processes.identity(worker)
        slots = info.get("slots")
        if "slots" in info or foreground is not None or early:
            if type(slots) is not int or not 1 <= width <= background_limit(slots, 0):
                raise ValueError("未确认足够的原生后台槽位")
            assert identity["createTime"] == info["workerStarted"], "开始采样前驻留模型进程已变化"
            if foreground is None:
                foreground = slots
            if type(foreground) is not int or not 1 <= foreground <= slots <= 64:
                raise ValueError("请求压力超出当前隔离探测范围")
            if progress.get("active"):
                _burst(chat, model, {}, seen_ids, logs, run_id, slots)
        deadline = time.monotonic() + (_WAVE_WAIT if slots else 6)
        while (current := status(client))["visionProgress"].get("active") and time.monotonic() < deadline:
            time.sleep(.05)
        _crawl_point(current, None)
        started = time.monotonic_ns()
        baseline = []
        if not sample_stage:
            if slots:
                for number in range(1, TRIALS + 1):
                    with _sample(model, run_id, "wave", "baseline", number) as observation:
                        _burst(chat, model, observation, seen_ids, logs, run_id, foreground)
                        baseline.append(observation["firstTokenMs"])
            else:
                baseline = _baseline(chat, model, run_id, "wave", seen_ids, logs=logs)
        previous = time.monotonic_ns()
        _check_quiet(logs, run_id, started, previous)
        rows, seen, bindings = [], set(), set()
        for number in range(1 if sample_stage else TRIALS):
            phase = "early" if early else "prefill" if prefill else "preempting"
            with _sample(model, run_id, "wave", phase, number + 1) as observation:
                required = targets - seen if number == TRIALS - 1 or purpose else set()
                active = _next_wave(client, width, rows[-1]["wave"] if rows else 0, sample_stage, required,
                                    purpose=purpose)
                _capture_wave(observation, active)
                if purpose:
                    for row in active["requests"]:
                        assert row["stage"] == stages.stage(purpose) and row["effort"]
                        binding = row.get("calibration")
                        if attempt_bindings is not None:
                            assert binding and re.fullmatch("[a-f0-9]{64}", binding)
                            attempt_bindings.add(binding)
                        if not binding:
                            # An ordinary, uncalibrated worker still carries an execution identity.
                            binding = row["execution"]
                        assert re.fullmatch("[a-f0-9]{64}", binding)
                        bindings.add((row["generation"], row["effort"], binding))
                    assert len(bindings) == 1, "校准过程中推理代次或档位改变"
                if not rows:
                    resumed = active["resumed"]
                elif not slots:
                    assert active["resumed"] > last_resumed, "两次抢占间未观察到后台恢复"
                last_resumed = active["resumed"]
                if slots:
                    offset = _clock_offset()
                    traces = _burst(chat, model, observation, seen_ids, logs, run_id, foreground)
                    elapsed = observation["firstTokenMs"]
                    trial = _pressure_release(client, logs, run_id, active, traces, previous,
                                              prefill=sample_stage, slots=slots,
                                              router_pid=runtime["processes"]["llama"]["pid"],
                                              worker_port=info["workerPort"], offset=offset)
                    trial["foregroundRequests"] = traces
                else:
                    request_id, elapsed = _timed(chat, model, observation, seen_ids)
                    trial = _wave_release(client, logs, run_id, active, request_id, previous, prefill=prefill)
                trial.update(trial=number + 1, firstTokenMs=elapsed)
                observation.update(trial)
                previous = trial["completedNs"] if slots else trial["releasedNs"]
                seen.update(r["purpose"] for r in trial["lanes"])
                rows.append(trial)
    final = status(client)["visionProgress"]
    assert all(processes.is_alive(p) for p in (identity, runtime["supervisor"], runtime["processes"]["llama"]))
    after = _model(runtime, logs, final, key=key, model=model, requested=requested)
    assert all(info.get(k) == after.get(k) for k in ("workerPid", "workerPort", "workerStarted", "slots")), (
        f"采样期间 {model} 进程或槽位已切换")
    measured = [r["firstTokenMs"] for r in rows]
    recoveries = active["resumed"] - resumed
    report = {"runId": run_id, "model": model, "workerPid": worker, "width": width, "prefill": prefill,
              "purposes": sorted(seen), "resumed": recoveries, "unreleased": final["unreleased"],
              "foreground": foreground, "slots": slots, "early": early,
              "waves": [r["wave"] for r in rows],
              "purposesByWave": [[lane["purpose"] for lane in r["lanes"]] for r in rows],
              "calibrationByWave": [[lane.get("calibration") for lane in r["lanes"]] for r in rows],
              "baseline": baseline, "preempting": measured}
    if slots:
        report.update(routerPid=runtime["processes"]["llama"]["pid"], workerPort=info["workerPort"],
                      workerStarted=identity["createTime"], generation=active["requests"][0].get("generation"))
        for field in ("retained", "completed", "queued", "backgroundLimit", "excessDispatches", "gatewayWaitMs",
                      "nativeAdmissionMs"):
            report[field] = [r[field] for r in rows]
    else:
        report.update(lastSlots=[r["lastSlot"] for r in rows], cancel=[r["cancelMs"] for r in rows],
                      slotRelease=[r["slotReleaseMs"] for r in rows],
                      waveToRelease=[r["waveToReleaseMs"] for r in rows],
                      maxWaveToReleaseMs=max(r["waveToReleaseMs"] for r in rows),
                      entryToRelease=[r["entryToReleaseMs"] for r in rows],
                      maxEntryToReleaseMs=max(r["entryToReleaseMs"] for r in rows))
    if not sample_stage:
        report.update(_scores(baseline, measured))
    _emit(dict(event="latencySummary", scenario="wave", **report))
    if not sample_stage and seen != targets:
        raise AssertionError("前台并发测试未覆盖指定的后台阶段")
    assert not report["unreleased"], "后台槽位未释放"
    report["samples"] = _public(rows)
    return report
