"""Measure real streaming SmartXH latency and inspect the worker's monotonic trace."""
from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
import re
import time
import threading

import httpx
import psutil

from tests.materials_versions import status
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager import processes, state


TRIALS = 20
IDLE_SECONDS = 5
SHORT_PROMPT = "请只回答一个汉字，好。"


def _request(chat: httpx.Client) -> tuple[str, float]:
    """Time the first visible token. Drain the stream to avoid overlapping trials."""
    body = {"model": "SmartXH", "messages": [{"role": "user", "content": SHORT_PROMPT}],
            "stream": True, "temperature": 0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False}}
    first = None
    started = time.monotonic_ns()
    with chat.stream("POST", "/v1/chat/completions", json=body) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            for choice in json.loads(data)["choices"]:
                content = choice.get("delta", {}).get("content")
                if first is None and content and content.strip():
                    first = time.monotonic_ns()
        else:
            raise AssertionError("Incomplete SmartXH stream")
        assert first is not None, "No visible answer token"
        return stream.headers["x-request-id"], (first - started) / 1_000_000


def _wait_for_chunk(client: httpx.Client, previous: int) -> int:
    """Poll admin status only. A new persisted chunk separates consecutive probes."""
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        current = status(client)
        phase, progress = current["hybridStatus"], current["indexProgress"]
        if phase == "building" and previous < progress["done"] < progress["total"]:
            return progress["done"]
        if phase == "unavailable":
            raise RuntimeError(progress["reason"])
        time.sleep(0.08)
    raise TimeoutError(f"No new in-progress chunk after {previous}, phase {phase}, progress {progress}")


def probe_model_start(gateway: str, key: str, home: Path, stop: threading.Event) -> str | None:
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
                identifier, first = _request(chat)
                print(f"SmartXH startup probe, run {runtime['runId']}, PID {child['pid']}, first token {first:.1f} ms",
                      flush=True)
                return identifier
    return None


def _busy_stream(chat: httpx.Client, client: httpx.Client) -> tuple[int, str]:
    """Hold real generation past an idle window, then disconnect without draining."""
    body = {"model": "SmartXH", "messages": [{"role": "user", "content": "依次逐个写出从1到3000的整数。"}],
            "stream": True, "temperature": 0, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}}
    deadline = time.monotonic() + IDLE_SECONDS + 1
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
                print(f"Sustained SmartXH activity, disconnect at chunk {paused}", flush=True)
                return paused, stream.headers["x-request-id"]
    raise RuntimeError("SmartXH stream finished before the sustained-activity check")


def _entries(logs: Path) -> dict[str, tuple[int, int, int, int]]:
    entries = {}
    for path in logs.glob("*/gateway.log*"):
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                offset = line.find('{"event":"http_request"')
                if offset < 0:
                    continue
                record, _ = json.JSONDecoder().raw_decode(line[offset:])
                if record["route"] == "llama_completion" and "activityStartNs" in record:
                    entries[record["requestId"]] = (
                        record["activityStartNs"], record["activityEndNs"],
                        record["activityStartSequence"], record["activityEndSequence"],
                    )
    return entries


def _events(logs: Path, source_name: str = "index", *, run_id: str | None = None) -> list[tuple[int, str, int]]:
    result = []
    for path in logs.glob("*/supervisor.log*"):
        if run_id is not None and path.parent.name != run_id:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        pattern = rf"materials-{source_name} (\w+) monotonic_ns=(\d+)(?: pid=(\d+))?"
        for kind, stamp, pid in re.findall(pattern, source):
            result.append((int(stamp), kind, int(pid or 0)))
    return sorted(result)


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
        if (previous in ("loading", "dispatch", "cancel", "unreleased")
                or any(started <= stamp <= finished and kind != "suspended" for stamp, kind, _ in events)):
            raise ValueError(f"采样期间存在 {worker} 后台推理，请重新测量")


def crawl_latency(client: httpx.Client, gateway: str, key: str, runtime: dict, logs: Path,
                  task: str | None) -> dict:
    """None selects idle. An empty task ID pins the current update before warmup."""
    current = status(client)
    if task == "":
        task = current.get("taskId") or ""
    _crawl_point(current, task, warmup=True)
    supervisor = runtime["supervisor"]
    model = runtime["processes"]["llama"]
    assert processes.is_alive(supervisor) and processes.is_alive(model), "请检查管理进程和模型进程"
    process = psutil.Process(supervisor["pid"])
    with httpx.Client(base_url=gateway, headers={"Authorization": f"Bearer {key}"} if key else {}, trust_env=False,
                      timeout=60, limits=httpx.Limits(keepalive_expiry=30)) as chat:
        _request(chat)
        points = [_crawl_point(status(client), task)]
        peak = process.memory_info().rss
        samples = []
        started = time.monotonic_ns()
        for _ in range(TRIALS):
            samples.append(_request(chat)[1])
            points.append(_crawl_point(status(client), task))
            peak = max(peak, process.memory_info().rss)
        finished = time.monotonic_ns()
    assert processes.is_alive(supervisor) and processes.is_alive(model), "采样期间管理进程或模型进程已更换"
    _check_quiet(logs, runtime["runId"], started, finished)
    if task and not any(b["bytes"] > a["bytes"] or (b["phase"] == a["phase"] and b["done"] > a["done"])
                        for a, b in pairwise(points)):
        raise ValueError(f"任务 {task} 在采样期间没有采集进展，无法验证重叠")
    return {"runId": runtime["runId"], "model": "SmartXH", "modelPid": model["pid"], "prompt": SHORT_PROMPT,
            "taskId": task, "phases": list(dict.fromkeys(p["phase"] for p in points)) if task else [],
            "start": points[0], "end": points[-1], "supervisorSamplePeakRssBytes": peak,
            "warmups": 1, "firstTokenMs": samples, "p95Ms": sorted(samples)[18]}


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


def _check_trace(logs: Path, ids: list[str]) -> bool:
    entries = _entries(logs)
    events = _events(logs)
    dispatches = [stamp for stamp, kind, _ in events if kind == "dispatch"]
    suspensions = [stamp for stamp, kind, _ in events if kind == "suspended"]
    completions = [stamp for stamp, kind, _ in events if kind == "complete"]
    assert set(ids) <= entries.keys(), "Missing gateway activity traces"
    last_pause = last_sequence = overlaps = 0
    for request_id in ids:
        entered, left, begin, end = entries[request_id]
        assert entered < left and last_sequence < begin < end
        last_sequence = end
        resumed = left + IDLE_SECONDS * 1_000_000_000
        observed = next((t for t in suspensions if entered <= t < resumed), None)
        assert observed is not None, "Worker did not observe SmartXH activity within idle window"
        before = [t for t in dispatches if last_pause < t < entered]
        assert before, "No worker dispatch between trials"
        racing = [t for t in dispatches if entered <= t < observed]
        assert len(racing) <= 1, "Multiple chunks dispatched while detecting a foreground request"
        assert not any(observed <= t < resumed for t in dispatches), "Chunk dispatched while paused"
        started = before + racing
        ended = [t for t in completions if last_pause < t <= observed]
        assert len(ended) == len(started), "Worker suspended with an unaccounted inference"
        for index, (start, finish) in enumerate(zip(started, ended, strict=True)):
            assert 0 <= finish - start <= 2_000_000_000, "Background request exceeded two seconds"
            assert not index or ended[index - 1] <= start, "Concurrent background requests"
        inflight = sum(t >= entered for t in ended)
        assert inflight <= 1, "More than one in-flight chunk before observation"
        overlaps += inflight
        last_pause = resumed
        print("Preemption ns", json.dumps({"entered": entered, "observed": observed, "left": left,
                                          "sequence": [begin, end], "lastDispatch": started[-1],
                                          "lastCompletion": ended[-1], "racing": len(racing), "inFlight": inflight}))
    print(f"Observed in-flight background work on {overlaps}/{len(ids)} requests", flush=True)
    return overlaps > 0


def _server_idle(settings: EmbeddingSettings) -> bool:
    """Check server slots independently of the worker's client-side timestamps."""
    with httpx.Client(base_url=f"http://127.0.0.1:{settings.port}", timeout=2, trust_env=False) as peer:
        key = Path(settings.api_key_file).read_text(encoding="ascii").strip()
        response = peer.get("/slots", params={"model": settings.model}, headers={"Authorization": f"Bearer {key}"})
        if response.status_code in (403, 404, 501):
            print(f"NOT VERIFIED: embedding slot telemetry unavailable ({response.status_code})", flush=True)
            return False
        slots = response.raise_for_status().json()
        assert isinstance(slots, list) and slots and all(slot["is_processing"] is False for slot in slots)
        print(f"Embedding server idle during preemption, {len(slots)} slots", flush=True)
        return True


def preemption(client: httpx.Client, gateway: str, key: str, cache: Path, logs: Path,
               settings: EmbeddingSettings) -> tuple[float, bool]:
    """Caller passes only the ready, newly created cache from the temporary test home."""
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(base_url=gateway, headers=headers, trust_env=False, timeout=60,
                      limits=httpx.Limits(keepalive_expiry=30)) as chat:
        _request(chat)
        baseline = [_request(chat)[1] for _ in range(TRIALS)]
        assert status(client)["hybridStatus"] == "ready"
        cache.unlink()
        probes = []
        completed = 0
        for number in range(TRIALS):
            completed = _wait_for_chunk(client, completed)
            probes.append(_request(chat))
            # A racing chunk can finish during the foreground call. Require a
            # pause before another completed chunk qualifies as a resumed trial.
            deadline = time.monotonic() + IDLE_SECONDS
            while time.monotonic() < deadline:
                current = status(client)
                if current["hybridStatus"] == "paused":
                    completed = current["indexProgress"]["done"]
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("Worker did not pause on foreground traffic")
            if number == 0:
                idle_verified = _server_idle(settings)
            print(f"Preemption {number + 1}/{TRIALS}, chunk {completed}, first token {probes[-1][1]:.1f} ms",
                  flush=True)
        _wait_for_chunk(client, completed)
        completed, stream_id = _busy_stream(chat, client)
    ids, measured = zip(*probes, strict=True)
    # Await the last resumed chunk before reading the final suspension and gateway records.
    _wait_for_chunk(client, completed)
    overlap = _check_trace(logs, [*ids, stream_id])
    entered, left, *_ = _entries(logs)[stream_id]
    assert left - entered >= IDLE_SECONDS * 1_000_000_000, "No continuous busy interval"
    plain, busy = sorted(baseline)[18], sorted(measured)[18]  # Nearest-rank P95 of 20.
    print("SmartXH first visible token (ms)", json.dumps({
        "baseline": baseline, "preempting": measured, "baselineP95": plain, "preemptingP95": busy,
        "incrementP95": busy - plain,
    }), flush=True)
    return busy - plain, idle_verified and overlap


def _release_ms(events: list[tuple[int, str, int]], entered: int, previous: int) -> tuple[float, int]:
    """Require a fresh dispatch before the request and an actual, confirmed slot release after it."""
    recent = [(t, k) for t, k, _ in events if t > previous]
    prior = [(t, k) for t, k in recent if t <= entered]
    if not prior or prior[-1][1] != "dispatch":
        raise AssertionError("No in-flight visual request when the foreground request started")
    after = [(t, k) for t, k in recent if t > entered]
    if [k for _, k in after[:2]] != ["cancel", "released"]:
        raise AssertionError(f"Visual inference did not cancel and release its slot: {after[:2]}")
    return (after[1][0] - after[0][0]) / 1_000_000, after[1][0]


def _vision_state(client: httpx.Client, *, cancelled: int | None = None) -> dict:
    deadline = time.monotonic() + (120 if cancelled is None else 60)
    while time.monotonic() < deadline:
        current = status(client)
        phase, progress = current.get("visionStatus"), current.get("visionProgress", {})
        if not phase or phase == "unavailable" or progress.get("unreleased", 0):
            raise RuntimeError(f"Vision {phase}, progress {progress}")
        if cancelled is None and phase == "processing":
            return progress
        if cancelled is not None and phase == "paused" and progress["cancelled"] > cancelled:
            return progress
        time.sleep(.05)
    raise TimeoutError(f"No visual work or no foreground preemption, last state {phase}, progress {progress}")


def vision_preemption(client: httpx.Client, gateway: str, key: str, logs: Path) -> None:
    """Use the managed worker and backlog from this live test. Do not inject fake visual tasks."""
    if status(client)["hybridStatus"] not in ("disabled", "ready"):
        raise ValueError("Wait for a ready index or use a lexical profile before measuring vision")
    with httpx.Client(base_url=gateway, headers={"Authorization": f"Bearer {key}"} if key else {},
                      trust_env=False, timeout=60, limits=httpx.Limits(keepalive_expiry=30)) as chat:
        _request(chat)
        baseline = [_request(chat)[1] for _ in range(TRIALS)]
        assert status(client)["visionStatus"] != "processing", "Vision active during baseline"
        previous = time.monotonic_ns()
        probes, releases = [], []
        for number in range(TRIALS):
            active = _vision_state(client)
            if not number:
                resumed = active["resumed"]
            request_id, elapsed = _request(chat)
            paused = _vision_state(client, cancelled=active["cancelled"])
            # The pause flag is set before the model is asked to free the
            # slot. Wait for the separate acknowledgement and gateway trace.
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                entries = _entries(logs)
                events = _events(logs, "vision")
                if request_id in entries and any(
                        stamp > entries[request_id][0] and kind in ("released", "unreleased")
                        for stamp, kind, _ in events):
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("No matching gateway request and visual slot release trace")
            release, previous = _release_ms(events, entries[request_id][0], previous)
            probes.append(elapsed)
            releases.append(release)
            print(f"Vision {number + 1}/{TRIALS}, first token {elapsed:.1f} ms, slot released in {release:.1f} ms",
                  flush=True)
        plain, busy = sorted(baseline)[18], sorted(probes)[18]
        print("SmartXH visual preemption (ms)", json.dumps({
            "baseline": baseline, "preempting": probes, "baselineP95": plain, "preemptingP95": busy,
            "incrementP95": busy - plain, "slotRelease": releases,
            "resumed": paused["resumed"] - resumed, "unreleased": paused["unreleased"],
        }), flush=True)
        assert paused["resumed"] - resumed >= TRIALS - 1, "Vision did not resume between requests"
        assert busy - plain <= 300 and not paused["unreleased"], "Visual preemption exceeded its budget"
