"""Measure two concurrent admin readers against one supervisor and one or two simulated models."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import secrets
import signal
from statistics import median
import sys
import time

import psutil

from tests import customer_stack, model_presets
from tests.materials_installed import AdminClient
from vastarmorai_service_manager import state
from vastarmorai_service_manager.admin_auth import API_PATH


_SETTINGS = API_PATH + "/resource-settings"
_RESOURCES = API_PATH + "/resources"
_TARGET = {"windowMinutes": 10, "intervalMs": 100}
_HZ = 10
_SECONDS = 660


def _clients(stack: ExitStack, root: Path, runtime: dict) -> list[AdminClient]:
    home = root / "home"
    config = home / "config/vastarmorai.json"

    def check_owner():
        model_presets.owned_runtime(config, runtime, root / "profile")

    check_owner()
    setup = state.state_dir(config, base=home / "state") / runtime["runId"] / "admin-setup.code"
    assert Path(runtime["adminSetupCodePath"]) == setup
    readers = [stack.enter_context(AdminClient(runtime["endpoints"]["admin"], check_owner)) for _ in range(2)]
    password = secrets.token_urlsafe(24)
    readers[0].post(API_PATH + "/setup", json={"code": setup.read_text().strip(),
                                                "password": password}).raise_for_status()
    for reader in readers:
        reader.login(password)
    current = readers[0].get(_SETTINGS).raise_for_status().json()
    saved = readers[0].put(_SETTINGS, json={"settings": _TARGET, "revision": current["revision"]})
    assert saved.raise_for_status().json()["settings"] == _TARGET
    assert readers[1].get(_SETTINGS).raise_for_status().json() == saved.json()
    return readers


def _snapshot(client: AdminClient, cursor: str | None = None) -> dict:
    reply = client.get(_RESOURCES, params={"cursor": cursor} if cursor else {}, timeout=5)
    report = reply.raise_for_status().json()
    assert reply.headers["cache-control"] == "no-store"
    assert report["reset"] is (cursor is None) and report["cursor"]
    assert report["intervalSeconds"] == .1 and report["windowMinutes"] == 10
    assert len(report["requests"]) <= 20 and len(report["samples"]) <= 6000
    report["_bytes"] = len(reply.content)
    return report


def _model(sample: dict, role: str = "main") -> dict:
    return next((row for row in sample.get("models", [])
                 if row.get("role") == role and row.get("name") == "tool-loop"), {})


def _warm(client: AdminClient, embedding: bool) -> dict:
    deadline = time.monotonic() + 30
    while True:
        report = _snapshot(client)
        latest = report["samples"][-1] if report["samples"] else {}
        model = _model(latest)
        other = _model(latest, "embedding")
        if (report["storage"]["state"] == "ok" and model.get("liveActive") == 1
                and model.get("liveIntervalMs") == (200 if embedding else 100)
                and (model.get("liveGenerationTps") or 0) > 0
                and model.get("generationTps") == 0 and model.get("slots") == 8
                and (not embedding or other.get("liveIntervalMs") == 200 and other.get("liveActive") == 1
                     and (other.get("promptTps") or 0) > 0 and other.get("generation") != model.get("generation"))
                and not any(report[key] for key in ("stale", "servicesStale", "requestsStale"))):
            return report
        if time.monotonic() >= deadline:
            raise TimeoutError(f"未等到独立的槽位采样、结算和批量写入。主模型 {model} 嵌入模型 {other}")
        time.sleep(.2)


def _p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


@dataclass
class _Reader:
    client: AdminClient
    cursor: str
    roles: tuple[str, ...] = ("main",)
    stamps: list[float] = field(default_factory=list)
    elapsed: list[float] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    live: dict[str, dict[float, dict]] = field(default_factory=dict)
    visibility_ms: dict[str, list[float]] = field(default_factory=dict)

    def poll(self) -> None:
        start = time.monotonic()
        report = _snapshot(self.client, self.cursor)
        self.elapsed.append((time.monotonic() - start) * 1000)
        self.sizes.append(report["_bytes"])
        seen = time.time()
        assert not report["stale"]
        assert report["storage"]["state"] == "ok" and report["storage"]["dropped"] == 0
        self.cursor = report["cursor"]
        for row in report["samples"]:
            assert not self.stamps or row["at"] > self.stamps[-1], "增量时间戳重复或回退"
            self.stamps.append(row["at"])
            for role in self.roles:
                model = _model(row, role)
                if model.get("liveStatus") not in ("live", "partial"):
                    continue
                assert model["liveIntervalMs"] == 100 * len(self.roles) and model["liveAt"] <= row["at"]
                stream = self.live.setdefault(role, {})
                if model["liveAt"] not in stream:
                    stream[model["liveAt"]] = model
                    self.visibility_ms.setdefault(role, []).append((seen - model["liveAt"]) * 1000)


def _summary(readers: list[_Reader], rss: list[int], seconds: int, final: dict) -> dict:
    """Use the common prefix only, since the last two HTTP reads may straddle a tick."""
    count = min(len(reader.stamps) for reader in readers)
    assert count and all(reader.stamps[:count] == readers[0].stamps[:count] for reader in readers)
    assert max(len(reader.stamps) for reader in readers) <= count + _HZ
    expected = _HZ * seconds
    p95 = [_p95(reader.elapsed) for reader in readers]
    history = [row["at"] for row in final["samples"]]
    assert history and history[-1] - history[0] < 600
    assert all(a < b for a, b in zip(history, history[1:]))
    assert final["storage"]["state"] == "ok" and final["storage"]["dropped"] == 0
    result = dict(seconds=seconds, expected=expected, samples=count, missed=max(0, expected - count),
                  readsPerAdmin=[len(reader.elapsed) for reader in readers], p95Ms=p95,
                  history=len(history), dropped=final["storage"]["dropped"])
    if seconds == _SECONDS:
        assert len(rss) == 60
        before, after = median(rss[:30]), median(rss[30:])
        result.update(rssMiB=[before / 2**20, after / 2**20], rssGrowthMiB=(after - before) / 2**20)
        assert result["rssGrowthMiB"] <= 32, result
        assert result["missed"] <= expected * .01 and count <= expected + 1, result
        assert all(n >= expected * .99 for n in result["readsPerAdmin"]), result
        assert max(p95) < 100, result
        assert history[0] > readers[0].stamps[0] and len(history) >= 6000 - result["missed"] - 1, result
    return result


def _poll(readers: list[_Reader], process: psutil.Process, seconds: int) -> tuple[float, list[int]]:
    rss = []
    with ThreadPoolExecutor(max_workers=len(readers)) as pool:
        start = time.monotonic()
        for tick in range(1, seconds * _HZ + 1):
            due = start + tick / _HZ
            remaining = due - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            lateness = time.monotonic() - due
            if tick % _HZ == 0 and tick > 600 * _HZ:
                assert lateness < 1 and process.is_running(), "无法在指定时间核对监管器内存"
                rss.append(process.memory_info().rss)
            if lateness >= 1 / _HZ and tick < seconds * _HZ:
                continue  # Do not generate a burst after a slow HTTP request.
            pending = [pool.submit(reader.poll) for reader in readers]
            for reply in pending:
                reply.result()
            if tick % (60 * _HZ) == 0:
                print(f"{tick // _HZ}s  samples={len(readers[0].stamps)}  reads={len(readers[0].elapsed)}", flush=True)
    return start, rss


def _ledger(client: AdminClient) -> dict:
    """Only the earlier task has settled. An in-flight slot cannot be billed as another task."""
    report = client.get(API_PATH + "/analytics").raise_for_status().json()
    models = list(report["models"])
    for year in report["years"]:
        if year != report["year"]:
            earlier = client.get(API_PATH + "/analytics", params={"year": year}).raise_for_status().json()
            models.extend(earlier["models"])
    assert models and all(model["model"] == "tool-loop" for model in models)
    counts = {key: sum(model[key] for model in models) for key in ("input", "cached", "output")}
    assert counts == {"input": 80, "cached": 16, "output": 300} and report["lifetimeTokens"] == 396, counts
    return counts


def _observations(reader: _Reader, expected: int, role: str = "main") -> dict:
    rows = list(reader.live[role].values())
    delays = reader.visibility_ms[role]
    assert rows and all(row["liveActive"] == 1 for row in rows)
    extra = {}
    if role == "embedding":
        assert all(row["slots"] == 8 and row["context"] == 32768 and 0 <= row["liveUsed"] < 1024
                   and row.get("liveGenerationTps") is None and row.get("generationTps") is None for row in rows)
        settled_rows = {row["at"]: row for row in rows if row.get("promptTps") is not None}
        assert settled_rows and all(row["queued"] == 2 and row["highWater"] == 1024 and row["active"] == 1
                                    for row in settled_rows.values())
        extra["settledMedianTps"] = median(row["promptTps"] for row in settled_rows.values())
        # Completed short requests contribute only to cumulative prompt throughput.
        assert abs(extra["settledMedianTps"] - 640) < 10, extra
        rates = [row["livePromptTps"] for row in rows if (row.get("livePromptTps") or 0) > 0]
        assert rates and abs(median(rates) - 512) < 15
    else:
        assert all(row["liveUsed"] >= 96 and row.get("generationTps") in (None, 0) for row in rows)
        rates = [row["liveGenerationTps"] for row in rows if (row.get("liveGenerationTps") or 0) > 0]
    growth = sum(right["liveUsed"] > left["liveUsed"] for left, right in zip(rows, rows[1:]))
    settled = len({row["at"] for row in rows})
    assert len(rows) > settled and growth >= 3 and rates, "未观察到独立于结算的实时进度"
    return dict(unique=len(rows), positive=len(rates), visibleMissed=max(0, expected - len(rows)),
                growth=growth, settlements=settled, medianTps=median(rates),
                visibleWithinInterval=sum(delay <= 100 * len(reader.roles) for delay in delays),
                visibilityP95Ms=_p95(delays),
                bytes=sum(reader.sizes), p95Bytes=_p95(reader.sizes), **extra)


def _probes(events: list[dict], start: float, seconds: int, hz: int = _HZ) -> dict:
    """Time the fake server's first and final body writes from receipt of each slots request."""
    selected = [event for event in events if start <= event["begin"] < start + seconds]
    slots = [event for event in selected if event["path"] == "/slots"]
    assert slots and all(event["begin"] <= event["first"] <= event["end"] for event in slots)
    sizes = [row["size"] for row in slots]
    return dict(seconds=seconds, requests=len(slots), hz=len(slots) / seconds,
                missed=max(0, seconds * hz - len(slots)), bytes=sum(sizes),
                p95Bytes=_p95(sizes), maxBytes=max(sizes),
                metrics=sum(event["path"] == "/metrics" for event in selected),
                firstChunkP95Ms=_p95([(row["first"] - row["begin"]) * 1000 for row in slots]),
                fullBodyP95Ms=_p95([(row["end"] - row["begin"]) * 1000 for row in slots]))


def _shared(one: dict, two: dict, hz: int = _HZ) -> None:
    """Permit one boundary crossing and clock jitter, never a second producer."""
    assert two["hz"] <= one["hz"] * 1.25 + 1 / one["seconds"], (one, two)
    for phase in (one, two):
        assert phase["requests"] <= phase["seconds"] * hz + 1, phase
        assert phase["seconds"] // 5 - 1 <= phase["metrics"] <= math.ceil(phase["seconds"] / 5) + 1, phase


def _measure(clients: list[AdminClient], process: psutil.Process, seconds: int, root: Path, embedding: bool) -> dict:
    logs = {"main": root / "resource-probe.jsonl"}
    if embedding:
        logs["embedding"] = root / "embedding-probe.jsonl"
    hz = _HZ // len(logs)
    initial = _warm(clients[0], embedding)
    before = _ledger(clients[0])
    single = _Reader(clients[0], initial["cursor"], tuple(logs))
    baseline = 10 if seconds == _SECONDS else 3
    first, _ = _poll([single], process, baseline)
    # Both readers consume the same cursor. No full snapshot or login inside the measured interval.
    readers = [_Reader(client, single.cursor, tuple(logs)) for client in clients]
    start, rss = _poll(readers, process, seconds)
    final = _snapshot(clients[0])
    result = _summary(readers, rss, seconds, final)
    result.update(fullBytes=final["_bytes"], ledger=before)
    total = 0
    for role, log in logs.items():
        # The writer may still be appending a later event. Only consume complete lines.
        events = [json.loads(line) for line in log.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
        assert sum(row["path"] == "/models/sse" for row in events) == int(role == "main")
        assert all(row["role"] == role and row["path"] not in ("invalid", "disconnected") for row in events)
        shared = min(len(reader.live[role]) for reader in readers)
        assert list(readers[0].live[role].items())[:shared] == list(readers[1].live[role].items())[:shared]
        one, two = _probes(events, first, baseline, hz), _probes(events, start, seconds, hz)
        total += two["requests"]
        samples = [_observations(reader, seconds * hz, role) for reader in readers]
        stats = dict(single=one, dual=two, baselineAdmin=_observations(single, baseline * hz, role), perAdmin=samples)
        if embedding:
            result[role] = stats
        else:
            result.update(stats)  # Preserve the original single-model report.
        _shared(one, two, hz)
        if seconds == _SECONDS and embedding:
            assert two["missed"] <= seconds * hz * .01, stats
            assert all(sample["visibleMissed"] <= seconds * hz * .01 for sample in samples), stats
    assert total <= seconds * _HZ + 1, result
    assert _ledger(clients[0]) == before
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--embedding", action="store_true", help="Also run a busy private same-name embedding model")
    parser.add_argument("--smoke", action="store_true", help="Exercise the protocol only, without performance gates")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so acceptance checks are enabled")
    with (
        customer_stack.running_stack(model_paths=None, work_root=args.work_root, resource_probe=True,
                                     embedding_probe=args.embedding) as (root, runtime),
        ExitStack() as stack,
    ):
        clients = _clients(stack, root, runtime)
        process = psutil.Process(runtime["supervisor"]["pid"])
        result = _measure(clients, process, 3 if args.smoke else _SECONDS, root, args.embedding)
    assert not root.exists(), "压测临时工作区未清理"
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    main()
