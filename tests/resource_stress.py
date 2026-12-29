"""Measure two concurrent admin readers against one isolated supervisor and a simulated model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import secrets
from statistics import median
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
    return report


def _warm(client: AdminClient) -> dict:
    deadline = time.monotonic() + 30
    while True:
        report = _snapshot(client)
        if (report["storage"]["state"] == "ok" and report["samples"]
                and not any(report[key] for key in ("stale", "servicesStale", "requestsStale"))):
            return report
        if time.monotonic() >= deadline:
            raise TimeoutError("未等到有效的资源采集和批量写入")
        time.sleep(.2)


@dataclass
class _Reader:
    client: AdminClient
    cursor: str
    stamps: list[float] = field(default_factory=list)
    elapsed: list[float] = field(default_factory=list)

    def poll(self) -> None:
        start = time.monotonic()
        report = _snapshot(self.client, self.cursor)
        self.elapsed.append((time.monotonic() - start) * 1000)
        assert not report["stale"]
        assert report["storage"]["state"] == "ok" and report["storage"]["dropped"] == 0
        self.cursor = report["cursor"]
        for row in report["samples"]:
            assert not self.stamps or row["at"] > self.stamps[-1], "增量时间戳重复或回退"
            self.stamps.append(row["at"])


def _summary(readers: list[_Reader], rss: list[int], seconds: int, final: dict) -> dict:
    """Use the common prefix only, since the last two HTTP reads may straddle a tick."""
    count = min(len(reader.stamps) for reader in readers)
    assert count and all(reader.stamps[:count] == readers[0].stamps[:count] for reader in readers)
    assert max(len(reader.stamps) for reader in readers) <= count + _HZ
    expected = _HZ * seconds
    p95 = [sorted(reader.elapsed)[math.ceil(.95 * len(reader.elapsed)) - 1] for reader in readers]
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


def _measure(clients: list[AdminClient], process: psutil.Process, seconds: int) -> dict:
    # Seed both readers with the exact same cursor, keeping only the increments during measurement.
    cursor = _warm(clients[0])["cursor"]
    readers = [_Reader(client, cursor) for client in clients]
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
    return _summary(readers, rss, seconds, _snapshot(clients[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Exercise the protocol only, without performance gates")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so acceptance checks are enabled")
    with customer_stack.running_stack(model_paths=None, work_root=args.work_root) as (root, runtime), ExitStack() as stack:
        clients = _clients(stack, root, runtime)
        process = psutil.Process(runtime["supervisor"]["pid"])
        result = _measure(clients, process, 3 if args.smoke else _SECONDS)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
