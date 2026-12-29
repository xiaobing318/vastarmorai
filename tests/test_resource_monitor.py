"""Resource telemetry is passive, profile-local and independent of the scheduler."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tests.resource_fixtures import _unavailable, counters
from vastarmorai_service_manager import resource_monitor as monitor


@pytest.fixture
def clock(counters, monkeypatch):
    state = SimpleNamespace(now=1000, wall=10000)
    monkeypatch.setattr(monitor, "time", SimpleNamespace(
        monotonic=lambda: state.now, time=lambda: state.wall + state.now,
    ))
    return state


def _configure(instance, minutes, interval):
    return instance.save_settings({"revision": instance.settings()["revision"],
                                   "settings": {"windowMinutes": minutes, "intervalMs": interval}})


def test_bounded_window_and_clock_discontinuities(tmp_path, clock, counters):
    rows = [{"durationMs": n} for n in reversed(range(30))]
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=lambda: rows, services=list)
    _configure(instance, 10, 5000)
    for _ in range(182):
        instance._sample()
        instance._read_requests()
        clock.now += 5
    state = instance.snapshot()
    assert state["intervalSeconds"] == 5 and not state["stale"]
    assert state["requests"] == rows[:20]
    assert [row["at"] for row in state["samples"]] == list(range(11315, 11910, 5))
    assert state["samples"][-1]["writeBps"] == 0
    clock.now += 5
    counters.written += 500
    instance._sample()
    assert instance.snapshot()["samples"][-1]["writeBps"] is None
    clock.wall -= 100
    clock.now += 5
    instance._sample()
    records = instance.snapshot()["samples"]
    assert len(records) == 1 and records[0]["cpuPercent"] is None
    clock.now += 901
    instance._sample()
    assert len(instance.snapshot()["samples"]) == 1


def test_late_gateway_result_is_discarded_even_if_it_returns_valid_rows(tmp_path, clock):
    def delayed():
        clock.now += 2.1
        return [{"durationMs": 6}]

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=delayed, services=list)
    instance._read_requests()
    view = instance.snapshot()
    assert view["requestsStale"] and view["requestsAt"] is None and not view["requests"]
    instance.stop()
    instance._requests = lambda: [{"durationMs": 1}]
    instance._read_requests()
    assert instance.snapshot()["requestsAt"] is None


def test_read_failures_are_independent_and_previous_success_is_dated(tmp_path, clock):
    models = [{"id": "example"}]
    services = [{"status": "ready"}]
    requests = [{"durationMs": 12}]
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=lambda: models, requests=lambda: requests,
                                       services=lambda: services)
    before = instance.snapshot()
    assert before["stale"] and before["requestsStale"] and before["servicesStale"]
    assert before["requestsAt"] is before["servicesAt"] is None
    instance._read_volumes()
    instance._read_services()
    instance._sample()
    instance._read_requests()
    first = instance.snapshot()
    assert first["requestsAt"] == first["servicesAt"] == 11000
    assert not first["requestsStale"] and not first["servicesStale"]
    first["samples"][0]["volumes"][0]["roles"].clear()
    first["requests"][0].clear()
    requests.clear()
    services[0]["status"] = "failed"
    models.clear()
    instance._requests = instance._models = _unavailable
    clock.now += 5
    instance._read_volumes()
    instance._read_services()
    instance._sample()
    instance._read_requests()
    second = instance.snapshot()
    previous, current = second["samples"]
    assert previous["volumes"][0]["roles"] == ["data", "models"]
    assert previous["models"] == [{"id": "example"}] and current["models"] == []
    assert second["requests"] == [{"durationMs": 12}] and second["requestsAt"] == 11000
    assert second["requestsStale"] and not second["servicesStale"] and not second["stale"]
    assert second["services"] == services and second["servicesAt"] == 11005
    assert "local details" not in json.dumps(second)
    instance._requests = lambda: None
    clock.now += 5
    instance._read_volumes()
    instance._read_services()
    instance._sample()
    instance._read_requests()
    state = instance.snapshot()
    assert state["requestsStale"] and state["requestsAt"] == 11000
    clock.now += 15
    assert not instance.snapshot()["stale"]
    clock.now += .001
    assert instance.snapshot()["stale"] and instance.snapshot()["servicesStale"]
    instance._services = _unavailable
    instance._requests = list
    instance._read_volumes()
    instance._read_services()
    instance._sample()
    instance._read_requests()
    restored = instance.snapshot()
    assert not restored["requestsStale"] and restored["requests"] == [] and restored["servicesStale"]


def test_slow_gateway_has_one_inflight_read_and_does_not_block_host(tmp_path, counters, monkeypatch):
    calls = []
    reads = []
    entered, release = threading.Event(), threading.Event()

    def read():
        calls.append(threading.current_thread())
        return []

    def slow_requests():
        reads.append(threading.current_thread())
        entered.set()
        release.wait(3)
        return []

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=read, requests=slow_requests, services=list)
    _configure(instance, 1, 100)
    try:
        instance.start()
        instance.start()
        assert entered.wait(2)
        deadline = time.monotonic() + 1.5
        while len(instance.snapshot()["samples"]) < 3 and time.monotonic() < deadline:
            time.sleep(.01)
        assert len(instance.snapshot()["samples"]) >= 3
        assert instance.snapshot()["requestsStale"] and len(reads) == 1
        assert calls == [instance._thread] * len(calls)
        release.set()
        deadline = time.monotonic() + 2
        while instance.snapshot()["requestsStale"] and time.monotonic() < deadline:
            time.sleep(.01)
        assert not instance.snapshot()["stale"] and not instance.snapshot()["requestsStale"]
        assert len(set(reads)) == 1
    finally:
        release.set()
        instance.stop()
        instance.stop()
    assert not instance._thread.is_alive() and instance.snapshot()["stale"]


def test_stop_while_sampling_prevents_late_publication_or_more_reads(tmp_path, counters):
    started, resume = threading.Event(), threading.Event()
    actions = []

    def read_models():
        started.set()
        resume.wait(3)
        return []

    def read_other():
        actions.append("called")
        return []

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=read_models, requests=read_other, services=read_other)
    instance.start()
    try:
        assert started.wait(2)
        stopper = threading.Thread(target=instance.stop)
        stopper.start()
        assert instance._stop.wait(2)
        stopped_actions = actions.copy()
        resume.set()
        stopper.join(2)
        assert not stopper.is_alive() and not instance._thread.is_alive()
        assert actions == stopped_actions and not instance.snapshot()["samples"]
    finally:
        resume.set()
        instance.stop()


def test_incremental_reads_keep_hidden_history_but_reset_on_revision_or_rollback(tmp_path, clock):
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=list, services=list)
    assert instance.snapshot()["intervalSeconds"] == .5
    _configure(instance, 1, 100)
    first = instance.snapshot()
    for n in range(6006):
        clock.now = 1000 + n / 10
        instance._sample()
    small = instance.snapshot(first["cursor"])
    assert small["reset"] and len(small["samples"]) == 600 and len(instance._samples) == 6000
    assert not instance.snapshot(small["cursor"])["samples"]
    saved = _configure(instance, 10, 100)
    full = instance.snapshot(small["cursor"])
    assert full["reset"] and full["revision"] == saved["revision"] and len(full["samples"]) == 6000
    clock.now += .1
    instance._sample()
    for _ in range(2):
        delta = instance.snapshot(full["cursor"])
        assert not delta["reset"] and len(delta["samples"]) == 1 and not delta["samples"][0]["breakBefore"]
    assert instance.snapshot("unknown")["reset"]
    _configure(instance, 10, 200)
    clock.now += .2
    instance._sample()
    assert instance.snapshot()["samples"][-1]["breakBefore"]
    clock.wall -= 10
    instance._sample()
    reset = instance.snapshot(delta["cursor"])
    assert reset["reset"] and len(reset["samples"]) == 1 and reset["samples"][0]["breakBefore"]


def test_restart_keeps_anonymous_history_after_empty_live_batch(tmp_path, counters):
    previous = {"at": time.time() - 1, "durationMs": 6, "outcome": "complete", "status": 200,
                "requestBytes": 5, "responseBytes": 6, "route": "mcp"}
    first = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, services=list, requests=lambda: [previous])
    _configure(first, 8, 200)
    first.start()
    try:
        deadline = time.monotonic() + 3
        while (not first.snapshot()["samples"] or not first.snapshot()["requests"]) and time.monotonic() < deadline:
            time.sleep(.01)
        before = first.snapshot()
        assert before["samples"] and before["requests"] == [previous]
    finally:
        first.stop()
    assert first.snapshot()["storage"]["state"] == "ok"
    second = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, services=list, requests=list)
    second.start()
    try:
        second._read_requests()
        after = second.snapshot(before["cursor"])
        assert after["reset"] and after["samples"][0] == {**before["samples"][0], "volumesStale": True}
        assert after["requests"] == [dict(previous, previousRun=True)] and not after["requestsStale"]
        assert after["intervalSeconds"] == .2 and after["windowMinutes"] == 8
    finally:
        second.stop()


def test_models_and_slots_change_independently_without_polling_for_admins(tmp_path, clock, monkeypatch):
    row = {"at": 11000, "generation": "a", "slotsAt": 11000, "used": 10}
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=lambda: [row], services=list, requests=list)
    changes = []
    monkeypatch.setattr(instance._store, "append",
                        lambda source, at, payload: changes.append(payload) if source == "models" else None)
    for _ in range(3):
        instance._sample()
        clock.now += .5
    row.update(slotsAt=11001.5, used=15)
    instance._sample()
    assert [rows[0]["used"] for rows in changes] == [10, 15]
    assert [s["models"][0]["used"] for s in instance.snapshot()["samples"]] == [10, 10, 10, 15]


def test_slow_disk_save_does_not_hold_sampler_lock_or_publish_before_commit(tmp_path, clock, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, services=list, requests=list)
    entered, release = threading.Event(), threading.Event()
    previous = instance.snapshot()
    save = instance._settings.save

    def waiting(body):
        entered.set()
        assert release.wait(5)
        return save(body)

    monkeypatch.setattr(instance._settings, "save", waiting)
    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(_configure, instance, 2, 1000)
        try:
            assert entered.wait(2)
            pool.submit(instance._sample).result(timeout=2)
            interim = instance.snapshot(previous["cursor"])
            assert interim["revision"] == previous["revision"] and not interim["reset"]
            assert interim["samples"][-1]["intervalMs"] == 500
        finally:
            release.set()
        saved = task.result(timeout=3)
    after = instance.snapshot(interim["cursor"])
    assert after["reset"] and after["intervalSeconds"] == 1 and after["revision"] == saved["revision"]


def test_writer_shutdown_does_not_wait_for_native_request_probe(tmp_path, counters):
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        release.wait(5)
        return [{"at": time.time()}]

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=blocked, services=list)
    instance.start()
    try:
        assert entered.wait(2)
        deadline = time.monotonic() + 2
        while not instance.snapshot()["samples"] and time.monotonic() < deadline:
            time.sleep(.01)
        assert instance.snapshot()["samples"]
        instance.stop(time.monotonic() + .4)
        assert instance._probes["requests"].is_alive()
        report = instance.snapshot()
        assert report["storage"]["state"] == "ok" and report["requestsAt"] is None
    finally:
        release.set()
        instance.stop()
    assert not instance._probes["requests"].is_alive()
    assert instance.snapshot()["requestsAt"] is None


def test_stalled_mount_cannot_block_service_or_device_updates(tmp_path, counters, monkeypatch):
    from vastarmorai_service_manager import resource_host

    entered, release = threading.Event(), threading.Event()
    services_updated, devices_updated = threading.Event(), threading.Event()
    calls = []

    def volumes():
        calls.append("volumes")
        entered.set()
        release.wait(5)
        return []

    def devices():
        if entered.is_set():
            devices_updated.set()
        return ()

    def services():
        if entered.is_set():
            services_updated.set()
        return []

    monkeypatch.setattr(resource_host, "_cards", devices)
    monkeypatch.setattr(monitor, "_SLOW_INTERVAL", .02)
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=list, services=services)
    monkeypatch.setattr(instance._host, "volumes", volumes)
    try:
        instance.start()
        assert entered.wait(1)
        assert services_updated.wait(1) and devices_updated.wait(1)
        assert calls == ["volumes"]
    finally:
        release.set()
        instance.stop()
    assert all(not thread.is_alive() for thread in instance._probes.values())


def test_rollback_excludes_future_cached_values_from_live_and_persisted_models(tmp_path, clock, monkeypatch):
    rows = [
        dict(name="main", statusAt=11000, at=11000, generationTps=12, slotsAt=11000, slots=2, used=25),
        dict(name="embedding", statusAt=11000, at=11000, status="loaded"),
    ]
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=lambda: rows, services=list, requests=list)
    writes = []
    monkeypatch.setattr(instance._store, "append",
                        lambda source, at, payload: writes.append(payload) if source == "models" else None)
    instance._sample()
    clock.wall -= 30
    instance._sample()
    assert writes[-1] == instance.snapshot()["samples"][-1]["models"] == []
    rows[0].update(statusAt=10970, at=10970)
    clock.now += .5
    instance._sample()
    assert writes[-1] == [{**rows[0], "slotsAt": None, "slots": None, "used": None}]
    rows[0].update(slotsAt=10971, at=11000)
    clock.now += .5
    instance._sample()
    model, = writes[-1]
    assert model["used"] == 25 and model["at"] is model["generationTps"] is None


def test_restored_volume_is_stale_until_live_probe_succeeds(tmp_path, clock, monkeypatch):
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, services=list, requests=list)
    old = [{"roles": ["data"], "total": 100, "free": 42}]
    monkeypatch.setattr(instance._store, "start", lambda now: [("volumes", now - 1, old)])
    instance._restore(clock.wall + clock.now)
    instance._sample()
    first = instance.snapshot()["samples"][-1]
    assert first["volumes"] == old and first["volumesStale"]
    instance._read_volumes()
    clock.now += .5
    instance._sample()
    assert not instance.snapshot()["samples"][-1]["volumesStale"]
