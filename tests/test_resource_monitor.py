"""Resource telemetry is passive, local to one supervisor run and independent of the scheduler."""
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager import resource_host as host, resource_monitor as monitor


@dataclass(order=True)
class _Device:
    name: str
    path: Path

    def __truediv__(self, name):
        return self.path / name


def _device(root, address, values):
    # A PCI address is a logical sysfs name. Colons are reserved on Windows.
    path = root / address.replace(":", "-")
    for name, value in values.items():
        node = path / name
        node.parent.mkdir(parents=True, exist_ok=True)
        node.write_text(str(value) + "\n", encoding="ascii")
    return _Device(address, path)


def test_cards_use_pci_identity_and_sensor_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "sys", SimpleNamespace(platform="linux"))
    devices = []

    def add(address, values):
        devices.append(_device(tmp_path, address, values))

    def glob(pattern):
        return (card for card in devices if fnmatchcase(card.name, pattern))

    monkeypatch.setattr(host, "_AMD", SimpleNamespace(glob=glob))
    add("0000:e3:00.0", {
        "gpu_busy_percent": 0, "mem_info_vram_used": 0, "mem_info_vram_total": 32000000000,
        "current_link_speed": "32.0 GT/s PCIe", "current_link_width": 16,
        "hwmon/hwmon8/name": "amdgpu", "hwmon/hwmon8/power1_average": 17500000,
        "hwmon/hwmon8/temp3_label": "edge", "hwmon/hwmon8/temp3_input": 31500,
        "hwmon/hwmon8/temp1_label": "junction", "hwmon/hwmon8/temp1_input": 37000,
        "hwmon/hwmon8/temp5_label": "mem", "hwmon/hwmon8/temp5_input": 28000,
        "hwmon/hwmon3/name": "other", "hwmon/hwmon3/power1_average": 99,
    })
    add("0000:03:00.0", {
        "gpu_busy_percent": 101, "mem_info_vram_used": 1025, "mem_info_vram_total": 1024,
        "current_link_speed": "Unknown speed", "current_link_width": -1,
        "hwmon/hwmon4/name": "amdgpu", "hwmon/hwmon4/power1_input": 0,
        "hwmon/hwmon4/temp3_label": "edge", "hwmon/hwmon4/temp3_input": "broken",
    })
    add("0000:c3:00.0", {"gpu_busy_percent": 89})
    add("0000:zz:00.0", {"gpu_busy_percent": 55})
    partial, missing, full = host._cards()
    assert full == dict(pci="0000:e3:00.0", usage=0, vramUsed=0, vramTotal=32000000000,
                        temperature=31.5, hotspot=37, memoryTemperature=28, powerWatts=17.5,
                        linkWidth=16, linkSpeed="32.0 GT/s PCIe")
    assert partial == dict(pci="0000:03:00.0", usage=None, vramUsed=None, vramTotal=1024,
                           temperature=None, hotspot=None, memoryTemperature=None, powerWatts=0,
                           linkWidth=None, linkSpeed=None)
    assert missing["pci"] == "0000:c3:00.0" and missing["usage"] == 89 and missing["temperature"] is None
    monkeypatch.setattr(host, "sys", SimpleNamespace(platform="win32"))
    assert host._cards() == []


def _unavailable(*args, **kwargs):
    raise PermissionError("local details must stay private")


@pytest.fixture
def counters(monkeypatch):
    values = SimpleNamespace(read=123, written=455, cpu=59.5)
    fake = SimpleNamespace(
        cpu_count=lambda: 8, cpu_percent=lambda: values.cpu,
        virtual_memory=lambda: SimpleNamespace(total=3000, used=2900, available=100),
        disk_usage=lambda path: SimpleNamespace(total=12000, free=0),
        disk_io_counters=lambda *, nowrap: SimpleNamespace(read_bytes=values.read, write_bytes=values.written),
    )
    monkeypatch.setattr(host, "psutil", fake)
    monkeypatch.setattr(host, "_cards", list)
    return values


def test_host_first_read_zero_rates_resets_and_independent_failures(tmp_path, counters):
    models = tmp_path / "models directory"
    models.mkdir()
    probe = host.HostSampler(tmp_path, models)
    assert probe.sample(None) == {
        "cpuPercent": None, "logicalCpus": 8, "readBps": None, "writeBps": None, "gpus": [],
        "ramTotal": 3000, "ramUsed": 2900, "ramAvailable": 100,
        "volumes": [{"roles": ["data", "models"], "total": 12000, "free": 0}],
    }
    counters.read += 125
    counters.cpu = 0
    sample = probe.sample(2.5)
    assert sample["readBps"] == 50 and sample["writeBps"] == 0 and sample["cpuPercent"] == 0
    counters.read = 4
    counters.written += 500
    sample = probe.sample(5)
    assert sample["readBps"] is None and sample["writeBps"] == 100
    models.rmdir()
    saved = host.psutil.cpu_percent, host.psutil.disk_io_counters
    host.psutil.cpu_percent = host.psutil.disk_io_counters = host.psutil.virtual_memory = _unavailable
    sample = probe.sample(5)
    assert sample["logicalCpus"] == 8 and sample["ramUsed"] is sample["cpuPercent"] is sample["readBps"] is None
    assert sample["volumes"] == [{"roles": ["data"], "total": 12000, "free": 0},
                                 {"roles": ["models"], "total": None, "free": None}]
    host.psutil.cpu_percent, host.psutil.disk_io_counters = saved
    counters.written += 3900
    sample = probe.sample(5)
    assert sample["cpuPercent"] is sample["writeBps"] is None
    assert probe.sample(5)["writeBps"] == 0


def test_native_volume_probe_gets_a_unicode_path(tmp_path, counters):
    def windows_usage(path):
        if not isinstance(path, str):
            raise TypeError("expected a unicode string")
        return SimpleNamespace(total=81, free=2)

    directory = tmp_path / "测试 数据"
    directory.mkdir()
    host.psutil.disk_usage = windows_usage
    probe = host.HostSampler(directory, directory)
    assert probe.sample(None)["volumes"] == [{"roles": ["data", "models"], "total": 81, "free": 2}]


def test_missing_gpu_and_volume_probes_do_not_hide_healthy_fields(tmp_path, counters, monkeypatch):
    monkeypatch.setattr(host, "_cards", _unavailable)
    host.psutil.disk_usage = host.psutil.cpu_count = _unavailable
    host.psutil.disk_io_counters = lambda *, nowrap: None
    probe = host.HostSampler(tmp_path, tmp_path)
    probe.sample(None)
    sample = probe.sample(5)
    assert sample["gpus"] == [] and sample["logicalCpus"] is sample["readBps"] is sample["writeBps"] is None
    assert sample["volumes"] == [{"roles": ["data", "models"], "total": None, "free": None}]
    assert sample["cpuPercent"] == counters.cpu and sample["ramAvailable"] == 100


@pytest.fixture
def clock(counters, monkeypatch):
    state = SimpleNamespace(now=1000, wall=10000)
    monkeypatch.setattr(monitor, "time", SimpleNamespace(
        monotonic=lambda: state.now, time=lambda: state.wall + state.now,
    ))
    return state


def test_bounded_window_and_clock_discontinuities(tmp_path, clock, counters):
    rows = [{"durationMs": n} for n in reversed(range(30))]
    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=list, requests=lambda: rows, services=list)
    for _ in range(182):
        instance._sample()
        instance._read_requests()
        clock.now += 5
    state = instance.snapshot()
    assert state["intervalSeconds"] == 5 and not state["stale"]
    assert state["requests"] == rows[:20]
    assert [row["at"] for row in state["samples"]] == list(range(11010, 11910, 5))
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
    instance._sample()
    instance._read_requests()
    restored = instance.snapshot()
    assert not restored["requestsStale"] and restored["requests"] == [] and restored["servicesStale"]


def test_slow_gateway_has_one_inflight_read_and_does_not_block_host(tmp_path, counters, monkeypatch):
    monkeypatch.setattr(monitor, "_INTERVAL", .05)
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

    instance = monitor.ResourceMonitor(tmp_path, tmp_path, models=read, requests=slow_requests, services=read)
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
        resume.set()
        stopper.join(2)
        assert not stopper.is_alive() and not instance._thread.is_alive()
        assert not actions and not instance.snapshot()["samples"]
    finally:
        resume.set()
        instance.stop()
