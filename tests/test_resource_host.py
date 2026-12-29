"""Host telemetry collects counters independently of hardware discovery."""
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
import threading
from types import SimpleNamespace

from tests.resource_fixtures import _unavailable, counters
from vastarmorai_service_manager import resource_host as host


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
    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: 101.1))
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
    partial, missing, full = (card.sample() for card in host._cards())
    assert full == dict(pci="0000:e3:00.0", usage=0, vramUsed=0, vramTotal=32000000000,
                        temperature=31.5, hotspot=37, memoryTemperature=28, powerWatts=17.5,
                        linkWidth=16, linkSpeed="32.0 GT/s PCIe", linkAt=101.1)
    assert partial == dict(pci="0000:03:00.0", usage=None, vramUsed=None, vramTotal=1024,
                           temperature=None, hotspot=None, memoryTemperature=None, powerWatts=0,
                           linkWidth=None, linkSpeed=None, linkAt=101.1)
    assert missing["pci"] == "0000:c3:00.0" and missing["usage"] == 89 and missing["temperature"] is None
    monkeypatch.setattr(host, "sys", SimpleNamespace(platform="win32"))
    assert not host._cards()


def test_rediscovery_replaces_layout_without_blocking_fast_samples(tmp_path, counters, monkeypatch):
    device = _device(tmp_path, "0000:01:00.0", {
        "gpu_busy_percent": 10, "mem_info_vram_used": 20, "current_link_width": 8,
        "hwmon/hwmon2/name": "amdgpu", "hwmon/hwmon2/power1_input": 1_000_000,
        "hwmon/hwmon2/temp1_label": "edge", "hwmon/hwmon2/temp1_input": 33000,
    })
    now = 101.125
    layouts = []
    entered, release = threading.Event(), threading.Event()

    def discover():
        layouts.append(now)
        if len(layouts) == 2:
            entered.set()
            release.wait(3)
        return (host._Card.discover(device),) if len(layouts) <= 2 else ()

    monkeypatch.setattr(host, "_cards", discover)
    monkeypatch.setattr(host, "time", SimpleNamespace(time=lambda: now))
    probe = host.HostSampler(tmp_path, tmp_path)
    assert not probe.sample(None)["gpus"]
    probe.refresh_devices()
    first, = probe.sample(.1)["gpus"]
    assert first["temperature"] == 33 and first["powerWatts"] == 1 and first["linkAt"] == now
    now += 5
    (device / "current_link_width").write_text("16", encoding="ascii")
    (device / "gpu_busy_percent").write_text("50", encoding="ascii")
    (device / "mem_info_vram_used").write_text("90", encoding="ascii")
    sensor = device / "hwmon/hwmon2"
    (sensor / "temp1_input").write_text("35000", encoding="ascii")
    (sensor / "power1_input").write_text("0", encoding="ascii")
    (sensor / "temp1_label").write_text("mem", encoding="ascii")
    worker = threading.Thread(target=probe.refresh_devices)
    worker.start()
    try:
        assert entered.wait(2)
        latest, = probe.sample(.1)["gpus"]
        assert latest == {**first, "temperature": 35, "usage": 50, "powerWatts": 0, "vramUsed": 90}
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    changed, = probe.sample(.1)["gpus"]
    assert changed == {**latest, "linkWidth": 16, "linkAt": now, "temperature": None, "memoryTemperature": 35}
    (sensor / "temp1_input").unlink()
    assert probe.sample(.1)["gpus"][0]["memoryTemperature"] is None
    probe.refresh_devices()
    assert not probe.sample(.1)["gpus"] and len(layouts) == 3


def test_host_first_read_zero_rates_resets_and_independent_failures(tmp_path, counters):
    models = tmp_path / "models directory"
    models.mkdir()
    probe = host.HostSampler(tmp_path, models)
    assert probe.volumes() == [{"roles": ["data", "models"], "total": 12000, "free": 0}]
    assert probe.sample(None) == {
        "cpuPercent": None, "logicalCpus": 8, "readBps": None, "writeBps": None, "gpus": [],
        "ramTotal": 3000, "ramUsed": 2900, "ramAvailable": 100,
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
    assert probe.volumes() == [{"roles": ["data"], "total": 12000, "free": 0},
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
    assert probe.volumes() == [{"roles": ["data", "models"], "total": 81, "free": 2}]


def test_missing_gpu_and_volume_probes_do_not_hide_healthy_fields(tmp_path, counters, monkeypatch):
    monkeypatch.setattr(host, "_cards", _unavailable)
    host.psutil.disk_usage = host.psutil.cpu_count = _unavailable
    host.psutil.disk_io_counters = lambda *, nowrap: None
    probe = host.HostSampler(tmp_path, tmp_path)
    assert probe.volumes() == [{"roles": ["data", "models"], "total": None, "free": None}]
    probe.sample(None)
    sample = probe.sample(5)
    assert sample["gpus"] == [] and sample["logicalCpus"] is sample["readBps"] is sample["writeBps"] is None
    assert sample["cpuPercent"] == counters.cpu and sample["ramAvailable"] == 100
