"""Read host counters for the admin page without touching the inference scheduler."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
import threading
import time

import psutil


_AMD = Path("/sys/bus/pci/drivers/amdgpu")
_PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
_TEMPERATURES = {"edge": "temperature", "junction": "hotspot", "mem": "memoryTemperature"}
_UNAVAILABLE = (OSError, psutil.Error, ValueError, OverflowError, RuntimeError, TypeError)


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _number(path: Path, high: int = 2**63 - 1, *, low: int = 0) -> int | None:
    text = _text(path)
    if not re.fullmatch(r"-?[0-9]{1,19}", text):
        return None
    value = int(text)
    return value if low <= value <= high else None


@dataclass(frozen=True)
class _Card:
    device: Path
    temperatures: tuple[tuple[str, Path], ...]
    power: tuple[Path, ...]
    link_speed: str | None
    link_width: int | None
    link_at: float

    @classmethod
    def discover(cls, device: Path) -> _Card:
        # Driver reloads may change both hwmon names and channel assignments.
        temperatures = []
        power = []
        for sensor in (device / "hwmon").glob("hwmon[0-9]*"):
            if _text(sensor / "name") != "amdgpu":
                continue
            for label in sensor.glob("temp[0-9]*_label"):
                key = _TEMPERATURES.get(_text(label).lower())
                if key:
                    temperatures.append((key, label.with_name(label.name.replace("_label", "_input"))))
            power.extend((sensor / "power1_average", sensor / "power1_input"))
        speed = _text(device / "current_link_speed")
        width = _number(device / "current_link_width", 32, low=1)
        return cls(device, tuple(temperatures), tuple(power),
                   speed if re.fullmatch(r"[0-9]+(?:\.[0-9]+)? GT/s(?: PCIe)?", speed) else None,
                   width, time.time())

    def sample(self) -> dict:
        total = _number(self.device / "mem_info_vram_total", low=1)
        used = _number(self.device / "mem_info_vram_used")
        if total is not None and used is not None and used > total:
            used = None
        result = {
            "pci": self.device.name, "usage": _number(self.device / "gpu_busy_percent", 100),
            "vramUsed": used, "vramTotal": total,
            "temperature": None, "hotspot": None, "memoryTemperature": None, "powerWatts": None,
            "linkSpeed": self.link_speed, "linkWidth": self.link_width, "linkAt": self.link_at,
        }
        for key, path in self.temperatures:
            value = _number(path, 300000, low=-273150)
            if value is not None:
                result[key] = value / 1000
        for path in self.power:
            value = _number(path)
            if value is not None:
                result["powerWatts"] = value / 1_000_000
                break
        return result


def _cards() -> tuple[_Card, ...]:
    if sys.platform != "linux":
        return ()
    # The driver's directory has a single entry per PCI device, independent of DRM and HIP ordinals.
    return tuple(_Card.discover(device) for device in sorted(_AMD.glob("*:*:*.*")) if _PCI.fullmatch(device.name))


def _volumes(paths: dict[str, Path]) -> list[dict]:
    volumes = {}
    for role, path in paths.items():
        try:
            device = path.stat().st_dev
        except OSError:
            device = None
        key = device if device is not None else role
        row = volumes.setdefault(key, {"roles": [], "total": None, "free": None})
        row["roles"].append(role)
        if device is not None and row["total"] is None:
            try:
                # psutil on Windows passes the argument straight to a Unicode-only native API.
                usage = psutil.disk_usage(str(path))
                row.update(total=usage.total, free=usage.free)
            except _UNAVAILABLE:
                pass
    return list(volumes.values())


class HostSampler:
    """The monitor thread owns all deltas, including psutil's thread-local CPU baseline."""

    def __init__(self, data_dir: Path, models_root: Path):
        self.paths = {"data": data_dir, "models": models_root}
        self._cpu_ready = False
        self._disk = None
        self._lock = threading.Lock()
        self._cards: tuple[_Card, ...] = ()

    def refresh_devices(self) -> None:
        """Publish a complete sensor layout. Never wait on filesystem I/O under the lock."""
        try:
            layout = _cards()
        except _UNAVAILABLE:
            layout = ()
        with self._lock:
            self._cards = layout

    def volumes(self) -> list[dict]:
        return _volumes(self.paths)

    def sample(self, elapsed: float | None) -> dict:
        result = dict(cpuPercent=None, logicalCpus=None, ramTotal=None, ramUsed=None, ramAvailable=None,
                      readBps=None, writeBps=None, gpus=[])
        with self._lock:
            layout = self._cards
        try:
            result["gpus"] = [card.sample() for card in layout]
        except _UNAVAILABLE:
            pass
        try:
            result["logicalCpus"] = psutil.cpu_count()
        except _UNAVAILABLE:
            pass
        try:
            cpu = psutil.cpu_percent()
            valid = 0 <= cpu <= 100
            if elapsed and self._cpu_ready and valid:
                result["cpuPercent"] = cpu
            self._cpu_ready = valid
        except _UNAVAILABLE:
            self._cpu_ready = False
        try:
            ram = psutil.virtual_memory()
            result.update(ramTotal=ram.total, ramUsed=ram.used, ramAvailable=ram.available)
        except _UNAVAILABLE:
            pass
        previous, self._disk = self._disk, None
        try:
            # Use whole-device totals. A counter reset starts a new window.
            disk = psutil.disk_io_counters(nowrap=False)
            if disk is not None and previous is not None and elapsed:
                if disk.read_bytes >= previous.read_bytes:
                    result["readBps"] = round((disk.read_bytes - previous.read_bytes) / elapsed)
                if disk.write_bytes >= previous.write_bytes:
                    result["writeBps"] = round((disk.write_bytes - previous.write_bytes) / elapsed)
            self._disk = disk
        except _UNAVAILABLE:
            pass
        return result
