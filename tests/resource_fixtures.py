"""Machine-independent counters for the host sampler and monitor."""
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager import resource_host as host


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
    monkeypatch.setattr(host, "_cards", tuple)
    return values
