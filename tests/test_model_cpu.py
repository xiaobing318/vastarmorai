"""Model CPU placement against a simulated topology, without changing thread masks."""

from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vastarmorai_service_manager import model_cpu as cpu
from vastarmorai_service_manager.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def host(tmp_path, monkeypatch):
    config = load_config(ROOT / "vastarmorai.json", validate_files=False)
    config.raw["llamaServer"].pop("partitionCpu", None)
    config.raw["materialsSync"].pop("hybrid", None)
    main = tmp_path / "models.ini"
    main.write_text(config.render_preset(validate_files=False), encoding="utf-8")
    embedding = tmp_path / "embedding.ini"
    embedding.write_bytes(config.embedding_preset.read_bytes())
    config = replace(config, embedding_preset=embedding)
    machine = SimpleNamespace(machine=lambda: "x86_64")
    allowed = set(range(48))
    quotas = {}
    root = cpu.resources._CPU
    files = {root / "present": "0-47", root / "online": "0-47"}
    for i in range(48):
        files[root / f"cpu{i}/topology/thread_siblings_list"] = f"{i % 24},{i % 24 + 24}"
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(cpu, "platform", machine)
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _: allowed, raising=False)
    monkeypatch.setattr(cpu.resources, "_read", files.__getitem__)
    monkeypatch.setattr(cpu.resources, "_cgroup_limits", lambda ram: (ram, quotas))
    monkeypatch.setattr(cpu, "allow_at_launch", Mock(return_value=True))
    return SimpleNamespace(config=config, main=main, embedding=embedding, allowed=allowed, files=files, quotas=quotas,
                           select=lambda **env: cpu.select(config, main, env))


def test_complete_physical_groups_and_private_calibration_identity(host):
    layout = host.select()
    assert layout.cpus("llama") == (*range(12), *range(24, 36))
    assert layout.cpus("embedding") == (*range(12, 19), *range(36, 43))
    assert len(host.allowed - set(layout.cpus("llama")) - set(layout.cpus("embedding"))) == 10
    manager = SimpleNamespace(cpu_partition=layout)
    assert cpu.binding(manager) == layout.binding
    for role in ("llama", "embedding"):
        assert cpu.assigned(manager, role) == layout.cpus(role)
        assert cpu.assigned(Mock(), role) == cpu.assigned(SimpleNamespace(cpu_partition=None), role) == ()
    assert cpu.binding(Mock()) is cpu.binding(SimpleNamespace()) is None
    assert "HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0" in json.dumps(layout.binding)
    assert {layout.binding, host.select().binding} == {layout.binding}
    with pytest.raises(FrozenInstanceError):
        layout.llama = ()
    with pytest.raises(KeyError):
        layout.cpus("gateway")
    for i in range(48):
        host.files[cpu.resources._CPU / f"cpu{i}/topology/thread_siblings_list"] = f"{i & ~1}-{i | 1}"
    adjacent = host.select()
    assert adjacent.cpus("llama") == tuple(range(24)) and adjacent.cpus("embedding") == tuple(range(24, 38))
    assert adjacent.binding != layout.binding


@pytest.mark.parametrize("section,key,value", [
    ("llamaServer", "partitionCpu", False), ("llamaServer", "partitionCpu", 1),
    ("materialsSync", "hybrid", False), ("embeddingServer", "device", "cpu"),
    ("llamaServer", "arguments", ["-t", "8"]), ("llamaServer", "arguments", ["--threads", "0"]),
    ("llamaServer", "arguments", ["--threads_batch=12"]), ("llamaServer", "arguments", ["-Cr", "2-8"]),
])
def test_manual_launch_settings_take_precedence(host, section, key, value):
    host.config.raw[section][key] = value
    assert host.select() is None


def test_implicit_ini_or_native_affinity_tuning_prevents_placement(host):
    for key in ("LLAMA_ARG_THREADS", "LLAMA_ARG_NUMA", "KMP_AFFINITY", "OMP_NUM_THREADS", "GOMP_CPU_AFFINITY",
                "HSA_OVERRIDE_CPU_AFFINITY_DEBUG"):
        assert host.select(**{key: "0"}) is None
    cpu.allow_at_launch.return_value = False
    assert host.select(HOME="/isolated") is None
    cpu.allow_at_launch.assert_called_once_with({"HOME": "/isolated"})


@pytest.mark.parametrize("extra", ["threads = 3", "t = 3", "LLAMA_ARG_THREADS = 3", "cpu-strict = 1",
                                   "spec-draft-cpu-mask = 0x70", "numa = isolate", "[unverified]", "n-gpu-layers = 0"])
def test_explicit_preset_options_do_not_get_overridden(host, extra):
    for path in (host.main, host.embedding):
        original = path.read_bytes()
        path.write_bytes(original + b"\n" + extra.encode())
        assert host.select() is None
        path.write_bytes(original)


def test_unsupported_or_incomplete_host_never_claims_a_partition(host):
    root = cpu.resources._CPU
    for path, value in ((root / "online", "0-46"), (root / "present", "0-63"),
                        (root / "cpu24/topology/thread_siblings_list", "1,24"),
                        (root / "cpu24/topology/thread_siblings_list", "0-24")):
        previous, host.files[path] = host.files[path], value
        assert host.select() is None
        host.files[path] = previous
    host.quotas[root] = (48, 1)
    assert host.select() is None
    host.quotas.clear()
    host.allowed.remove(47)
    assert host.select() is None
    host.allowed.add(47)
    assert host.select()
    cpu.platform.machine = lambda: "aarch64"
    assert host.select() is None
    cpu.platform.machine = lambda: "x86_64"
    cpu.sys.platform = "win32"
    assert host.select() is None


@pytest.mark.parametrize("n,expected", [
    (1, None), (2, None), (3, (1, 1, 1)), (4, (2, 1, 1)), (6, (3, 1, 2)),
    (8, (4, 2, 2)), (10, (5, 3, 2)), (15, (7, 4, 4)), (16, (8, 4, 4)),
    (24, (12, 7, 5)), (32, (16, 9, 7)), (64, (32, 19, 13)),
])
@pytest.mark.parametrize("smt", ["single", "paired", "mixed"])
def test_ratio_uses_physical_cores_of_different_sizes(host, n, expected, smt):
    root, groups, count = cpu.resources._CPU, [], 0
    for i in range(n):
        pair = smt == "paired" or smt == "mixed" and i % 2 == 0
        group = (count, count + 1) if pair else (count,)
        for member in group:
            host.files[root / f"cpu{member}/topology/thread_siblings_list"] = ",".join(map(str, group))
        groups.append(group)
        count += len(group)
    host.allowed.clear()
    host.allowed.update(range(count))
    host.files[root / "online"] = host.files[root / "present"] = f"0-{count - 1}"
    layout = host.select()
    if expected is None:
        assert layout is None
        return
    main, index, reserve = expected
    assert layout.llama == tuple(groups[:main])
    assert layout.embedding == tuple(groups[main:main + index])
    assert n - len(layout.llama) - len(layout.embedding) == reserve and 5 * reserve >= n
    assert set(layout.cpus("llama")).isdisjoint(layout.cpus("embedding"))


def test_unreadable_or_inconsistent_evidence_falls_back(host, monkeypatch):
    monkeypatch.setattr(cpu.resources, "_cgroup_limits", Mock(side_effect=OSError))
    assert host.select() is None
    host.main.unlink()
    assert host.select() is None


def test_preset_must_be_a_bounded_regular_file_at_a_known_path(host):
    relative = replace(host.config, embedding_preset=Path("embedding.ini"))
    assert cpu.select(relative, host.main, {}) is None
    original = host.embedding.read_bytes()
    host.embedding.write_bytes(original + b"\n#" + b" " * cpu._PRESET_LIMIT)
    assert host.select() is None
    host.embedding.unlink()
    assert host.select() is None
    host.embedding.mkdir()
    assert host.select() is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX pipes")
def test_fifo_and_symlink_are_rejected_before_open(host, monkeypatch):
    attempted = []

    def guarded(path, *args, **kwargs):
        if path == host.embedding:
            attempted.append(path)
            raise OSError
        return open(path, *args, **kwargs)

    monkeypatch.setattr(cpu, "open", guarded, raising=False)
    saved = host.embedding.rename(host.embedding.with_suffix(".saved"))
    host.embedding.symlink_to(saved)
    assert host.select() is None
    host.embedding.unlink()
    os.mkfifo(host.embedding)
    assert host.select() is None
    assert not attempted


def test_preset_replaced_during_check_disables_placement(host, monkeypatch):
    def replacing(path, *args, **kwargs):
        if path == host.embedding:
            path.rename(path.with_suffix(".old"))
            path.write_bytes(path.with_suffix(".old").read_bytes())
        return open(path, *args, **kwargs)

    monkeypatch.setattr(cpu, "open", replacing, raising=False)
    assert host.select() is None


def test_late_probe_cannot_change_the_launch_decision(host, monkeypatch):
    start, original = cpu.background_check, cpu._automatic
    release = threading.Event()
    pending = []

    def delayed(path, *, embedding=False):
        if embedding:
            assert release.wait(3)
        return original(path, embedding=embedding)

    def submit(check):
        pending.append(start(check))
        return pending[-1]

    monkeypatch.setattr(cpu, "background_check", submit)
    monkeypatch.setattr(cpu, "_automatic", delayed)
    environment = {"HOME": "/isolated"}
    try:
        manager = SimpleNamespace(cpu_partition=cpu.select(host.config, host.main, environment))
        assert not pending[0].done() and manager.cpu_partition is None
        assert cpu.allow_at_launch.call_args.args[0] is not environment
    finally:
        release.set()
        result = pending[0].result(timeout=3)
    assert isinstance(result, cpu.Partition)
    assert cpu.assigned(manager, "llama") == ()
