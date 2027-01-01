"""Synthetic host/device trees, fake tool output and real, isolated pipe cancellation."""

import sys
import time
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vastarmorai_service_manager import cli
from vastarmorai_service_manager.config import load_config
from vastarmorai_service_manager.materials_sync import vision_resources as resources

ROOT = Path(__file__).resolve().parents[1]
BUILD = "version: 1.1.1-dev (build 13048, commit 612546c44)\nbuilt with compiler\n"
PCI = ("0000:c3:00.0", "0000:03:00.0")
HIP = f"71526333 71526333 {' '.join(PCI)}"
LISTING = """Available devices:
  ROCm1: Same model (100 MiB, 60 MiB free)
  ROCm0: Same model (100 MiB, 30 MiB free)
"""
FIT = "ROCm1 22 10 3\nROCm0 21 10 2\nHost 11 0 1\n"
MIB = 1024 * 1024


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value) + "\n", encoding="ascii")


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "sys", SimpleNamespace(platform="linux"))
    for key in ("GGML_CUDA_DEVICES", "GGML_BACKEND_PATH", "LLAMA_ARG_N_PARALLEL", "LLAMA_ARG_CTX_SIZE",
                "LLAMA_ARG_KV_UNIFIED", "LLAMA_ARG_KV_UNIFIED_PER_SLOT", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_FIT"):
        monkeypatch.delenv(key, raising=False)
    config = load_config(ROOT / "vastarmorai.json", validate_files=False)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("llama-server", "llama-fit-params", "libggml-hip.so"):
        (tools / name).touch()
    preset = tmp_path / "models.ini"
    preset.write_bytes((ROOT / "configure/SmartXH.ini").read_bytes())
    folder = tmp_path / "SmartXH"
    folder.mkdir()
    for index in (1, 2):
        (folder / f"SmartXH-UD-Q6_K_XL-{index:05d}-of-00002.gguf").write_bytes(b"GGUF")
    config = replace(config, executable=tools / "llama-server", preset=preset, models_root=tmp_path)

    class PciTree:
        def __truediv__(self, bus):
            # PCI addresses remain unchanged in HIP output and fingerprints.
            return tmp_path / "pci" / bus.replace(":", "-")

    monkeypatch.setattr(resources, "_PCI", PciTree())
    for index, bus in enumerate(PCI):
        card = resources._PCI / bus
        _put(card / "vendor", "0x1002")
        _put(card / "device", "0x7551")
        _put(card / "unique_id", index)
        _put(card / "mem_info_vram_total", 100 * MIB)
        _put(card / "mem_info_vram_used", (70 - index * 30) * MIB)
        _put(card / "amdgpu/module/version", "1.2.3")
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(card / "amdgpu"), str(card / "driver"))
        else:
            (card / "driver").symlink_to("amdgpu", target_is_directory=True)

    def run(argv, cancelled, *, backend=None):
        if cancelled():
            raise CancelledError
        if backend:
            assert backend == tools / "libggml-hip.so" and argv[-1] == "_vision_hip"
            return outputs["hip"]
        tool = Path(argv[0])
        assert tool.parent == tools
        if argv[1:] == ["--version"]:
            return outputs[tool.name]
        if argv[1:] == ["--list-devices"]:
            assert tool.name == "llama-server"
            return outputs["listing"]
        assert tool.name == "llama-fit-params"
        return outputs["fit"]

    outputs = {"llama-server": BUILD, "llama-fit-params": BUILD, "hip": HIP, "listing": LISTING, "fit": FIT}
    probe = Mock(side_effect=run)
    monkeypatch.setattr(resources, "_run", probe)
    return SimpleNamespace(config=config, outputs=outputs, probe=probe)


def _profile(system, **kwargs):
    return resources.profile(system.config, lambda: False, **kwargs)


def test_hardware_mapping_uses_hip_ordinal_and_keeps_fit_out_of_live_path(system):
    profile = _profile(system)
    assert profile.devices == ("ROCm0", "ROCm1") and profile.pci == PCI
    assert profile.reserve == (2048 * MIB, 2048 * MIB)
    assert profile.vram_total == (100 * MIB, 100 * MIB)
    assert profile.fit_mib == () and profile.ctx_size == 524288 and profile.parallel == 8 and profile.kv_unified
    assert all("llama-fit-params" not in a.args[0][0] for a in system.probe.call_args_list)
    estimate = _profile(system, estimate=True)
    assert estimate.fingerprint == profile.fingerprint
    assert estimate.fit_mib == (("ROCm0", 21, 10, 2), ("ROCm1", 22, 10, 3), ("Host", 11, 0, 1))
    argv = system.probe.call_args.args[0]
    assert argv[1:5] == ["--offline", "--fit-print", "on", "--model"]
    assert Path(argv[5]).is_absolute()
    assert argv[6:] == ["--device", "ROCm0,ROCm1", "--split-mode", "layer", "--n-gpu-layers", "all",
                        "--flash-attn", "on", "--ctx-size", "524288", "--parallel", "8",
                        "--batch-size", "2048", "--ubatch-size", "512"]


def test_managed_snapshot_and_overrides_bind_per_device_reserve(system, tmp_path):
    snapshot = tmp_path / "snapshot.ini"
    snapshot.write_text(system.config.render_preset(validate_files=False).replace("fit-target = 2048",
                                                                                 "fit-target = 3072/4096"))
    before = _profile(system, snapshot=snapshot)
    assert before.reserve == (3072 * MIB, 4096 * MIB)
    system.config.preset.write_text("[invalid]")
    assert _profile(system, snapshot=snapshot) == before
    arguments = system.config.raw["llamaServer"]["arguments"]
    arguments += ["--tags", "--fit-target=0"]
    assert _profile(system, snapshot=snapshot).reserve == before.reserve
    arguments += ["--fit-target", "5120"]
    after = _profile(system, snapshot=snapshot)
    assert after.reserve == (5120 * MIB,) * 2 and after.fingerprint != before.fingerprint
    arguments += ["-fitt", "256,512"]
    with pytest.raises(ValueError, match="重复"):
        _profile(system, snapshot=snapshot)
    del arguments[-4:-2]
    assert _profile(system, snapshot=snapshot).reserve == (256 * MIB, 512 * MIB)


def test_legacy_fixed_gpu_profile_stays_available(system):
    preset = system.config.preset
    preset.write_text(preset.read_text().replace("n-gpu-layers = auto", "n-gpu-layers = all")
                      .replace("fit = on", "fit = off").replace("fit-target = 2048", ""))
    assert _profile(system).reserve == (0, 0)


def test_auto_and_all_fit_profiles_have_distinct_grants_and_equal_reserves(system):
    preset = system.config.preset
    content = preset.read_text().replace("n-gpu-layers = all", "n-gpu-layers = auto")
    preset.write_text(content)
    auto = _profile(system)
    preset.write_text(content.replace("n-gpu-layers = auto", "n-gpu-layers = all"))
    all_layers = _profile(system)
    assert auto.reserve == all_layers.reserve == (2048 * MIB,) * 2
    assert auto.fingerprint != all_layers.fingerprint


@pytest.mark.parametrize("args", [["--fit-target=4096"], ["--fit-target"], ["--tags"],
                                  ["--unknown", "--fit-target", "0"], ["--device", "ROCm1"]])
def test_unverified_cli_boundaries_never_grant_capacity(system, args):
    system.config.raw["llamaServer"]["arguments"] += args
    with pytest.raises(ValueError):
        _profile(system)
    system.probe.assert_not_called()


@pytest.mark.parametrize("invalid", ["", "1024,", "/1024", "-1", "3.0", "1,2,3", "2//3", "2147483648"])
def test_ambiguous_fit_target_never_grants_capacity(invalid):
    with pytest.raises(ValueError):
        resources.fit_targets(invalid, 2)


def test_resident_allocation_uses_worker_identity_and_hip_order(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "_KFD", tmp_path)
    monkeypatch.setattr(resources.vision_model, "alive", lambda worker: worker == (5142, 331, 5))
    worker = (5142, 331, 5)
    folder = tmp_path / "proc/331"
    for device, slot, bytes_ in [(91, 3, 201), (60, 195, 105)]:
        node = tmp_path / f"topology/nodes/{device}"
        _put(node / "gpu_id", device)
        _put(node / "properties", f"domain 0\nlocation_id {slot << 8}")
        _put(folder / f"vram_{device}", bytes_)
    assert resources.allocation(worker, PCI) == (105, 201)
    with pytest.raises(ValueError):
        resources.allocation(worker, PCI[:1])
    with pytest.raises(ValueError):
        resources.allocation((5142, 331, 6), PCI)
    (folder / "vram_91").unlink()
    with pytest.raises(ValueError):
        resources.allocation(worker, PCI)


def test_fingerprint_rejects_reordering_but_allows_isolated_runtime_paths(system):
    before = _profile(system)
    system.config.raw["llamaServer"].update(preferredPort=60999)
    system.config.raw["llamaServer"]["arguments"] += ["--log-file", "temporary", "--api-key", "ignored"]
    system.config = replace(system.config, models_root=system.config.models_root / "alternate")
    assert _profile(system) == before
    system.outputs["hip"] = f"71526333 71526333 {PCI[1]} {PCI[0]}"
    assert _profile(system).fingerprint != before.fingerprint
    system.outputs["hip"] = HIP
    system.outputs["llama-server"] = BUILD.replace("13048", "13049")
    assert _profile(system).fingerprint != before.fingerprint
    system.outputs["llama-server"] = BUILD
    system.config.preset.write_text(system.config.preset.read_text().replace("parallel = 8", "parallel = 4"))
    assert _profile(system).fingerprint != before.fingerprint


@pytest.mark.parametrize(("key", "bad"), [
    ("hip", HIP.replace(PCI[1], PCI[0])), ("hip", HIP.replace(PCI[1], "../../outside")),
    ("hip", HIP.replace(PCI[1], "")), ("hip", "0 0 " + PCI[0]), ("hip", HIP.replace("c3:00", "c3:ff")),
    ("listing", LISTING.replace("ROCm1", "ROCm0")), ("listing", LISTING.replace("30 MiB", "999 MiB")),
    ("listing", LISTING.replace("100 MiB", "99 MiB")), ("listing", LISTING.replace("ROCm1", "GPU1")),
    ("llama-server", "unknown"), ("llama-server", BUILD * 2),
])
def test_ambiguous_card_mapping_or_build_rejected(system, key, bad):
    system.outputs[key] = bad
    with pytest.raises(ValueError):
        _profile(system)


@pytest.mark.parametrize("bad", ["", FIT + "Host 1 2 3", FIT.replace("ROCm0", "ROCm1"),
                                  FIT.replace("Host 11", "Host -11"), FIT.replace("Host 11", "Host 12 11"),
                                  FIT.replace("ROCm1", "unknown"), FIT + "-ngl 1 -c 4096"])
def test_estimate_rejects_untrusted_output_without_executing_it(system, bad):
    system.outputs["fit"] = bad
    assert _profile(system, estimate=True).fit_mib == ()
    assert system.probe.call_count == 5


def test_estimate_requires_same_build_and_cancellable_probe(system, monkeypatch):
    system.outputs["llama-fit-params"] = BUILD.replace("612546c44", "abcdef123")
    assert _profile(system, estimate=True).fit_mib == ()
    assert system.probe.call_args.args[0][-1] == "--version"
    with pytest.raises(CancelledError):
        resources.profile(system.config, lambda: True)
    monkeypatch.setenv("GGML_CUDA_DEVICES", "3")
    with pytest.raises(ValueError, match="虚拟"):
        _profile(system)


@pytest.mark.parametrize("change", ["parallel = 0", "parallel = 8\nparallel = 4", "parallel = 4 --unsafe",
                                     "parallel = 8\nnp = 5"])
def test_ambiguous_pool_never_reaches_native_tool(system, change):
    preset = system.config.preset
    preset.write_text(preset.read_text().replace("parallel = 8", change))
    with pytest.raises(ValueError):
        _profile(system, estimate=True)
    system.probe.assert_not_called()


@pytest.fixture
def host(system, tmp_path, monkeypatch):
    profile = _profile(system)
    cpu = tmp_path / "cpu"
    root = tmp_path / "cgroup"
    monkeypatch.setattr(resources, "_CPU", cpu)
    resources._siblings.cache_clear()
    monkeypatch.setattr(resources, "_CGROUP", root)
    monkeypatch.setattr(resources, "_MEMBERSHIP", tmp_path / "self")
    _put(tmp_path / "self", "0::/parent/app")
    _put(root / "cgroup.controllers", "cpu memory")
    parent, child = root / "parent", root / "parent/app"
    for group in parent, child:
        _put(group / "memory.max", "max")
        _put(group / "memory.high", "max")
        _put(group / "cpu.max", "max 100000")
    for i, siblings in enumerate(("0,2", "1,3", "0,2", "1,3")):
        _put(cpu / f"cpu{i}/topology/thread_siblings_list", siblings)
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=900))
    ticks = [SimpleNamespace(user=0.0, system=0, nice=0, irq=0, softirq=0, steal=0, iowait=0)
             for _ in range(4)]
    monkeypatch.setattr(resources.psutil, "cpu_times", lambda *, percpu: ticks)
    now = iter(range(0, 10**10, 250_000_000))
    monkeypatch.setattr(resources, "time", SimpleNamespace(monotonic_ns=lambda: next(now)))
    yield SimpleNamespace(sampler=resources.Sampler(profile), parent=parent, child=child, ticks=ticks)
    resources._siblings.cache_clear()


def test_sampling_applies_parent_and_child_bounds_even_when_affinity_hides_smt_load(host):
    _put(host.parent / "memory.max", 1024)
    _put(host.parent / "memory.current", 512)
    _put(host.child / "memory.high", 600)
    _put(host.child / "memory.current", 100)
    _put(host.parent / "cpu.max", "150000 100000")
    _put(host.parent / "cpu.stat", "usage_usec 200000\nnr_periods 34")
    first = host.sampler.sample()
    assert first.cpu_cores == 1.5 and first.cpu_free == 0
    assert first.ram_free == 500 and first.vram_free == (30 * MIB, 60 * MIB)
    _put(host.parent / "cpu.stat", "usage_usec 450000")
    _put(host.child / "memory.current", 700)
    _put(resources._PCI / PCI[1] / "mem_info_vram_used", 80 * MIB)
    second = host.sampler.sample()
    assert second.cpu_free == 0.5 and second.ram_free == 0 and second.vram_free == (30 * MIB, 20 * MIB)
    host.ticks[0].user += 0.1
    host.ticks[2].user += 0.15
    host.ticks[3].user += 0.05
    assert host.sampler.sample().cpu_free == pytest.approx(0.8)


def test_worker_mask_counts_both_siblings_separately_from_host_room(host, monkeypatch):
    allowed = {0, 1, 2, 3}
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda pid: allowed, raising=False)
    sampler = resources.Sampler(host.sampler.profile, cpus=(0, 2))
    first = sampler.sample()
    assert first.pool_cores == 1 and not first.pool_free
    host.ticks[0].user += .125
    host.ticks[2].user += .125
    hot = sampler.sample()
    assert hot.cpu_free == 1 and not hot.pool_free and not hot.pool_room(1)
    host.ticks[1].user += .25
    idle = sampler.sample()
    assert idle.pool_free == idle.cpu_free == 1 and idle.pool_room(1)
    assert not resources.cpu_room(idle, 1)
    allowed.remove(2)
    with pytest.raises(resources.DeviceChanged):
        sampler.sample()


def test_mixed_smt_masks_count_each_complete_physical_core_once(host, monkeypatch):
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda _: set(range(4)), raising=False)
    for i, key in enumerate(("0,2", "1", "0,2", "3")):
        _put(resources._CPU / f"cpu{i}/topology/thread_siblings_list", key)
    sampler = resources.Sampler(host.sampler.profile, cpus=(0, 1, 2))
    assert sampler.sample().pool_cores == 2
    assert sampler.sample().pool_free == 2
    with pytest.raises(resources.DeviceChanged):
        resources.Sampler(host.sampler.profile, cpus=(0, 1)).sample()


@pytest.mark.parametrize("cores", [1, 2, 3, 7, 12])
def test_small_idle_pool_can_attempt_one_job_but_cannot_overcommit(cores):
    sample = resources.Sample(1, (), 0, 8, 7, pool_cores=cores, pool_free=.75 * cores)
    assert sample.pool_room(cores + 1, idle_singleton=True)
    assert not sample.pool_room(cores + 1)
    assert not resources.Sample(1, (), 0, 8, 7, pool_cores=cores,
                                pool_free=.75 * cores - .01).pool_room(cores + 1, idle_singleton=True)


def test_namespace_root_may_be_a_limited_cgroup(host):
    root = resources._CGROUP
    _put(resources._MEMBERSHIP, "0::/")
    _put(root / "memory.max", 800)
    _put(root / "memory.high", "max")
    _put(root / "memory.current", 600)
    _put(root / "cpu.max", "50000 100000")
    _put(root / "cpu.stat", "usage_usec 100")
    assert host.sampler.sample().ram_free == 200
    assert host.sampler.sample().cpu_free == 0.5


@pytest.mark.parametrize("bad", ["used", "total", "identity", "membership", "cpu", "memory"])
def test_bad_samples_invalidate_cpu_baseline_without_reusing_values(host, bad):
    host.sampler.sample()
    assert host.sampler.sample().cpu_free == 2
    path, value = {
        "used": (resources._PCI / PCI[0] / "mem_info_vram_used", 101 * MIB),
        "total": (resources._PCI / PCI[0] / "mem_info_vram_total", 99 * MIB),
        "identity": (resources._PCI / PCI[0] / "unique_id", 88),
        "membership": (resources._MEMBERSHIP, "0::/../outside"),
        "cpu": (host.child / "cpu.max", "1000 0"),
        "memory": (host.parent / "memory.max", "-999"),
    }[bad]
    saved = path.read_bytes()
    _put(path, value)
    with pytest.raises(ValueError):
        host.sampler.sample()
    path.write_bytes(saved)
    assert host.sampler.sample().cpu_free == 0


def test_private_role_rejects_missing_backend_and_unknown_arguments(monkeypatch):
    monkeypatch.delenv("_VASTARMORAI_HIP_BACKEND", raising=False)
    assert cli.main(["_vision_hip"]) == 1
    assert cli.main(["_vision_hip", "unexpected"]) != 0


@pytest.mark.skipif(sys.platform != "linux", reason="The isolated HIP probe is Linux only")
def test_probe_bounded_cancelled_and_private(monkeypatch, tmp_path):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,0")
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "999")
    monkeypatch.setenv("VASTARMORAI_KNOWLEDGE_PEER", "private")
    monkeypatch.setattr(resources.tempfile, "tempdir", str(tmp_path))
    argv = [sys.executable, "-I", "-B", "-c"]
    output = resources._run(argv + [
        "import os; print(os.environ['ROCR_VISIBLE_DEVICES'], 'LLAMA_ARG_CTX_SIZE' in os.environ, "
        "'VASTARMORAI_KNOWLEDGE_PEER' in os.environ, os.environ['LLAMA_CACHE'])"
    ], lambda: False)
    visibility, tuning, peer, work = output.strip().split(maxsplit=3)
    assert (visibility, tuning, peer) == ("1,0", "False", "False")
    assert Path(work).parent == tmp_path and not Path(work).exists()
    with pytest.raises(ValueError, match="超限"):
        resources._run(argv + ["print('A' * 70000)"], lambda: False)
    abort = Mock(side_effect=[False, True])
    slow = argv + ["import time; time.sleep(30)"]
    with pytest.raises(CancelledError):
        resources._run(slow, abort)
    monkeypatch.setattr(resources, "_TIMEOUT", .15)
    start = time.monotonic()
    with pytest.raises(ValueError, match="超时"):
        resources._run(slow, lambda: False)
    assert time.monotonic() - start < 3 and not list(tmp_path.iterdir())


def test_only_worker_load_already_counted_by_physical_cores_is_reusable(host, monkeypatch):
    usage = iter([0, .4, .5])
    monkeypatch.setattr(host.sampler, "_usage", lambda: resources.WorkerUsage((), 0, next(usage)))
    assert host.sampler.sample().worker_cores == 0
    host.ticks[0].user += .25
    host.ticks[2].user += .20
    host.ticks[1].user += .10
    snapshot = host.sampler.sample()
    assert snapshot.cpu_free == pytest.approx(.6)
    assert snapshot.worker_cores == pytest.approx(.8)  # 1.6 logical cores minus .8 SMT overlap.
    _put(host.child / "cpu.max", "100000 100000")
    _put(host.child / "cpu.stat", "usage_usec 500000")
    assert host.sampler.sample().worker_cores == 0
