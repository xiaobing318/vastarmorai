"""Offline guardrails for the isolated ROCm matrix."""
from contextlib import suppress
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from tests import model_matrix as matrix


@pytest.mark.parametrize(("requested", "reported"), [("all", "66/66"), ("50", "50/66"), ("auto", "61/66")])
def test_attest_actual_layers(requested, reported):
    matrix.verify_primary_layers(reported, requested)


@pytest.mark.parametrize(("requested", "reported"), [
    ("all", "65/66"), ("all", "0/0"), ("50", "49/66"), ("50", "51/66"), ("auto", "67/66"), ("auto", "0/66"),
])
def test_refuse_incomplete_or_invalid_offload(requested, reported):
    with pytest.raises(ValueError):
        matrix.verify_primary_layers(reported, requested)


@pytest.mark.parametrize("case", ["T03", "T05", "T08", "T10", "T11", "T12", "T15-recovery", "T16"])
def test_required_gpu_case_rejects_cpu_fallback(case, tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ValueError("显存不足")

    monkeypatch.setattr(matrix.embedding_placement, "choose_device", unavailable)
    with pytest.raises(ValueError, match=f"{case}.*显存不足"):
        matrix.choose(None, None, tmp_path, case)


def test_reject_missed_full_fit_and_uncontrolled_partial_case():
    partial = SimpleNamespace(layers=25, projector=None)
    with pytest.raises(ValueError, match="独立复算"):
        matrix.verify_embedding_layers("T03", "25/37", "CPU", partial, full_possible=True)
    matrix.verify_embedding_layers("T13", "25/37", "CPU", partial)
    with pytest.raises(matrix.NoPartialFit):
        matrix.verify_embedding_layers("T13", "37/37", "CPU", SimpleNamespace(layers=-1, projector=None))
    with pytest.raises(ValueError):
        matrix.verify_embedding_layers("T08", "0/37", "CPU", None)


def test_per_card_reserve_and_short_stages(monkeypatch):
    targets = (2048, 3072)
    readings = iter([(2048, 3072), (2090, 3072), (2050, 3071), (2090, 3120)])
    monkeypatch.setattr(matrix.vision_resources, "kfd_buses", lambda: {})
    meter = matrix.Meter(("a", "b"), targets)
    monkeypatch.setattr(meter, "_read_free", lambda: next(readings))
    meter.stage("warm")
    assert matrix.meets_target(meter.stages, targets)
    meter.stage("run")
    assert meter.stages["warm"] == [2050, 3071]
    assert not matrix.meets_target(meter.stages, targets)
    assert not matrix.meets_target({}, targets)
    with pytest.raises(ValueError):
        matrix.meets_target({"warm": [2048]}, targets)


def test_synchronous_free_read_cannot_hide_a_shortfall(monkeypatch):
    monkeypatch.setattr(matrix.vision_resources, "kfd_buses", lambda: {})
    meter = matrix.Meter(("a", "b"), (2048, 3072))
    values = [(2200, 3200), (2200, 3071), (2200, 3200)]
    monkeypatch.setattr(meter, "_read_free", Mock(side_effect=values))
    meter.sample()
    assert meter.free() == values[1]
    meter.sample()
    assert not matrix.meets_target(meter.stages, meter.targets)


@pytest.mark.parametrize("error", [ValueError("估算超时"), ValueError("主模型空闲显存低于预留"),
                                   matrix.embedding_placement.NoOffload("没有可安全卸载的嵌入层")])
def test_only_no_offload_is_retryable_during_selection(tmp_path, monkeypatch, error):
    monkeypatch.setattr(matrix.embedding_placement, "choose_device", Mock(side_effect=error))
    kind = matrix.NoPartialFit if isinstance(error, matrix.embedding_placement.NoOffload) else ValueError
    with pytest.raises(kind, match=str(error)):
        matrix.choose(None, None, tmp_path, "T13")


def test_rendered_device_order_and_cpu_request_must_match_plan():
    plan = dict(device="ROCm1,ROCm0", **{"tensor-split": "2,1", "split-mode": "layer", "fit": "off",
                "n-gpu-layers": "all", "mmproj-device": "none", "mmproj-offload": "false",
                "kv-offload": "true", "op-offload": "true"})
    placement = SimpleNamespace(ini_options=lambda: plan)
    matrix.verify_plan("gpu", placement, plan, {})
    with pytest.raises(ValueError, match="计划"):
        matrix.verify_plan("gpu", placement, dict(plan, device="ROCm0,ROCm1"), {})
    with pytest.raises(ValueError, match="显式 CPU"):
        matrix.verify_plan("cpu", placement, plan, {})


def test_actual_worker_identity_and_physical_target_order(monkeypatch):
    process = Mock()
    process.create_time.return_value = 12.
    process.cmdline.return_value = ["llama-server", "--fit-target", "9404,8052"]
    monkeypatch.setattr(matrix.psutil, "Process", lambda pid: process)
    matrix.verify_worker((5000, 95, 12.), {"fit-target": "9404,8052"})
    with pytest.raises(ValueError, match="fit-target"):
        matrix.verify_worker((5000, 95, 12.), {"fit-target": "8052,9404"})
    with pytest.raises(ValueError, match="已更换"):
        matrix.verify_worker((5000, 95, 13.), {"fit-target": "9404,8052"})


def test_buffers_must_belong_to_positive_split_and_projector_must_allocate():
    partial = SimpleNamespace(devices=("ROCm1", "ROCm0"), split=(1, 0))
    matrix.verify_allocation([("ROCm1", "10")], "ROCm0", (12, 44), partial)
    for buffers, usage in [([], (12, 44)), ([("ROCm0", "10")], (12, 0)),
                           ([("ROCm1", "10")], (0, 44)), ([("ROCm1", "0")], (12, 44))]:
        with pytest.raises(ValueError):
            matrix.verify_allocation(buffers, "ROCm0", usage, partial)


def test_single_fault_case_measures_baseline_and_real_partial_first(monkeypatch):
    cards = ("a", "b")
    failed = matrix.NoPartialFit("no partial")
    failed.free = (8000, 7100)
    group = Mock(side_effect=[(cards, (4000, 7000)), failed, None])
    monkeypatch.setattr(matrix, "group", group)
    tests = [("T15", matrix.QWEN, "gpu")]
    matrix.run_group(None, "0,1", None, tests)
    assert group.call_args_list[0].args[2:] == (None, [])
    for call, target in zip(group.call_args_list[1:], ("2048,3928", "4928,4028"), strict=True):
        assert call.args[2:] == (target, [("T13", matrix.QWEN, "gpu"), *tests], cards)


def test_limit_drift_retry_and_never_retry_a_failed_margin(monkeypatch):
    cards = ("0000:e3:00.0", "0000:c3:00.0")
    group = Mock(side_effect=matrix.DriftError(cards))
    monkeypatch.setattr(matrix, "group", group)
    tests = [("T03", matrix.QWEN, "gpu")]
    with pytest.raises(matrix.DriftError):
        matrix.run_group(None, "0,1", None, tests)
    assert group.call_count == 2
    group.assert_called_with(None, "0,1", None, tests, cards)
    group.reset_mock()
    group.side_effect = RuntimeError("margin")
    with pytest.raises(RuntimeError, match="margin"):
        matrix.run_group(None, "0,1", None, tests)
    assert group.call_count == 1


@pytest.mark.parametrize("case", ["T14", "T15"])
def test_fault_cases_require_a_real_injection(case, tmp_path, monkeypatch):
    monkeypatch.setattr(matrix.embedding_placement, "choose_device", Mock(side_effect=ValueError("unrelated")))
    with pytest.raises(ValueError, match="未复现"):
        matrix.choose(None, None, tmp_path, case)


@pytest.mark.parametrize(("case", "requested", "reported", "projector"), [
    ("T11", 35, "35/37", None), ("T12", -1, "25/25", "ROCm0"),
])
def test_embedding_gpu_requires_positive_actual_layers(case, requested, reported, projector):
    placement = SimpleNamespace(layers=requested, projector=projector)
    matrix.verify_embedding_layers(case, reported, projector or "CPU", placement)
    for layers in ("0/37", "0/0", "36/35"):
        with pytest.raises(ValueError, match=case):
            matrix.verify_embedding_layers(case, layers, projector or "CPU", placement)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux process group")
def test_failed_preload_reaps_worker_even_if_router_already_exited(tmp_path, monkeypatch):
    # Simulate a worker that never announces a port and ignores graceful shutdown.
    script = """
import os, signal, time
from pathlib import Path
if os.fork() == 0:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path("worker.pid").write_text(str(os.getpid()))
    time.sleep(15)
else:
    while not Path("worker.pid").exists():
        time.sleep(.01)
"""
    key = tmp_path / "key"
    key.write_text("local-test")
    meter = SimpleNamespace(owners={}, lock=threading.Lock())
    worker = None

    def failed_preload(router, *_):
        nonlocal worker
        assert router.wait(timeout=5) == 0
        worker = psutil.Process(int((tmp_path / "worker.pid").read_text()))
        assert os.getpgid(worker.pid) == router.pid
        raise RuntimeError("failed before publish")

    monkeypatch.setattr(matrix, "wait_ready", failed_preload)
    argv = [sys.executable, "-B", "-c", script, "--port", str(matrix.port_number())]
    try:
        with pytest.raises(RuntimeError, match="failed before publish"):
            with matrix.server(tmp_path, "dummy", argv, key, meter, tmp_path / "cache"):
                pytest.fail("unexpected readiness")
        assert not meter.owners
        assert worker is not None
        worker.wait(timeout=2)
    finally:
        if worker is not None:
            with suppress(psutil.NoSuchProcess):
                worker.kill()
                worker.wait(timeout=2)
