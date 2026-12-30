"""Offline guardrails for the isolated ROCm matrix."""
from contextlib import suppress
import os
import sys
from types import SimpleNamespace

import psutil
import pytest

from tests import model_matrix as matrix


@pytest.mark.parametrize(("requested", "reported"), [("all", "66/66"), ("50", "50/66"), ("auto", "61/66")])
def test_attest_actual_layers(requested, reported):
    matrix.verify_primary_layers(reported, requested)


@pytest.mark.parametrize(("requested", "reported"), [
    ("all", "65/66"), ("all", "0/0"), ("50", "49/66"), ("50", "51/66"), ("auto", "67/66"),
])
def test_refuse_incomplete_or_invalid_offload(requested, reported):
    with pytest.raises(ValueError):
        matrix.verify_primary_layers(reported, requested)


@pytest.mark.parametrize("case", ["T11", "T12", "T13", "T15-recovery"])
def test_required_gpu_case_rejects_cpu_fallback(case, tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ValueError("显存不足")

    monkeypatch.setattr(matrix.embedding_placement, "choose_device", unavailable)
    with pytest.raises(ValueError, match=f"{case}.*显存不足"):
        matrix.choose(None, None, tmp_path, case)


@pytest.mark.parametrize("case", ["T03", "T05", "T08", "T10", "T16"])
def test_dual_gpu_case_preserves_cpu_fallback_diagnostic(case, tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ValueError("显存不足")

    monkeypatch.setattr(matrix.embedding_placement, "choose_device", unavailable)
    assert matrix.choose(None, None, tmp_path, case) == (None, "显存不足")
    matrix.verify_embedding_layers(case, "0/37", "CPU", None)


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
    meter = SimpleNamespace(owners={})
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
