"""One virtual drain clock, even across stalled workers and unrelated cleanup failures."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vastarmorai_service_manager import lifecycle_gate, processes, state, supervisor_shutdown
from vastarmorai_service_manager.admin_listener import AdminListener
from vastarmorai_service_manager.analytics_sampler import UsageSampler
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.materials_sync.vision import VisionRuntime
from vastarmorai_service_manager.request_gate import Preparation, Writes
from vastarmorai_service_manager.supervisor import Supervisor


@pytest.fixture
def manager(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    raw = json.loads((root / "vastarmorai.json").read_bytes())
    config = SimpleNamespace(path=state.default_config_path(), log_dir=state.paths().state / "logs", raw=raw)
    manager = Supervisor(config)
    manager.preparation = Preparation(manager.directory, Writes(manager.run_id), manager.root / "maintenance-response.json")
    manager.log = Mock()
    monkeypatch.setattr(lifecycle_gate, "maintenance_pending", lambda: False)
    return manager


@pytest.mark.parametrize("maintenance", [False, True])
@pytest.mark.parametrize("stalled", [False, True])
def test_all_worker_and_gateway_waits_share_one_deadline(manager, monkeypatch, maintenance, stalled):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(supervisor_shutdown, "time", SimpleNamespace(monotonic=lambda: clock.now))
    waits = []

    class Worker:
        ident = 1

        def __init__(self, name, cost):
            self.name = name
            self.cost = cost

        def is_alive(self):
            return self.cost > 0

        def join(self, timeout):
            waits.append((self.name, timeout))
            elapsed = min(self.cost, timeout)
            self.cost -= elapsed
            clock.now += elapsed

    scheduler = manager.materials_sync = Scheduler(Mock(), Mock(), dict, logging.getLogger(__name__))
    scheduler.vision = VisionRuntime(manager, scheduler)
    scheduler.vision._worker = Worker("vision", 90 if stalled else 3)
    scheduler.embedding._worker = Worker("embedding", 4)
    scheduler._timer, scheduler._worker = Worker("timer", 1), Worker("update", 2)

    def flush(deadline):
        assert deadline == 120
        assert all(worker._stop.is_set() for worker in (scheduler, scheduler.vision, scheduler.embedding))
        clock.now += 2

    manager.resources = SimpleNamespace(stop=flush)
    manager.admin = AdminListener(Mock(), Mock())
    manager.admin.thread = Worker("admin", 6)
    manager.sampler = UsageSampler(Mock(), "http://127.0.0.1", manager.runtime["supervisor"], manager.run_id)
    manager.sampler.thread = Worker("sampler", 1)

    def drain(timeout):
        waits.append(("gateway", timeout))
        clock.now += min(timeout, 1)
        reply = manager.gateway_commit or {"runId": manager.run_id, "interruptedTasks": 0}
        state.write_json(manager.directory / "gateway.closed", reply)
        return 0

    manager.children = [SimpleNamespace(record={"name": "gateway"}, process=SimpleNamespace(wait=drain),
                                        join_output=Mock(), threads=[])]
    if maintenance:
        assert manager.preparation.writes.drain()
        manager.gateway_commit = {"runId": manager.run_id, "token": "b" * 32}
    assert manager.shutdown() is not stalled
    assert manager.preparation.writes.closed and manager.preparation.writes.stopping is not maintenance
    assert manager.admin.server.force_exit and manager.sampler.stopping.is_set()
    manager.admin.listener.close.assert_called_once()
    manager.children[0].join_output.assert_called_once()
    assert clock.now == 120
    if stalled:
        assert waits[0] == ("vision", 18) and all(wait == 0 for _, wait in waits[1:])
        assert {name for name, _ in waits} == {"vision", "embedding", "timer", "update", "admin", "gateway", "sampler"}
        failure = manager.runtime["cleanupError"]
        assert all(word in failure for word in ("视觉", "索引", "timer", "update", "统计采集器", "管理服务线程"))
    else:
        assert waits == [("vision", 18), ("embedding", 15), ("timer", 11), ("update", 10),
                         ("admin", 5), ("admin", 2), ("gateway", 2), ("sampler", 1)]


def test_timed_out_submit_lock_never_extends_drain():
    service = Scheduler(Mock(), Mock(), dict, logging.getLogger(__name__))
    service._lock = Mock()
    service._lock.acquire.return_value = False
    with pytest.raises(RuntimeError, match="接纳未结束"):
        service.stop(deadline=0)
    service._lock.acquire.assert_called_once_with(timeout=0)
    service._lock.release.assert_not_called()
    assert service._stop.is_set() and service.embedding._stop.is_set()


def test_failed_monitor_listener_and_child_do_not_block_other_cleanup(manager, monkeypatch):
    manager.resources = Mock()
    manager.resources.stop.side_effect = RuntimeError("writer")
    manager.materials_sync = Mock()
    manager.sampler = Mock()
    manager.admin_reservation = Mock()
    manager.admin_reservation.close.side_effect = OSError("listener")
    released = manager.gateway_reservation = Mock()
    manager.persist = Mock()
    manager.runtime["processes"] = {name: {"name": name} for name in ("llama", "materials")}
    manager.children = [SimpleNamespace(record=record, threads=[], join_output=Mock())
                        for record in manager.runtime["processes"].values()]
    manager.children[0].join_output.side_effect = OSError("stdout")
    terminate = Mock(side_effect=[OSError("process"), True])
    monkeypatch.setattr(processes, "terminate_owned", terminate)
    monkeypatch.setattr(processes, "all_alive", lambda record: [])
    assert not manager.shutdown()
    assert manager.preparation.writes.closed
    assert [call.args[0]["name"] for call in terminate.call_args_list] == ["materials", "llama"]
    manager.materials_sync.stop.assert_called_once()
    manager.sampler.stop.assert_called_once()
    manager.sampler.confirm_stopped.assert_called_once()
    released.close.assert_called_once()
    manager.children[-1].join_output.assert_called_once()
    assert all(word in manager.runtime["cleanupError"] for word in ("writer", "listener", "process", "stdout"))
