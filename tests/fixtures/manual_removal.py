"""A managed catalog for deletion, replacement and compensation."""
import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import publisher, runtime
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.scheduler import Scheduler
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def service(repo, monkeypatch):
    path = repo.path.with_name("配置 文件.json")
    state.write_json(path, state.read_json(Path(__file__).resolve().parents[2] / "vastarmorai.json"))
    scheduler = Scheduler(repo, None, lambda: {}, logging.getLogger("removal"))
    scheduler._writes = Writes()
    scheduler.intake = Intake(repo)
    scheduler.set_available(True)
    manager = SimpleNamespace(
        config=SimpleNamespace(path=path), run_id="test", route_generation=1, stop_event=Event(),
        preparation=SimpleNamespace(writes=scheduler._writes), materials_sync=scheduler,
        store=SimpleNamespace(_locked=nullcontext),
    )
    monkeypatch.setattr(runtime, "_readers", lambda manager: ("reader",))
    scheduler.publisher = publisher.Publisher(repo, partial(runtime.publication_command, manager))
    monkeypatch.setattr(scheduler.publisher, "_wait", lambda *a, **kw: None)
    yield scheduler
    scheduler.stop()
    assert not scheduler._writes.materials_busy and not scheduler._writes.active


def _body(repo, *, dataset="第一组", uid=None):
    target = {"scope": "entry", "id": uid} if uid else {"scope": "dataset"}
    return {**target, "dataset": dataset, "revision": repo.head().revision}
