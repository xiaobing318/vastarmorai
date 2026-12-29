"""Official understanding, retry and model replacement."""
import pytest

from tests.fixtures.reasoning import _select

from vastarmorai_service_manager.materials_sync import official_understanding as official
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


class Publisher:
    def __init__(self, repository):
        self.repository = repository

    def capture(self):
        return self.repository.head()

    def publish(self, targets, parent, version, cancelled, *, task, report):
        assert not cancelled()
        assert targets.active == parent == self.repository.head().active
        self.repository.activate(version, parent, max_versions=5)


@pytest.fixture
def worker(service):
    manual, probe = service
    manual.scheduler.publisher = Publisher(manual.repository)
    return official.OfficialWorker(manual.vision), probe


async def drain(engine, probe):
    for _ in range(15):
        engine.retry = 0
        if not await engine.step(probe):
            return
    pytest.fail("官网理解未按期停止")


def restart(engine):
    engine.scheduler.intake = Intake(engine.repository)
    return official.OfficialWorker(engine.vision)


def _switch(engine, projector):
    engine.vision.identities["visual"] = projector
    _select(engine.vision, "low")
    return restart(engine)


def _draft(engine, key):
    with engine.queue._db() as db:
        row = db.execute("SELECT data FROM official_drafts WHERE path=?", (key,)).fetchone()
    return official._restore(row[0]) if row else {}
