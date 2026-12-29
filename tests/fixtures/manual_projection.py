"""Checkpoint and retry state for incomplete document readings."""
from collections import Counter

import pytest

from tests.fixtures.manual_store import restart
from tests.fixtures.manual_worker import drain
from tests.fixtures.reasoning import _select
from tests.portable_materials import localize

from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary


_PAGE = b"0 g 10 15 20 25 re f 40 15 20 40 re f 70 15 20 55 re f BT /F1 6 Tf 55 4 Td (1) Tj ET"
_EXTRA = b"BT /F1 6 Tf 5 4 Td (Second page) Tj ET"


async def _resume(runner, ready, projector):
    runner.vision.identities["visual"] = projector
    _select(runner.vision, "low")
    runner = restart(runner)
    for _ in range(3):
        await drain(runner, ready)
    return runner


def _copy(repo, tmp_path, mode):
    from vastarmorai_service_manager.materials_sync import backup
    from vastarmorai_service_manager.materials_sync.repository import Repository

    copy = Repository(tmp_path / "新目录 测试.sqlite3")
    backup.export_database(repo.path, copy.path, version=repo.head().active if mode == "single" else None)
    localize(copy.path)
    copy.initialize(tmp_path / "unused")
    return copy


@pytest.fixture
def reads(service, monkeypatch):
    runner, _ = service
    _select(runner.vision, "low")
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 8)
    outcomes = {"blank": EmptyMaterial, "early": MissingSummary}
    counts = Counter()
    answer = worker.understand.understand

    async def read(client, slot, fragment, context):
        key = fragment["text"].strip()
        counts[key] += 1
        if issue := outcomes.get(key):
            raise issue()
        return await answer(client, slot, fragment, context)

    async def combine(client, slot, fragments):
        assert len(fragments) >= 2
        return "合并后的说明"

    monkeypatch.setattr(worker.understand, "understand", read)
    monkeypatch.setattr(worker.understand, "synthesize", combine)
    return counts, outcomes


async def _advance(service, count):
    runner, probe = service
    for _ in range(count):
        runner.retry_at = 0
        assert await runner.step(probe)
