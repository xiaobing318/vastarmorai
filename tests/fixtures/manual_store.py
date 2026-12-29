"""Seeded repositories, version activation and resumable manual batches."""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.evidence_fixtures import reviewed
from tests.portable_materials import localize

from vastarmorai_service_manager.materials_sync import backup, knowledge_store as store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_worker import KnowledgeWorker
from vastarmorai_service_manager.materials_sync.repository import Repository


_KEY = "Products/sample.md"
_DOC = """+++
title = "样例"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 样例

- 产品编号：AH-TEST
"""
_ID = "1" * 32
_OTHER = "2" * 32
_PATH = f"Knowledge/{_ID}.md"


@pytest.fixture
def repo():
    with TemporaryDirectory() as folder:
        base = Path(folder)
        seed = base / "seed"
        (seed / _KEY).parent.mkdir(parents=True)
        (seed / _KEY).write_text(_DOC, encoding="utf-8")
        repository = Repository(base / "user/materials.sqlite3")
        repository.initialize(seed)
        yield repository


def _request(repo, *, identifier=_ID, dataset="第一组", data=b"original", fact="核准事实"):
    current = next((r for r in store.list_entries(repo) if r["id"] == identifier), {})
    return {"id": identifier, "dataset": dataset, "name": "https://www.vastarmor.com.cn/vga/",
            "data": data, "digest": sha256(data).hexdigest(), "related": {"../image.png": b"picture"},
            "expected": current.get("digest", ""), "baseRevision": repo.head().revision,
            "expectedStamp": current.get("stamp", ""), "model": "test", "state": "ready",
            "fragments": [{"location": "第一段", "text": "网页", "facts": [fact, "保留"], "approved": [fact],
                           "pending": ["建议"], "summary": "理解副本"}]}


class _Publisher:
    def __init__(self, repo, fail=False):
        self.repo = repo
        self.fail = fail

    def capture(self):
        return self.repo.head()

    def publish(self, targets, parent, version, cancelled, *, task, report, activation=nullcontext):
        assert targets.active == parent == self.repo.head().active
        assert version == self.repo.head().pending
        if not self.repo.snapshot(version).knowledge and activation is nullcontext:
            staged = [source["knowledge"] for source in self.repo.sources(version).values()
                      if source.get("sourceKind") == "manual"]
            assert staged and all(item["state"] in ("pending", "skipped") for item in staged)
        if self.fail:
            raise CancelledError
        with activation() as receipt:
            self.repo.activate(version, parent, task=task, report=report, max_versions=5, receipt=receipt)


def _publish(repo, *items, fail=False):
    items = [deepcopy(item) for item in items]
    for item in items:
        parts = item["fragments"]
        if parts and all("proofs" not in p and "candidates" not in p for p in parts):
            reviewed(item)
    return store.publish(repo, _Publisher(repo, fail), items, lambda: False)


def _withdraw(repo):
    return store.withdraw(repo, _Publisher(repo), _ID, repo.head().revision, lambda: False)


async def _interrupt(worker, probe, monkeypatch):
    publisher = worker.scheduler.publisher
    publish = publisher.publish

    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(publisher, "publish", interrupted)
        with pytest.raises(CancelledError):
            await worker.step(probe)


def cancel(queue, uid, action="cancel"):
    queue.cancel_batch(uid, queue.batch_status(uid)[0]["revision"], action)


def restart(worker):
    worker.scheduler.intake = Intake(worker.repository)
    return KnowledgeWorker(worker.vision)


def _migrate(repo, folder, *, version=None):
    folder.mkdir()
    target = Repository(folder / "materials.sqlite3")
    backup.export_database(repo.path, target.path, version=version)
    localize(target.path)
    target.initialize(folder / "unused")
    assert target.head().uuid != repo.head().uuid and not Intake(target).path.exists()
    assert not target.knowledge_receipts()
    return target
