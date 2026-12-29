"""Review of candidate previews under a controlled model runtime."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.fixtures.vision import _runtime

from vastarmorai_service_manager import materials_sync
from vastarmorai_service_manager.materials_sync import preview_raster, public_review


@pytest.fixture
def audit(monkeypatch):
    qt = pytest.importorskip("PySide6.QtGui")
    image = qt.QImage(1450, 1024, qt.QImage.Format.Format_RGB32)
    image.fill(qt.QColor("white"))
    image.setPixelColor(1449, 1023, qt.QColor("red"))
    load = Mock(return_value=image)
    monkeypatch.setattr(preview_raster, "load", load)
    runtime = _runtime()
    runtime.identities = dict(visual="model")
    runtime.current = lambda *args: True
    runtime.scheduler.knowledge_work = nullcontext
    queue = runtime.scheduler.intake = SimpleNamespace(generation=1)
    probe = SimpleNamespace(ready=AsyncMock(return_value=True))
    target = dict(index=3, owner="private", key="frame", cursor=0, failures=0, official=False)
    saved = []

    def save(intake, revision, model, row, cursor, status):
        assert intake is queue and revision == "rev" and model == "model"
        assert row["key"] == target["key"] and row["cursor"] == target["cursor"]
        saved.append((cursor, status))
        target.update(cursor=cursor, failures=target["failures"] + (status == "retry"))

    def targets(intake, revision, model):
        assert intake is queue and revision == "rev" and model == "model"
        return [target.copy()] if target["failures"] < 3 else []

    store = SimpleNamespace(targets=Mock(side_effect=targets), save_review=save)
    monkeypatch.setattr(materials_sync, "preview_store", store, raising=False)
    return SimpleNamespace(vision=runtime, worker=public_review.PublicReviewWorker(runtime), target=target,
                           image=image, load=load, probe=probe, queue=queue, saved=saved, store=store)
