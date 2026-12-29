"""Embedding workers and searchable fixtures for both content origins."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tests import pixel_permissions
from tests.evidence_fixtures import reviewed

from vastarmorai_mcp_materials import official_copies
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings
from vastarmorai_service_manager.materials_sync import knowledge_embeddings, knowledge_store
from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def settings(tmp_path):
    service = EmbeddingSettings(12345, "1" * 64, 100, 1.0, "local",
                                str(tmp_path / "materials-embedding-1234567812345678.key"), dimensions=3, vision=True)
    return MaterialSettings(tmp_path, 3, 12, 2000, 6000, tmp_path / "materials.sqlite3", service)


def _png(width: int) -> bytes:
    gui = pytest.importorskip("PySide6.QtGui")
    image = gui.QImage(width, 40, gui.QImage.Format.Format_RGB32)
    image.fill(0xff334455)
    return png_bytes(image)


@pytest.fixture
def repository(settings):
    root = settings.root / "seed"
    doc = root / "AboutVASTARMOR/brand.md"
    doc.parent.mkdir(parents=True)
    doc.write_text('''+++
section = "AboutVASTARMOR"
title = "品牌愿景"
page_type = "brand_vision"
source_url = "https://www.vastarmor.com.cn/brand/"
verified_at = "2026-12-17"
source_status = "body_verified"
transcription_status = "not_required"
+++
# 品牌愿景

技术研发在上海和深圳。''', encoding="utf-8")
    repository = Repository(settings.database)
    repository.initialize(root)
    return repository


def _publish(repository, data: bytes, *, visual=True, counts=(15, 17)):
    entries = []
    for i, count in enumerate(counts):
        item = {"id": str(i) * 32, "name": f"sample{i}.png", "dataset": "test", "model": "reader",
                "digest": sha256(data).hexdigest(), "data": data, "expected": "",
                "baseRevision": repository.head().revision, "fragments": [
                    {"location": "未审核", "text": "", "visual": True, "facts": [], "summary": "猜测"},
                    {"location": "图片 总览", "text": f"散热目标 {count}", "visual": visual,
                     "facts": [f"散热目标 {count}", f"风扇 {count}"], "literalCount": 1, "summary": "背景摘要"},
                ]}
        entries.append(reviewed(item))

    def publish(targets, parent, version, cancelled, **kwargs):
        repository.activate(version, parent)

    knowledge_store.publish(repository, SimpleNamespace(capture=lambda: None, publish=publish), entries, lambda: False)


def _worker(repository, settings, report, *, visual=True, parallelism=None):
    return knowledge_embeddings.KnowledgeIndex(
        repository, replace(settings.embedding, vision=visual), Writes(), lambda: False, report.append,
        parallelism=parallelism, permits=lambda revision: pixel_permissions.fixture(repository, revision),
    )


def _official(repository, png, *, archive):
    path = "AboutVASTARMOR/brand.md"
    data, name, mime = png, "chart.png", "image/png"
    if archive:
        name, mime = "images/chart.png", "application/zip"
        stream = BytesIO()
        with ZipFile(stream, "w") as package:
            package.writestr("images/other.png", _png(32))
            package.writestr(name, data)
        data = stream.getvalue()
    url = "https://www.vastarmor.com.cn/" + ("product.zip" if archive else name)
    digest = repository.put_blob(data)
    snapshot = repository.snapshot()
    binding = official_copies.binding(path, snapshot.documents[path], repository.sources()[path], {url: digest})
    copy = {"binding": binding, "processor": "reader", "state": "partial", "overview": "测试图",
            "fragments": [{"visual": True, "location": "图片 总览", "sha256": digest, "url": url, "name": name,
                           "text": "", "summary": "未公开资料", "observationModel": "viewer",
                           "observations": ["架子上有一把扳手"]}]}
    reviewed(copy, official=True)
    parent = snapshot.head.active
    version = repository.stage(parent, {}, assets={url: {"sha256": digest, "size": len(data), "mime": mime}},
                               links={path: [url]}, understandings={path: copy})
    repository.activate(version, parent)
    return path
