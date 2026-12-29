"""An isolated embedding index with two distinguishable source documents."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_materials import retrieval
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager.materials_sync.repository import Repository


SETTINGS = EmbeddingSettings(12345, "a" * 64, 123, 1.0, "example", str(
    Path(__file__).parent.parent / "materials-embedding-0123456789abcdef.key"), 3)
VECTOR = retrieval.checked_vector([1, 0, 0])

FIRST, OTHER = "AboutVASTARMOR/brand.md", "AboutVASTARMOR/company.md"


@pytest.fixture
def repository():
    with TemporaryDirectory() as work:
        root = Path(work)
        for path, title, kind, route in (
            (FIRST, "品牌愿景", "brand_vision", "brand"),
            (OTHER, "公司介绍", "about", "about"),
        ):
            file = root / "seed" / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f'''+++
section = "AboutVASTARMOR"
title = "{title}"
page_type = "{kind}"
source_url = "https://www.vastarmor.com.cn/{route}/"
verified_at = "2026-12-17"
source_status = "body_verified"
transcription_status = "not_required"
+++
# {title}

技术研发记录。''', encoding="utf-8")
        store = Repository(root / "materials.sqlite3")
        store.initialize(root / "seed")
        yield store
