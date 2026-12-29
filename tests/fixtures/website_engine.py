"""Conditional site fetches against an isolated repository."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_service_manager.materials_sync import adapters, engine
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import Fetcher, Response
from vastarmorai_service_manager.materials_sync.repository import Repository


BRAND = ORIGIN + "/brand/"

PICTURE = ORIGIN + "/static/upload/poster.png"
KEY = "AboutVASTARMOR/BrandVision/index.md"

BODY = b"\x89PNG\r\n\x1a\nimage"
DOC = f"""+++
title = "品牌愿景"
section = "AboutVASTARMOR"
source_url = "{BRAND}"
source_status = "body_verified"
verified_at = "2026-10-01"
transcription_status = "not_required"
page_type = "brand_vision"
+++

# 品牌愿景

旧资料
"""


def brand(name="新愿景"):
    return f"""<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>{name}</p><img src="{PICTURE}"></div></html>""".encode()


@pytest.fixture
def site(monkeypatch):
    pages = {BRAND: brand(), PICTURE: BODY}

    async def get(self, url, *, asset=False, conditional=None):
        data = pages[url]
        self.requests += 1
        self.attempted.add(url)
        if isinstance(data, Exception):
            raise data
        if isinstance(data, int):
            return Response(url, data, {}, b"")
        self.bytes += len(data)
        return Response(url, 200, {"etag": '"tag"'}, data)

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    with TemporaryDirectory() as folder:
        seed = Path(folder) / "seed"
        (seed / KEY).parent.mkdir(parents=True)
        (seed / KEY).write_text(DOC, encoding="utf-8")
        repo = Repository(Path(folder) / "materials.sqlite3")
        repo.initialize(seed)
        yield repo, pages


def update(repo, *, check=False, max_versions=3):
    progress = []
    report = engine.run(repo, check=check, cancelled=lambda: False, progress=progress.append)
    assert progress[-1]["phase"] == "compare"
    if version := report["candidate"]:
        assert not check
        assert repo.head().pending == version
        repo.activate(version, repo.head().active, max_versions=max_versions)
    return report
