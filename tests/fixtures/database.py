"""Seeded material repositories and profile import transactions."""
from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_service_manager import lifecycle_gate, state
from vastarmorai_service_manager.materials_sync import backup
from vastarmorai_service_manager.materials_sync.repository import Repository


SEED = Path(__file__).resolve().parents[2] / "src/vastarmorai-materials"
KEY = "Products/test.md"
OTHER = "Products/other.md"
DOC = """+++
title = "产品甲"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 产品甲

- 型号：AH-TEST
"""


@pytest.fixture
def root():
    with TemporaryDirectory() as path:
        yield Path(path)


@pytest.fixture
def store(root):
    seed = root / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(DOC, encoding="utf-8")
    (seed / OTHER).write_text(DOC, encoding="utf-8")
    repo = Repository(root / "user/materials.sqlite3")
    repo.initialize(seed)
    shutil.rmtree(seed)
    return repo


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "中文 用户"))
    monkeypatch.setattr(lifecycle_gate, "_catalog", lambda: tmp_path / "catalog")
    config = state.default_config_path()
    config.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parents[2] / "vastarmorai.json", config)
    seed = tmp_path / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(DOC, encoding="utf-8")
    source = Repository(tmp_path / "other" / "materials.sqlite3")
    source.initialize(seed)
    target = Repository(state.data_dir(config) / "materials.sqlite3")
    transfer = tmp_path / "官方 录入.sqlite3"
    backup.export_database(source.path, transfer)
    return config, target, transfer, seed


def _files(folder):
    return {p.name: (p.stat().st_ino, p.read_bytes()) for p in folder.iterdir() if p.is_file()}


def deny_work_cleanup(monkeypatch, target):
    rmdir = Path.rmdir

    def deny(path):
        if path.parent == target.parent and path.name.startswith("materials-backup-"):
            assert not target.with_suffix(".import.json").exists() and not list(path.iterdir())
            raise PermissionError("simulated cleanup failure")
        return rmdir(path)

    monkeypatch.setattr(Path, "rmdir", deny)
