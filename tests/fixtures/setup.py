"""An isolated installation with disposable profile and package registrations."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from vastarmorai_service_manager import installation, state
from vastarmorai_service_manager.config import read_json


PROJECT = Path(__file__).resolve().parents[2]
_version_prefix, _patch = installation.__version__.rsplit(".", 1)
NEXT_VERSION = f"{_version_prefix}.{int(_patch) + 1}"


def sandbox(tmp_path, monkeypatch):
    # The synthetic one-document distribution has its own retirement policy.
    monkeypatch.setattr(installation, "RETIRED_MATERIALS", ())
    monkeypatch.setattr(installation, "RETIREMENT_SHA256", "")
    executable = tmp_path / "程序 目录" / "vastarmorai-gui"
    templates = executable.parent / "defaults"
    (templates / "configure").mkdir(parents=True)
    for filename in ("vastarmorai.json", "vastarmorai.schema.json", "configure/SmartXH.ini",
                     "configure/embedding.schema.json", "configure/websearch-references.json",
                     "configure/Qwen3-VL-Embedding-8B.ini", "configure/Qwen3-VL-Embedding-8B.embedding.json",
                     "configure/embeddinggemma-2.ini", "configure/embeddinggemma-2.embedding.json"):
        shutil.copyfile(PROJECT / filename, templates / filename)
    shutil.copyfile(PROJECT / "configure/embedding.schema.json", templates / "embedding.schema.json")
    material = templates / "src/vastarmorai-materials/index.md"
    material.parent.mkdir(parents=True)
    material.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "_MEIPASS", str(templates), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    monkeypatch.delenv("VASTARMORAI_HOME", raising=False)
    return installation.paths()


def _registered_profile(user, default):
    """Simulate enrollment without assigning ownership of an existing profile file."""
    marker = user.config / "layout.json"
    layout = read_json(marker)
    primary, secondary = "a" * 24, "b" * 24
    path = user.config / "profiles" / secondary / "vastarmorai.json"
    state.write_json(path, read_json(default))
    origin = {"directory": str(user.home.parent / "legacy")}
    layout.update(defaultProfile=primary, importedFrom=origin, sharedFiles=[], profiles={
        identifier: {
            "source": origin, "config": str(config), "data": str(state.data_dir(config)),
            "runtime": str(state.state_dir(config)), "files": [],
        }
        for identifier, config in ((primary, default), (secondary, path))
    })
    state.write_json(marker, layout)
    return path


def _materials_database(config):
    from vastarmorai_service_manager.materials_sync.repository import Repository

    seed = installation.default_root() / "src/vastarmorai-materials"
    (seed / "Products").mkdir()
    (seed / "Products/index.md").write_text(
        '+++\nsection = "Products"\nsource_url = "https://example.org/"\n+++\n\n# Product\n', encoding="utf-8"
    )
    path = state.data_dir(config) / "materials.sqlite3"
    Repository(path).initialize(seed)
    return path
