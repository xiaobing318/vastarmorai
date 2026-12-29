"""Local admin credentials and a writable service configuration."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests import isolated_settings

from vastarmorai_service_manager import admin_auth, state
from vastarmorai_service_manager.admin_settings import AdminSettings


PASSWORD = "local test only password"


def existing_credential(directory, password=PASSWORD):
    path = directory / "admin-auth.json"
    state.write_json(path, admin_auth.Credential.create(password.encode()).serialize())
    return path


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def deployment(tmp_path, tmp_path_factory, monkeypatch):
    path, home, identity = isolated_settings.initialize(tmp_path, tmp_path_factory.getbasetemp(), monkeypatch)
    config = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    config["mcpServers"][0]["settings"]["root"] = "corpus"
    isolated_settings.verify(home, identity, path)
    (path.parent / "corpus").mkdir()
    search = config["mcpServers"][1]
    search["settings"] = {"provider": "auto"}
    second = copy.deepcopy(search)
    second.update(id="vastarmorai-mcp-secondary", enabled=False, settings={"provider": "brave"})
    config["mcpServers"].append(second)
    isolated_settings.verify(home, identity, path)
    state.write_json(path, config)
    store = AdminSettings(path)
    store.test_root = (home, identity)
    return store
