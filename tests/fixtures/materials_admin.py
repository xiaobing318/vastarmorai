"""An authenticated materials API and controllable scheduler."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import admin, admin_auth, state


BASE = admin_auth.API_PATH + "/materials-sync"
ORIGIN = "http://127.0.0.1:31811"
PASSWORD = "test only materials admin"


class _Scheduler:
    def __init__(self, directory):
        self.available = True
        self.repository = SimpleNamespace(
            path=directory / "materials.sqlite3",
            overview=lambda: {"version": 2, "previousVersion": 1, "running": None},
            documents=lambda section, text, page, size: {"filter": [section, text, page, size]},
            document=lambda path: {"body": "资料"} if path == "Products/doc.md" else None,
            history=lambda: {"items": [{"id": "old"}]},
            report=lambda task: {"id": task} if task == "old" else None,
        )
        self.running = False

    def status(self):
        return {"running": self.running}

    def save_settings(self, store, revision, settings):
        return store.save_materials(revision, settings, busy=self.running)

    def submit(self, action, expected=None, review=None):
        if self.running:
            raise RuntimeError("busy")
        if action == "rollback" and expected != (2, 1):
            raise ValueError("stale")
        if action == "review":
            if review["revision"] != "current":
                raise ValueError("stale")
            self.review = review
        self.running = True
        return action + "-task"


@pytest.fixture
async def server(tmp_path, monkeypatch):
    config = state.default_config_path()
    state.write_json(config, state.read_json(Path(__file__).resolve().parents[2] / "vastarmorai.json"))
    directory = state.data_dir(config)
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    state.write_json(directory / "admin-auth.json", admin_auth.Credential.create(PASSWORD.encode()).serialize())
    controller = SimpleNamespace(materials_sync=_Scheduler(directory))
    app = admin.create_admin_app(controller, config, directory, 31811, tmp_path)
    async with app.router.lifespan_context(app):
        yield controller.materials_sync, app


def _browser(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers={"Origin": ORIGIN})


async def _login(client):
    response = await client.post(admin_auth.API_PATH + "/login", json={"password": PASSWORD})
    client.headers["X-CSRF-Token"] = response.json()["csrfToken"]
