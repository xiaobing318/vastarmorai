"""Exercise authenticated readers with a pre-existing custom admin credential."""

import secrets
from pathlib import Path

import httpx

from vastarmorai_service_manager import admin, state
from vastarmorai_service_manager.admin_auth import API_PATH, Credential


_PASSWORD = secrets.token_urlsafe(24)


def reader_app(directory: Path, *, logs=None, live_peer=None):
    credential = Credential.create(_PASSWORD.encode())
    state.write_json(directory / "admin-auth.json", credential.serialize())
    return admin.create_admin_app(object(), state.default_config_path(), directory, 31811,
                                  directory / "static", logs=logs, live_peer=live_peer)


async def login(client: httpx.AsyncClient) -> None:
    response = await client.post(API_PATH + "/login", json={"password": _PASSWORD})
    assert response.status_code == 200
    client.headers["X-CSRF-Token"] = response.json()["csrfToken"]
