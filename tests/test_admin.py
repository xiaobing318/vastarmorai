from __future__ import annotations

from http.cookiejar import CookieJar
from pathlib import Path

import httpx
import pytest

from vastarmorai_service_manager import admin
from vastarmorai_service_manager.admin_auth import API_PATH, AdminAuth, AdminError


ORIGIN = "http://127.0.0.1:31811"
SERVICE = "vastarmorai-mcp-materials"


class Controller:
    def __init__(self):
        self.commands = []

    def admin_snapshot(self):
        return {SERVICE: {"type": "materials", "status": "running", "port": 31813, "lastAction": "start",
                          "effectiveSettings": {"defaultLimit": 5}, "pidToken": "internal"}}

    def admin_command(self, action, service_id, payload):
        from vastarmorai_service_manager.admin_settings import RevisionConflict

        if service_id != SERVICE:
            raise KeyError(service_id)
        if payload.get("revision") == "old":
            raise RevisionConflict("stale")
        self.commands.append((action, service_id, payload))


@pytest.fixture
def server(tmp_path, monkeypatch):
    from vastarmorai_service_manager import admin_settings

    class Settings:
        def __init__(self, path):
            pass

        def snapshot(self):
            return {"revision": "new", "configuredKeys": {"tavily": True}, "instances": [
                {"id": SERVICE, "enabled": True, "type": "materials", "preferredPort": 31813,
                 "settings": {"defaultLimit": 5}},
            ]}

    monkeypatch.setattr(admin_settings, "AdminSettings", Settings)
    monkeypatch.setattr(admin.AdminAPI, "usage_report", lambda self, year: {"year": year, "longestTaskMs": 3_600_000})
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<html>vastarmorai console</html>", encoding="utf-8")
    controller = Controller()
    return controller, admin.create_admin_app(controller, tmp_path / "cfg.json", tmp_path / "state", 31811, assets)


def browser(app, *, host="127.0.0.1", port=31811, peer="127.0.0.1", cookies=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 48231)),
                             base_url=f"http://{host}:{port}", headers={"Origin": f"http://{host}:{port}"},
                             cookies=cookies)


async def sign_in(client, password="xbyang"):
    response = await client.post(API_PATH + "/login", json={"password": password})
    assert response.status_code == 200
    client.headers["X-CSRF-Token"] = response.json()["csrfToken"]
    return response


async def test_public_shell_session_and_mutating_routes(server):
    controller, app = server
    async with browser(app) as client:
        home = await client.get("/")
        assert home.status_code == 200 and "vastarmorai console" in home.text
        assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
        assert (await client.get(API_PATH + "/session")).json() == {"authenticated": False}
        assert (await client.get(API_PATH + "/services")).status_code == 401
        response = await sign_in(client)
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie and f"Path={API_PATH}" in cookie
        services = (await client.get(API_PATH + "/services")).json()
        assert services["services"][0]["port"] == 31813
        assert "pidToken" not in services["services"][0]
        assert services["configuredKeys"] == {"tavily": True}
        path = API_PATH + f"/services/{SERVICE}"
        assert (await client.post(path + "/stop", json={})).status_code == 200
        assert controller.commands[-1] == ("stop", SERVICE, {})
        assert (await client.put(path + "/settings", json={"revision": "old", "settings": {}})).status_code == 409
        assert (await client.put(path + "/settings", json={"revision": "new", "settings": {}})).status_code == 200
        assert (await client.get(API_PATH + "/analytics?year=2026")).json()["longestTaskMs"] == 3_600_000
        assert (await client.get(API_PATH + "/analytics?year=-2")).status_code == 400
        assert (await client.post(API_PATH + "/logout", json={})).status_code == 200
        assert (await client.get(API_PATH + "/services")).status_code == 401


async def test_change_persists_hash_and_revokes_every_session(server, tmp_path):
    _, app = server
    async with browser(app) as first, browser(app) as second:
        await sign_in(first)
        await sign_in(second)
        old_credential = (tmp_path / "state" / "admin-auth.json").read_bytes()
        assert (await first.post(API_PATH + "/password", json={"currentPassword": "xbyang",
                                                               "newPassword": "全新 Password"})).status_code == 200
        assert (await second.get(API_PATH + "/session")).json() == {"authenticated": False}
        assert (await first.post(API_PATH + "/login", json={"password": "xbyang"})).status_code == 401
        new_credential = (tmp_path / "state" / "admin-auth.json").read_bytes()
        assert new_credential != old_credential and "全新 Password" not in new_credential.decode()
        auth = AdminAuth(tmp_path / "state")
        token, session = auth.login("全新 Password")
        assert auth.session(token) == session


async def test_rejects_foreign_origin_host_peer_and_missing_csrf(server):
    controller, app = server
    for connection in (browser(app, host="evil.example"), browser(app, peer="10.0.0.2"), browser(app, port=31810)):
        async with connection as client:
            assert (await client.get("/")).status_code == 403
    async with browser(app) as client:
        assert (await client.post(API_PATH + "/login", headers={"Origin": "http://127.0.0.1:31810"},
                                  json={"password": "xbyang"})).status_code == 403
        await sign_in(client)
        path = API_PATH + f"/services/{SERVICE}/stop"
        assert (await client.post(path, headers={"X-CSRF-Token": "wrong"}, json={})).status_code == 403
        assert (await client.post(path, headers={"Origin": "null"}, json={})).status_code == 403
        assert (await client.post(path, content=b"{}")).status_code == 415
        assert (await client.post(path, content=b"x" * 32769,
                                  headers={"Content-Type": "application/json"})).status_code == 413
        assert (await client.post(path, json={"unexpected": "ignored?"})).status_code == 400
        assert controller.commands == []


async def test_default_http_port_origin_is_same_authority(tmp_path):
    app = admin.create_admin_app(Controller(), tmp_path / "cfg.json", tmp_path / "state", 80, tmp_path)
    async with browser(app, port=80) as client:
        for host, origin in [("127.0.0.1", "http://127.0.0.1"), ("localhost:80", "http://localhost"),
                             ("localhost", "http://localhost:80")]:
            response = await client.post(API_PATH + "/login", headers={"Host": host, "Origin": origin},
                                         json={"password": "xbyang"})
            assert response.status_code == 200
        for host, origin in [("localhost:81", "http://localhost:81"), ("localhost", "http://localhost:81"),
                             ("localhost", "http://127.0.0.1"), ("localhost:80:80", "http://localhost:80")]:
            response = await client.post(API_PATH + "/login", headers={"Host": host, "Origin": origin},
                                         json={"password": "xbyang"})
            assert response.status_code == 403


async def test_same_browser_can_manage_two_local_installations(tmp_path):
    jar = CookieJar()
    a = admin.create_admin_app(Controller(), tmp_path / "one.json", tmp_path / "one", 31811, tmp_path)
    b = admin.create_admin_app(Controller(), tmp_path / "two.json", tmp_path / "two", 31821, tmp_path)
    async with browser(a, port=31811, cookies=jar) as first, browser(b, port=31821, cookies=jar) as second:
        await sign_in(first)
        assert (await second.get(API_PATH + "/session")).json() == {"authenticated": False}
        await sign_in(second)
        assert len(jar) == 2
        assert (await first.get(API_PATH + "/session")).json()["csrfToken"] == first.headers["X-CSRF-Token"]
        assert (await second.get(API_PATH + "/session")).json()["csrfToken"] == second.headers["X-CSRF-Token"]
        assert (await first.post(API_PATH + "/logout", json={})).status_code == 200
        assert (await second.get(API_PATH + "/session")).json()["authenticated"]
        assert len(jar) == 1


async def test_service_list_includes_removed_runtime_and_unregistered_config(server, monkeypatch):
    controller, app = server
    removed = "vastarmorai-mcp-old"
    monkeypatch.setattr(controller, "admin_snapshot", lambda: {
        removed: {"id": removed, "enabled": True, "type": "materials", "preferredPort": 31815,
                  "status": "running", "port": 31816, "settings": {"defaultLimit": 2},
                  "effectiveSettings": {"defaultLimit": 2}, "pidToken": "internal"},
    })
    async with browser(app) as client:
        await sign_in(client)
        services = {row["id"]: row for row in (await client.get(API_PATH + "/services")).json()["services"]}
        assert services[SERVICE]["configurationStatus"] == "pendingRestart"
        assert services[removed]["configurationStatus"] == "removed"
        assert services[removed]["port"] == 31816 and services[removed]["status"] == "running"
        assert services[removed]["type"] == "materials" and not services[removed]["enabled"]
        assert "pidToken" not in services[removed]


async def test_changed_provider_type_retains_running_instance_details(server, monkeypatch):
    controller, app = server
    monkeypatch.setattr(controller, "admin_snapshot", lambda: {
        SERVICE: {"type": "websearch", "preferredPort": 31814, "settings": {"provider": "auto"},
                  "status": "running", "port": 31816, "effectiveSettings": {"provider": "brave"}},
    })
    async with browser(app) as client:
        await sign_in(client)
        row, = (await client.get(API_PATH + "/services")).json()["services"]
        assert row["id"] == SERVICE and row["configurationStatus"] == "typeChanged"
        assert row["type"] == "websearch" and row["configuredType"] == "materials"
        assert row["port"] == 31816 and row["status"] == "running"
        assert row["settings"] == {"provider": "auto"} and row["effectiveSettings"] == {"provider": "brave"}


def test_invalid_credential_fails_closed(tmp_path):
    path = tmp_path / "admin-auth.json"
    data = '{"algorithm":"unknown"}'
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid admin credential"):
        AdminAuth(tmp_path)
    assert path.read_text(encoding="utf-8") == data


def test_login_attempt_limit_and_expiry(tmp_path, monkeypatch):
    from vastarmorai_service_manager import admin_auth

    # Lower cost of checking the limiter without changing the production work factor.
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    auth = AdminAuth(tmp_path)
    for _ in range(admin_auth.MAX_FAILURES):
        with pytest.raises(AdminError, match="invalid_credentials"):
            auth.login("bad")
    with pytest.raises(AdminError, match="too_many_attempts"):
        auth.login("xbyang")
    now = admin_auth.time.monotonic()
    monkeypatch.setattr(admin_auth.time, "monotonic", lambda: now + admin_auth.ATTEMPT_WINDOW + 1)
    token, _ = auth.login("xbyang")
    monkeypatch.setattr(admin_auth.time, "monotonic",
                        lambda: now + admin_auth.ATTEMPT_WINDOW + admin_auth.SESSION_SECONDS + 2)
    assert auth.session(token) is None


async def test_admin_reads_real_configuration_and_empty_usage(tmp_path, monkeypatch):
    from vastarmorai_mcp_websearch import engines
    from vastarmorai_service_manager import admin_settings, state

    catalog = {
        "sample": {"id": "sample", "label": "Sample", "scope": "general"},
        "reference": {"id": "reference", "label": "Reference", "scope": "encyclopedia"},
    }
    monkeypatch.setattr(engines, "ENGINE_CATALOG", catalog)
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", ("reference", "sample"))
    install = tmp_path / "installation"
    install.mkdir()
    monkeypatch.setattr(state, "application_root", lambda: install)
    monkeypatch.setattr(admin_settings, "installation_key_file", lambda: install / "vastarmorai-secrets.json")
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(tmp_path / "state"))
    config = install / "vastarmorai.json"
    config.write_bytes((Path(__file__).resolve().parents[1] / "vastarmorai.json").read_bytes())
    app = admin.create_admin_app(Controller(), config, state.state_dir(config), 31811, install)
    async with browser(app) as client:
        await sign_in(client)
        response = await client.get(API_PATH + "/services")
        assert response.status_code == 200
        services = response.json()
        assert services["autoEngineCatalog"] == list(catalog.values())
        assert services["defaultAutoEngineOrder"] == ["reference", "sample"]
        assert {row["id"] for row in services["services"]} == {SERVICE, "vastarmorai-mcp-websearch"}
        assert len(services["configuredKeys"]) == 5 and not any(services["configuredKeys"].values())
        report = (await client.get(API_PATH + "/analytics?year=2026")).json()
        assert report["lifetimeTokens"] == 0 and report["completedTasks"] == 0
        assert report["longestTaskMs"] is None
