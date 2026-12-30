from __future__ import annotations

import asyncio
import os
import subprocess
import time
from http.cookiejar import CookieJar
from pathlib import Path

import httpx
import pytest

from tests.fixtures.access import PASSWORD, existing_credential
from vastarmorai_service_manager import admin, admin_auth, admin_setup, state
from vastarmorai_service_manager.admin_auth import API_PATH, AdminAuth, AdminError


ORIGIN = "http://127.0.0.1:31811"
SERVICE = "vastarmorai-mcp-materials"


def signed_up_app(controller, config, directory, port, assets):
    existing_credential(directory)
    return admin.create_admin_app(controller, config, directory, port, assets)


class Controller:
    def __init__(self):
        self.commands = []

    def admin_snapshot(self):
        return {SERVICE: {"type": "materials", "status": "running", "port": 31813, "lastAction": "start",
                          "restarts": 3, "effectiveSettings": {"defaultLimit": 5}, "pidToken": "internal"}}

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
    return controller, signed_up_app(controller, state.default_config_path(), tmp_path / "state", 31811, assets)


def browser(app, *, host="127.0.0.1", port=31811, peer="127.0.0.1", cookies=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 48231)),
                             base_url=f"http://{host}:{port}", headers={"Origin": f"http://{host}:{port}"},
                             cookies=cookies)


async def sign_in(client, password=PASSWORD):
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
        before = time.time()
        services = (await client.get(API_PATH + "/services")).json()
        assert before <= services["snapshotAt"] <= time.time()
        assert services["services"][0]["restarts"] == 3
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


async def test_resources_read_only_local_authenticated_snapshot(server, tmp_path):
    controller, app = server
    from vastarmorai_service_manager.resource_monitor import ResourceMonitor

    samples = []
    monitor = ResourceMonitor(tmp_path, tmp_path, models=lambda: samples.append("models") or [],
                              requests=lambda: samples.append("gateway") or [], services=lambda: [])
    controller.resource_snapshot = monitor.snapshot
    path = API_PATH + "/resources"
    async with browser(app) as client:
        assert (await client.get(path)).status_code == 401
        await sign_in(client)
        monitor._sample()
        monitor._read_requests()
        async with browser(app, cookies=client.cookies) as second:
            replies = await asyncio.gather(client.get(path), second.get(path))
        for reply in replies:
            assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
            assert len(reply.json()["samples"]) == 1 and tmp_path.name not in reply.text
        assert samples == ["models", "gateway"]
        assert (await client.get(path + "?model=unknown")).status_code == 400
        assert (await client.post(path, json={})).status_code == 405
        async with browser(app, peer="192.0.2.1", cookies=client.cookies) as remote:
            assert (await remote.get(path)).status_code == 403
        assert (await client.get(path, headers={"Host": "example.com"})).status_code == 403
        controller.resource_snapshot = lambda: (_ for _ in ()).throw(OSError("private information"))
        failed = await client.get(path)
        assert failed.status_code == 503 and "private" not in failed.text
        await client.post(API_PATH + "/logout", json={})
        assert (await client.get(path)).status_code == 401


async def test_resources_allow_one_bounded_cursor_and_no_other_fields(server):
    controller, app = server
    controller.resource_snapshot = lambda cursor=None: {"cursor": cursor}
    path = API_PATH + "/resources"
    async with browser(app) as client:
        await sign_in(client)
        for query in ("cursor=", "cursor=a&cursor=b", "other=x&cursor=a", "cursor=a+b", "cursor=" + "a" * 129):
            assert (await client.get(f"{path}?{query}")).status_code == 400
        cursor = "run_1:23-a.b"
        assert (await client.get(path, params={"cursor": cursor})).json() == {"cursor": cursor}


async def test_resource_settings_session_conflicts_and_write_gate(server, tmp_path):
    from vastarmorai_service_manager.resource_monitor import ResourceMonitor

    controller, app = server
    path = API_PATH + "/resource-settings"
    monitor = ResourceMonitor(tmp_path, tmp_path, models=list, requests=list, services=list)
    controller.resource_settings = monitor.settings
    controller.save_resource_settings = monitor.save_settings
    controller.resource_snapshot = monitor.snapshot
    async with browser(app) as first, browser(app) as second:
        assert (await first.get(path)).status_code == 401
        assert (await first.put(path, json={})).status_code == 401
        await sign_in(first)
        await sign_in(second)
        before = (await first.get(path)).raise_for_status().json()
        assert (await second.get(path)).json() == before
        report = API_PATH + "/resources"
        cursor = (await second.get(report)).raise_for_status().json()["cursor"]
        assert not (await second.get(report, params={"cursor": cursor})).json()["reset"]
        body = {"revision": before["revision"], "settings": {"windowMinutes": 10, "intervalMs": 100}}
        for headers in ({"Origin": "http://example.com"}, {"X-CSRF-Token": ""}):
            assert (await first.put(path, json=body, headers=headers)).status_code == 403
        for invalid in ({}, {**body, "revision": 0}, {**body, "extra": 1},
                        {**body, "settings": {"windowMinutes": 5, "intervalMs": 101}}):
            assert (await first.put(path, json=invalid)).status_code == 400
        assert (await first.put(path + "?other=1", json=body)).status_code == 400
        assert (await first.get(path)).json() == before
        saved = (await first.put(path, json=body)).raise_for_status().json()
        assert saved["settings"] == body["settings"] and saved["revision"] != before["revision"]
        current = (await second.get(report, params={"cursor": cursor})).raise_for_status().json()
        assert current["reset"] and current["revision"] == saved["revision"]
        assert current["intervalSeconds"] == 0.1 and current["windowMinutes"] == 10
        conflict = await second.put(path, json=body)
        assert conflict.status_code == 409 and conflict.json() == {"error": "stale_revision"}
        assert (await second.get(path)).json() == saved
        assert app.state.writes.drain()
        blocked = await first.put(path, json={**body, "revision": saved["revision"]})
        assert blocked.status_code == 503 and blocked.json() == {"error": "maintenance"}
        assert (await first.get(path)).json() == saved


async def test_resource_settings_preserve_last_save_and_hide_storage_errors(server, tmp_path, monkeypatch):
    from vastarmorai_service_manager.resource_settings import ResourceSettings

    controller, app = server
    path = API_PATH + "/resource-settings"
    store = ResourceSettings(tmp_path)
    controller.resource_settings = store.snapshot
    controller.save_resource_settings = store.save
    async with browser(app) as client:
        await sign_in(client)
        before = store.snapshot()
        body = {"revision": before["revision"], "settings": {"windowMinutes": 7, "intervalMs": 200}}

        def fail(*_):
            raise OSError("private failure details")

        with monkeypatch.context() as patch:
            patch.setattr(state, "write_json", fail)
            reply = await client.put(path, json=body)
            assert reply.status_code == 503 and reply.json() == {"error": "settings_write_failed"}
        assert (await client.get(path)).json() == before
        damaged = tmp_path / "resource-monitor.json"
        damaged.write_bytes(b"{")
        reply = await client.put(path, json=body)
        assert reply.status_code == 409 and reply.json() == {"error": "stale_revision"}
        broken = (await client.get(path)).raise_for_status().json()
        assert broken["invalid"] and broken["activeRevision"] == before["revision"]
        reply = await client.put(path, json={**body, "revision": broken["revision"]})
        assert reply.status_code == 503 and reply.json() == {"error": "settings_unavailable"}
        assert damaged.read_bytes() == b"{"
        damaged.rename(tmp_path / "broken.json")
        repaired = (await client.get(path)).raise_for_status().json()
        assert not repaired["invalid"] and repaired["revision"] != broken["revision"]
        saved = await client.put(path, json={**body, "revision": repaired["revision"]})
        assert saved.raise_for_status().json()["settings"] == body["settings"]


async def test_change_persists_hash_and_revokes_every_session(server, tmp_path):
    _, app = server
    async with browser(app) as first, browser(app) as second:
        await sign_in(first)
        await sign_in(second)
        old_credential = (tmp_path / "state" / "admin-auth.json").read_bytes()
        assert (await first.post(API_PATH + "/password", json={"currentPassword": PASSWORD,
                                                               "newPassword": "全新 admin Password"})).status_code == 200
        assert (await second.get(API_PATH + "/session")).json() == {"authenticated": False}
        assert (await first.post(API_PATH + "/login", json={"password": PASSWORD})).status_code == 401
        new_credential = (tmp_path / "state" / "admin-auth.json").read_bytes()
        assert new_credential != old_credential and "全新 admin Password" not in new_credential.decode()
        auth = AdminAuth(tmp_path / "state")
        token, session = auth.login("全新 admin Password")
        assert auth.session(token) == session


async def test_rejects_foreign_origin_host_peer_and_missing_csrf(server):
    controller, app = server
    for connection in (browser(app, host="evil.example"), browser(app, peer="10.0.0.2"), browser(app, port=31810)):
        async with connection as client:
            assert (await client.get("/")).status_code == 403
    async with browser(app) as client:
        assert (await client.post(API_PATH + "/login", headers={"Origin": "http://127.0.0.1:31810"},
                                  json={"password": PASSWORD})).status_code == 403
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
    app = signed_up_app(Controller(), state.default_config_path(), tmp_path / "state", 80, tmp_path)
    async with browser(app, port=80) as client:
        for host, origin in [("127.0.0.1", "http://127.0.0.1"), ("localhost:80", "http://localhost"),
                             ("localhost", "http://localhost:80")]:
            response = await client.post(API_PATH + "/login", headers={"Host": host, "Origin": origin},
                                         json={"password": PASSWORD})
            assert response.status_code == 200
        for host, origin in [("localhost:81", "http://localhost:81"), ("localhost", "http://localhost:81"),
                             ("localhost", "http://127.0.0.1"), ("localhost:80:80", "http://localhost:80")]:
            response = await client.post(API_PATH + "/login", headers={"Host": host, "Origin": origin},
                                         json={"password": PASSWORD})
            assert response.status_code == 403


async def test_same_browser_can_manage_two_local_installations(tmp_path):
    jar = CookieJar()
    a = signed_up_app(Controller(), state.default_config_path(), tmp_path / "one", 31811, tmp_path)
    b = signed_up_app(Controller(), state.default_config_path(), tmp_path / "two", 31821, tmp_path)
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
        assert services[SERVICE]["restarts"] == 0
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
    # Lower cost of checking the limiter without changing the production work factor.
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    existing_credential(tmp_path)
    auth = AdminAuth(tmp_path)
    for _ in range(admin_auth.MAX_FAILURES):
        with pytest.raises(AdminError, match="invalid_credentials"):
            auth.login("bad")
    with pytest.raises(AdminError, match="too_many_attempts"):
        auth.login(PASSWORD)
    now = admin_auth.time.monotonic()
    monkeypatch.setattr(admin_auth.time, "monotonic", lambda: now + admin_auth.ATTEMPT_WINDOW + 1)
    token, _ = auth.login(PASSWORD)
    monkeypatch.setattr(admin_auth.time, "monotonic",
                        lambda: now + admin_auth.ATTEMPT_WINDOW + admin_auth.SESSION_SECONDS + 2)
    assert auth.session(token) is None


async def test_admin_reads_real_configuration_and_empty_usage(tmp_path, monkeypatch):
    from vastarmorai_mcp_websearch import engines

    catalog = {
        "sample": {"id": "sample", "label": "Sample", "scope": "general"},
        "reference": {"id": "reference", "label": "Reference", "scope": "encyclopedia"},
    }
    monkeypatch.setattr(engines, "ENGINE_CATALOG", catalog)
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", ("reference", "sample"))
    install = tmp_path / "installation"
    install.mkdir()
    config = state.default_config_path()
    config.parent.mkdir()
    config.write_bytes((Path(__file__).resolve().parents[1] / "vastarmorai.json").read_bytes())
    app = signed_up_app(Controller(), config, state.data_dir(config), 31811, install)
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


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    directory = tmp_path / "data"
    run = tmp_path / "state" / ("a" * 24) / ("b" * 32)

    def start():
        return admin.create_admin_app(Controller(), state.default_config_path(), directory, 31811, tmp_path,
                                      run_directory=run)

    return start, directory, run / admin_setup.CODE_NAME


@pytest.mark.parametrize("legacy", [False, True])
async def test_one_time_setup_replaces_only_missing_or_default_credential(bootstrap, legacy, tmp_path):
    start, directory, path = bootstrap
    credential = directory / "admin-auth.json"
    if legacy:
        existing_credential(directory, "xbyang")
    initial = credential.read_bytes() if legacy else None
    app = start()
    code = path.read_text().strip()
    assert len(code) == 43
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700
    async with browser(app) as client:
        snapshot = await client.get(API_PATH + "/setup")
        status = snapshot.json()
        assert 0 < status.pop("expiresInSeconds") <= 900 and code not in snapshot.text
        assert status == {"setupRequired": True, "expired": False, "codePath": path.relative_to(tmp_path).as_posix()}
        assert (await client.get(API_PATH + "/session")).json() == {"authenticated": False}
        login = await client.post(API_PATH + "/login", json={"password": "xbyang"})
        assert login.status_code == 403 and login.json()["error"] == "setup_required"
        for route in ("services", "analytics", "gateway-settings"):
            assert (await client.get(API_PATH + "/" + route)).status_code == 401
        body = {"code": code, "password": PASSWORD}
        for password in ("xbyang", "中" * 14, "中" * 342, 42, None):
            bad = await client.post(API_PATH + "/setup", json={**body, "password": password})
            assert bad.status_code == 400 and bad.json()["error"] == "invalid_password"
        assert (credential.read_bytes() if credential.exists() else None) == initial
        responses = await asyncio.gather(*(client.post(API_PATH + "/setup", json=body) for _ in range(3)))
        assert sorted(r.status_code for r in responses) == [200, 409, 409]
        assert not path.exists() and not path.with_name(admin_setup.STAGING_NAME).exists()
        assert (await client.post(API_PATH + "/setup/renew", json={})).json() == {
            "setupRequired": False, "codePath": None, "expiresInSeconds": 0, "expired": False,
        }
        assert (await client.get(API_PATH + "/session")).json() == {"authenticated": False}
        assert PASSWORD not in credential.read_text() and code not in credential.read_text()
        await sign_in(client)
        assert (await client.post(API_PATH + "/password", json={
            "currentPassword": PASSWORD, "newPassword": "中" * 14,
        })).json()["error"] == "invalid_password"
    async with browser(start()) as client:
        assert not path.exists()
        await sign_in(client)


async def test_custom_legacy_password_remains_valid_and_unmodified(bootstrap):
    start, directory, path = bootstrap
    old = existing_credential(directory, "custom")
    initial = old.read_bytes()
    async with browser(start()) as client:
        assert not path.exists()
        await sign_in(client, "custom")
        assert old.read_bytes() == initial
        assert (await client.post(API_PATH + "/setup", json={"code": "", "password": PASSWORD})).status_code == 409


async def test_password_character_and_utf8_byte_boundaries(bootstrap):
    start, _, path = bootstrap
    async with browser(start()) as client:
        password = "中" * 15
        exact = "中" * 341 + "x"
        assert len(exact.encode("utf-8")) == 1024
        body = {"code": path.read_text().strip(), "password": exact + "x"}
        assert (await client.post(API_PATH + "/setup", json=body)).json()["error"] == "invalid_password"
        assert (await client.post(API_PATH + "/setup", json={**body, "password": password})).status_code == 200
        await sign_in(client, password)
        change = {"currentPassword": password, "newPassword": exact + "x"}
        assert (await client.post(API_PATH + "/password", json=change)).json()["error"] == "invalid_password"
        change["newPassword"] = exact
        assert (await client.post(API_PATH + "/password", json=change)).status_code == 200
        await sign_in(client, exact)


async def test_finished_setup_never_touches_run_code_again(bootstrap, monkeypatch):
    start, _, path = bootstrap
    setup = API_PATH + "/setup"
    app = start()
    async with browser(app) as client:
        body = {"code": path.read_text().strip(), "password": PASSWORD}
        assert (await client.post(setup, json=body)).status_code == 200
        assert not path.exists()

        def unexpected(*_):
            pytest.fail("Finished setup must not touch a code file")

        for action in ("publish", "check_identity", "discard"):
            monkeypatch.setattr(admin_setup, action, unexpected)
        for instance in (app, start()):
            async with browser(instance) as tab:
                current, renew, retry = await asyncio.gather(
                    tab.get(setup), tab.post(setup + "/renew", json={}), tab.post(setup, json=body),
                )
                assert current.json() == renew.json() == {
                    "setupRequired": False, "expired": False, "expiresInSeconds": 0, "codePath": None,
                }
                assert retry.status_code == 409 and not path.exists()


async def test_expiry_read_only_renew_once_and_maintenance_gate(bootstrap, monkeypatch):
    from types import SimpleNamespace

    now = 1
    monkeypatch.setattr(admin_auth, "time", SimpleNamespace(monotonic=lambda: now))
    start, _, path = bootstrap
    app = start()
    old = path.read_text().strip()
    body = {"code": old, "password": PASSWORD}
    setup = API_PATH + "/setup"
    async with browser(app) as client:
        assert (await client.post(setup + "/renew", json={})).status_code == 200
        assert path.read_text().strip() == old
        now += 900
        assert (await client.get(setup)).json()["expired"]
        assert (await client.post(setup, json=body)).json()["error"] == "setup_expired"
        assert app.state.writes.drain()
        assert (await client.get(setup)).json()["expired"]
        assert (await client.post(setup + "/renew", json={})).status_code == 503
        assert (await client.post(setup, json=body)).status_code == 503
        assert path.read_text().strip() == old
        app.state.writes.resume()
        publications = []
        publish = admin_setup.publish

        def tracking(target, code):
            publications.append(code)
            return publish(target, code)

        monkeypatch.setattr(admin_setup, "publish", tracking)
        responses = await asyncio.gather(*(client.post(setup + "/renew", json={}) for _ in range(5)))
        assert all(r.json()["expiresInSeconds"] == 900 for r in responses)
        fresh = path.read_text().strip()
        assert publications == [fresh] and old != fresh
        assert (await client.post(setup, json=body)).json()["error"] == "invalid_setup_code"
        assert (await client.post(setup, json={**body, "code": fresh})).status_code == 200


async def test_setup_requires_local_origin_exact_routes_and_rate_limits(bootstrap):
    start, _, path = bootstrap
    app = start()
    setup = API_PATH + "/setup"
    async with browser(app) as client:
        for url in (setup, setup + "/renew"):
            assert (await client.post(url, headers={"Origin": "null"}, json={})).status_code == 403
            assert (await client.post(url, content=b"{}")).status_code == 415
            assert (await client.put(url, json={})).status_code == 401
        assert (await client.post(setup + "/other", json={})).status_code == 401
        assert (await client.get(setup + "/renew")).status_code == 401
        for _ in range(admin_auth.MAX_FAILURES):
            response = await client.post(setup, json={"code": "wrong", "password": PASSWORD})
            assert response.status_code == 400
        blocked = await client.post(setup, json={"code": path.read_text().strip(), "password": PASSWORD})
        assert blocked.status_code == 429 and blocked.headers["Retry-After"] == "60"
        assert (await client.post(setup + "/renew", json={})).status_code == 200


async def test_renewal_window_is_independent_of_verification_and_preserves_valid_code(bootstrap, monkeypatch):
    from types import SimpleNamespace

    now = 1
    monkeypatch.setattr(admin_auth, "time", SimpleNamespace(monotonic=lambda: now))
    start, _, path = bootstrap
    setup = API_PATH + "/setup"
    renew = setup + "/renew"
    async with browser(start()) as client:
        old = path.read_text().strip()
        now += admin_auth.SETUP_SECONDS
        replies = await asyncio.gather(*(client.post(renew, json={}) for _ in range(admin_auth.MAX_RENEWALS + 1)))
        assert sum(response.status_code == 200 for response in replies) == admin_auth.MAX_RENEWALS
        blocked, = (response for response in replies if response.status_code == 429)
        assert blocked.headers["Retry-After"] == "60" and blocked.json()["error"] == "too_many_attempts"
        fresh = path.read_text().strip()
        assert fresh != old and not (await client.get(setup)).json()["expired"]
        now += admin_auth.ATTEMPT_WINDOW - 1
        assert (await client.post(renew, json={})).status_code == 429
        assert (await client.post(setup, json={"code": old, "password": PASSWORD})).status_code == 400
        now += 1
        assert (await client.post(renew, json={})).status_code == 200
        assert path.read_text().strip() == fresh
        for _ in range(admin_auth.MAX_RENEWALS - 1):
            assert (await client.post(renew, json={})).status_code == 200
        assert (await client.post(renew, json={})).status_code == 429
        assert (await client.post(setup, json={"code": fresh, "password": PASSWORD})).status_code == 200
        await sign_in(client)


async def test_setup_write_failure_is_retryable_and_refuses_damaged_credential(bootstrap, monkeypatch):
    start, directory, path = bootstrap
    async with browser(start()) as client:
        body = {"code": path.read_text().strip(), "password": "x" * 1024}

        def fail(*_):
            raise OSError

        with monkeypatch.context() as patch:
            patch.setattr(state, "write_json", fail)
            assert (await client.post(API_PATH + "/setup", json=body)).status_code == 503
        assert path.read_text().strip() == body["code"]
        damaged = directory / "admin-auth.json"
        directory.mkdir(exist_ok=True)
        damaged.write_bytes(b"{")
        assert (await client.post(API_PATH + "/setup", json=body)).status_code == 503
        assert damaged.read_bytes() == b"{"
        damaged.unlink()
        assert (await client.post(API_PATH + "/setup", json=body)).status_code == 200


async def test_setup_shutdown_cleans_code_and_locked_on_permission_failure(bootstrap, monkeypatch):
    start, directory, path = bootstrap
    app = start()
    async with app.router.lifespan_context(app):
        assert path.exists()
    assert not path.exists()
    if os.name == "nt":
        def reject(*_):
            raise PermissionError()
        monkeypatch.setattr(admin_setup, "_windows_private_file", reject)
    else:
        path.parent.chmod(0o755)
    async with browser(start()) as client:
        assert (await client.get("/")).status_code != 401
        assert (await client.get(API_PATH + "/setup")).json() == {
            "setupRequired": True, "expired": False, "codePath": None, "expiresInSeconds": 0,
        }
        assert (await client.post(API_PATH + "/setup", json={"code": "", "password": PASSWORD})).status_code == 503
        assert (await client.get(API_PATH + "/services")).status_code == 401
        assert not path.exists() and not (directory / "admin-auth.json").exists()


def test_setup_staging_cleanup_on_error_and_ownership_check(bootstrap, monkeypatch):
    start, directory, path = bootstrap

    def reject(*_):
        raise PermissionError()

    with monkeypatch.context() as patch:
        patch.setattr(admin_setup.os, "replace", reject)
        start()
    assert not path.exists() and not path.with_name(admin_setup.STAGING_NAME).exists()
    auth = AdminAuth(directory, run_directory=path.parent)
    code = path.read_text().strip()
    path.rename(path.with_suffix(".old"))
    path.write_text("not an issued code")
    with pytest.raises(AdminError, match="setup_unavailable"):
        auth.setup(code, PASSWORD)
    assert path.read_text() == "not an issued code"


def test_runtime_cleanup_removes_only_known_setup_files(tmp_path):
    from vastarmorai_service_manager.supervisor import cleanup_runtime_files

    run_id = "c" * 32
    directory = tmp_path / run_id
    directory.mkdir()
    unknown = directory / "unrelated.code"
    for path in (directory / admin_setup.CODE_NAME, directory / admin_setup.STAGING_NAME, unknown):
        path.touch()
    cleanup_runtime_files(tmp_path, {"runId": run_id})
    assert list(directory.iterdir()) == [unknown]


@pytest.mark.skipif(os.name != "nt", reason="Tests Windows setup file ACLs")
def test_windows_setup_private_acl(bootstrap):
    start, _, path = bootstrap
    start()
    check_acl = """
$ErrorActionPreference = 'Stop'
$acl = Get-Acl -LiteralPath $env:VAI_TEST_CODE_PATH
$rules = $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
if (-not $acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or $rules[0].IsInherited -or
    $rules[0].IdentityReference.Value -ne $sid.Value -or $rules[0].AccessControlType -ne 'Allow') { exit 1 }
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", check_acl],
                   env={**os.environ, "VAI_TEST_CODE_PATH": str(path)}, check=True, timeout=30)
