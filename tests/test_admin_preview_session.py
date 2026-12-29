"""An in-flight materials read belongs to the session that requested it."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from starlette.requests import ClientDisconnect

from tests.fixtures.materials_admin import BASE, PASSWORD, _browser, _login, server
from vastarmorai_service_manager import admin_auth
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.materials_sync import knowledge_admin, review_admin


_MARKER = b"synthetic-materials-content"
_PNG = b"\x89PNG\r\n\x1a\n" + _MARKER


def _reader(kind, scheduler, monkeypatch, pause):
    scheduler.intake = SimpleNamespace()
    if kind == "document":
        scheduler.repository.document = pause({"body": _MARKER.decode()})
        return BASE + "/document", {"path": "Products/test.md"}
    if kind == "review":
        monkeypatch.setattr(review_admin.sheets, "preview", pause(_PNG))
        return BASE + "/review-sheets/test/preview", {
            "version": 1, "revision": "current", "epoch": 2, "snapshot": "one", "itemId": "item",
        }
    params = {"id": "a" * 32}
    if kind == "original":
        monkeypatch.setattr(knowledge_admin.knowledge_store, "entry", lambda *a, **kw: {"name": "test.png"})
        monkeypatch.setattr(knowledge_admin.knowledge_store, "original", pause((_PNG, "test.png")))
        return BASE + "/knowledge/original", {**params, "revision": "current", "inline": 1}
    monkeypatch.setattr(knowledge_admin.knowledge_transfer, "imported", lambda repo: {})
    monkeypatch.setattr(knowledge_admin.knowledge_store, "entry", pause({
        "body": _MARKER.decode(), "stamp": "test", "revision": "current", "restriction": "", "fragments": [],
    }))
    return BASE + "/knowledge/entry", params


@pytest.mark.parametrize("kind", ["review", "original", "entry", "document"])
@pytest.mark.parametrize("change", ["logout", "password", "other-logout"])
async def test_materials_read_rechecks_original_session_after_worker(server, monkeypatch, kind, change):
    scheduler, app = server
    loop = asyncio.get_running_loop()
    started, resume = asyncio.Event(), threading.Event()

    def pause(result):
        def read(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(10), "The test did not release the worker"
            return result

        return read

    url, params = _reader(kind, scheduler, monkeypatch, pause)
    async with _browser(app) as client, _browser(app) as other:
        await _login(client)
        await _login(other)
        pending = asyncio.create_task(client.get(url, params=params))
        try:
            await asyncio.wait_for(started.wait(), 5)
            if change == "password":
                changed = await other.post(API_PATH + "/password", json={
                    "currentPassword": PASSWORD, "newPassword": "test-only replacement password",
                })
            else:
                actor = client if change == "logout" else other
                changed = await actor.post(API_PATH + "/logout", json={})
                await _login(actor)  # A subsequent login has its own session.
            assert changed.status_code == 200 and changed.json() == {"authenticated": False}
        finally:
            resume.set()
            response = await pending
        assert response.headers["cache-control"] == "no-store"
        if change == "other-logout":
            assert response.status_code == 200 and _MARKER in response.content
        else:
            assert response.status_code == 401 and response.json() == {"error": "login_required"}
            assert _MARKER not in response.content and "content-disposition" not in response.headers
        session = (await client.get(API_PATH + "/session")).json()
        assert session["authenticated"] == (change != "password")


async def test_successful_read_does_not_extend_a_session_expiring_during_head(server, monkeypatch):
    scheduler, app = server
    now = 100.0
    monkeypatch.setattr(admin_auth, "time", SimpleNamespace(monotonic=lambda: now))

    def expire(path):
        nonlocal now
        now += 1
        return {"body": _MARKER.decode()}

    async with _browser(app) as client:
        await _login(client)
        now += admin_auth.SESSION_SECONDS - 1
        url = BASE + "/document?path=Products/doc.md"
        assert (await client.get(url)).status_code == 200
        scheduler.repository.document = expire
        response = await client.head(url)
        assert response.status_code == 401 and not response.content
        assert response.headers["cache-control"] == "no-store"


async def test_logout_after_headers_stops_the_body_without_a_second_response(server):
    _, app = server
    messages = []
    async with _browser(app) as client:
        await _login(client)

        async def interrupt(scope, receive, send):
            async def record(message):
                messages.append(message["type"])
                await send(message)
                if message["type"] == "http.response.start":
                    assert message["status"] == 200
                    changed = await client.post(API_PATH + "/logout", json={})
                    assert changed.status_code == 200

            await app(scope, receive, record)

        async with _browser(interrupt) as reader:
            reader.cookies.update(client.cookies)
            with pytest.raises(ClientDisconnect):
                await reader.get(BASE + "/document", params={"path": "Products/doc.md"})
        assert messages == ["http.response.start"]
