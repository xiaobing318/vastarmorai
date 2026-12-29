"""Exercise the real loopback guards, task admission, and one-use file downloads."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from tests.portable_materials import localize
from vastarmorai_service_manager import admin, admin_auth, state
from vastarmorai_service_manager.materials_sync import downloads


BASE = admin_auth.API_PATH + "/materials-sync"
ORIGIN = "http://127.0.0.1:31811"
PASSWORD = "test only materials admin"
DIGEST = "a" * 64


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
    state.write_json(config, state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json"))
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


async def test_materials_admin_browsing_and_revision(server):
    scheduler, app = server
    async with _browser(app) as client:
        for route in ("status", "settings", "versions", "documents", "history", "reviews", "tickets/test", "download/test"):
            assert (await client.get(BASE + "/" + route)).status_code == 401
        await _login(client)
        status = (await client.get(BASE + "/status")).json()
        assert status == {"available": True, "version": 2, "previousVersion": 1, "running": False}
        result = await client.get(BASE + "/documents?section=Products&q=型号&page=2&pageSize=40")
        assert result.json() == {"filter": ["Products", "型号", 2, 40]}
        assert (await client.get(BASE + "/document?path=Products/doc.md")).json()["body"] == "资料"
        assert (await client.get(BASE + "/history")).json()["items"] == [{"id": "old"}]
        assert (await client.get(BASE + "/report?id=old")).json() == {"id": "old"}
        for query in ("?page=0", "?pageSize=101", "?section=other", "?q=%00"):
            assert (await client.get(BASE + "/documents" + query)).status_code == 400
        assert (await client.get(BASE + "/document?path=missing")).status_code == 404
        assert (await client.get(BASE + "/report?id=missing")).status_code == 404
        settings = (await client.get(BASE + "/settings")).json()
        settings["settings"].update(enabled=True, dailyAt="08:10")
        updated = await client.put(BASE + "/settings", json=settings)
        assert updated.status_code == 200 and updated.json()["settings"] == settings["settings"]
        assert (await client.put(BASE + "/settings", json=settings)).status_code == 409
        scheduler.available = False
        assert (await client.get(BASE + "/status")).json() == {"available": False}
        assert (await client.post(BASE + "/update", json={})).status_code == 503


async def test_settings_options_are_opt_in_and_read_only(server, monkeypatch):
    scheduler, app = server
    scheduler.available = False
    monkeypatch.setattr("os.process_cpu_count", lambda: 11)
    url = BASE + "/settings"
    async with _browser(app) as client:
        assert (await client.get(url + "?options=1")).status_code == 401
        await _login(client)
        original = (await client.get(url)).raise_for_status().json()
        assert original.keys() == {"settings", "revision"}
        extended = (await client.get(url + "?options=1")).raise_for_status().json()
        options = extended["options"]
        assert extended == {**original, "options": options}
        assert options.keys() == {"ranges", "presets", "autoThreads"}
        assert options["autoThreads"] == 5
        assert options["ranges"] == {
            "requestsPerSecond": {"minimum": 1, "maximum": 8}, "maxInFlight": {"minimum": 1, "maximum": 24},
            "parserThreads": {"minimum": 1, "maximum": 32}, "networkRetries": {"minimum": 0, "maximum": 5},
            "maxRoundMinutes": {"minimum": 5, "maximum": 180}, "maxRequests": {"minimum": 100, "maximum": 10000},
        }
        balanced = {key: original["settings"][key] for key in options["ranges"]}
        assert options["presets"] == {
            "conservative": {"requestsPerSecond": 2, "maxInFlight": 4, "parserThreads": 2,
                             "networkRetries": 2, "maxRoundMinutes": 45, "maxRequests": 2000},
            "balanced": balanced, "performance": {**balanced, "requestsPerSecond": 8, "maxInFlight": 24},
        }
        assert (await client.put(url, json=extended)).status_code == 400
        assert (await client.get(url + "?options=0")).json() == original
        saved = (await client.put(url + "?options=1", json=original)).raise_for_status().json()
        assert saved == original


async def test_busy_settings_check_revision_then_validation_before_limit_conflicts(server):
    scheduler, app = server
    scheduler.running = True
    url = BASE + "/settings"
    async with _browser(app) as client:
        await _login(client)
        original = (await client.get(url)).raise_for_status().json()
        path = state.default_config_path()
        content = path.read_bytes()
        schedule = {"enabled": True, "dailyAt": "07:30"}
        invalid = {**schedule, "parserThreads": True, "maxInFlight": 1}
        stale = await client.put(url, json={"revision": "old", "settings": invalid})
        assert stale.status_code == 409 and stale.json()["error"] == "stale_revision"
        for settings in (invalid, {}, {**schedule, "unknown": 3}, {**schedule, "maxRequests": 99}):
            response = await client.put(url, json={"revision": original["revision"], "settings": settings})
            assert response.status_code == 400 and response.json()["error"] == "invalid_settings"
        for key, value in (("requestsPerSecond", 2), ("maxInFlight", 10), ("parserThreads", 2),
                           ("networkRetries", 0), ("maxRoundMinutes", 60), ("maxRequests", 500)):
            change = {"revision": original["revision"], "settings": {key: value}}
            response = await client.put(url, json=change)
            assert response.status_code == 409 and response.json()["error"] == "materials_busy"
        assert path.read_bytes() == content
        assert not scheduler.repository.path.with_name("materials.activation.json").exists()
        change = {**schedule, "parserThreads": "auto", "idleSeconds": 10}
        saved = (await client.put(url, json={"revision": original["revision"], "settings": change})).raise_for_status()
        assert saved.json()["settings"] == original["settings"] | change
        assert saved.json() == (await client.get(url)).json()
        for patch in ({"dailyAt": "12:00"}, {"maxVersions": 2}, {"enabled": False}):
            previous = saved.json()
            update = {"revision": previous["revision"], "settings": patch}
            saved = (await client.put(url, json=update)).raise_for_status()
            assert saved.json()["settings"] == previous["settings"] | patch


@pytest.mark.parametrize("content", ["{}", "not json"])
async def test_hot_enable_rejects_foreign_activation_before_writing_settings(server, content):
    scheduler, app = server
    path = scheduler.repository.path.with_name("materials.activation.json")
    path.write_text(content, encoding="utf-8")
    async with _browser(app) as client:
        await _login(client)
        original = (await client.get(BASE + "/settings")).json()
        change = {**original, "settings": {**original["settings"], "enabled": True}}
        result = await client.put(BASE + "/settings", json=change)
        assert result.status_code == 503 and result.json()["error"] == "settings_write_failed"
        assert (await client.get(BASE + "/settings")).json() == original
        assert path.read_text(encoding="utf-8") == content


async def test_command_guards_and_rollback_version(server):
    scheduler, app = server
    async with _browser(app) as client:
        await _login(client)
        for route in ("check", "update", "rollback", "asset", "export", "supplement", "review"):
            for headers in ({"X-CSRF-Token": "invalid"}, {"Origin": "https://example.org"}):
                assert (await client.post(BASE + "/" + route, json={}, headers=headers)).status_code == 403
        for route, data in (("update", {"url": "example"}), ("asset", {"sha256": "../a"}),
                            ("asset", {"sha256": None}), ("rollback", {}),
                            ("rollback", {"version": 2, "previousVersion": True})):
            assert (await client.post(BASE + "/" + route, json=data)).status_code == 400
        conflict = await client.post(BASE + "/rollback", json={"version": 3, "previousVersion": 2})
        assert conflict.status_code == 409 and conflict.json()["error"] == "stale_revision"
        for action in ("rollback", "check", "update", "supplement"):
            scheduler.running = False
            payload = {"version": 2, "previousVersion": 1} if action == "rollback" else {}
            response = await client.post(BASE + "/" + action, json=payload)
            assert response.status_code == 202 and response.json() == {"taskId": action + "-task"}
            assert (await client.post(BASE + "/update", json={})).status_code == 409
        assert app.state.writes.drain()
        assert (await client.post(BASE + "/export", json={})).status_code == 503


async def test_review_accepts_only_current_scoped_identifiers(server):
    scheduler, app = server
    async with _browser(app) as client:
        await _login(client)
        payload = {"version": 2, "revision": "current", "ids": ["a", "b"], "action": "approve"}
        for invalid in ({"version": True}, {"revision": None}, {"ids": ["a", "a"]}, {"ids": []},
                        {"ids": [str(i) for i in range(51)]}, {"ids": [None]}, {"action": "edit"},
                        {"text": "untrusted change"}, {"ids": "a"}):
            assert (await client.post(BASE + "/review", json=payload | invalid)).status_code == 400
        assert (await client.post(BASE + "/supplement", json={"url": "example"})).status_code == 400
        stale = await client.post(BASE + "/review", json=payload | {"revision": "old"})
        assert stale.status_code == 409 and stale.json()["error"] == "stale_revision"
        response = await client.post(BASE + "/review", json=payload)
        assert response.status_code == 202 and response.json() == {"taskId": "review-task"}
        assert scheduler.review == payload
        assert (await client.post(BASE + "/supplement", json={})).status_code == 409


async def _export(client, digest=None, **selection):
    response = await client.post(BASE + ("/asset" if digest else "/export"),
                                 json={"sha256": digest, **selection} if digest else selection)
    assert response.status_code == 202
    path = BASE + "/tickets/" + response.json()["taskId"]
    async with asyncio.timeout(5):
        while True:
            status = await client.get(path)
            if status.json()["status"] != "pending":
                return path, status.json()
            await asyncio.sleep(0.005)


_DOC_PATH = "Products/card.md"
_DOC = """+++
section = "Products"
title = "产品"
page_type = "product_detail"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
+++

# 产品

- 型号：AH-CARD
"""


@pytest.fixture
async def export_server(server):
    """Even a legacy empty request must be tied to a real database revision."""
    from vastarmorai_service_manager.materials_sync.repository import Repository

    scheduler, app = server
    repo = Repository(scheduler.repository.path)
    seed = repo.path.parent / "seed"
    (seed / _DOC_PATH).parent.mkdir(parents=True)
    (seed / _DOC_PATH).write_text(_DOC, encoding="utf-8")
    repo.initialize(seed)
    scheduler.repository = repo
    return scheduler, app


@pytest.mark.parametrize("change", ["exit", "ambiguous", "worker", "effort", "identity", "visual",
                                    "generation", "queue", "runtime", "library"])
async def test_public_preview_stats_do_not_outlive_the_worker_or_generation(server, monkeypatch, change):
    from tests.test_materials_vision import _runtime
    from vastarmorai_service_manager.materials_sync import preview_store, vision_model

    scheduler, app = server
    runtime = scheduler.vision = _runtime()
    runtime._resident = (1, 2, 3)
    runtime._weights = {"model": "identity"}
    runtime.identities = {"visual": "visual"}
    runtime.preview_generation = "one"
    queue = scheduler.intake = SimpleNamespace(preview_generation="one")
    scheduler.status = lambda: scheduler.vision.snapshot()
    scheduler.repository.overview = lambda: {"revision": "v1"}
    head = SimpleNamespace(revision="v1")
    scheduler.repository.head = lambda: head
    monkeypatch.setattr(vision_model, "alive", lambda _: change != "exit")
    if change == "ambiguous":
        runtime._resident = None

    def scan(intake, model):
        assert model == "visual" and intake is queue and not runtime._lock.locked()
        if change in ("exit", "ambiguous"):
            pytest.fail("Statistics requested on an unverified worker")
        if change == "worker":
            runtime._resident = (2, 3, 4)
        elif change == "effort":
            runtime.reasoning_changed()
        elif change == "identity":
            runtime._weights["model"] = "other"
        elif change == "visual":
            runtime.identities["visual"] = "other"
        elif change == "generation":
            queue.preview_generation = runtime.preview_generation = "two"
        elif change == "queue":
            scheduler.intake = SimpleNamespace(preview_generation="one")
        elif change == "runtime":
            scheduler.vision = _runtime()
        elif change == "library":
            head.revision = "v2"
        return {"allowed": 7, "unavailable": False}

    monkeypatch.setattr(preview_store, "stats", scan)
    async with _browser(app) as client:
        await _login(client)
        result = (await client.get(BASE + "/status")).raise_for_status().json()
        assert result["available"] and result["revision"] == "v1"
        counts = result["publicPreview"]
        assert counts["unavailable"] and counts["refreshing"] and not counts["allowed"]
        scheduler.intake, scheduler.vision = queue, runtime
        runtime._resident, runtime._bound_epoch = (3, 4, 5), runtime._policy_epoch
        runtime.identities["visual"] = "visual"
        head.revision = "v1"
        change = "recovered"
        result = (await client.get(BASE + "/status")).raise_for_status().json()
        assert result["publicPreview"] == {"allowed": 7, "unavailable": False}


async def test_admin_can_only_disable_current_official_previews_even_without_claims(export_server):
    from tests.evidence_fixtures import reviewed
    from tests.test_official_previews import KEY, _search, _site
    from vastarmorai_service_manager.materials_sync import catalog, preview_refs, preview_store
    from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake

    scheduler, app = export_server
    repo = scheduler.repository
    _site(repo)
    copy = repo.sources()[KEY]["understanding"]
    copy["fragments"][0].update(pending=[], candidates=[], proofs=[],
                                 observations=["树枝上有花朵"], observationModel="viewer")
    reviewed(copy, official=True)
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={KEY: copy}), parent)
    scheduler.intake = queue = Intake(repo)
    revision = repo.head().revision
    target, = preview_store.targets(queue, revision, "viewer")
    preview_store.save_review(queue, revision, "viewer", target, 1, "allowed")
    items = [i for i in _search(repo, "实际工作环境记录")[0] if "visual" in i["proof"]]
    item, = preview_refs.register(queue, "reader", "viewer", revision, items)
    path = BASE + "/official-previews"
    params = {"revision": revision}
    async with _browser(app) as client:
        assert (await client.get(path, params=params)).status_code == 401
        assert (await client.post(path, json={})).status_code == 401
        await _login(client)
        for query in ("", "?revision=", "?revision=1&revision=2", "?revision=1&key=unknown"):
            assert (await client.get(path + query)).status_code == 400
        assert (await client.get(path, params={"revision": "old"})).status_code == 409
        result = (await client.get(path, params=params)).raise_for_status().json()
        original, = result["items"]
        assert result["revision"] == revision
        assert original == dict(key=original["key"], owner=KEY, name="poster.png", location="图片 总览", blocked=False)
        body = {**params, "key": original["key"]}
        assert (await client.post(path, json=body, headers={"X-CSRF-Token": "wrong"})).status_code == 403
        for invalid in ({"action": "allow"}, {"revision": None}, {"key": None}, {"key": "path/to/file"}):
            assert (await client.post(path, json=body | invalid)).status_code == 400
        for invalid in ({"revision": "old"}, {"key": "0" * 64}):
            assert (await client.post(path, json=body | invalid)).status_code == 409
        assert app.state.writes.drain()
        assert (await client.post(path, json=body)).status_code == 503
        app.state.writes.resume()
        renderer = preview_refs.Renderer()
        assert renderer.read(queue, "reader", "viewer", item["ref"], "info", 0, 0)["width"] == 30
        assert (await client.post(path, json=body)).raise_for_status().json() == {"blocked": True}
        assert (await client.get(path, params=params)).status_code == 409
        assert (await client.post(path, json=body)).status_code == 409
        latest = repo.head().revision
        assert latest != revision
        listed = (await client.get(path, params={"revision": latest})).raise_for_status().json()
        current, = listed["items"]
        assert current["key"] != original["key"]
        assert current == original | {"blocked": True, "key": current["key"]}
        assert (await client.post(path, json=body | {"revision": latest})).status_code == 409
        assert not preview_refs.register(queue, "reader", "viewer", latest, items)
        with pytest.raises(catalog.StaleRevision):
            renderer.read(Intake(repo), "reader", "viewer", item["ref"], "info", 0, 0)


@pytest.mark.parametrize("asset", [False, True])
@pytest.mark.parametrize("endpoint", ["ticket", "claim"])
async def test_legacy_requests_bind_revision_and_reject_withdrawal(export_server, asset, endpoint):
    scheduler, app = export_server
    repo = scheduler.repository
    digest = repo.put_blob(b"image")
    repo.refresh(1, sources={}, assets={"img": {"mime": "image/png", "sha256": digest}},
                 links={_DOC_PATH: ["img"]})
    async with _browser(app) as client:
        await _login(client)
        ticket, ready = await _export(client, digest if asset else None)
        latest = repo.overview()["latestVersionName"]
        assert ready["filename"] == (digest + ".png" if asset else f"materials-all-{latest}.sqlite3")
        repo.restrict({_DOC_PATH: "核验失效"})
        response = await client.get(ticket if endpoint == "ticket" else ready["url"])
        assert response.status_code == 409 and response.json()["error"] == "stale_revision"
        assert (await client.get(ready["url"])).status_code == 404
        assert not list(repo.path.parent.glob(downloads.EXPORT_PREFIX + "*"))


@pytest.mark.parametrize("cancel", [False, True])
async def test_ticket_poll_and_claim_racing_with_withdrawal_or_cancellation(export_server, monkeypatch, cancel):
    from vastarmorai_service_manager.materials_sync import catalog

    scheduler, app = export_server
    repo = scheduler.repository
    async with _browser(app) as client:
        await _login(client)
        ticket, ready = await _export(client)
        verify = catalog.ensure
        waiting, release = threading.Barrier(3), threading.Event()

        def paused(*args, **kwargs):
            waiting.wait(5)
            assert release.wait(5)
            return verify(*args, **kwargs)

        monkeypatch.setattr(catalog, "ensure", paused)
        concurrent = asyncio.gather(client.get(ticket), client.get(ready["url"]))
        try:
            await asyncio.to_thread(waiting.wait, 5)
            if cancel:
                assert (await client.request("DELETE", ticket, json={})).status_code == 204
            else:
                repo.restrict({_DOC_PATH: "核验失效"})
        finally:
            release.set()
        for response in await concurrent:
            if cancel:
                assert response.status_code == 404 and response.json()["error"] == "materials_not_found"
            else:
                assert response.status_code == 409 and response.json()["error"] == "stale_revision"
        assert not list(repo.path.parent.glob(downloads.EXPORT_PREFIX + "*"))


@pytest.fixture
async def history_server(server, monkeypatch):
    """After a rollback, the newest, active, selected and prepared versions all differ."""
    from vastarmorai_service_manager.materials_sync import repository
    from vastarmorai_service_manager.materials_sync.repository import Repository

    # 不同时区和跨日时间，确认文件名与版本选择一致。
    created = "2026-12-17T15:59:59.999999Z"
    monkeypatch.setattr(repository, "_now", lambda: created)
    scheduler, app = server
    root = scheduler.repository.path.parent
    seed, local = root / "seed", root / "local"
    (seed / _DOC_PATH).parent.mkdir(parents=True)
    (seed / _DOC_PATH).write_text(_DOC, encoding="utf-8")
    local.mkdir()
    (local / "machine-only.txt").write_text("local", encoding="utf-8")
    repo = Repository(scheduler.repository.path)
    repo.initialize(seed, local)
    scheduler.repository = repo
    repo.start("report-only", "check")
    repo.finish("report-only", "success", {"complete": True})
    for version, created in ((2, "2026-12-17T16:00:00.100000Z"), (3, "2026-12-17T08:00:01.000001-08:00")):
        asset = repo.put_blob(f"image-only-{version}".encode())
        html = repo.put_blob(f"<html>page-only-{version}</html>".encode())
        candidate = repo.stage(
            version - 1, {_DOC_PATH: _DOC + f"body-only-{version}"},
            sources={_DOC_PATH: {"htmlSha256": html}},
            assets={"image": {"sha256": asset, "mime": "image/png"}}, links={_DOC_PATH: ["image"]},
        )
        repo.activate(candidate, version - 1)
    repo.rollback(1)
    repo.restrict_versions({2: {_DOC_PATH: "核验已撤回"}}, withdrawn={"image": True})
    repo.start("live-only", "update")
    repo.stage(1, {_DOC_PATH: _DOC + "candidate-only"})
    async with _browser(app) as client:
        await _login(client)
        yield client, repo


async def test_confirmed_catalog_and_stale_ticket_after_restriction(history_server):
    client, repo = history_server
    status = (await client.get(BASE + "/status")).json()
    catalog = (await client.get(BASE + "/versions")).json()
    assert status["version"] == catalog["version"] == 1
    assert status["latestVersion"] == catalog["latestVersion"] == 3
    assert status["versionName"] == catalog["versionName"] == "2026-12-17-23-59-59"
    assert status["latestVersionName"] == catalog["latestVersionName"] == "2026-12-18-00-00-01"
    assert [item["version"] for item in catalog["items"]] == [3, 2, 1]
    assert [item["versionName"] for item in catalog["items"]] == [
        "2026-12-18-00-00-01", "2026-12-18-00-00-00", "2026-12-17-23-59-59",
    ]
    item = catalog["items"][1]
    assert item["restrictedCount"] == item["documentCount"] == item["verifiedCount"] == item["assetCount"] == 1
    assert item["assetBytes"] == len(b"image-only-2") and item["sections"] == {"Products": 1}
    selection = {"version": 2, "revision": catalog["revision"]}
    assert catalog["revision"] == status["revision"]
    page = (await client.get(BASE + "/documents", params={**selection, "q": "body-only-2"})).json()
    assert page["total"] == 1 and page["version"] == 2 and page["items"][0]["restricted"]
    row = (await client.get(BASE + "/document", params={**selection, "path": _DOC_PATH})).json()
    assert row["identity"] == repo.identities(2)[_DOC_PATH] and row["htmlArchive"] == "stored"
    assert row["body"].endswith("body-only-2") and row["restriction"] == "核验已撤回"
    digest = row["assets"][0]["sha256"]
    _, ticket = await _export(client, digest, **selection)
    assert (await client.get(ticket["url"])).content == b"image-only-2"
    _, ticket = await _export(client, digest, **{**selection, "version": 3})
    assert ticket == {"status": "failed"}
    assert (await client.get(BASE + "/documents", params={**selection, "version": 4})).status_code == 409
    _, ticket = await _export(client, **selection)
    asset_ticket, _ = await _export(client, digest, **selection)
    repo.restrict({_DOC_PATH: "再次变更"})
    for response in (
        await client.get(ticket["url"]),
        await client.get(asset_ticket),
        await client.get(BASE + "/documents", params=selection),
        await client.get(BASE + "/document", params={**selection, "path": _DOC_PATH}),
        await client.post(BASE + "/asset", json={**selection, "sha256": digest}),
        await client.post(BASE + "/export", json=selection),
        await client.post(BASE + "/export", json={"revision": selection["revision"]}),
    ):
        assert response.status_code == 409 and response.json()["error"] == "stale_revision"
    assert not list(repo.path.parent.glob(downloads.EXPORT_PREFIX + "*"))


async def test_version_selection_requires_valid_credentials_and_targets(server):
    scheduler, app = server

    def submit(action, *, expected, revision):
        assert action == "rollback" and expected == (7, 2)
        if revision != "current":
            raise ValueError("stale")
        return "switch"

    scheduler.submit = submit
    async with _browser(app) as client:
        await _login(client)
        for query in ("version=1", "revision=old", "version=0&revision=old", "version=1&version=3&revision=old"):
            assert (await client.get(BASE + "/documents?" + query)).status_code == 400
        for route, body in (("asset", {"sha256": DIGEST, "revision": "old"}),
                            ("export", {"version": 1}), ("export", {"version": True, "revision": "current"}),
                            ("export", {"version": 1, "revision": None}), ("export", {"directory": "/tmp"}),
                            ("rollback", {"version": 7, "targetVersion": 2}),
                            ("rollback", {"version": 7, "targetVersion": 2, "previousVersion": 6, "revision": "old"})):
            assert (await client.post(BASE + "/" + route, json=body)).status_code == 400
        request = {"version": 7, "targetVersion": 2, "revision": "current"}
        assert (await client.post(BASE + "/rollback", json={**request, "revision": "old"})).status_code == 409
        assert (await client.post(BASE + "/rollback", json=request)).json() == {"taskId": "switch"}


async def test_revision_change_between_admission_and_preparation_is_a_conflict(history_server, monkeypatch):
    from vastarmorai_service_manager.materials_sync import backup

    client, repo = history_server
    export = backup.export_database

    def after_safety_change(*args, **kwargs):
        repo.restrict({_DOC_PATH: "原件已失效"})
        return export(*args, **kwargs)

    monkeypatch.setattr(backup, "export_database", after_safety_change)
    response = await client.post(BASE + "/export", json={"version": 2, "revision": repo.head().revision})
    assert response.status_code == 202
    ticket = BASE + "/tickets/" + response.json()["taskId"]
    async with asyncio.timeout(5):
        while (status := await client.get(ticket)).status_code == 200:
            assert status.json()["status"] == "pending"
            await asyncio.sleep(0.005)
    assert status.status_code == 409 and status.json()["error"] == "stale_revision"
    assert (await client.get(ticket)).status_code == 404
    assert not list(repo.path.parent.glob(downloads.EXPORT_PREFIX + "*"))


@pytest.mark.parametrize("single", [True, False])
async def test_portable_export_rebuilds_only_requested_history_and_reachable_blobs(history_server, single):
    from vastarmorai_mcp_materials import database
    from vastarmorai_service_manager.materials_sync.repository import Repository

    client, repo = history_server
    _, ticket = await _export(client, revision=repo.head().revision, **({"version": 2} if single else {}))
    response = await client.get(ticket["url"])
    assert response.status_code == 200 and ticket["filename"] in response.headers["content-disposition"]
    assert ticket["filename"] == ("materials-2026-12-18-00-00-00.sqlite3" if single
                                  else "materials-all-2026-12-18-00-00-01.sqlite3")
    for marker in (b"candidate-only", b"live-only", b"report-only", b"machine-only.txt", repo.head().uuid.encode()):
        assert marker not in response.content
    for marker in (b"body-only-3", b"page-only-3", b"image-only-3"):
        assert (marker in response.content) == (not single)
    db = Repository(repo.path.parent / "target" / "materials.sqlite3")
    db.path.parent.mkdir()
    db.path.write_bytes(response.content)
    assert db.head().epoch == repo.head().epoch
    localize(db.path)
    db.initialize(db.path.parent / "missing-seed")
    head = db.head()
    assert head.pending is None and head.uuid != repo.head().uuid and head.epoch == repo.head().epoch + 1
    assert (head.active, head.previous) == ((2, None) if single else (1, 3))
    assert db.confirmed_versions() == ((2,) if single else (3, 2, 1))
    assert db.snapshot(2).restrictions == {_DOC_PATH: "核验已撤回"} and db.withdrawn() == {"image"}
    assert not db.maintenance("localChanges") and not db.report("live-only")
    assert not db.report("report-only")
    with database.reader(db.path) as restored:
        history = restored.execute("SELECT kind,status,progress,report FROM tasks").fetchall()
        assert history == ([] if single else [("check", "success", "{}", '{"complete":true}')])
    for version in db.confirmed_versions():
        assert db.snapshot(version).documents == repo.snapshot(version).documents
        assert db.identities(version) == repo.identities(version)
        assert db.links(version) == repo.links(version) and db.assets(version) == repo.assets(version)
    with database.reader(db.path) as source:
        assert not source.execute("SELECT 1 FROM sqlite_schema WHERE name='vectors'").fetchone()
        assert source.execute("SELECT count(*) FROM blobs").fetchone()[0] == (2 if single else 4)
        assert not source.execute("PRAGMA foreign_key_check").fetchone()
    assert db.stage(head.active, {_DOC_PATH: _DOC + "new"}) > 4


async def test_single_export_omits_deleted_seed_and_unrelated_observations(server):
    from vastarmorai_service_manager.materials_sync.repository import Repository

    scheduler, app = server
    repo = Repository(scheduler.repository.path)
    seed = repo.path.parent / "seed"
    retired = "Products/former.md"
    (seed / _DOC_PATH).parent.mkdir(parents=True)
    (seed / _DOC_PATH).write_text(_DOC, encoding="utf-8")
    retired_text = _DOC.replace("AH-CARD", "AH-PAST") + "\nretired-only-raw"
    (seed / retired).write_text(retired_text, encoding="utf-8")
    repo.initialize(seed)
    scheduler.repository = repo
    identities = repo.identities()
    repo.set_missing({identity: 1 for identity in identities.values()})
    repo.activate(repo.stage(1, {retired: None}), 1)
    repo.restrict_versions({2: {_DOC_PATH: "待复核"}}, withdrawn={"unavailable-image": True})
    async with _browser(app) as client:
        await _login(client)
        for single in (True, False):
            _, ready = await _export(client, revision=repo.head().revision, **({"version": 2} if single else {}))
            data = (await client.get(ready["url"])).content
            assert (b"retired-only-raw" in data) == (not single)
            assert (identities[retired].encode() in data) == (not single)
            db = Repository(repo.path.parent / str(single) / "materials.sqlite3")
            db.path.parent.mkdir()
            db.path.write_bytes(data)
            localize(db.path)
            db.initialize(db.path.parent / "missing-seed")
            assert db.maintenance("reviewed") == ({_DOC_PATH: _DOC} if single else repo.maintenance("reviewed"))
            expected = {identities[_DOC_PATH]: 1} if single else repo.maintenance("missing")
            assert db.maintenance("missing") == expected
            assert db.withdrawn() == {"unavailable-image"} and db.snapshot().restrictions == {_DOC_PATH: "待复核"}


async def test_selected_export_scopes_the_shipped_audit_manifests(server):
    from vastarmorai_service_manager.materials_sync.comparison import asset_key, seed_hashes, seed_pages
    from vastarmorai_service_manager.materials_sync.repository import Repository

    scheduler, app = server
    repo = Repository(scheduler.repository.path)
    repo.initialize(Path(__file__).resolve().parents[1] / "src/vastarmorai-materials")
    scheduler.repository = repo
    seed = repo.maintenance("source-manifest")
    product = seed["products"][0]
    driver = seed["drivers"][0]
    article = seed["wechat"]["articles"][0]
    paths = {row["document_path"] for row in (product, driver, article)}
    removed = {path: None for path in repo.snapshot().documents.keys() - paths}
    repo.activate(repo.stage(1, removed), 1)
    async with _browser(app) as client:
        await _login(client)
        _, ready = await _export(client, version=2, revision=repo.head().revision)
        data = (await client.get(ready["url"])).content
    for key in ("products", "drivers", "news"):
        assert seed[key][-1]["document_path"].encode() not in data
    assert seed["products"][-1]["model"].encode() not in data
    assert b"wallpaper-download-dimensions" not in data
    target = Repository(repo.path.parent / "excerpt" / "materials.sqlite3")
    target.path.parent.mkdir()
    target.path.write_bytes(data)
    localize(target.path)
    target.initialize(target.path.parent / "absent")
    assert target.snapshot().documents.keys() == paths
    manifest = target.maintenance("source-manifest")
    assert manifest["products"] == [product] and manifest["drivers"] == [driver] and manifest["news"] == []
    assert manifest["wechat"]["articles"] == [article]
    assert all(e["identity"] == article["identity"] for a in manifest["wechat"]["albums"] for e in a["entries"])
    assert manifest["counts"]["distinct_wechat_articles"] == 1
    assert not manifest["wallpapers"] and not manifest["dealers"] and not manifest["shops"]
    assert all(r["page_url"] == product["source_url"] for i in manifest["image_evidence"]["items"]
               for r in i["references"])
    assert manifest["image_evidence"]["scope"]["product_description_references"] == len(product["description_image_urls"])
    assert manifest["image_evidence"]["counts"]["visual_statuses"] == {"verified": 8}
    assert "ocr_frames_or_tiles" not in manifest["image_evidence"]["scope"]
    assert seed_pages(manifest)[asset_key(product["source_url"])] == product["html_sha256"]
    for url in product["description_image_urls"]:
        assert seed_hashes(manifest)[asset_key(url)] == seed_hashes(seed)[asset_key(url)]
    parameters = manifest["parameter_attachments"]
    differences = target.maintenance("parameter-source-differences")
    assert differences["summary"] == parameters["summary"] and parameters["unique_files"] == 1
    assert differences["summary"]["products"] == 1 and differences["products"][0]["model"] == product["model"]
    assert "worksheet_cells" not in parameters["summary"]
    assert target.maintenance("manual-downloads")["counts"]["other_resources"] == 0
    assert {r["id"] for r in target.maintenance("source-conflicts")["items"]} == {
        "absent-image-footnote-context", "r9700-mistral-source-label"}
    assert repo.maintenance("source-manifest") == seed


@pytest.mark.parametrize("asset", [False, True])
async def test_single_use_session_bound_download_and_cleanup(export_server, monkeypatch, asset):
    from vastarmorai_service_manager.materials_sync import backup

    _, app = export_server
    paths = []

    def save(db, target, cancelled, **selection):
        assert not cancelled()
        paths.append(target.parent)
        target.write_bytes(b"snapshot")
        return "materials.sqlite3"

    def save_asset(db, digest, target, **selection):
        assert digest == DIGEST
        save(db, target, lambda: False)
        return "picture.png"

    monkeypatch.setattr(backup, "export_database", save)
    monkeypatch.setattr(backup, "export_asset", save_asset)
    async with _browser(app) as alice, _browser(app) as bob:
        await _login(alice)
        await _login(bob)
        ticket, result = await _export(alice, DIGEST if asset else None)
        url = result["url"]
        assert url.startswith(BASE + "/download/") and result["status"] == "ready"
        assert (await bob.get(ticket)).status_code == 404
        assert (await bob.get(url)).status_code == 404
        assert (await alice.head(url)).status_code == 405
        assert (await alice.get(url, headers={"Range": "bytes=0-1"})).status_code == 416
        assert app.state.writes.active == 0
        first, second = sorted(await asyncio.gather(alice.get(url), alice.get(url)), key=lambda r: r.status_code)
        assert first.status_code == 200 and first.content == b"snapshot"
        assert first.headers["content-disposition"].startswith("attachment;")
        assert first.headers["cache-control"] == "no-store"
        assert second.status_code == 404 and (await alice.get(ticket)).status_code == 404
        assert not paths[0].exists()


async def test_cancel_ready_ticket_requires_its_own_session_and_frees_export_slot(export_server):
    scheduler, app = export_server
    async with _browser(app) as alice, _browser(app) as bob:
        await _login(alice)
        ticket, ready = await _export(alice)
        assert (await bob.request("DELETE", ticket, json={})).status_code == 401
        await _login(bob)
        assert (await bob.request("DELETE", ticket, json={})).status_code == 404
        for headers in ({"X-CSRF-Token": "wrong"}, {"Origin": "https://example.org"}):
            assert (await alice.request("DELETE", ticket, headers=headers, json={})).status_code == 403
        assert (await alice.request("DELETE", ticket, json={"filename": "snapshot"})).status_code == 400
        assert (await alice.get(ticket)).json() == ready
        scheduler.available = False  # Cleanup must survive a disabled scheduler.
        assert (await alice.request("DELETE", ticket, json={})).status_code == 204
        assert (await alice.get(ready["url"])).status_code == 404
        assert (await alice.get(ticket)).status_code == 404
        assert (await alice.request("DELETE", ticket, json={})).status_code == 404
        assert not list(scheduler.repository.path.parent.glob(downloads.EXPORT_PREFIX + "*"))
        scheduler.available = True
        _, replacement = await _export(alice)
        assert replacement["url"] != ready["url"] and (await alice.get(replacement["url"])).status_code == 200


async def test_cancel_pending_ticket_waits_for_worker_before_cleanup_and_unlock(export_server, monkeypatch):
    from vastarmorai_service_manager.materials_sync import backup

    scheduler, app = export_server
    started, stopped, release = threading.Event(), threading.Event(), threading.Event()
    writes = app.state.writes
    paths = []

    def prepare(db, target, cancelled, **selection):
        paths.append(target.parent)
        target.write_bytes(b"partial")
        started.set()
        while not release.wait(.005):
            if cancelled():
                stopped.set()
                assert release.wait(5)
                raise InterruptedError
        return "materials.sqlite3"

    monkeypatch.setattr(backup, "export_database", prepare)
    async with _browser(app) as alice, _browser(app) as bob:
        await _login(alice)
        await _login(bob)
        result = await alice.post(BASE + "/export", json={})
        ticket = BASE + "/tickets/" + result.json()["taskId"]
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert (await bob.request("DELETE", ticket, json={})).status_code == 404
            assert (await alice.get(ticket)).json() == {"status": "pending"}
            assert (await alice.request("DELETE", ticket, json={})).status_code == 204
            assert await asyncio.to_thread(stopped.wait, 5)
            assert (await alice.get(ticket)).status_code == 404
            assert writes.preparing_export and writes.materials_busy and writes.active == 1
            assert paths[0].is_dir() and (await alice.post(BASE + "/export", json={})).status_code == 409
        finally:
            release.set()
        async with asyncio.timeout(5):
            while writes.active:
                await asyncio.sleep(.005)
        assert not paths[0].exists() and not writes.materials_busy and not writes.preparing_export
        assert (await alice.post(BASE + "/export", json={})).status_code == 202


async def test_expiry_failure_and_drain_remove_temporary_exports(export_server, monkeypatch):
    from vastarmorai_service_manager.materials_sync import backup

    _, app = export_server
    paths = []
    started = threading.Event()

    def save(db, target, cancelled, **selection):
        paths.append(target.parent)
        target.write_bytes(b"snapshot")
        if len(paths) == 1:
            raise OSError("out of space")
        if len(paths) == 3:
            started.set()
            for _ in range(500):
                if cancelled():
                    raise InterruptedError
                threading.Event().wait(0.01)
        return "materials.sqlite3"

    monkeypatch.setattr(backup, "export_database", save)
    monkeypatch.setattr(downloads, "TICKET_SECONDS", 0.25)
    async with _browser(app) as client:
        await _login(client)
        _, failed = await _export(client)
        assert failed == {"status": "failed"} and not paths[0].exists()
        assert not app.state.writes.materials_busy and not app.state.writes.preparing_export
        _, ready = await _export(client)
        assert (await client.post(BASE + "/export", json={})).status_code == 409
        await asyncio.sleep(0.3)
        assert not paths[1].exists()
        assert (await client.get(ready["url"])).status_code == 404
        assert (await client.post(BASE + "/export", json={})).status_code == 202
        assert await asyncio.to_thread(started.wait, 5)
        assert app.state.writes.preparing_export
        assert not app.state.writes.drain()
        assert await asyncio.to_thread(app.state.writes.drain, 5)
        assert not paths[2].exists() and not app.state.writes.materials_busy
        assert not app.state.writes.preparing_export


async def test_export_and_publication_share_admission_only_until_the_copy_is_ready(export_server, monkeypatch):
    from vastarmorai_service_manager.materials_sync import backup
    from vastarmorai_service_manager.materials_sync.scheduler import Scheduler

    scheduler, app = export_server
    writes = app.state.writes
    started, release = threading.Event(), threading.Event()
    scheduler.repository.last_slot = lambda: None
    service = Scheduler(scheduler.repository, None, lambda: {}, logging.getLogger("test"))
    service._writes = writes
    service.set_available(True)
    scheduler.submit = service.submit

    def save(db, target, cancelled, **selection):
        started.set()
        assert release.wait(5)
        target.write_bytes(b"ready")
        return "materials.sqlite3"

    def asset(db, digest, target, **selection):
        target.write_bytes(b"asset")
        return "picture.png"

    monkeypatch.setattr(backup, "export_database", save)
    monkeypatch.setattr(backup, "export_asset", asset)
    async with _browser(app) as client:
        await _login(client)
        with writes.condition:
            writes.materials_busy = True
        conflict = await client.post(BASE + "/export", json={})
        assert conflict.status_code == 409 and conflict.json()["error"] == "materials_busy"
        _, ready = await _export(client, DIGEST)
        assert (await client.get(ready["url"])).content == b"asset"
        with writes.condition:
            assert writes.materials_busy
            writes.materials_busy = False
        task = asyncio.create_task(_export(client))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert writes.materials_busy
            conflict = await client.post(BASE + "/update", json={})
            assert conflict.status_code == 409 and conflict.json()["error"] == "materials_busy"
        finally:
            release.set()
            service.stop()
        _, ready = await task
        assert not writes.materials_busy
        assert (await client.get(ready["url"])).content == b"ready"


async def test_download_disconnect_cleans_the_snapshot_and_releases_its_handle(tmp_path):
    path = tmp_path / "snapshot"
    path.write_bytes(b"x" * (2 * 1024 * 1024))
    response = downloads._Download(path, "materials.sqlite3", path.unlink)
    received = asyncio.Event()
    sent = 0

    async def disconnect():
        await received.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal sent
        if message["type"] == "http.response.body":
            sent += len(message["body"])
            received.set()
            await asyncio.sleep(5)

    async with asyncio.timeout(2):
        await response({"asgi": {"spec_version": "2.3"}}, disconnect, send)
    assert not path.exists() and 0 < sent < 2 * 1024 * 1024


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_download_stalled_client_cannot_hold_a_snapshot_forever(tmp_path, monkeypatch, spec):
    monkeypatch.setattr(downloads, "TRANSFER_IDLE_SECONDS", 0.1)
    path = tmp_path / "snapshot"
    path.write_bytes(b"archive")
    response = downloads._Download(path, "materials.sqlite3", path.unlink)

    async def stalled(*_args):
        await asyncio.sleep(5)

    async with asyncio.timeout(2):
        with pytest.raises(TimeoutError):
            await response({"asgi": {"spec_version": spec}}, stalled, stalled)
    assert not path.exists()


def test_new_manager_reaps_only_its_own_interrupted_exports(tmp_path):
    from vastarmorai_service_manager.request_gate import Writes

    folder = tmp_path / "local"
    other = tmp_path / "other"
    folder.mkdir()
    other.mkdir()
    # Abrupt exit bypasses exception handling and all Python finalizers.
    code = """
import os, sys
from pathlib import Path
from vastarmorai_service_manager.materials_sync.downloads import _Workspace

for name in sys.argv[1:]:
    workspace = _Workspace.create(Path(name))
    (workspace.path / "snapshot").write_bytes(b"private copy")
    (workspace.path / "snapshot-journal").write_bytes(b"journal")
os._exit(77)
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, folder, other], timeout=15)
    assert result.returncode == 77
    orphan, = folder.iterdir()
    unrelated, = other.iterdir()
    active = downloads._Workspace.create(folder)
    (active.path / "snapshot").write_bytes(b"active")
    fake = folder / (downloads.EXPORT_PREFIX + "a" * 32)
    fake.mkdir(mode=0o700)
    (fake / "snapshot").write_bytes(b"unowned")
    # Even a copied valid marker is not evidence that a directory belongs to this instance.
    (fake / "owner.json").write_bytes((orphan / "owner.json").read_bytes())
    downloads.Downloads(Writes(), folder)
    assert not orphan.exists()
    assert (unrelated / "snapshot").read_bytes() == b"private copy"
    assert (active.path / "snapshot").read_bytes() == b"active"
    assert (fake / "snapshot").read_bytes() == b"unowned"
    active.cleanup()


def test_export_recovery_preserves_unknown_contents_and_uncertain_owners(tmp_path, monkeypatch):
    workspace = downloads._Workspace.create(tmp_path)
    snapshot = workspace.path / "snapshot"
    snapshot.write_bytes(b"copy")
    monkeypatch.setattr(downloads.processes, "identity_state", lambda _: "unknown")
    downloads._Workspace.recover(tmp_path)
    assert snapshot.exists()
    unexpected = workspace.path / "personal-file"
    unexpected.write_bytes(b"unrelated")
    monkeypatch.setattr(downloads.processes, "identity_state", lambda _: "dead")
    downloads._Workspace.recover(tmp_path)
    assert unexpected.read_bytes() == b"unrelated"
    unexpected.unlink()
    redirected = tmp_path / "unrelated"
    try:
        redirected.hardlink_to(snapshot)
    except OSError:
        return
    downloads._Workspace.recover(tmp_path)
    assert redirected.read_bytes() == b"copy" and snapshot.exists()


async def test_shutdown_removes_file_during_download(export_server, monkeypatch):
    from vastarmorai_service_manager.materials_sync import backup

    scheduler, app = export_server
    manager = downloads.Downloads(app.state.writes, scheduler.repository.path.parent)
    owner = admin_auth.Session("csrf", float("inf"))
    started = asyncio.Event()

    def save(db, target, cancelled, **selection):
        target.write_bytes(b"snapshot")
        return "materials.sqlite3"

    monkeypatch.setattr(backup, "export_database", save)
    task = manager.start(owner, scheduler.repository.path, None, revision=scheduler.repository.head().revision)
    ticket = manager.tickets[task]
    await ticket.task
    path = ticket.folder.path

    async def stall(message):
        started.set()
        await asyncio.sleep(5)

    async def transfer():
        request = SimpleNamespace(method="GET", headers={}, path_params={"token": ticket.token})
        response = await manager.claim(owner, request)
        await response({"asgi": {"spec_version": "2.4"}}, None, stall)

    stream = asyncio.create_task(transfer())
    async with asyncio.timeout(2):
        await started.wait()
        with pytest.raises(admin_auth.AdminError, match="materials_not_found"):
            manager.cancel(owner, task)
        assert (path / "snapshot").read_bytes() == b"snapshot"
        await manager.close()
    assert stream.cancelled() and not manager.tickets and not path.exists()


async def test_real_materials_snapshot_download_and_history(server, tmp_path):
    from vastarmorai_mcp_materials.database import snapshot
    from vastarmorai_service_manager.materials_sync.repository import Repository

    scheduler, app = server
    repository = Repository(scheduler.repository.path)
    repository.initialize(Path(__file__).resolve().parents[1] / "src/vastarmorai-materials")
    scheduler.repository = repository
    repository.start("example", "check", None)
    repository.finish("example", "success", {"complete": True, "changes": [{"kind": "added"}]})
    async with _browser(app) as client:
        await _login(client)
        status = (await client.get(BASE + "/status")).json()
        assert status["documentCount"] == len(repository.snapshot().documents) and status["assetCount"] > 0
        history = (await client.get(BASE + "/history")).json()
        detail = (await client.get(BASE + "/report?id=example")).json()
        assert history["items"][0]["id"] == detail["id"] and detail["report"]["changes"] == [{"kind": "added"}]
        key = next(key for key, urls in repository.links().items() if urls)
        item = (await client.get(BASE + "/document", params={"path": key})).json()
        asset = item["assets"][0]
        _, ticket = await _export(client, asset["sha256"])
        data = (await client.get(ticket["url"])).content
        assert len(data) == asset["size"] and hashlib.sha256(data).hexdigest() == asset["sha256"]
        _, ticket = await _export(client)
        destination = tmp_path / "export.sqlite3"
        destination.write_bytes((await client.get(ticket["url"])).content)
        assert snapshot(destination).documents == repository.snapshot().documents


def test_desktop_export_paths_and_managed_storage(tmp_path):
    from PySide6.QtCore import QUrl
    from vastarmorai_service_manager.desktop_web import AdminPage, safe_download_target

    page = SimpleNamespace(port=31811)
    url = ORIGIN + downloads.DOWNLOAD_PATH + DIGEST
    assert AdminPage.acceptNavigationRequest(page, QUrl(url), 0, True)
    for invalid in (url[:-1], url + "?x=y", url + "#x", url + "/more", url.replace("31811", "31234")):
        assert not AdminPage.acceptNavigationRequest(page, QUrl(invalid), 0, True)
    database = state.data_dir(state.default_config_path()) / "materials.sqlite3"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"db")
    assert not safe_download_target(database, export=True)
    assert not safe_download_target(database.with_name("materials.sqlite3-journal"), export=False)
    for name in ("materials.sqlite3", "MATERIALS-VECTORS.SQLite3", "materials.sqlite3-wal",
                 "sessions.sqlite3-journal", "analytics.sqlite3-shm", "materials.sqlite3. ",
                 "materials.v1-abc.sqlite3", ".materials.v2-abc.sqlite3", "materials.pre-migration.sqlite3",
                 "materials-vectors.sqlite3.corrupt-abc", "materials.sqlite3.pre-migration"):
        assert not safe_download_target(tmp_path / name, export=True)
    other = tmp_path / "materials-2026-12-18-03-00-00.sqlite3"
    assert safe_download_target(other, export=True)
    other.write_bytes(b"existing")
    assert not safe_download_target(other, export=True)
    alias = tmp_path / "alias-test"
    # Windows may forbid creating symbolic links for the test user.
    try:
        alias.symlink_to(database)
    except OSError:
        return
    try:
        assert not safe_download_target(alias, export=True)
    finally:
        alias.unlink()


@pytest.mark.parametrize("field, stage", [
    ("validityEffort", "validity"), ("reasoningEffort", "understand"),
    ("reviewEffort", "verify"), ("previewEffort", "public_review"),
])
async def test_manual_reasoning_requires_an_active_model_and_serializes_concurrent_saves(server, monkeypatch,
                                                                                      field, stage):
    from vastarmorai_service_manager.materials_sync import preview_store, reasoning_policy

    scheduler, app = server
    url = BASE + "/settings"
    async with _browser(app) as client:
        await _login(client)
        initial = (await client.get(url)).raise_for_status().json()
        identity = "a" * 64

        def update(level):
            return {"revision": initial["revision"], "settings": {field: level, "reasoningModel": identity}}

        denied = await client.put(url, json=update("quick"))
        assert denied.status_code == 400 and denied.json()["error"] == "invalid_settings"
        assert (await client.get(url)).json() == initial

        def validate(model, level):
            if model != identity or level not in ("quick", "steady"):
                raise ValueError

        invalidated, applied = [], []
        levels = ["tiny", "quick", "steady", "deep"]
        vision = SimpleNamespace(scheduler=SimpleNamespace(intake=object()), validate_reasoning=validate,
                                 reasoning=lambda: dict(ready=True, levels=levels,
                                                        effectiveByStage=reasoning_policy.effective({}, levels)),
                                 reasoning_changed=lambda changed, settings: applied.append((changed, settings)))
        monkeypatch.setattr(scheduler, "save_settings", lambda store, revision, settings:
                            store.save_materials(revision, settings, vision=vision))
        monkeypatch.setattr(preview_store, "invalidate_reasoning", invalidated.append)
        first, second = await asyncio.gather(*(client.put(url, json=update(level)) for level in ("quick", "steady")))
        assert {first.status_code, second.status_code} == {200, 409}
        assert invalidated == ([vision.scheduler.intake] if stage == "public_review" else [])
        committed = first if first.is_success else second
        assert (await client.get(url)).json() == committed.json()
        assert applied == [(frozenset({stage}), committed.json()["settings"])]
