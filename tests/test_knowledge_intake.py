"""Exercise local binary uploads, durable resumable drafts and bounded public page acquisition."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
import hashlib
import os
import sqlite3
import threading
from types import SimpleNamespace

import anyio
import httpcore
import httpx
import pytest

from tests.evidence_fixtures import witnessed
from vastarmorai_service_manager import admin, admin_auth, state
from vastarmorai_service_manager.materials_sync import knowledge_intake as intake, knowledge_store, knowledge_web
from vastarmorai_service_manager.materials_sync.repository import Repository


_ROOT = admin_auth.API_PATH + "/materials-sync/knowledge/"
_ORIGIN = "http://127.0.0.1:31811"
_PASSWORD = "local knowledge test"
_BINARY = {"Content-Type": "application/octet-stream"}
_PNG = b"\x89PNG\r\n\x1a\nopaque"
_SEED = """+++
title = "样例"
section = "Products"
source_url = "https://www.vastarmor.com.cn/vga/"
source_status = "body_verified"
verified_at = 2026-12-17
transcription_status = "not_required"
page_type = "product_detail"
+++

# 样例
"""


@pytest.fixture
def queue(tmp_path):
    seed = tmp_path / "seed"
    (seed / "Products").mkdir(parents=True)
    (seed / "Products/sample.md").write_text(_SEED, encoding="utf-8")
    repo = Repository(tmp_path / "user/materials.sqlite3")
    repo.initialize(seed)
    return intake.Intake(repo)


def _draft(queue):
    return queue.create("owner", "资料集", queue.repository.head().revision)


def test_byte_limit_includes_exact_size_and_rejected_replacement_cannot_change_checkpoint(queue, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_worker

    assert intake.MAX_BYTES == 32 * 1024 * 1024
    payload = b"A" * 4096 + b"B"
    monkeypatch.setattr(intake, "MAX_BYTES", len(payload))
    uid = _draft(queue)
    queue.upload(uid, "owner", "input.txt", payload)
    with pytest.raises(ValueError, match="32 MiB"):
        queue.upload(uid, "owner", "input.txt", payload + b"C")
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert len(job["items"]) == 1
    original = queue.load(job, 0)
    assert original["data"] == payload
    identity = {"visual": "unused", "text": "offline"}
    checkpoint = knowledge_worker._resume(original, None, identity, lambda: False, None, identity)
    positions = [row["location"] for row in checkpoint["layout"]]
    assert len(set(positions)) == 2
    reloaded = queue.load(job, 0)
    assert reloaded["digest"] == original["digest"]
    resumed = knowledge_worker._resume(reloaded, checkpoint, identity, lambda: False, None, identity)
    assert [row["location"] for row in resumed["layout"]] == positions


@pytest.mark.parametrize(("operation", "object_name"), [
    (sqlite3.SQLITE_CREATE_TABLE, "jobs"),
    (sqlite3.SQLITE_INSERT, "owner"),
    (sqlite3.SQLITE_TRANSACTION, "COMMIT"),
])
def test_interrupted_first_queue_write_does_not_claim_the_final_name(queue, monkeypatch, operation, object_name):
    original = sqlite3.connect
    before = set(queue.path.parent.iterdir())

    def fail_once(*args, **kwargs):
        db = original(*args, **kwargs)
        db.set_authorizer(lambda op, name, *_: sqlite3.SQLITE_DENY if (op, name) == (operation, object_name)
                          else sqlite3.SQLITE_OK)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", fail_once)
        with pytest.raises(sqlite3.DatabaseError), queue._db():
            pytest.fail("an uncommitted queue was opened")
    assert set(queue.path.parent.iterdir()) == before
    reopened = intake.Intake(queue.repository)
    uid = _draft(reopened)
    queue.check(uid, "owner")
    assert intake.owned_files(queue.repository.path) == {queue.path}
    with queue._db() as db:
        assert db.execute("PRAGMA auto_vacuum").fetchone()[0] == 1
    if os.name != "nt":
        assert not queue.path.stat().st_mode & 0o077


def test_competing_initializers_keep_the_winning_queue_and_its_jobs(queue, monkeypatch):
    paused, release = threading.Event(), threading.Event()
    initialize = intake.knowledge_transfer.initialize

    def pause_first(db):
        initialize(db)
        if not paused.is_set():
            paused.set()
            assert release.wait(10)

    def initialize_first():
        with queue._db() as db:
            return db.execute("SELECT id FROM jobs").fetchone()[0]

    monkeypatch.setattr(intake.knowledge_transfer, "initialize", pause_first)
    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(initialize_first)
        try:
            assert paused.wait(10)
            assert not queue.path.exists()
            uid = _draft(intake.Intake(queue.repository))
            winner = queue.path.stat()
        finally:
            release.set()
        assert first.result(timeout=10) == uid
    assert os.path.samestat(queue.path.stat(), winner)
    assert list(queue.path.parent.glob(f".{queue.path.name}*")) == []


@pytest.mark.parametrize("kind", ["foreign", "journal", "race"])
def test_initial_queue_publication_preserves_unidentified_files(queue, monkeypatch, kind):
    path = queue.path if kind != "journal" else queue.path.with_name(queue.path.name + "-journal")

    def place_foreign():
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE unrelated(data)")
        path.chmod(0o600)
        return path.read_bytes()

    if kind == "race":
        initialize = intake.knowledge_transfer.initialize

        def replace_before_publication(db):
            nonlocal expected
            initialize(db)
            assert not path.exists()
            expected = place_foreign()

        monkeypatch.setattr(intake.knowledge_transfer, "initialize", replace_before_publication)
    else:
        expected = place_foreign()
    with pytest.raises((ValueError, sqlite3.DatabaseError)), queue._db():
        pytest.fail("an unrelated database was accepted")
    assert path.read_bytes() == expected
    if kind == "journal":
        assert not queue.path.exists()


def test_queue_does_not_publish_or_unlink_a_replaced_stage(queue, monkeypatch):
    check = intake.checked_path
    replaced = []

    def substitute(path):
        if not replaced and path.name.startswith(f".{queue.path.name}.stage-") and path.exists():
            path.rename(path.with_suffix(".saved"))
            path.write_bytes(b"unrelated")
            replaced.append(path)
        return check(path)

    monkeypatch.setattr(intake, "checked_path", substitute)
    with pytest.raises(intake.QueueMismatch), queue._db():
        pytest.fail("a replaced temporary queue was accepted")
    assert not queue.path.exists()
    assert replaced[0].read_bytes() == b"unrelated"


def test_job_restart_controls_and_cleanup(queue):
    with pytest.raises(admin_auth.AdminError):
        queue.check("0" * 32, "owner")
    uid = _draft(queue)
    with pytest.raises(admin_auth.AdminError):
        queue.upload(uid, "other", "doc.txt", b"hello")
    queue.upload(uid, "owner", "docs/doc.txt", b"hello")
    assert queue.next_job() is None
    assert intake.owned_files(queue.repository.path) == {queue.path}
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert queue.load(job, 0)["data"] == b"hello"
    queue.save(job, 0, {"read": 1})
    queue.progress(job, 0, "第 1 页")
    queue = intake.Intake(queue.repository)
    job = queue.next_job()
    assert queue.read(job, 0) == {"read": 1}
    assert queue.status()[0]["message"] == "第 1 页"
    queue.control(uid, "other", "pause")
    assert queue.cancelled(job) and queue.next_job() is None
    with pytest.raises(CancelledError), queue.publishing(job):
        pytest.fail("A paused job cannot publish")
    queue.control(uid, "other", "resume")
    resumed = queue.next_job()
    assert not queue.cancelled(resumed) and queue.cancelled(job)
    queue.save(job, 0, {"late": True})
    assert queue.read(resumed, 0) == {"read": 1}
    queue.finish(resumed, "临时错误")
    assert queue.status()[0]["status"] == "failed"
    queue.control(uid, "other", "retry")
    retry = queue.next_job()
    assert queue.load(retry, 0)["data"] == b"hello"
    with queue.publishing(retry):
        with pytest.raises(admin_auth.AdminError, match="materials_busy"):
            queue.control(uid, "other", "cancel")
        queue.finish(retry)
    assert queue.status()[0]["done"] == 1
    assert queue.read(retry, 0) is None and queue.next_job() is None
    assert b"hello" not in queue.path.read_bytes()
    copy = queue.path.read_bytes()
    queue.path.rename(queue.path.with_suffix(".bak"))
    queue.path.write_bytes(copy)
    assert not intake.owned_files(queue.repository.path)


def test_name_size_and_draft_expiry(queue, monkeypatch):
    uid = _draft(queue)
    for invalid in ("../file.txt", "a/../file.txt", "/root/doc.txt", "C:/file.txt",
                    "dir\\file.txt", "invalid.zip", "a//b.txt", "a/./b.txt", "x\0.txt"):
        with pytest.raises(ValueError):
            queue.upload(uid, "owner", invalid, b"hello")
    queue.upload(uid, "owner", "a.txt", b"abc")
    with pytest.raises(ValueError, match="同名"):
        queue.upload(uid, "owner", "A.txt", b"abc")
    monkeypatch.setattr(intake, "_MAX_BATCH", 4)
    with pytest.raises(ValueError, match="512 MiB"):
        queue.upload(uid, "owner", "b.txt", b"aa")
    monkeypatch.setattr(intake, "_MAX_COUNT", 1)
    with pytest.raises(ValueError, match="512 份"):
        queue.upload(uid, "owner", "b.txt", b"a")
    monkeypatch.setattr(intake, "_EXPIRY", -1)
    with pytest.raises(admin_auth.AdminError):
        queue.commit(uid, "owner")
    assert intake.Intake(queue.repository).next_job() is None


def test_local_images_are_batch_scoped_and_required(queue):
    uid = _draft(queue)
    page = b'<p>caption</p><img src="../pictures/a%20b.png"><img alt="" src="/decor.png">'
    with pytest.raises(ValueError, match="配图"):
        queue.upload(uid, "owner", "article/info.html", page)
    queue.upload(uid, "owner", "pictures/a b.png", _PNG)
    result = queue.upload(uid, "owner", "article/info.html", page)
    assert result["change"] == "new" and result["warnings"]
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert queue.load(job, 1)["related"] == {"../pictures/a%20b.png": _PNG}


@pytest.mark.parametrize("ref", [
    "/assets/photo.png", "https://example.org/photo.png", "//example.org/photo.png",
    "../../photo.png", "%2Fassets/photo.png", "%2e%2e/%2e%2e/photo.png",
    r"..\photo.png", "file:///photo.png", "https://[invalid", "%ff.png", "",
])
def test_local_image_reference_never_falls_back_to_a_batch_or_external_path(ref):
    page = f'<img alt="" src="/decor.png"><img src="{ref}?sample=hidden#private">'.encode()
    with pytest.raises(ValueError, match="相对路径") as err:
        knowledge_web.local_images("docs/page.html", page, lambda _: pytest.fail("invalid lookup"))
    assert "公开网页" in str(err.value)
    assert not any(s in str(err.value) for s in ("example.org", "photo.png", "hidden", "private"))


@pytest.mark.parametrize(("image", "reason", "hint"), [
    (None, "missing", "同一批次"), (b"not an image", "format", "格式"), (_PNG, "size", "32 MiB"),
])
def test_local_image_issue_is_specific_and_numbered(monkeypatch, image, reason, hint):
    page = (b'<img src="/decor.png" alt=""><img src="a.png"><img src="a.png">'
            b'<img src="../b.png?sample=hidden#private">')
    if reason == "size":
        monkeypatch.setattr(knowledge_web, "MAX_BYTES", len(page) + len(_PNG) + 1)
    with pytest.raises(ValueError, match=hint) as err:
        knowledge_web.local_images("docs/info.htm", page, {"docs/a.png": _PNG, "b.png": image}.get)
    assert (err.value.reason, err.value.position) == (reason, 2)
    assert "hidden" not in str(err.value) and "private" not in str(err.value)


def test_body_image_number_ignores_an_earlier_decorative_use_of_the_same_source():
    page = (b'<img alt="" src="a.png"><img src="b.png"><img src="b.png">'
            b'<img role="none" src="decor.png"><img src="a.png">')
    for available, missing in (("a.png", 1), ("b.png", 2)):
        with pytest.raises(knowledge_web.LocalImageError) as err:
            knowledge_web.local_images("page.html", page, {available: _PNG}.get)
        assert (err.value.position, err.value.reason) == (missing, "missing")
    images, warnings = knowledge_web.local_images("page.html", page, lambda _: _PNG)
    assert list(images) == ["a.png", "b.png", "decor.png"] and not warnings


async def test_local_html_upload_reports_reference_then_accepts_corrected_copy(queue, server):
    async with _client(server) as client:
        current = (await client.get(_ROOT + "status")).raise_for_status().json()
        uid = (await client.post(_ROOT + "create", json={"dataset": "网页", "revision": current["revision"]})).json()["id"]

        async def upload(name, raw):
            return await client.post(_ROOT + "upload", params={"id": uid, "name": name}, headers=_BINARY, content=raw)

        assert (await upload("images/a.png", _PNG)).status_code == 200
        invalid = await upload("page.html", b'<img src="/images/a.png?sample=hidden">')
        assert invalid.status_code == 400
        assert invalid.json()["error"] == "invalid_fields"
        assert invalid.json()["imageIssue"] == {"reason": "reference", "position": 1}
        assert "相对路径" in invalid.json()["detail"] and "hidden" not in invalid.text
        corrected = b'<img src="images/a.png"><img src="/optional.png" role="presentation">'
        result = (await upload("page.html", corrected)).raise_for_status().json()
        assert result["size"] == len(corrected) + len(_PNG)
        assert result["warnings"] == ["有 1 张装饰性配图未保存"]
        assert (await client.post(_ROOT + "control", json={"id": uid, "action": "cancel"})).status_code == 200


def _publish(queue, data, name="first.txt", *, eligible=False):
    class Publisher:
        def capture(self):
            return repo.head()

        def publish(self, targets, parent, version, cancelled, *, task, report):
            repo.activate(version, parent, task=task, report=report, max_versions=5)

    repo = queue.repository
    item = {"name": name, "dataset": "资料集", "digest": hashlib.sha256(data).hexdigest(), "data": data,
            "id": "1" * 32, "model": "example", "baseRevision": repo.head().revision, "expected": "",
            "fragments": [{"location": "正文", "facts": ["甲"], "pending": ["乙"], "approved": ["甲"]}]}
    if eligible:
        item["state"] = "ready"
        witnessed(item)
    knowledge_store.publish(repo, Publisher(), [item], lambda: False)
    return item["id"]


@pytest.mark.parametrize("action", ["withdraw", "revoke", "reject"])
def test_rotation_preempts_completed_work_for_safety_and_renews_its_claim(queue, action):
    original = _publish(queue, b"hello")
    revision = queue.repository.head().revision
    uid = queue.enqueue([original], revision)
    job = queue.next_job()
    queue.save(job, 0, {"state": "skipped"}, complete="已处理")
    urgent = queue.enqueue([original], revision, action=action)
    assert queue.cancelled(job)
    safety = queue.next_job(defer_inference=True)
    assert safety["id"] == urgent
    queue.finish(safety)
    resumed = queue.next_job(defer_inference=True)
    assert resumed["id"] == uid and resumed["done"] == 1 and resumed["token"] != job["token"]
    assert queue.read(resumed, 0) == {"state": "skipped"}


def test_unchanged_and_replacement_and_model_work(queue):
    original = _publish(queue, b"hello")
    revision = queue.repository.head().revision
    uid = _draft(queue)
    assert queue.upload(uid, "owner", "first.txt", b"hello")["change"] == "same"
    queue.commit(uid, "owner")
    assert queue.next_job() is None and queue.status()[0]["status"] == "completed"
    model_id = queue.enqueue([original], revision)
    assert queue.active_ids() == {original}
    assert queue.load(queue.next_job(), 0)["data"] == b"hello"
    uid = _draft(queue)
    assert queue.upload(uid, "owner", "first.txt", b"new")["change"] == "replace"
    queue.commit(uid, "owner")
    job = queue.next_job()
    item, = job["items"]
    assert job["action"] == "import" and item["id"] == original
    assert item["expectedStamp"] == knowledge_store.entry(queue.repository, original)["stamp"]
    queue.control(model_id, "admin", "cancel")
    assert queue.active_ids() == {original}
    assert not queue.active_ids([{"id": original, "stamp": "updated"}])
    with pytest.raises(admin_auth.AdminError, match="invalid_batch"):
        queue.control(uid, "admin", "cancel")
    queue.cancel_batch(uid, queue.batch_status(uid)[0]["revision"])
    assert queue.next_job() is None
    uid = queue.enqueue([original], revision)
    queue.finish(queue.next_job(), "失败")
    assert queue.active_ids() == {original}
    assert not queue.active_ids([{"id": original, "stamp": "更新"}])


class _Pool:
    def __init__(self, routes):
        self.routes = routes

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    @asynccontextmanager
    async def stream(self, method, url, *, headers, **options):
        assert method == "GET" and set(headers) == {"accept-encoding", "user-agent"}
        status, values, payload = self.routes[url]

        async def stream():
            yield payload

        yield SimpleNamespace(status=status, headers=values, aiter_stream=stream)


async def test_public_html_fetch_limits_and_redirects(monkeypatch):
    site = "https://example.org/"
    headers = [(b"content-type", b"text/html")]
    routes = {site: (200, headers, b'<img src="/a.png"><img alt="" src="http://example.org/decor">'),
              site + "a.png": (200, [], _PNG)}
    monkeypatch.setattr(knowledge_web.network, "public_connection_pool", lambda: _Pool(routes))
    name, _, related, warnings = await knowledge_web.fetch_page(site + "#fragment")
    assert name == site and related == {"/a.png": _PNG} and warnings
    for url in ("https://127.0.0.1/", "http://example.org/", "https://user:pass@example.org/"):
        with pytest.raises(ValueError):
            await knowledge_web.fetch_page(url)
        routes[site + "a.png"] = (302, [(b"location", url.encode())], b"")
        with pytest.raises(ValueError, match="配图"):
            await knowledge_web.fetch_page(site)
    routes[site] = (200, headers, b"".join(f'<img src="{i}">'.encode() for i in range(17)))
    with pytest.raises(ValueError, match="16"):
        await knowledge_web.fetch_page(site)
    monkeypatch.setattr(knowledge_web.network, "BODY_LIMIT", 4)
    with pytest.raises(ValueError, match="大小"):
        await knowledge_web.fetch_page(site)


async def test_public_html_transfer_credits_only_received_required_bytes(monkeypatch):
    site = "https://example.org/"
    html = b'<img src="a"><img src="b"><img alt="" src="decoration">'
    mib = 1024 ** 2
    deadlines, limits = [], []

    class Pool(_Pool):
        @asynccontextmanager
        async def stream(self, method, url, *, extensions, **options):
            limits.append(extensions["timeout"])
            page = url == site
            sizes = {"a": [mib // 2 - len(html)], "b": [mib // 2 - 1, 1, 2 * mib, 15 * mib, mib],
                     "decoration": [len(_PNG)]}
            lengths = [len(html)] if page else sizes[url.removeprefix(site)]

            async def body():
                for index, size in enumerate(lengths):
                    deadlines.append(anyio.current_effective_deadline())
                    prefix = html if page else _PNG if not index else b""
                    yield prefix.ljust(size, b".")
                deadlines.append(anyio.current_effective_deadline())

            headers = {"content-length": str(sum(lengths)), "content-type": "text/html" if page else "image/png"}
            yield httpcore.Response(200, headers=headers, content=body())

    monkeypatch.setattr(knowledge_web.network, "public_connection_pool", lambda: Pool({}))
    start = anyio.current_time()
    _, _, images, warnings = await knowledge_web.fetch_page(site)
    assert list(images) == ["a", "b", "decoration"] and not warnings
    assert all(limit == {"connect": 35, "read": 20, "write": 5, "pool": 5} for limit in limits)
    assert deadlines[0] - start == pytest.approx(60, abs=1)
    assert [round(d - deadlines[0]) for d in deadlines[:10]] == [0, 0, 0, 0, 0, 0, 30, 90, 540, 540]
    assert deadlines[-1] == deadlines[-2] and deadlines[-1] - anyio.current_time() <= 10


async def test_public_html_decoration_deadline_keeps_body_and_required_images(monkeypatch):
    site = "https://example.org/"
    html = b'<img alt="" src="slow"><img src="a"><img alt="" src="last">'
    calls = []

    class Pool(_Pool):
        @asynccontextmanager
        async def stream(self, method, url, **options):
            calls.append(url)
            if url == site + "slow":
                await anyio.sleep_forever()
            async with super().stream(method, url, **options) as response:
                yield response

    routes = {site: (200, [(b"content-type", b"text/html")], html), site + "a": (200, [], _PNG)}
    monkeypatch.setattr(knowledge_web.network, "public_connection_pool", lambda: Pool(routes))
    monkeypatch.setattr(knowledge_web, "_DECORATION_SECONDS", 0.01)
    async with asyncio.timeout(3):
        result = await knowledge_web.fetch_page(site)
    assert calls == [site, site + "a", site + "slow"]
    assert result == (site, html, {"a": _PNG}, ["有 2 张装饰性配图未保存"])


async def test_public_html_required_deadline_rejects_preview_and_same_draft_can_retry(server, monkeypatch):
    site = "https://example.org/"
    html = b'<img src="chart.png">'
    stalled = True

    class Pool(_Pool):
        @asynccontextmanager
        async def stream(self, method, url, **options):
            if stalled and url != site:
                await anyio.sleep_forever()
            async with super().stream(method, url, **options) as response:
                yield response

    routes = {site: (200, [(b"content-type", b"text/html")], html), site + "chart.png": (200, [], _PNG)}
    monkeypatch.setattr(knowledge_web.network, "public_connection_pool", lambda: Pool(routes))
    async with _client(server) as client:
        current = (await client.get(_ROOT + "status")).raise_for_status().json()
        uid = (await client.post(_ROOT + "create", json={"dataset": "网页", "revision": current["revision"]})).json()["id"]
        async with asyncio.timeout(3):
            with monkeypatch.context() as short:
                short.setattr(knowledge_web, "_PAGE_SECONDS", 0.01)
                error = await client.post(_ROOT + "url", json={"id": uid, "url": site})
            assert error.status_code == 400 and "时限" in error.json()["detail"]
            stalled = False
            preview = (await client.post(_ROOT + "url", json={"id": uid, "url": site})).raise_for_status().json()
        assert preview == {"name": site, "size": len(html) + len(_PNG), "warnings": [], "change": "new"}
        assert (await client.post(_ROOT + "control", json={"id": uid, "action": "cancel"})).status_code == 200


@pytest.mark.parametrize("failure", [httpcore.ReadTimeout, httpcore.ConnectError])
async def test_public_html_network_diagnostics_distinguish_timeout(monkeypatch, failure):
    class Pool(_Pool):
        async def __aenter__(self):
            raise failure("private diagnostics")

    monkeypatch.setattr(knowledge_web.network, "public_connection_pool", lambda: Pool({}))
    with pytest.raises(ValueError) as caught:
        await knowledge_web.fetch_page("https://example.org/?test=private")
    assert ("时限" in str(caught.value)) == (failure is httpcore.ReadTimeout)
    assert "private" not in str(caught.value)


@pytest.fixture
async def server(queue, tmp_path, monkeypatch):
    directory = tmp_path / "admin"
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    state.write_json(directory / "admin-auth.json", admin_auth.Credential.create(_PASSWORD.encode()).serialize())
    scheduler = SimpleNamespace(repository=queue.repository, available=True, intake=queue,
                                embedding=SimpleNamespace(snapshot=lambda: {"knowledgeIndex": {"textDone": 3}}))
    app = admin.create_admin_app(SimpleNamespace(materials_sync=scheduler),
                                 state.default_config_path(), directory, 31811, tmp_path)
    async with app.router.lifespan_context(app):
        yield app


@asynccontextmanager
async def _client(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN,
                                 headers={"Origin": _ORIGIN}) as client:
        assert (await client.get(_ROOT + "status")).status_code == 401
        login = await client.post(admin_auth.API_PATH + "/login", json={"password": _PASSWORD})
        client.headers["X-CSRF-Token"] = login.json()["csrfToken"]
        yield client


async def test_public_html_disconnect_stops_fetch_before_staging(queue, server, monkeypatch):
    started, closed = asyncio.Event(), asyncio.Event()

    async def slow_fetch(url):
        started.set()
        try:
            await asyncio.Future()
        finally:
            closed.set()

    async def disconnected(scope, receive, send):
        consumed = False

        async def next_message():
            nonlocal consumed
            if consumed:
                await started.wait()
                return {"type": "http.disconnect"}
            event = await receive()
            consumed = not event.get("more_body", False)
            return event

        await server(scope, next_message if scope["path"] == _ROOT + "url" else receive, send)

    monkeypatch.setattr(knowledge_web, "fetch_page", slow_fetch)
    async with _client(disconnected) as client:
        current = (await client.get(_ROOT + "status")).raise_for_status().json()
        uid = (await client.post(_ROOT + "create", json={"dataset": "网页", "revision": current["revision"]})).json()["id"]
        async with asyncio.timeout(3):
            response = await client.post(_ROOT + "url", json={"id": uid, "url": "https://example.org/"})
        assert response.status_code == 204 and started.is_set() and closed.is_set()
        with queue._db() as db:
            assert not db.execute("SELECT 1 FROM pieces WHERE job=?", (uid,)).fetchall()
        assert (await client.post(_ROOT + "control", json={"id": uid, "action": "cancel"})).status_code == 200


@pytest.mark.parametrize("phase", ["waiting", "late", "finishing", "writing", "maintenance"])
async def test_public_html_stop_cancels_read_but_drains_admitted_upload(server, queue, monkeypatch, phase):
    gate = server.state.writes
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    upload = queue.upload
    staged = []

    async def fetch(url):
        if phase in {"waiting", "late"}:
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if phase != "late":
                    raise
        if phase == "finishing":
            gate.begin_stop()
        if phase == "maintenance":
            assert not gate.drain()
            gate.resume()
        return url, b"<p>text</p>", {}, []

    def stage(*args):
        if phase == "writing":
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        staged.append(True)
        return upload(*args)

    monkeypatch.setattr(knowledge_web, "fetch_page", fetch)
    monkeypatch.setattr(queue, "upload", stage)
    async with _client(server) as client:
        current = (await client.get(_ROOT + "status")).raise_for_status().json()
        uid = (await client.post(_ROOT + "create", json={"dataset": "网页", "revision": current["revision"]})).json()["id"]
        pending = asyncio.create_task(client.post(_ROOT + "url", json={"id": uid, "url": "https://example.org/"}))
        try:
            async with asyncio.timeout(3):
                if phase in {"waiting", "late", "writing"}:
                    await entered.wait()
                    assert gate.active == 1
                    gate.begin_stop()
                    if phase == "writing":
                        assert not gate.streams
                        release.set()
                response = await pending
        finally:
            release.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        if phase in {"maintenance", "writing"}:
            assert response.status_code == 200 and staged == [True]
        else:
            assert response.status_code == 503 and response.headers["X-Vastarmor-Gate"] == "stopping"
            assert not staged
        assert not gate.streams and not gate.active and not gate.failed
        assert gate.finish_stop(timeout=0) == 0


async def test_binary_upload_requires_correct_api_session_and_csrf(queue, server, monkeypatch):
    async with _client(server) as client, _client(server) as other:
        current = (await client.get(_ROOT + "status")).raise_for_status().json()
        assert current["knowledgeIndex"]["textDone"] == 3
        uid = (await client.post(_ROOT + "create", json={"dataset": "测试", "revision": current["revision"]})).json()["id"]
        target = _ROOT + "upload?id=" + uid + "&name=article.txt"
        assert (await client.post(target, json={})).status_code == 415
        assert (await other.post(target, content=b"hello", headers=_BINARY)).status_code == 409
        for headers in ({"Origin": "https://example.org"}, {"X-CSRF-Token": "invalid"}):
            assert (await client.post(target, content=b"hello", headers=_BINARY | headers)).status_code == 403
        assert (await client.post(_ROOT + "commit", content=b"hello", headers=_BINARY)).status_code == 415
        monkeypatch.setattr(knowledge_web, "MAX_BYTES", 5)
        assert (await client.post(target, content=b"abcdef", headers=_BINARY)).status_code == 413
        result = (await client.post(target, content=b"hello", headers=_BINARY)).raise_for_status().json()
        assert result == {"name": "article.txt", "change": "new", "size": 5, "warnings": []}
        assert (await client.post(_ROOT + "commit", json={"id": uid})).status_code == 200
        assert queue.load(queue.next_job(), 0)["data"] == b"hello"


async def test_entry_evidence_and_review_endpoints(queue, server):
    uid = _publish(queue, b"<p>html</p>", "a.html", eligible=True)
    async with _client(server) as client:
        detail = (await client.get(_ROOT + "entry", params={"id": uid})).raise_for_status().json()
        url = _ROOT + "text-gaps"
        params = {"revision": detail["revision"], "pageSize": 10}
        assert (await client.get(url, params=params)).raise_for_status().json()["total"] == 0
        for invalid in ({}, {**params, "page": 0}, {**params, "pageSize": 101}, {**params, "id": uid}):
            assert (await client.get(url, params=invalid)).status_code == 400
        assert (await client.get(url, params={"revision": "stale"})).status_code == 409
        assert detail["entry"]["fragments"][0]["approved"] == ["甲"]
        payload = {"id": uid, "revision": detail["revision"]}
        original = await client.get(_ROOT + "original", params={**payload, "inline": 1})
        assert original.status_code == 415 and b"<p>html</p>" not in original.content
        review = {**payload, "action": "approve", "fragment": 0, "fact": 0}
        assert (await client.post(_ROOT + "action", json=review)).status_code == 400
        review.update(kind="fact", fact=1)
        assert (await client.post(_ROOT + "action", json={**review, "fact": -1})).status_code == 400
        assert (await client.post(_ROOT + "action", json={**review, "revision": "old"})).status_code == 409
        assert (await client.post(_ROOT + "action", json=review)).status_code == 200
        job = queue.next_job()
        assert job["action"] == "approve" and job["fragment"] == 0 and job["fact"] == 1
        assert (await client.post(_ROOT + "control", json={"id": job["id"], "action": "pause"})).status_code == 200
        assert queue.cancelled(job)


async def test_image_preview_is_revision_bound(queue, server):
    uid = _publish(queue, _PNG, "first.png")
    async with _client(server) as client:
        payload = {"id": uid, "revision": queue.repository.head().revision}
        assert (await client.get(_ROOT + "original", params=payload)).status_code == 400
        payload["inline"] = 1
        preview = (await client.get(_ROOT + "original", params=payload)).raise_for_status()
        assert preview.content == _PNG and preview.headers["content-type"] == "image/png"
        payload["revision"] = "stale"
        assert (await client.get(_ROOT + "original", params=payload)).status_code == 409


def test_mixed_replacement_transfers_related_images_on_split_and_failure(queue):
    _publish(queue, b"previous", "foo.html")
    uid = _draft(queue)
    queue.upload(uid, "owner", "chart.png", _PNG)
    queue.upload(uid, "owner", "foo.html", b'<img src="chart.png">')
    queue.commit(uid, "owner")
    fresh = queue.next_job()
    assert fresh["id"] == uid and [row["name"] for row in fresh["items"]] == ["chart.png"]
    queue.finish(fresh)
    job = queue.next_job()
    assert queue.load(job, 0)["related"] == {"chart.png": _PNG}
    queue.failure(job, "失败")
    queue.finish(job)
    failed, = [row for row in queue.status() if row["status"] == "failed"]
    queue.control(failed["id"], "owner", "retry")
    assert queue.load(queue.next_job(), 0)["related"] == {"chart.png": _PNG}


def test_changed_related_image_cannot_reuse_staged_evidence(queue):
    uid = _draft(queue)
    queue.upload(uid, "owner", "index.html", b'<img src="a.png">', web={"a.png": _PNG})
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert queue.load(job, 0)["related"] == {"a.png": _PNG}
    with queue._db() as db:
        db.execute("UPDATE images SET data=? WHERE job=?", (_PNG + b"changed", uid))
    with pytest.raises(ValueError, match="关联图"):
        queue.load(job, 0)


def test_cancelled_processing_not_restarted_after_history_rollover(queue):
    identifier = _publish(queue, b"hello")
    revision = queue.repository.head().revision
    uid = queue.enqueue([identifier], revision)
    assert queue.next_job(defer_inference=True) is None
    assert queue.status()[0]["status"] == "queued"
    queue.control(uid, "owner", "cancel")
    with queue._db() as db:
        db.executemany("INSERT INTO jobs(id,action,dataset,baseRevision,status,owner,updated,args) "
                       "VALUES(?,'import','资料集',?,'completed','',?,'{}')",
                       [(str(i), revision, 1e10 + i) for i in range(110)])
    queue = intake.Intake(queue.repository)
    assert queue.next_job() is None
    assert queue.active_ids(knowledge_store.list_entries(queue.repository), {identifier: "other"}) == {identifier}


def test_out_of_order_prefix_is_transactional_and_old_claims_cannot_write(queue, monkeypatch):
    uid = _draft(queue)
    for name in ("a", "b", "c"):
        queue.upload(uid, "owner", name + ".txt", name.encode())
    queue.commit(uid, "owner")
    first = queue.next_job()
    queue.save(first, 2, {"state": "pending"}, complete="第三项")
    assert queue.status()[0]["done"] == 0
    restarted = intake.Intake(queue.repository)
    current = restarted.next_job()
    assert restarted.window(current, 3) == [0, 1]
    queue.save(first, 0, {"late": True}, complete="过期")
    queue.failure(first, "过期")
    queue.finish(first)
    assert restarted.read(current, 0) is None
    assert restarted.read(current, 2) == {"state": "pending"}
    restarted.save(current, 1, {"state": "pending"}, complete="第二项")
    with monkeypatch.context() as patch:
        def interrupt(*_args):
            raise RuntimeError("模拟进度更新前中断")

        patch.setattr(restarted, "_progress", interrupt)
        with pytest.raises(RuntimeError, match="中断"):
            restarted.save(current, 0, {"state": "pending"}, complete="第一项")
    assert restarted.read(current, 0) is None and restarted.status()[0]["done"] == 0
    restarted.save(current, 0, {"state": "pending"}, complete="第一项")
    assert restarted.status()[0]["done"] == 3
    restarted.cancel_batch(uid, restarted.batch_status(uid)[0]["revision"])
    with restarted._db() as db:
        assert db.execute("SELECT count(*) FROM pieces").fetchone()[0] == 0
        assert db.execute("SELECT args FROM jobs WHERE id=?", (uid,)).fetchone()[0] == '{}'


def test_restart_after_two_failures_preserves_cursor_retries_and_remaining_checkpoint(queue):
    uid = _draft(queue)
    for name in ("a", "b", "c"):
        queue.upload(uid, "owner", name + ".txt", name.encode())
    queue.commit(uid, "owner")
    old = queue.next_job()
    queue.save(old, 0, {"state": "pending"}, complete="第一项")
    queue.save(old, 1, {"verifying": {"location": "正文"}})
    second = old["items"][1]["id"]
    for attempt in (1, 2):
        current = queue.next_job()
        assert current["done"] == 1
        assert queue.failure(current, "暂时失败", "v1") == 2 ** attempt
    restarted = intake.Intake(queue.repository)
    job = restarted.next_job()
    assert restarted.window(job, 3) == [1, 2]
    restarted.save(job, 2, {"state": "pending"}, complete="第三项")
    assert restarted.failure(job, "三次错误", "v1") == 0
    parent = restarted.next_job()
    assert parent["done"] == 2 and parent["id"] == uid
    assert restarted.cancelled(job)
    restarted.finish(parent)
    failed, = [x for x in restarted.status() if x["status"] == "failed"]
    restarted.control(failed["id"], "owner", "retry")
    child = restarted.next_job()
    assert child["items"][0]["id"] == second
    assert restarted.read(child, 0) == {"verifying": {"location": "正文"}}


def test_window_keeps_oldest_then_matches_type_and_limits_referenced_bytes(queue, monkeypatch):
    uid = _draft(queue)
    for name in ("a.txt", "b.png", "c.txt", "d.txt"):
        queue.upload(uid, "owner", name, b"123456")
    queue.commit(uid, "owner")
    job = queue.next_job()
    monkeypatch.setattr(intake, "MAX_BYTES", 7)
    assert queue.window(job, 4) == [0, 2]
    queue.save(job, 0, {"state": "pending"}, complete="第一项")
    queue.save(job, 2, {"state": "pending"}, complete="第三项")
    assert queue.window(queue.next_job(), 4) == [1, 3]


def test_draft_discard_releases_gate_and_resumes_after_interruption(queue, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event

    rev = queue.repository.head().revision
    uid = queue.create("owner", "可重建", rev, mode="new")
    for name in ("first.txt", "second.txt"):
        queue.upload(uid, "owner", name, b"data")
    entered, proceed = Event(), Event()
    original = queue._db

    @contextmanager
    def pause_between_pieces():
        with original() as db:
            yield db
            remaining = db.execute("SELECT count(*) FROM pieces WHERE job=?", (uid,)).fetchone()[0]
        if remaining == 1 and not entered.is_set():
            entered.set()
            assert proceed.wait(5)
            raise OSError("interrupted")

    monkeypatch.setattr(queue, "_db", pause_between_pieces)
    with ThreadPoolExecutor(max_workers=2) as workers:
        cancel = workers.submit(queue.control, uid, "owner", "cancel")
        try:
            assert entered.wait(5)
            with pytest.raises(admin_auth.AdminError):
                queue.upload(uid, "owner", "late.txt", b"late")
            assert not queue.status()
            other = workers.submit(queue.create, "other", "可重建", rev, mode="new").result(timeout=3)
            workers.submit(queue.control, other, "other", "cancel").result(timeout=3)
        finally:
            proceed.set()
        with pytest.raises(OSError, match="interrupted"):
            cancel.result()
    fresh = intake.Intake(queue.repository)
    assert fresh.next_job() is None
    with fresh._db() as db:
        for table in ("jobs", "pieces", "images"):
            assert not db.execute(f"SELECT 1 FROM {table}").fetchone()
    with pytest.raises(admin_auth.AdminError):
        fresh.create("owner", "可重建", rev, operationId=uid)


def test_expired_drafts_swept_outside_gate(queue, monkeypatch):
    for _ in range(3):
        uid = _draft(queue)
        queue.upload(uid, "owner", "sample.txt", b"raw")
    with queue._db() as db:
        db.execute("UPDATE jobs SET updated=1")
    original = queue._discard
    calls = []

    def observe(uid, owner):
        assert not queue._batch_gate.locked() and not queue._lock.locked()
        calls.append(uid)
        original(uid, owner)

    monkeypatch.setattr(queue, "_discard", observe)
    queue._sweep_at = 0
    queue.create("owner", "资料集", queue.repository.head().revision, mode="new")
    assert len(set(calls)) == 3
    with queue._db() as db:
        assert not db.execute("SELECT 1 FROM pieces").fetchone()
