"""End-to-end administration of the active edition through authenticated ASGI requests."""

from hashlib import sha256
import shutil
from types import SimpleNamespace
import uuid

import pytest

from tests.test_filtered_evidence import _page
from tests.test_knowledge_files import _pdf
from tests.test_knowledge_intake import _BINARY, _PASSWORD, _ROOT, _client
from tests.test_knowledge_removal import service
from tests.test_knowledge_store import repo, _ID, _KEY, _OTHER, _PATH, _publish, _request
from vastarmorai_service_manager import admin, admin_auth, state
from vastarmorai_service_manager.materials_sync import knowledge_store, knowledge_worker


@pytest.fixture
async def app(service, tmp_path, monkeypatch):
    directory = tmp_path / "管理 服务"
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 25)
    state.write_json(directory / "admin-auth.json", admin_auth.Credential.create(_PASSWORD.encode()).serialize())
    server = admin.create_admin_app(SimpleNamespace(materials_sync=service), state.default_config_path(),
                                    directory, 31811, tmp_path)
    async with server.router.lifespan_context(server):
        yield server


async def test_copied_queue_reports_an_identity_conflict_without_rebinding_or_writing(app, repo, service):
    intake = service.intake
    async with _client(app) as client:
        request = {"dataset": "设备录入", "revision": repo.head().revision}
        created = (await client.post(_ROOT + "create", json=request)).raise_for_status().json()
        original = intake.path
        aside = original.with_suffix(".saved")
        before = sha256(original.read_bytes()).digest()
        original.rename(aside)
        try:
            shutil.copy2(aside, original)
            for response in (await client.get(_ROOT + "status"), await client.post(_ROOT + "create", json=request)):
                assert response.status_code == 503
                body = response.json()
                assert body["error"] == "knowledge_queue_mismatch" and "导入队列" in body["detail"]
                assert str(repo.path.parent) not in response.text and created["id"] not in response.text
                assert sha256(original.read_bytes()).digest() == before
            invalid = await client.get(_ROOT + "status?batchId=invalid")
            assert invalid.status_code == 400 and invalid.json()["error"] == "invalid_fields"
        finally:
            aside.replace(original)
        restored = (await client.get(_ROOT + "status")).raise_for_status().json()
        assert restored["revision"] == request["revision"] and not restored["entries"]


async def test_manual_origin_and_revision_polling(app, repo, monkeypatch):
    _publish(repo, _request(repo), _request(repo, identifier=_OTHER, dataset="第二组"))
    documents = admin_auth.API_PATH + "/materials-sync/documents"
    async with _client(app) as client:
        async def page(**params):
            return (await client.get(documents, params={"pageSize": 1, **params})).raise_for_status().json()

        assert (await page())["total"] == 3
        assert (await page(section="Knowledge"))["total"] == 2
        assert (await page(origin="manual", page=2))["items"][0]["path"] == f"Knowledge/{_OTHER}.md"
        assert (await page(origin="official"))["items"][0]["path"] == _KEY
        assert (await page(origin="official", section="Knowledge"))["total"] == 0
        assert (await page(origin="manual", section="Products"))["total"] == 0
        status = (await client.get(_ROOT + "status")).raise_for_status().json()
        assert len(status["entries"]) == 2
        with monkeypatch.context() as patch:
            patch.setattr(knowledge_store, "list_entries", lambda _: pytest.fail("Unchanged list was rebuilt"))
            same = (await client.get(_ROOT + "status", params={"revision": status["revision"]})).json()
            assert same == {k: v for k, v in status.items() if k != "entries"}
        assert (await client.get(_ROOT + "status?revision=a&revision=b")).status_code == 400
        assert (await client.get(_ROOT + "status?batchId=123")).status_code == 400


@pytest.mark.parametrize("safety", ["blocked", "unknown"])
async def test_private_review_reports_frame_hold_across_approval_and_revocation(app, repo, safety, monkeypatch):
    candidate = "同一页待审温度"
    # Keep the legacy entry independent and give it its own sealed physical page.
    data = _pdf([b"BT /F1 14 Tf 10 40 Td (" + label + b") Tj ET" for label in (b"Hello", b"Independent", b"Legacy")])
    item = _page(repo, page=1, data=data)
    page, = item["fragments"]
    page.update(safety="allowed", pending=[candidate])
    item["fragments"].extend([
        dict(location="PDF 第 1 页 第 2 段", safety=safety, text="同帧"),
        dict(location="PDF 第 2 页", safety="allowed", text="独立页", facts=["独立页"]),
        dict(location="PDF 第 3 页", text="旧版", facts=["旧版"]),
    ])
    _publish(repo, item)

    async with _client(app) as client:
        async def inspect():
            result = (await client.get(_ROOT + "entry", params={"id": _ID})).raise_for_status().json()
            assert result["revision"] == repo.head().revision
            parts = result["entry"]["fragments"]
            assert [part.get("frameSafety") for part in parts] == [safety, safety, None, None]
            raw = knowledge_store.entry(repo, _ID)
            assert raw["stamp"] == result["entry"]["stamp"]
            assert raw["frameSet"] == item["frameSet"]
            assert all("frameSafety" not in part for part in raw["fragments"])
            served = str(repo.snapshot().knowledge[_ID])
            assert candidate not in served and "独立页" in served and "旧版" in served
            return parts[0]

        assert candidate in (await inspect())["pending"]
        # Older, unnormalized records can disagree between a full page and a later segment.
        with monkeypatch.context() as legacy:
            original = knowledge_store.entry

            def raw(repository, identifier):
                result = original(repository, identifier)
                result["fragments"][0]["safety"] = "allowed"
                result["fragments"][2]["frameSafety"] = "blocked"
                return result

            legacy.setattr(knowledge_store, "entry", raw)
            details = (await client.get(_ROOT + "entry", params={"id": _ID})).raise_for_status().json()
            parts = details["entry"]["fragments"]
            assert parts[0]["safety"] == "allowed" and parts[0]["frameSafety"] == safety
            assert "frameSafety" not in parts[2]
        for action in ("approve", "revoke"):
            request = _page(repo, page=1, data=data)
            sealed = knowledge_store.entry(repo, _ID)
            request.update(fragments=sealed["fragments"], skipLayout=sealed["skipLayout"])
            part = request["fragments"][0]
            assert candidate in part["pending" if action == "approve" else "approved"]
            command = dict(action=action, fragment=0, kind="fact", fact=part["candidates"].index(candidate))
            if action == "approve":
                with pytest.raises(ValueError):
                    knowledge_worker.review(request, command)
                # Recreate an old private approval to verify it cannot override a sibling hold.
                prior, = [p for p in part["proofs"] if p["kind"] == "fact" and p["index"] == command["fact"]]
                prior["manual"] = "approved"
                knowledge_worker.project_facts(part, request["skipLayout"], {})
            else:
                knowledge_worker.review(request, command)
            _publish(repo, request)
            outcome = await inspect()
            assert (candidate in outcome["approved"]) == (action == "approve")


async def test_batch_creation_replay_conflict_and_cancel(app, repo, service):
    uid = uuid.uuid4().hex
    revision = repo.head().revision
    body = {"mode": "new", "operationId": uid, "dataset": " 瀚铠 e\u0301 A3 ", "revision": revision}
    async with _client(app) as client, _client(app) as other:
        for invalid in ({"mode": "unexpected"}, {"operationId": None}, {"operationId": "../bad"}):
            assert (await client.post(_ROOT + "create", json=body | invalid)).status_code == 400
        for _ in range(2):
            assert (await client.post(_ROOT + "create", json=body)).raise_for_status().json() == {"id": uid}
        assert (await other.post(_ROOT + "create", json=body)).status_code == 409
        duplicate = body | {"operationId": uuid.uuid4().hex, "dataset": "瀚铠 é A3"}
        assert (await other.post(_ROOT + "create", json=duplicate)).status_code == 409
        upload = await client.post(_ROOT + "upload", params={"id": uid, "name": "销售 说明.txt"},
                                   content="测试".encode(), headers=_BINARY)
        upload.raise_for_status()
        for _ in range(2):
            result = await client.post(_ROOT + "commit", json={"id": uid})
            assert result.raise_for_status().json() == {"ok": True, "batchId": uid}
        assert (await other.post(_ROOT + "commit", json={"id": uid})).status_code == 409
        current = (await client.get(_ROOT + "status", params={"batchId": uid, "revision": revision})).json()
        batch, = current["batches"]
        assert batch["dataset"] == "瀚铠 é A3" and batch["id"] == current["jobs"][0]["batchId"] == uid
        assert batch["total"] == 1 and batch["status"] == "open"
        target = {"batchId": uid, "revision": batch["revision"]}
        cancel = _ROOT + "cancel-batch"
        assert (await client.post(cancel, json=target | {"action": 1})).status_code == 400
        assert (await client.post(cancel, json=target | {"revision": "obsolete"})).status_code == 409
        assert (await client.post(cancel, json=target, headers={"Origin": "https://example.org"})).status_code == 403
        result = (await client.post(cancel, json=target)).raise_for_status().json()
        assert result["ok"] and not result["replayed"]
        assert result["batch"]["status"] == "cancelled" and result["batch"]["lastRevision"] == batch["revision"]
        replay = (await client.post(cancel, json=target)).raise_for_status().json()
        assert replay == {**result, "replayed": True}
        assert service.intake.next_job() is None
        assert service.intake.batch_status(uid)[0]["status"] == "cancelled"


@pytest.mark.parametrize("scope", ["entry", "dataset"])
async def test_confirmed_removal_is_revision_bound(app, repo, scope):
    _publish(repo, _request(repo), _request(repo, identifier=_OTHER, dataset="第二组"))
    previous = repo.head().active
    target = {"scope": scope, "dataset": "第一组", "revision": repo.head().revision}
    if scope == "entry":
        target["id"] = _ID
    async with _client(app) as client:
        for endpoint in ("delete-preview", "delete"):
            url = _ROOT + endpoint
            assert (await client.post(url, json=target, headers={"X-CSRF-Token": "bad"})).status_code == 403
            assert (await client.post(url, json=target | {"scope": "all"})).status_code == 400
            assert (await client.post(url, json=target | {"id": _OTHER})).status_code == 400
            assert (await client.post(url, json=target | {"revision": "obsolete"})).status_code == 409
        preview = await client.post(_ROOT + "delete-preview", json=target)
        assert preview.raise_for_status().json() == target | {"count": 1}
        assert repo.head().active == previous
        result = (await client.post(_ROOT + "delete", json=target)).raise_for_status().json()
        assert result == {"ok": True, "count": 1, "revision": repo.head().revision}
        assert repo.document(_PATH) is None and set(repo.snapshot().knowledge) == {_OTHER}
        assert (await client.post(_ROOT + "delete", json=target)).status_code == 409
        repo.rollback(previous)
        current = (await client.get(_ROOT + "status", params={"revision": result["revision"]})).json()
        assert {item["id"] for item in current["entries"]} == {_ID, _OTHER}


def _damaged_batch(queue, revision, missing, *, mixed=False):
    from tests.test_knowledge_batch import cancel

    batch = queue.create("owner", "第一组", revision, mode="append")
    target = next(row for row in knowledge_store.list_entries(queue.repository) if row["id"] == _ID)
    queue.upload(batch, "owner", target["name"], b"new", web={})
    if mixed:
        queue.upload(batch, "owner", "added.txt", b"second")
    queue.commit(batch, "owner")
    with queue._db() as db:
        for table in missing:
            assert db.execute(f"DELETE FROM {table} WHERE batch=? AND entry=?", (batch, _ID)).rowcount == 1
    cancel(queue, batch)
    assert queue.batch_status(batch)[0]["status"] == "conflict"
    return batch


@pytest.mark.parametrize("missing", [("batch_items",), ("batch_manifest",), ("batch_items", "batch_manifest")])
@pytest.mark.parametrize("mixed", [True, False])
async def test_missing_batch_rows_protect_only_the_affected_scope(app, repo, service, missing, mixed):
    from tests.test_knowledge_batch import cancel
    from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake

    _publish(repo, _request(repo), dict(_request(repo, identifier=_OTHER), name="同组.txt"),
             _request(repo, identifier="3" * 32, dataset="第二组"))
    before = repo.head()
    batch = _damaged_batch(service.intake, before.revision, missing, mixed=mixed)
    service.intake = queue = Intake(repo)
    prior = queue.batch_detail(batch, queue.batch_status(batch)[0]["revision"], 1, 10)
    group = {"scope": "dataset", "dataset": "第一组", "revision": before.revision}
    entry = {**group, "scope": "entry", "id": _ID}
    async with _client(app) as client:
        for target in (group, entry):
            for endpoint in ("delete-preview", "delete"):
                response = await client.post(_ROOT + endpoint, json=target)
                assert response.status_code == 409
        preview = _ROOT + "delete-preview"
        assert (await client.post(preview, json=group | {"dataset": "第二组"})).status_code == 200
        sibling = await client.post(preview, json=entry | {"id": _OTHER})
        assert sibling.status_code == (409 if len(missing) == 2 else 200)
        assert repo.head() == before and knowledge_store.original(repo, _ID)[0] == b"original"
        assert queue.batch_detail(batch, prior["batch"]["revision"], 1, 10) == prior
        cancel(queue, batch, "keep")
        assert (await client.post(_ROOT + "delete", json=group)).raise_for_status().json()["count"] == 2


async def test_new_conflict_during_final_preload_aborts_deletion(app, repo, service, monkeypatch):
    _publish(repo, _request(repo))
    revision = repo.head().revision

    def wait(targets, head, cancelled, *, final):
        if final:
            _damaged_batch(service.intake, revision, ("batch_items",))

    monkeypatch.setattr(service.publisher, "_wait", wait)
    async with _client(app) as client:
        entry = {"dataset": "第一组", "revision": revision, "scope": "entry", "id": _ID}
        assert (await client.post(_ROOT + "delete-preview", json=entry)).status_code == 200
        assert (await client.post(_ROOT + "delete", json=entry)).status_code == 409
        assert repo.head().revision == revision and repo.head().pending is None
        assert knowledge_store.original(repo, _ID)[0] == b"original"


@pytest.mark.parametrize("stale", [False, True])
async def test_waiting_original_uses_single_use_ticket_and_rechecks_the_wait(app, repo, service, monkeypatch, stale):
    import asyncio
    from hashlib import sha256
    from vastarmorai_service_manager.materials_sync import catalog

    data = b"private replacement"
    revision = repo.head().revision
    wait = uuid.uuid4().hex
    job = uuid.uuid4().hex
    active = True

    def original(uid, wait_id, selected, *, check_only=False):
        if not active or (uid, wait_id, selected) != (job, wait, revision):
            raise catalog.StaleRevision
        if not check_only:
            return "https://example.org/file?secret", data

    monkeypatch.setattr(service.intake, "waiting_original", original, raising=False)
    url = _ROOT + "waiting-original"
    body = {"id": job, "waitId": wait, "revision": revision}
    async with _client(app) as client, _client(app) as other:
        assert (await client.post(url, json=body, headers={"X-CSRF-Token": "bad"})).status_code == 403
        assert (await client.post(url, json=body | {"waitId": uuid.uuid4().hex})).status_code == 409
        ticket = (await client.post(url, json=body)).raise_for_status().json()["taskId"]
        poll = _ROOT.removesuffix("knowledge/") + "tickets/" + ticket
        assert (await other.get(poll)).status_code == 404
        async with asyncio.timeout(5):
            while (result := (await client.get(poll)).raise_for_status().json())["status"] == "pending":
                await asyncio.sleep(.01)
        assert result["filename"] == sha256(data).hexdigest() + ".html.bin"
        assert (await other.get(result["url"])).status_code == 404
        active = not stale
        response = await client.get(result["url"])
        if stale:
            assert response.status_code == 409 and data not in response.content
        else:
            assert response.content == data
        assert (await client.get(result["url"])).status_code == 404


async def test_missing_summary_round_can_only_restart_from_current_admin_wait(app, service, repo, monkeypatch):
    from tests.test_knowledge_worker import drain, service as processing, submit
    from vastarmorai_service_manager.materials_sync import knowledge_worker, summary_policy

    worker, probe = processing.__wrapped__(repo, monkeypatch)
    service.intake = worker.queue
    submit(worker.queue, b"private source", "待核查.txt")
    attempts = []

    async def missing(client, slot, fragment, context):
        attempts.append(fragment["location"])
        raise summary_policy.MissingSummary(fragment["location"])

    with monkeypatch.context() as patch:
        patch.setattr(knowledge_worker.understand, "understand", missing)
        await drain(worker, probe)
        await drain(worker, probe)
    assert len(attempts) == 3 and not repo.snapshot().knowledge
    async with _client(app) as client:
        status = (await client.get(_ROOT + "status")).raise_for_status().json()
        failed, = [job for job in status["jobs"] if "summaryWait" in job]
        wait = failed["summaryWait"]
        assert wait["name"] == "待核查.txt" and wait["attempts"] == 3
        retry = {"id": failed["id"], "action": "retry"}
        assert (await client.post(_ROOT + "control", json=retry)).status_code == 409
        retry.update(revision=status["revision"], waitId=wait["id"])
        stale = retry | {"waitId": uuid.uuid4().hex}
        assert (await client.post(_ROOT + "control", json=stale)).status_code == 409
        assert (await client.post(_ROOT + "control", json=retry)).status_code == 200
        assert (await client.post(_ROOT + "control", json=retry)).status_code == 409
        await drain(worker, probe)
    assert repo.snapshot().knowledge
    assert knowledge_store.list_entries(repo)[0]["state"] == "ready"


@pytest.mark.parametrize("finish", ["retry", "cancel", "mutate", "published"])
async def test_waiting_illustrations_bind_dom_position_and_current_private_bytes(
        app, service, repo, monkeypatch, finish):
    import asyncio
    from hashlib import sha256
    from tests.test_knowledge_batch import cancel, restart
    from tests.test_knowledge_files import _picture
    from tests.test_knowledge_worker import drain, service as processing
    from vastarmorai_service_manager.materials_sync import knowledge_worker, summary_policy

    html = (b'<img src="a.png" alt=""><img src="z.png?secret"><img src="b.png">'
            b'<img src="z.png?secret">')
    images = {"z.png?secret": _picture(width=73), "b.png": _picture(width=73), "a.png": _picture(width=71)}
    worker, probe = processing.__wrapped__(repo, monkeypatch)
    queue = worker.queue
    if finish != "published":
        item = _request(repo, dataset="one", data=html)
        item["related"] = {k: _picture(width=34) for k in images}
        _publish(repo, item)
    uid = queue.create("owner", "one", repo.head().revision)
    queue.upload(uid, "owner", _request(repo)["name"], html, web=images)
    queue.commit(uid, "owner")
    staged, = queue.next_job()["items"]
    assert list(queue.staged(uid, staged)[1]) == list(images)
    duplicated = staged["relatedDigests"] + staged["relatedDigests"][:1]
    with pytest.raises(ValueError, match="关联图"):
        queue.staged(uid, {**staged, "relatedDigests": duplicated})

    async def missing(client, slot, fragment, context):
        raise summary_policy.MissingSummary()

    monkeypatch.setattr(knowledge_worker.understand, "understand", missing)
    worker = restart(worker)
    await drain(worker, probe)
    service.intake = queue = restart(worker).queue
    async with _client(app) as client, _client(app) as other:
        status = (await client.get(_ROOT + "status")).raise_for_status().json()
        job, = [j for j in status["jobs"] if "summaryWait" in j]
        wait = job["summaryWait"]
        body = {"id": job["id"], "waitId": wait["id"], "revision": status["revision"]}
        listing, download = _ROOT + "waiting-attachments", _ROOT + "waiting-original"
        assert (await client.post(listing, json=body, headers={"X-CSRF-Token": "bad"})).status_code == 403
        assert (await client.post(listing, json=body | {"source": "a.png"})).status_code == 400
        result = (await client.post(listing, json=body)).raise_for_status()
        assert "secret" not in result.text and ".png" not in result.text
        items = result.json()["items"]
        assert [i["position"] for i in items] == [1, 2, 3]
        assert len({i["attachment"] for i in items}) == 3
        for invalid, code in (("a.png", 400), (uuid.uuid4().hex, 409)):
            assert (await client.post(download, json=body | {"attachment": invalid})).status_code == code

        async def issue(index):
            payload = body | {"attachment": items[index]["attachment"]}
            ticket = (await client.post(download, json=payload)).raise_for_status().json()["taskId"]
            poll = _ROOT.removesuffix("knowledge/") + "tickets/" + ticket
            async with asyncio.timeout(5):
                while (result := (await client.get(poll)).raise_for_status().json())["status"] == "pending":
                    await asyncio.sleep(.01)
            return result

        for index, name in enumerate(("a.png", "z.png?secret", "b.png")):
            result = await issue(index)
            assert result["filename"] == sha256(images[name]).hexdigest() + ".png"
            assert (await other.get(result["url"])).status_code == 404
            assert (await client.get(result["url"])).content == images[name]
            assert (await client.get(result["url"])).status_code == 404
        url = (await issue(0))["url"]
        if finish == "cancel":
            cancel(queue, uid)
        elif finish == "mutate":
            with queue._db() as db:
                db.execute("UPDATE images SET data=? WHERE job=?", (b"bad", job["id"]))
        else:
            assert (await client.post(_ROOT + "control", json=body | {"action": "retry"})).status_code == 200
        response = await client.get(url)
        assert response.status_code == (503 if finish == "mutate" else 409)
        assert images["a.png"] not in response.content
