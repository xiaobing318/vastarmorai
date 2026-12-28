"""Exercise the real private queue, active publication and local presentation endpoints."""

import asyncio
import logging
import threading
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette

from tests.knowledge_samples import mock_upload
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import _ID, _publish, _request, _withdraw, repo
from tests import test_materials_reviews as reviews
from tests.test_materials_reviews import site
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_verify, preview_raster, preview_refs as refs, preview_routes as routes,
    preview_store as store, reviews_cache,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _add(repo, *, pending=False):
    item = _request(repo, data=b'<img src="../image.png">')
    item["related"]["../image.png"] = _picture(width=1048)
    part = item["fragments"][0]
    part.update(location="网页插图 1 总览", visual=True, pending=[])
    item["fragments"].append(dict(part, location="网页插图 1 局部 0,0,512,512", pending=["待审"] if pending else []))
    item["fragments"].append(dict(part, location="第二段", visual=False, facts=["正常摘要"], approved=[]))
    _publish(repo, item)
    return Intake(repo)


def _candidate(repo, text=False):
    stamp = repo.snapshot().knowledge[_ID]["stamp"]
    proof = {"stamp": stamp, "fact": 0}
    if text:
        proof["parts"] = [0]
    return {"owner": _ID, "index": 2 if text else 0, "kind": "text" if text else "image", "proof": proof}


def _allow(queue):
    rev = queue.repository.head().revision
    target, = store.targets(queue, rev, "model")
    store.save_review(queue, rev, "model", target, 1, "pending")
    with pytest.raises(catalog.StaleRevision):
        store.save_review(queue, rev, "model", target, 3, "allowed")
    target, = store.targets(queue, rev, "model")
    store.save_review(queue, rev, "model", target, 3, "allowed")


@pytest.mark.parametrize("status", ["allowed", "denied", "pending"])
def test_changed_raster_policy_drops_approval_and_cursor_but_preserves_veto(repo, monkeypatch, status):
    from vastarmorai_service_manager.materials_sync import knowledge_images

    queue = _add(repo)
    rev = repo.head().revision
    with monkeypatch.context() as old:
        old.setattr(knowledge_images, "RASTER_POLICY", "earlier")
        before, = store.targets(queue, rev, "model")
        store.save_review(queue, rev, "model", before, 1, status)
        if status == "allowed":
            item, = refs.register(queue, "A", "model", rev, [_candidate(repo)])

    reopened = Intake(repo)
    if status == "denied":
        assert store.stats(reopened, "model")["denied"] == 1
        assert not store.targets(reopened, rev, "model")
        return
    after, = store.targets(reopened, rev, "model")
    assert after["key"] != before["key"] and after["cursor"] == 0
    assert not refs.register(reopened, "A", "model", rev, [_candidate(repo)])
    if status == "allowed":
        with pytest.raises(catalog.StaleRevision):
            refs.Renderer().read(reopened, "A", "model", item["ref"], "info", 0, 0)


def test_native_tiles_bound_to_current_instance_model_and_approval(repo, monkeypatch):
    queue = _add(repo)
    rev = repo.head().revision
    candidate = _candidate(repo)
    assert not refs.register(queue, "A", "model", rev, [candidate])
    _allow(queue)
    assert store.stats(queue, "model")["allowed"] == 1
    item, = refs.register(queue, "A", "model", rev, [candidate, candidate])
    assert set(item) == {"ref", "kind", "source", "caption", "observation", "statement", "frame"}
    assert refs.register(queue, "A", "model", rev, [candidate]) == [item]
    reader = refs.Renderer()
    ref = item["ref"]
    reopened = Intake(repo)
    for instance, model in (("B", "model"), ("A", "new")):
        with pytest.raises(catalog.StaleRevision):
            reader.read(reopened, instance, model, ref, "info", 0, 0)
    with pytest.raises(RuntimeError, match="等待视觉模型"):
        reader.read(reopened, "A", "", ref, "info", 0, 0)

    def read(view, x=0):
        return reader.read(reopened, "A", "model", ref, view, x, 0)

    assert read("info")["width"] == 1048
    monkeypatch.setattr(preview_raster, "load", lambda *_: pytest.fail("duplicated decoding"))
    assert read("tile", 1).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        read("tile", 2)
    original = preview_raster.overview

    def withdraw(image):
        _withdraw(repo)
        return original(image)

    monkeypatch.setattr(preview_raster, "overview", withdraw)
    with pytest.raises(catalog.StaleRevision):
        read("preview")
    with pytest.raises(catalog.StaleRevision):
        read("info")


def test_cross_fragment_veto_and_safe_excerpt_eviction(repo, monkeypatch):
    queue = _add(repo, pending=True)
    rev = repo.head().revision
    assert store.stats(queue, "model")["denied"] == 1
    assert not store.targets(queue, rev, "model")
    image, text = _candidate(repo), _candidate(repo, True)
    item, = refs.register(queue, "A", "model", rev, [image, text])
    assert item["kind"] == "text"
    assert refs.Renderer().read(queue, "A", "model", item["ref"], "info", 0, 0)["text"] == "正常摘要"
    monkeypatch.setattr(refs, "_MAX_REFS", 1)
    _add(repo)
    refs.register(queue, "A", "model", repo.head().revision, [_candidate(repo, True)])
    with store.connection(queue) as db:
        assert not db.execute("SELECT 1 FROM preview_refs WHERE ref=?", (item["ref"],)).fetchone()


def test_unresolved_manual_history_is_unavailable_instead_of_a_model_decision(repo, monkeypatch):
    queue = _add(repo)
    _allow(queue)
    assert store.stats(queue, "model")["allowed"] == 1
    monkeypatch.setattr(store.knowledge_store, "preview_holds",
                        lambda *_: frozenset({store.knowledge_store._UNKNOWN_ORIGIN}))
    assert store.stats(queue, "model")["unavailable"]
    assert not store.targets(queue, repo.head().revision, "model")
    item, = refs.register(queue, "A", "model", repo.head().revision, [_candidate(repo), _candidate(repo, True)])
    assert item["kind"] == "text"


def test_private_state_validation_and_bounded_retries(repo):
    queue = _add(repo)
    rev = repo.head().revision
    for count in range(3):
        target, = store.targets(queue, rev, "model")
        assert target["failures"] == count
        store.save_review(queue, rev, "model", target, 0, "retry")
    assert not store.targets(queue, rev, "model")
    with store.connection(queue) as db:
        db.execute("UPDATE preview_reviews SET status='allowed'")
    with pytest.raises(ValueError):
        store.stats(queue, "model")


def test_loss_or_partial_write_of_rejection_blocks_official_previews(site, monkeypatch):
    repository, _ = site
    queue = Intake(repository)
    reviews._image(repository)
    rejection = reviews.reviews.listing(repository)["items"][0]
    request = reviews._request(repository, "reject", rejection["id"])
    with monkeypatch.context() as patch:
        patch.setattr(reviews_cache.Local, "flush", lambda self: None)
        with pytest.raises(ValueError, match="拒绝记录"):
            reviews._publish(repository, request)
    assert store.stats(queue, "model")["unavailable"]
    assert repository.head().revision != request["revision"]
    assert reviews.reviews.listing(repository)["items"][0]["status"] == "rejected"
    reviews._publish(repository, reviews._request(repository, "reject", rejection["id"]))
    revision = repository.head().revision
    assert rejection["sha256"] in store.view(queue, revision, "model").rejected
    with reviews_cache.reading(repository.path) as (db, head):
        path = reviews_cache.local(db, head).path
    saved = path.read_bytes()
    path.unlink()
    assert store.view(Intake(repository), revision, "model").rejected is None
    path.write_bytes(b"{")
    assert store.view(queue, revision, "model").rejected is None
    path.write_bytes(saved)
    assert rejection["sha256"] in store.view(queue, revision, "model").rejected


async def test_local_reader_contract_and_resource_revalidation(repo, monkeypatch):
    queue = _add(repo)
    _allow(queue)
    vision = SimpleNamespace(identities={"visual": "model"}, current=lambda purpose: purpose == "public_review")
    scheduler = SimpleNamespace(intake=queue, vision=vision, log=logging.getLogger())
    manager = SimpleNamespace(materials_sync=scheduler, route_generation=3, mcp_owners={"docs": 1})
    app = Starlette(routes=routes.preview_routes(manager))
    prefix = routes._PREFIX

    async def peer(manager, request):
        return "docs"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        request = {"candidates": [_candidate(repo)], "revision": repo.head().revision}
        assert (await client.post(prefix + "register", json=request)).status_code == 403
        monkeypatch.setattr(knowledge_verify, "_authenticate", peer)
        monkeypatch.setattr(knowledge_verify, "_active", lambda *args: True)
        assert (await client.post(prefix + "register", content=b"x" * 32769)).status_code == 413
        reply = await client.post(prefix + "register", json=request)
        item, = reply.json()["items"]
        payload = dict(ref=item["ref"], view="info", x=0, y=0)
        assert (await client.post(prefix + "read", json=payload)).json()["width"] == 1048
        for field in (dict(view="file"), dict(ref="/private"), dict(x=True), dict(x=-1), dict(path="/")):
            assert (await client.post(prefix + "read", json=payload | field)).status_code == 400
        assert (await client.post(prefix + "read", json=payload | dict(view="tile"))).content.startswith(b"\x89PNG")
        _withdraw(repo)
        assert (await client.post(prefix + "read", json=payload)).status_code == 410


async def test_cancelled_native_decoders_retain_slots_until_completion():
    workers = routes._Workers()
    stop = threading.Event()
    jobs = [asyncio.create_task(workers.run(lambda: stop.wait(5))) for _ in range(10)]
    try:
        await asyncio.sleep(0.02)
        assert workers.count == 10
        with pytest.raises(TimeoutError):
            await workers.run(lambda: 1)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        assert workers.count == 2
    finally:
        stop.set()
        await asyncio.gather(*jobs, return_exceptions=True)
    async with asyncio.timeout(3):
        while workers.count:
            await asyncio.sleep(0.01)


def test_withdrawal_also_protects_the_same_asset_under_another_owner(repo):
    queue = _add(repo)
    item = _request(repo, identifier="2" * 32, dataset="第二组", data=b'<img src="../image.png">')
    item["related"]["../image.png"] = _picture(width=1048)
    item["fragments"][0].update(location="网页插图 1 总览", visual=True, pending=[])
    _publish(repo, item)
    assert store.stats(queue, "model")["pending"] == 2
    _withdraw(repo)
    assert store.stats(queue, "model")["denied"] == 1
    assert not store.targets(queue, repo.head().revision, "model")


def test_incomplete_checkpoint_cannot_be_relabelled_as_approved(repo):
    queue = _add(repo)
    rev = repo.head().revision
    target, = store.targets(queue, rev, "model")
    store.save_review(queue, rev, "model", target, 1, "pending")
    with store.connection(queue) as db:
        db.execute("UPDATE preview_reviews SET status='allowed'")
    with pytest.raises(ValueError):
        refs.register(queue, "A", "model", rev, [_candidate(repo)])


def test_successful_revisit_keeps_the_active_reference_recent(repo):
    queue = _add(repo)
    _allow(queue)
    rev = repo.head().revision
    item, = refs.register(queue, "A", "model", rev, [_candidate(repo)])
    with store.connection(queue) as db:
        db.execute("UPDATE preview_refs SET touched=42")
    reader = refs.Renderer()
    with pytest.raises(ValueError):
        reader.read(queue, "A", "model", item["ref"], "tile", 9, 9)
    with store.connection(queue) as db:
        assert db.execute("SELECT touched FROM preview_refs").fetchone()[0] == 42
    reader.read(queue, "A", "model", item["ref"], "info", 0, 0)
    with store.connection(queue) as db:
        assert db.execute("SELECT touched FROM preview_refs").fetchone()[0] > 42


@pytest.mark.parametrize("reverse", [True, False])
def test_refusal_of_same_pixels_propagates_between_sources_and_survives_restart(repo, reverse):
    from tests.test_official_previews import KEY, _site, _approve, _search

    data = _picture(width=55)
    _site(repo, data=data)
    _approve(repo)
    manual = _request(repo, data=data)
    manual.update(name="another-name.png", related={})
    manual["fragments"][0].update(visual=True, location="图片 总览", pending=[])
    _publish(repo, manual)
    intake = Intake(repo)
    rev = repo.head().revision
    targets = {t["owner"]: t for t in store.targets(intake, rev, "model")}
    assert set(targets) == {_ID, KEY}
    allowed, denied = (KEY, _ID) if reverse else (_ID, KEY)
    store.save_review(intake, rev, "model", targets[allowed], 1, "allowed")
    official, = _search(repo)[0]
    candidate = official if reverse else _candidate(repo)
    ref, = refs.register(intake, "A", "model", rev, [candidate])
    reader = refs.Renderer()
    assert reader.read(intake, "A", "model", ref["ref"], "info", 0, 0)["width"] == 55
    store.save_review(Intake(repo), rev, "model", targets[denied], 0, "denied")
    for queue in (intake, Intake(repo)):
        assert store.stats(queue, "model")["denied"] == 2
        assert not refs.register(queue, "A", "model", rev, [candidate])
        with pytest.raises(catalog.StaleRevision):
            reader.read(queue, "A", "model", ref["ref"], "info", 0, 0)
        assert len(store.targets(queue, rev, "different-model")) == 2


def test_denial_before_other_owner_approval_blocks_only_same_page(repo):
    from tests.test_knowledge_files import _pdf
    from tests.test_knowledge_store import _OTHER

    items = []
    for owner in [_ID, _OTHER]:
        item = _request(repo, identifier=owner, data=_pdf())
        item.update(mock_upload(owner + ".pdf", item["data"]))
        item["fragments"] = [dict(item["fragments"][0], location=f"PDF 第 {n} 页", visual=True, pending=[])
                             for n in (1, 2)]
        items.append(item)
    _publish(repo, *items)
    queue = Intake(repo)
    rev = repo.head().revision
    tasks = {(row["owner"], row["index"]): row for row in store.targets(queue, rev, "model")}
    store.save_review(queue, rev, "model", tasks[_ID, 0], 0, "denied")
    with pytest.raises(catalog.StaleRevision):
        store.save_review(Intake(repo), rev, "model", tasks[_OTHER, 0], 1, "allowed")
    assert {(t["owner"], t["index"]) for t in store.targets(Intake(repo), rev, "model")} == {(_ID, 1), (_OTHER, 1)}
    store.save_review(queue, rev, "model", tasks[_OTHER, 1], 1, "allowed")
    assert store.stats(queue, "model")["allowed"] == 1
