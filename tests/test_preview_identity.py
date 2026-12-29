"""A managed alias changes public approval even when weights and effort stay identical."""

import pytest

from tests.fixtures.access import deployment
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import _ID, _OTHER, _publish, _request, repo
from tests.fixtures.website_review import KEY
from tests.fixtures.website_previews import _approve, _site
from tests.fixtures.manual_preview import _add, _allow, _candidate
from tests.fixtures.reasoning import service
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_worker, preview_continuity, preview_policy, preview_refs, preview_store as store,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


@pytest.mark.parametrize("manual", [False, True])
async def test_alias_round_trip_retires_approvals_but_keeps_completed_evidence_and_vetoes(repo, service, manual):
    runtime = service.start()
    visual = (await runtime.prepare(service.probe))["visual"]
    first = runtime.reasoning()["identity"]
    if manual:
        service.save(runtime, "deep")
    common = _picture(width=111)
    _site(repo, data=common)
    _approve(repo)
    items = []
    for uid, data in ((_ID, _picture(width=222)), (_OTHER, common)):
        item = _request(repo, identifier=uid, data=data)
        item.update(name=uid + ".png", related={}, model=visual, processor=visual, hasVisual=True)
        item["fragments"][0].update(location="图片 总览", visual=True, pending=[])
        items.append(item)
    _publish(repo, *items)
    revision = repo.head().revision
    queue = runtime.scheduler.intake
    targets = {t["owner"]: t for t in store.targets(queue, revision, visual)}
    store.save_review(queue, revision, visual, targets[KEY], 0, "denied")
    candidate = _candidate(repo)
    references = set()
    generations = set()
    old = None
    for name in ("Model-A.1", "Other-Alias", "Model-A.1"):
        service.switch(name)
        runtime = service.start()
        assert (await runtime.prepare(service.probe))["visual"] == visual
        assert runtime.level == "deep"
        assert (runtime.reasoning()["identity"] == first) == (name == "Model-A.1")
        assert runtime.preview_generation not in generations
        generations.add(runtime.preview_generation)
        if name == "Other-Alias":
            assert service.store.materials_snapshot()["settings"]["reasoningEffort"] == "auto"
        runtime.repository = repo
        worker = knowledge_worker.KnowledgeWorker(runtime)
        worker._schedule_missing(revision)
        queue = worker.queue
        assert not queue.status()
        assert store.stats(queue, visual)["denied"] == 2
        current, = store.targets(queue, revision, visual)
        assert current["owner"] == _ID and current["cursor"] == 0
        assert not preview_refs.register(queue, "reader", visual, revision, [candidate])
        if old:
            with pytest.raises(catalog.StaleRevision):
                store.save_review(queue, revision, visual, old, 1, "allowed")
        store.save_review(queue, revision, visual, current, 1, "allowed")
        issued, = preview_refs.register(queue, "reader", visual, revision, [candidate])
        assert issued["ref"] not in references
        for ref in references:
            with pytest.raises(catalog.StaleRevision):
                preview_refs.Renderer().read(queue, "reader", visual, ref, "info", 0, 0)
        references.add(issued["ref"])
        restarted = service.start()
        await restarted.prepare(service.probe)
        assert restarted.preview_generation == runtime.preview_generation
        assert preview_refs.register(restarted.scheduler.intake, "reader", visual, revision, [candidate]) == [issued]
        old = current


@pytest.mark.parametrize("tamper", [False, True])
def test_legacy_proof_checked_before_migrating_unbound_approval(repo, tamper):
    queue = _add(repo)
    token = store.bind_reasoning(queue, "model", "high", managed="A")
    _allow(queue)
    # Recreate the exact previous six-column layout and its external proof.
    with store.connection(queue, update=True) as db:
        db.execute("ALTER TABLE preview_policy DROP COLUMN managed")
        db.execute("UPDATE preview_policy SET effort='high'")
        db.execute("INSERT INTO preview_revocations VALUES('legacy-veto')")
    marker = preview_continuity.path(queue.path)
    old = marker.read_bytes()
    assert not store.stats(queue, "model")["allowed"]
    if tamper:
        with queue._db() as db:
            db.execute("DELETE FROM preview_revocations")
        with pytest.raises(preview_continuity.Unavailable):
            store.bind_reasoning(queue, "model", "high", managed="A")
        assert marker.read_bytes() == old
        with queue._db() as db:
            assert len(db.execute("PRAGMA table_xinfo(preview_policy)").fetchall()) == 6
        return
    assert store.bind_reasoning(queue, "model", "high", managed="A") != token
    assert marker.read_bytes() != old
    assert store.stats(Intake(repo), "model")["pending"] == 1
    with store.connection(queue) as db:
        assert preview_policy.read(db).managed == "A"
        assert "legacy-veto" in store._holds(db)
    with queue._db() as db:
        db.execute("UPDATE preview_policy SET managed='other'")
    with pytest.raises(preview_continuity.Unavailable):
        store.bind_reasoning(queue, "model", "high", managed="other")
