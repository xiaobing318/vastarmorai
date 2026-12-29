"""Private preview generations across removals, effort changes and older observations."""

from threading import Event, Thread

import pytest

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_removal import _body, service
from tests.fixtures.manual_store import _ID, _OTHER, _publish, _request, repo
from tests.fixtures.website_review import KEY
from tests.fixtures.website_previews import _approve, _site
from tests.fixtures.manual_preview import _add, _allow, _candidate
from vastarmorai_mcp_materials import preview_observations
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_removal, preview_continuity, preview_refs as refs, preview_store as store, reasoning_policy,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


@pytest.mark.parametrize("restore", ["rollback", "same-upload"])
def test_cutover_retires_references_even_when_the_exact_evidence_returns(repo, service, restore):
    queue = _add(repo)
    store.bind_reasoning(queue, "model", "high", managed="managed")
    _allow(queue)

    def issue():
        candidates = [_candidate(repo), _candidate(repo, True)]
        rows = refs.register(queue, "A", "model", repo.head().revision, candidates)
        assert len(rows) == 2
        return {item["ref"] for item in rows}

    old = issue()
    before = repo.head().active
    knowledge_removal.remove(service, _body(repo, uid=_ID), preview=False)
    assert not repo.snapshot().knowledge
    if restore == "rollback":
        repo.rollback(before)
    else:
        _add(repo)
    assert old.isdisjoint(issue())
    for ref in old:
        with pytest.raises(catalog.StaleRevision):
            refs.Renderer().read(queue, "A", "model", ref, "info", 0, 0)


def test_removal_invalidates_all_instances_and_delayed_issuance(repo, monkeypatch):
    queue = _add(repo)
    other = _request(repo, identifier=_OTHER, dataset="另一组")
    other["fragments"][0].update(visual=False, pending=[])
    _publish(repo, other)
    revision = repo.head().revision
    _allow(queue)
    chosen = [_candidate(repo), _candidate(repo, True)]
    sibling = dict(owner=_OTHER, index=0, kind="text",
                   proof={"stamp": repo.snapshot().knowledge[_OTHER]["stamp"], "fact": 0, "parts": [0]})
    original = refs.register(queue, "A", "model", revision, [*chosen, sibling])
    assert len(original) == 3
    assert len(refs.register(queue, "B", "model", revision, chosen)) == 2
    resolve = refs._resolve
    entered, resume = Event(), Event()

    def delayed(state, candidate):
        item = resolve(state, candidate)
        entered.set()
        assert resume.wait(5)
        return item

    late = []
    with monkeypatch.context() as patch:
        patch.setattr(refs, "_resolve", delayed)
        writer = Thread(target=lambda: late.append(refs.register(queue, "C", "model", revision, chosen)))
        writer.start()
        try:
            assert entered.wait(5)
            refs.invalidate(Intake(repo), [_ID, *(f"{i:032x}" for i in range(1024))])
        finally:
            resume.set()
            writer.join(timeout=5)
        assert not writer.is_alive() and late == [[]]
    with store.connection(queue) as db:
        assert [row[0] for row in db.execute("SELECT ref FROM preview_refs")] == [original[-1]["ref"]]
    # Even with exactly the same evidence, the removed owner's identifiers are never reused.
    issued = refs.register(Intake(repo), "A", "model", revision, [*chosen, sibling])
    assert len(issued) == 3 and issued[-1] == original[-1]
    for old, new in zip(original[:2], issued[:2], strict=True):
        assert old["ref"] != new["ref"]
        with pytest.raises(catalog.StaleRevision):
            refs.Renderer().read(queue, "A", "model", old["ref"], "info", 0, 0)


def test_generation_survives_restart_and_never_revives_earlier_approval(repo):
    queue = _add(repo)
    revision = repo.head().revision
    high = store.bind_reasoning(queue, "model", "high", managed="managed")
    _allow(queue)
    item, = refs.register(queue, "A", "model", revision, [_candidate(repo)])
    assert high == store.bind_reasoning(Intake(repo), "model", "high", managed="managed")
    assert store.stats(Intake(repo), "model")["allowed"] == 1
    store.invalidate_reasoning(Intake(repo))
    assert store.stats(queue, "model")["unavailable"]
    assert not store.targets(queue, revision, "model")
    text, = refs.register(queue, "A", "model", revision, [_candidate(repo), _candidate(repo, True)])
    assert text["kind"] == "text"
    low = store.bind_reasoning(queue, "model", "low", managed="managed")
    target, = store.targets(queue, revision, "model")
    store.save_review(queue, revision, "model", target, 1, "pending")
    late, = store.targets(queue, revision, "model")
    restored = store.bind_reasoning(Intake(repo), "model", "high", managed="managed")
    assert len({high, low, restored}) == 3
    with pytest.raises(catalog.StaleRevision):
        store.save_review(queue, revision, "model", late, 2, "allowed")
    current, = store.targets(queue, revision, "model")
    assert current["cursor"] == 0
    _allow(queue)
    with pytest.raises(catalog.StaleRevision):
        refs.Renderer().read(queue, "A", "model", item["ref"], "info", 0, 0)
    new, = refs.register(queue, "A", "model", revision, [_candidate(repo)])
    assert new["ref"] != item["ref"]


def test_generation_is_checked_inside_the_review_transaction(repo, monkeypatch):
    queue = _add(repo)
    revision = repo.head().revision
    store.bind_reasoning(queue, "model", "high", managed="managed")
    target, = store.targets(queue, revision, "model")
    original = store.view

    def stale(*args):
        state = original(*args)
        store.invalidate_reasoning(Intake(repo))
        return state

    monkeypatch.setattr(store, "view", stale)
    with pytest.raises(catalog.StaleRevision):
        store.save_review(queue, revision, "model", target, 1, "allowed")
    with store.connection(queue) as db:
        assert not db.execute("SELECT 1 FROM preview_reviews").fetchone()


def test_unknown_replacement_of_review_generation_fails_closed(repo):
    queue = _add(repo)
    store.bind_reasoning(queue, "model", "low", managed="managed")
    _allow(queue)
    with queue._db() as db:
        db.execute("DROP TABLE preview_policy")
    with pytest.raises(preview_continuity.Unavailable):
        store.bind_reasoning(queue, "model", "low", managed="managed")
    assert not refs.register(queue, "A", "model", repo.head().revision, [_candidate(repo)])


def test_an_unbound_worker_cannot_resume_an_older_approval_after_proof_repair(repo):
    queue = _add(repo)
    token = store.bind_reasoning(queue, "model", "high", managed="managed")
    _allow(queue)
    for bound in (None, "stale", token):
        queue.preview_generation = bound
        issued = refs.register(queue, "A", "model", repo.head().revision, [_candidate(repo)])
        assert bool(issued) == (bound == token)


@pytest.mark.parametrize("legacy", [False, True])
def test_an_official_veto_survives_effort_change_without_banning_sibling_attachments(repo, legacy):
    data, common = _picture(width=111), _picture(width=222)
    _site(repo, data=common)
    _approve(repo)
    html = _request(repo, data=b'<img src="../a.png"><img src="../b.png">')
    html.update(related={"../a.png": data, "../b.png": common})
    html["fragments"][0].update(location="网页插图 1 总览", visual=True, pending=[])
    safe = _request(repo, identifier=_OTHER, data=data)
    safe.update(name="safe.png", related={})
    safe["fragments"][0].update(location="图片 总览", visual=True, pending=[])
    _publish(repo, html, safe)
    queue = Intake(repo)
    revision = repo.head().revision
    model = reasoning_policy.execution({"visual": "model"}, "special")["visual"] if legacy else "model"
    if not legacy:
        store.bind_reasoning(queue, model, "special", managed="managed")
    targets = {t["owner"]: t for t in store.targets(queue, revision, model)}
    store.save_review(queue, revision, model, targets[KEY], 0, "denied")
    store.bind_reasoning(Intake(repo), "model", "low", ("special", "low"), managed="managed")
    prior = store.view(queue, revision, "model")
    multi = prior.frames[_ID, 0]
    assert len(multi.assets) == 2 and multi.key in prior.blocked
    with store.connection(queue) as db:
        assert multi.rejected(db)
    assert store.stats(queue, "model")["denied"] == 2
    store.bind_reasoning(queue, "model", "high", managed="managed")
    safe_target, = store.targets(Intake(repo), revision, "model")
    assert safe_target["owner"] == safe["id"]


@pytest.mark.parametrize("legacy_effort", ["", "high"])
def test_both_observation_proof_paths_accept_old_fingerprints(repo, legacy_effort):
    old = reasoning_policy.execution({"visual": "model"}, legacy_effort)["visual"]
    item = _request(repo, data=_picture(width=111))
    item.update(name="image.png", related={})
    item["fragments"][0].update(location="图片 总览", visual=True, pending=[],
                                 observations=["图中可见蓝色圆形"], observationModel=old)
    _publish(repo, item)
    queue = Intake(repo)
    revision = repo.head().revision
    entry = repo.snapshot().knowledge[_ID]
    observed = preview_observations._candidate(_ID, 0, entry, entry["fragments"][0], [0])
    store.bind_reasoning(queue, "model", "low", managed="managed")
    _allow(queue)
    for candidate in (observed, _candidate(repo)):
        resolved, = refs.register(queue, "A", "model", revision, [candidate])
        assert resolved["statement"] == "图中可见蓝色圆形"
    store.bind_reasoning(queue, "other", "low", managed="managed")
    target, = store.targets(queue, revision, "other")
    store.save_review(queue, revision, "other", target, 1, "allowed")
    assert not refs.register(queue, "A", "other", revision, [observed, _candidate(repo)])
