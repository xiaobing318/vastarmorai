"""Retained manual decisions must be visible to both preload rounds, before a restart or export."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256

import pytest

from tests.evidence_fixtures import pending_reading
from tests.knowledge_samples import mock_upload
from tests.test_knowledge_decisions import _FULL, _LABEL, _search
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_projection import _PAGE, _EXTRA
from tests.test_knowledge_readings import _blind, _proposal, _reading
from tests.test_knowledge_reapply import _review
from tests.test_knowledge_retained import _read_again
from tests.test_knowledge_store import _ID, _OTHER, _publish, _request, repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_vectors import settings
from tests.test_knowledge_worker import service, submit, drain
from tests.test_preview_store import _allow
from tests.test_review_overlap import _visible
from vastarmorai_mcp_materials import database, knowledge_vectors
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_decisions as decisions, knowledge_files, knowledge_projection, knowledge_removal,
    knowledge_store as store, knowledge_understand, preview_refs, preview_store, publisher,
    review_overlap, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand, visual_fact


_NAME = "设备.png"
_SHORT = visual_fact(_reading(condition=""))
_FAST = visual_fact(_reading(condition="FAST"))


def _check(item, target, *, portable=False):
    part, = item["fragments"]
    if portable:
        assert _LABEL not in str(part) and not part.get("pending") and not part.get("deferred")
        assert part["frameBlocked"]
    else:
        assert part["rejected"] == [_LABEL]
    if target == _FAST:
        assert part["automatic"] == [target]
    else:
        assert not any(part.get(field) for field in ("facts", "approved", "automatic"))
        assert target not in database.pair_raw(item)
        if portable:
            assert target not in str(part)
        elif target != _LABEL:
            assert part["pending"] == [target]
            assert part["deferred"] == {target: review_overlap.REASON}


def _preloads(repo, uid, target, monkeypatch):
    """Observe each candidate in both rounds while the active pointer still names the prior edition."""
    seen = []
    readers = ("first", "second")
    targets = publisher.Targets("test", 1, b"", readers)

    def command(payload):
        if not payload:
            return targets
        head = payload["head"]
        assert repo.head() == head
        if "task" in payload:
            with payload.get("activation", nullcontext)() as receipt:
                repo.activate(head.pending, head.active, expected_epoch=head.epoch, generation=head.operation,
                              receipt=receipt, max_versions=10)

    def ready(client, reader, head):
        assert head == repo.head()
        item = repo.sources(head.pending)[store._path(uid)]["knowledge"]
        if item["state"] == "ready":
            _check(item, target)
            projected = repo.snapshot(head.pending).knowledge[uid]
            assert database.serving_pair(item) == projected
            assert not {"rejected", "pending", "witnesses", "proofs"}.intersection(projected["fragments"][0])
            seen.append(reader)
            # Late reviews cannot change the evidence behind either acknowledgement.
            with pytest.raises(catalog.StaleRevision):
                store._record(repo, head.revision, {store._hash(uid)})
        return True

    monkeypatch.setattr(publisher, "_ready", ready)
    return publisher.Publisher(repo, command), seen


@pytest.mark.parametrize("route,action,candidate", [
    ("replace", "reject", _reading(condition="")),
    ("replace", "revoke", _reading(unit="")),
    ("delete", "reject", _reading(unit="")),
    ("delete", "revoke", _reading(condition="")),
    ("replace", "reject", _reading(condition="FAST")),
    ("delete", "revoke", _reading(condition="FAST")),
    ("delete", "reject", _FULL),
])
async def test_nonadjacent_return_before_restart_and_exports(repo, service, tmp_path, monkeypatch, settings,
                                                            route, action, candidate):
    runner, probe = service
    data = _picture()
    reading = _FULL

    async def generate(client, slot, prompt, image=None, **kw):
        if "noInformation" in prompt:
            return _proposal(reading)
        assert "ORIOLE" not in prompt
        return _blind(reading) if confirm or action == "revoke" else _blind()

    monkeypatch.setattr(knowledge_understand, "understand", understand)
    monkeypatch.setattr(vision_model, "deep_complete", generate)
    confirm = False
    pending_reading(runner.vision, lambda: not confirm and action == "revoke")
    submit(runner.queue, data, _NAME)
    await drain(runner, probe)
    row, = store.list_entries(repo)
    uid = row["id"]
    if action == "revoke":
        await _read_again(runner, probe, uid, "approve")
        _allow(runner.queue)
        rows, late = _search(repo)
        assert any(_LABEL in row for row in rows)
        ticket, = preview_refs.register(runner.queue, "test", "model", repo.head().revision, late)
        image = preview_refs.Renderer()
        assert image.read(runner.queue, "test", "model", ticket["ref"], "tile", 0, 0)
    await _read_again(runner, probe, uid, action)
    prior = store.entry(repo, uid)
    assert prior["fragments"][0]["rejected"] == [_LABEL]
    confirm, reading = True, candidate
    target = visual_fact(candidate)
    if route == "delete":
        body = dict(scope="entry", id=uid, dataset="one", revision=repo.head().revision)
        assert knowledge_removal.remove(runner.scheduler, body, preview=False)["count"] == 1
    else:
        submit(runner.queue, _picture(width=34), _NAME)
        await drain(runner, probe)
        assert await _visible(repo, "manual", target)

    gate, seen = _preloads(repo, uid, target, monkeypatch)
    monkeypatch.setattr(runner.scheduler, "publisher", gate)
    submit(runner.queue, data, _NAME)
    await drain(runner, probe)
    assert len(seen) == 4 and set(seen[:2]) == set(seen[2:]) == {"first", "second"}
    assert prior["version"] in repo.confirmed_versions()
    active = repo.head().active
    assert decisions.same(store.entry(repo, uid), prior)
    single = _migrate(repo, tmp_path / "single", version=active)
    whole = _migrate(repo, tmp_path / "all")
    for current in (repo, single, whole):
        item = store.entry(current, uid)
        _check(item, target, portable=current is not repo)
        assert await _visible(current, "manual", target) == (target == _FAST)
        assert store.original(current, uid) == (data, {})
        revision = current.head().revision
        plan = knowledge_vectors.plan(revision, current.snapshot().knowledge, settings.embedding)
        if target != _FAST:
            assert target not in str(plan.target.prompts)
        queue = Intake(current)
        state = preview_store.view(queue, revision, "model")
        assert state.frames[uid, 0].key in state.blocked
        assert not preview_refs.register(queue, "test", "model", revision, _search(current)[1])
    if action == "revoke":
        assert not preview_refs.register(runner.queue, "test", "model", repo.head().revision, late)
        with pytest.raises(catalog.StaleRevision):
            image.read(runner.queue, "test", "model", ticket["ref"], "tile", 0, 0)
    stable = repo.head().revision
    repo.initialize(tmp_path / "unused")
    assert repo.head().revision == stable
    _check(store.entry(_migrate(repo, tmp_path / "again", version=active), uid), target, portable=True)
    repo.rollback(prior["version"])
    assert store.entry(repo, uid)["fragments"][0]["rejected"] == [_LABEL]


def _copy(repo, data, related, *, name="https://example.invalid/doc", owner=_ID, prior=False):
    item = _request(repo, identifier=owner, dataset=owner, data=data)
    item.update(mock_upload(name, data))
    frames = item.get("_frames")
    links = [{"name": key, "digest": sha256(blob).hexdigest()} for key, blob in related.items()]
    layout = list(knowledge_files.iter_fragments(name, data, related, outline=True, outline_text=True,
                                                 manual=True, frames=frames))
    parts = [dict(location=row["location"], visual=row["visual"], text=row["text"], facts=[],
                  pending=[], summary="测量记录", safety="allowed") for row in layout]
    if prior:
        parts[0].update(pending=[_LABEL], approved=[_FAST], facts=[_FAST])
    else:
        parts[0].update(automatic=[_SHORT], approved=[_SHORT], facts=[_SHORT])
    item.update(name=name, related=related, fragments=parts, hasVisual=True,
                skipLayout=knowledge_projection.layout_id(item["digest"], links, layout, frames))
    return item


def test_one_targeted_history_query_restores_neither_approvals_nor_unrelated_pairs(repo, monkeypatch):
    data = b'<img src="a.png"><img src="b.png">'
    images = {"a.png": _picture(), "b.png": _picture(width=60)}
    _publish(repo, _copy(repo, data, images, prior=True))
    _publish(repo, _review(repo, "reject", _LABEL))
    for links in (dict(reversed(images.items())), {**images, "b.png": _picture(width=80)}):
        _publish(repo, _copy(repo, data, links))
        part = store.entry(repo, _ID)["fragments"][0]
        assert not part.get("rejected") and part["automatic"] == [_SHORT]

    reads = []
    confirmed = decisions.confirmed

    def trace(db, owners=None, *, denials=False):
        owners = list(owners)
        reads.append((owners, denials))
        yield from confirmed(db, owners, denials=denials)

    monkeypatch.setattr(decisions, "confirmed", trace)
    _publish(repo, _copy(repo, data, images), _copy(repo, data, images, owner=_OTHER))
    assert len(reads) == 1 and set(reads[0][0]) == {_ID, _OTHER} and reads[0][1]
    part, other = store.entry(repo, _ID)["fragments"]
    assert part["rejected"] == [_LABEL] and part["pending"] == [_SHORT]
    assert not part["approved"] and not other.get("rejected")
    assert store.entry(repo, _OTHER)["fragments"][0]["automatic"] == [_SHORT]


def test_only_confirmed_versions_of_the_requested_owner_can_supply_a_veto(repo):
    data = _picture()
    _publish(repo, _copy(repo, data, {}, name=_NAME), _copy(repo, data, {}, name=_NAME, owner=_OTHER))
    path = store._path(_ID)
    item = repo.sources()[path]["knowledge"]
    item["fragments"][0].update(rejected=[_LABEL])
    parent = repo.head().active
    pending = repo.stage(parent, {path: database.pair_raw(item)}, sources={path: store._source(item)})
    try:
        with database.reader(repo.path) as db:
            retained, = decisions.confirmed(db, [_ID])
            assert retained["id"] == _ID
            assert not list(decisions.confirmed(db, [_ID, _OTHER], denials=True))
    finally:
        repo.discard(pending)


def test_omitted_pdf_page_keeps_its_veto_on_return_and_checks_actual_supplement_pixels(repo):
    pytest.importorskip("PySide6.QtPdf")
    name = "分页.pdf"
    data, other = _pdf([_PAGE, _EXTRA]), _pdf([_EXTRA])
    prior = _copy(repo, data, {}, name=name, prior=True)
    image = next(knowledge_files.iter_fragments(name, data))["image"]
    digest = sha256(image).hexdigest()
    prior["fragments"][0].update(pixelDigest=digest, text="")
    _publish(repo, prior)
    _publish(repo, _review(repo, "reject", _LABEL))
    _publish(repo, _copy(repo, other, {}, name=name))
    skipped = _copy(repo, data, {}, name=name)
    page = skipped["fragments"].pop(0)
    skipped["skipped"] = [page["location"]]
    _publish(repo, skipped)
    saved = store.entry(repo, _ID)
    assert len(saved["fragments"]) == 1 and _LABEL not in database.pair_raw(saved)
    veto, = saved["reviewVetoes"]
    assert veto["pixelDigest"] == digest and veto["rejected"] == [_LABEL]
    _publish(repo, _copy(repo, other, {}, name=name))
    mismatch = _copy(repo, data, {}, name=name)
    mismatch["fragments"][0].update(pixelDigest="0" * 64, text="")
    with pytest.raises(ValueError, match="像素"):
        _publish(repo, mismatch)
    assert repo.head().pending is None
    _publish(repo, _copy(repo, data, {}, name=name))
    restored = store.entry(repo, _ID)
    assert "reviewVetoes" not in restored
    assert restored["fragments"][0]["pending"] == [_SHORT]
    assert restored["fragments"][0]["rejected"] == [_LABEL]


def test_limit_one_preserves_scoped_denial_without_the_discarded_witness(repo, monkeypatch):
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    data = _picture()
    _publish(repo, _copy(repo, data, {}, name=_NAME, prior=True))
    _publish(repo, _review(repo, "reject", _LABEL))
    _publish(repo, _copy(repo, _picture(width=80), {}, name=_NAME))
    with database.reader(repo.path) as db:
        assert not list(decisions.confirmed(db, [_ID], denials=True))
    _publish(repo, _copy(repo, data, {}, name=_NAME))
    part, = store.entry(repo, _ID)["fragments"]
    assert not part.get("rejected") and not part["automatic"]
    assert part["pending"] == [_SHORT] and part["deferred"] == {_SHORT: review_overlap.REASON}
    assert _LABEL not in str(part)
    exact = _copy(repo, data, {}, name=_NAME)
    exact["fragments"][0].update(automatic=[_LABEL], approved=[_LABEL], facts=[_LABEL])
    _publish(repo, exact)
    _check(store.entry(repo, _ID), _LABEL)


def test_concurrent_veto_before_staging_invalidates_the_batch_snapshot(repo, monkeypatch):
    data = _picture()
    _publish(repo, _copy(repo, data, {}, name=_NAME, prior=True))
    request = _copy(repo, data, {}, name=_NAME)
    rejection = _review(repo, "reject", _LABEL)
    keys = store._claims(rejection, rejection["fragments"][0]["location"], _LABEL)
    stage = repo.stage

    def race(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            revision = pool.submit(store._record, repo, kwargs["expected_revision"], keys,
                                   decisions=[rejection]).result(timeout=5)
        assert revision != kwargs["expected_revision"]
        return stage(*args, **kwargs)

    monkeypatch.setattr(repo, "stage", race)
    with pytest.raises(catalog.StaleRevision):
        _publish(repo, request)
    assert repo.head().pending is None
    assert store.entry(repo, _ID)["fragments"][0]["rejected"] == [_LABEL]
