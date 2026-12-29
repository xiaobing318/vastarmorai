"""Moving the ordinal of the same model inference must never restore it."""

import pytest

from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import _ID, _PATH, _publish, repo
from tests.fixtures.export import _export as _stage
from tests.fixtures.website_review import BRAND, IMAGE, KEY, _body, _copy, _export, _prepare
from tests.fixtures.website_worker import Publisher
from tests.fixtures.manual_review import _AUTO, _CLAIM, _apply, _graphic, _image, _view
from tests.fixtures.website_verification import _activate, _apply as _official_apply, _automatic
from tests.fixtures.layout import _issue
from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import (
    adapters, official_store, portable, repository, review_official, reviews, schema, veto,
)
from vastarmorai_service_manager.materials_sync.repository import Repository


@pytest.mark.parametrize("operation", ["query", "rollback", "reread", "single", "library"])
def test_manual_png_reordering_does_not_restore_a_refused_opinion(repo, tmp_path, operation):
    _publish(repo, _graphic(repo, (_CLAIM, _AUTO)))
    earlier = repo.head().active
    _publish(repo, _graphic(repo, (_AUTO, _CLAIM)))
    refused, kept = _view(repo)
    assert refused["text"] == _AUTO and kept["text"] == _CLAIM
    _apply(repo, {refused["itemId"]: "original"})
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == [_CLAIM]
    if operation in ("single", "library"):
        repo = _export(repo, tmp_path, earlier if operation == "single" else None)
    if operation in ("rollback", "library"):
        repo.rollback(earlier)
    if operation == "reread":
        _publish(repo, _graphic(repo, (_CLAIM, _AUTO)))
    snapshot = repo.snapshot(earlier if operation == "query" else None)
    assert _AUTO not in snapshot.knowledge[_ID]["fragments"][0]["facts"]


def test_moved_observation_cannot_be_reissued_after_export(repo, tmp_path):
    _publish(repo, _image(repo))
    refused, kept = _view(repo)
    _apply(repo, {refused["itemId"]: "original", kept["itemId"]: "accept"})
    moved = _export(repo, tmp_path, repo.head().active)
    item = _image(moved)
    part, = item["fragments"]
    part["observationCandidates"].reverse()
    part["observations"] = part["observationCandidates"].copy()
    part.pop("unconfirmedObservations")
    for point in part["proofs"]:
        point.update(index=1 - point["index"], decision="supported")
    _publish(moved, item)
    current, = moved.sources()[_PATH]["knowledge"]["fragments"]
    assert current["observations"] == [kept["text"]]
    assert [p["index"] for p in current["proofs"] if p.get("opinionOnly")] == [1]


def _official_read(repo, *values):
    head = repo.head()
    copy = repo.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    part.pop("opinionVetoes", None)
    part.update(facts=list(values), pending=list(values), automatic=list(values), candidates=list(values))
    reviewed(copy, official=True)
    part.pop("facts")
    record = official_store.read(repo, KEY, head.revision, review=True)
    ids = {row["id"] for _, _, row, *_ in reviews.proposals(record, copy)}
    official_store.publish(repo, Publisher(repo), head.revision, {KEY: copy}, lambda: False, proofs={KEY: ids})


@pytest.mark.parametrize("operation", ["query", "rollback", "reread", "single", "library"])
def test_official_png_reordering_does_not_restore_a_refused_opinion(repo, tmp_path, operation):
    _automatic(repo, _CLAIM, _AUTO)
    earlier = repo.head().active
    assert _AUTO in _body(repo)
    _official_read(repo, _AUTO, _CLAIM)
    refused = next(row for row in review_official.rows(repo) if row["text"] == _AUTO)
    assert refused["index"] == 0
    _activate(repo, _official_apply(repo, {refused["itemId"]: "original"}))
    assert _AUTO not in _body(repo) and _CLAIM in _body(repo)
    if operation in ("single", "library"):
        repo = _export(repo, tmp_path, earlier if operation == "single" else None)
    if operation in ("rollback", "library"):
        repo.rollback(earlier)
    if operation == "reread":
        _official_read(repo, _CLAIM, _AUTO)
        assert _CLAIM in _body(repo)
    snapshot = repo.snapshot(earlier if operation == "query" else None)
    body = next(doc.body for doc in build_snapshot(snapshot).documents if doc.relative_path == KEY)
    assert _AUTO not in body


def test_official_binding_change_keeps_attachment_refusal_and_literal_source(repo):
    _automatic(repo, _AUTO, _CLAIM)
    old = repo.sources()[KEY]["understanding"]["binding"]
    refused, _ = review_official.rows(repo)
    _activate(repo, _official_apply(repo, {refused["itemId"]: "original"}))
    body = "# 品牌愿景\n\n另一段可靠正文。"
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", body, "official:brand_vision", ".brand",
                             facts={"description_images": [IMAGE]}, asset_urls=(IMAGE,))
    _prepare(repo, [record], _picture())
    _copy(repo, _CLAIM, _AUTO, name="poster.png", location="图片 总览")
    assert repo.sources()[KEY]["understanding"]["binding"] != old
    row = next(r for r in review_official.rows(repo) if r["text"] == _AUTO)
    assert row["status"] == "rejected" and not row["choices"]
    _official_read(repo, _CLAIM, _AUTO)
    assert _AUTO not in _body(repo) and _CLAIM in _body(repo) and "另一段可靠正文" in _body(repo)


@pytest.mark.parametrize("official", [False, True])
def test_target_refusal_applies_to_reordered_incoming_approval(repo, tmp_path, official):
    if official:
        _automatic(repo, _CLAIM, _AUTO)
    else:
        _publish(repo, _graphic(repo, (_CLAIM, _AUTO)))
    path = _stage(repo, tmp_path / "stage", repo.head().active)
    if official:
        _official_read(repo, _AUTO, _CLAIM)
        refused = next(r for r in review_official.rows(repo) if r["text"] == _AUTO)
        _activate(repo, _official_apply(repo, {refused["itemId"]: "original"}))
    else:
        _publish(repo, _graphic(repo, (_AUTO, _CLAIM)))
        _apply(repo, {_view(repo)[0]["itemId"]: "original"})
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    moved = Repository(path)
    moved.initialize(tmp_path / "unused")
    if official:
        assert _AUTO not in _body(moved)
    else:
        assert _AUTO not in moved.snapshot().knowledge[_ID]["fragments"][0]["facts"]


@pytest.mark.parametrize("framed", [False, True])
def test_refusal_does_not_apply_to_another_fragment_of_the_same_page(repo, framed):
    if framed:
        _issue(repo, (40, 40))
        label = "幻灯片 1 插图 1 总览"
    else:
        _publish(repo, _graphic(repo, (_CLAIM, _AUTO)))
        label = "图片 局部 0,0,30,30"
    first = _view(repo)[0]
    assert first["text"] == _CLAIM
    _apply(repo, {first["itemId"]: "original"})
    with database.reader(repo.path) as db:
        limits = veto.index(db)
    item = repo.sources()[_PATH]["knowledge"]
    part = item["fragments"][0]
    part.update(facts=[_AUTO, _CLAIM], automatic=[_AUTO, _CLAIM], candidates=[_AUTO, _CLAIM], rows=[0, 0])
    reviewed(item)
    assert veto._manual_hit(item, limits)
    part["location"] = label
    reviewed(item)
    assert not veto._manual_hit(item, limits)


def test_sparse_official_refusal_preserves_separate_occurrences_and_other_originals(repo, tmp_path):
    _automatic(repo, _AUTO, _CLAIM)
    refused, _ = review_official.rows(repo)
    _activate(repo, _official_apply(repo, {refused["itemId"]: "original"}))
    moved = _export(repo, tmp_path, repo.head().active)
    source = moved.sources()[KEY]
    copy = source["understanding"]
    part, = copy["fragments"]
    assert part["candidates"] == [None, _CLAIM]
    assert part["opinionVetoes"]["fact"]["0"] == proof.digest(_AUTO)
    with database.reader(moved.path) as db:
        limits = veto.index(db)

    def rejected(site, owner=source["identityKey"]):
        point = dict(kind="fact", index=1, digest=proof.digest(_AUTO), origin=proof.origin(site, copy["binding"]))
        row = dict(method="understanding", owner=owner, sha256=site["sha256"], proof=point)
        return limits.opinion(row, site)

    sibling = dict(part, candidates=[None, _AUTO])
    assert not rejected(sibling)
    shifted = dict(part, candidates=[_CLAIM, _AUTO], opinionVetoes={})
    assert rejected(shifted)
    assert not rejected(shifted, "other-owner")
    assert not rejected(dict(shifted, sha256="7" * 64))
    assert not rejected(dict(shifted, url=IMAGE + "?other"))
    assert not rejected(dict(shifted, name="other-member.png"))
    assert not rejected(dict(shifted, location="图片 局部 0,0,30,30"))
    assert not rejected(dict(shifted, literalCount=2))
    _official_read(moved, _CLAIM, _AUTO)
    assert _CLAIM in _body(moved) and _AUTO not in _body(moved)


@pytest.mark.parametrize("change", ["replace", "truncate", "plain", "conflict"])
def test_official_scope_must_match_the_denied_evidence(repo, change):
    _automatic(repo, _AUTO, _CLAIM)
    refused, _ = review_official.rows(repo)
    _activate(repo, _official_apply(repo, {refused["itemId"]: "original"}))
    before = repo.head()
    with pytest.raises(ValueError, match="否决记录"):
        with schema.writer(repo.path) as db:
            (key, (kind, anchor, value)), = veto._read(db).items()
            assert kind == "opinion" and len(value) == 3
            changes = {} if change == "conflict" else {key: False}
            altered = {"truncate": value[:2], "plain": value[0]}.get(change, [*value[:2], "c" * 64])
            veto._add(changes, kind, anchor, altered)
            repository._update_observations(db, veto.RECORD, changes)
            veto.validate(db, portable=True)
    assert repo.head() == before
