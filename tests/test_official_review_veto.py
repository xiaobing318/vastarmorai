"""Official measurement holds survive label changes without relaxing approval proofs."""

import pytest

from tests.fixtures.manual_store import repo
from tests.fixtures.website_review import IMAGE, KEY, PNG, _body, _copy, _publish, _request, site
from tests.fixtures.website_previews import _approve, _site
from tests.fixtures.website_worker import Publisher
from tests.fixtures.website_sources import package
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_store, official_store, preview_store, reviews, reviews_cache as cache,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_OLD = "ORIOLE QUIET 排量：+18.60 L/min"
_NEW = "ORIOLE · QUIET · 排量: +18.60 L/min"


def _reprocess(repo, first, second):
    revision = repo.head().revision
    record = official_store.read(repo, KEY, revision, review=True)
    draft = repo.sources()[KEY]["understanding"]
    draft["processor"] = "new-reader"
    draft["fragments"][0]["pending"] = [second, first]
    proposals = list(reviews.proposals(record, draft))
    assert [text for _, text, *_ in proposals] == [second, first]
    return revision, draft, proposals


@pytest.mark.parametrize("first, second", [(_OLD, _NEW), (_NEW, _OLD)])
@pytest.mark.parametrize("action, status", [("reject", "rejected"), ("revoke", "revoked")])
def test_claim_hold_survives_independent_reverification_in_either_direction(site, first, second, action, status):
    repo, _ = site
    _copy(repo, first)
    before, = reviews.listing(repo)["items"]
    if action == "revoke":
        _publish(repo, _request(repo, "approve", before["id"]))
        assert first in _body(repo)
    _publish(repo, _request(repo, action, before["id"]))
    revision, draft, proposals = _reprocess(repo, first, second)
    assert all(reason == "该条证据已被拒绝或撤销" for _, _, _, reason, _ in proposals)
    claims = {row["claim"] for _, _, row, *_ in proposals}
    assert len(claims) == 2
    # Even persisted independent proof IDs cannot override a hold at publication.
    proofs = {row["id"] for _, _, row, *_ in proposals}
    official_store.publish(repo, Publisher(repo), revision, {KEY: draft}, lambda: False, proofs={KEY: proofs})
    assert not any(t in _body(repo) for t in (first, second))
    rows = reviews.listing(repo)["items"]
    assert len(rows) == 2 and all(r["status"] == status for r in rows)
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(repo, **_request(repo, "approve", rows[0]["id"]))
    if action == "reject":
        with cache.reading(repo.path) as (db, head):
            rejected = set(cache._read(db, head)["rejected"])
        with preview_store.connection(Intake(repo)) as db:
            stored = {row[0] for row in db.execute("SELECT key FROM preview_rejections")}
        assert rejected == stored
        if first == _NEW:
            assert claims <= rejected
    elif first == _NEW:
        assert claims <= repo.maintenance("revokedReviews").keys()


def test_approval_is_never_transferred_to_a_different_label(site):
    repo, _ = site
    _copy(repo, _OLD)
    row, = reviews.listing(repo)["items"]
    _publish(repo, _request(repo, "approve", row["id"]))
    revision, draft, proposals = _reprocess(repo, _OLD, _NEW)
    assert [bool(date) for *_, date in proposals] == [False, True]
    official_store.publish(repo, Publisher(repo), revision, {KEY: draft}, lambda: False)
    assert _OLD in _body(repo) and _NEW not in _body(repo)
    assert {row["text"]: row["status"] for row in reviews.listing(repo)["items"]} == {
        _OLD: "approved", _NEW: "pending"}


def test_revoking_legacy_label_also_protects_history_and_current_aliases(site):
    repo, _ = site
    _copy(repo, _NEW)
    first, = reviews.listing(repo)["items"]
    historical = _publish(repo, _request(repo, "approve", first["id"]))
    _copy(repo, _OLD, processor="legacy")
    second, = reviews.listing(repo)["items"]
    _publish(repo, _request(repo, "approve", second["id"]))
    report = reviews.apply(repo, **_request(repo, "revoke", second["id"]))
    assert KEY in repo.snapshot(historical).restrictions
    repo.activate(report["candidate"], repo.head().active)
    assert _OLD not in _body(repo) and _NEW not in _body(repo)


def test_same_publication_revokes_all_exact_proofs_of_both_measurement_labels(site):
    repo, _ = site
    _copy(repo, _OLD, _NEW)
    a, b = reviews.listing(repo)["items"]
    _publish(repo, _request(repo, "approve", a["id"], b["id"]))
    assert _OLD in _body(repo) and _NEW in _body(repo)
    _publish(repo, _request(repo, "revoke", a["id"]))
    assert _OLD not in _body(repo) and _NEW not in _body(repo)
    assert [r["status"] for r in reviews.listing(repo)["items"]] == ["revoked", "revoked"]


def test_archive_revocation_uses_the_member_from_the_exact_proof(repo):
    url = IMAGE.replace(".png", ".zip")
    data = package(("front.png", PNG), ("rear.png", PNG + b"rear"))
    _site(repo, _NEW, url=url, name="rear.png", data=data)
    row, = _approve(repo)
    _publish(repo, _request(repo, "revoke", row["id"]))
    with preview_store.connection(Intake(repo)) as db:
        keys = frozenset(k for k, in db.execute("SELECT key FROM preview_revocations"))
    assert knowledge_store.preview_blocked(keys, row["sha256"], "rear.png图片 总览")
    assert not knowledge_store.preview_blocked(keys, row["sha256"], "front.png图片 总览")


def test_measurement_holds_keep_owner_bytes_scope_condition_sign_and_units_distinct():
    item = {"method": "understanding", "owner": "owner", "sha256": "a" * 64, "input": "input"}
    field = {"scope": "device", "condition": "standard", "locator": "图片 总览", "basis": "已核对"}

    def keys(text, **changes):
        return cache.veto_claims(cache.candidate(item | changes, {**field, "text": text, **changes}))

    legacy = keys(_OLD)
    assert legacy < keys(_NEW)
    for changes in ({"owner": "other"}, {"sha256": "b" * 64}, {"condition": "boost"}, {"scope": "other"}):
        assert legacy.isdisjoint(keys(_NEW, **changes))
    for text in (_NEW.lower(), _NEW.replace("+", "-"), _NEW.replace("L/min", "L/s"),
                 _NEW.replace(" · ", "\t"), _NEW.replace("L/min", "L · min")):
        assert legacy.isdisjoint(keys(text))
