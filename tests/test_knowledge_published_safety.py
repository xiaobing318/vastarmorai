"""Cross-version restrictions apply to published locations, never to another copy or a private attempt."""

from concurrent.futures import CancelledError
from copy import deepcopy
import sqlite3

import pytest

from tests.evidence_fixtures import reviewed
from tests.test_knowledge_files import _pdf, _picture
from tests.test_knowledge_product_sheets import _columns, _read
from tests.test_knowledge_projection import _PAGE, _EXTRA
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, _request, repo
from tests.test_knowledge_transfer import _migrate
from tests.test_knowledge_veto_history import _copy, _NAME, _SHORT
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    knowledge_decisions, knowledge_store as store, knowledge_transfer, review_safety,
)


def _pair(repo, version):
    item = repo.sources(version)[_PATH]["knowledge"]
    assert database.pair_stamp(item) == item["stamp"]
    assert database.serving_pair(item) == repo.snapshot(version).knowledge[_ID]
    return item


def _limit(item, index=0, verdict="blocked"):
    changed = deepcopy(item)
    changed["fragments"][index]["safety"] = verdict
    review_safety.apply(changed["fragments"], manual=True)
    return changed


def _image(repo, data, owner=_ID):
    return _copy(repo, data, {}, name=_NAME, owner=owner)


@pytest.mark.parametrize("single", [True, False])
async def test_workbook_restriction_is_atomic_and_portable(repo, tmp_path, single):
    pairs = [s for i in range(116) for s in (f"规格{i}", "量" * 31)]
    data = _columns(("设备", "型号：\nAH-123X", *pairs))
    item = await _read(data)
    assert len(item["fragments"]) > 1

    def issue(result):
        _publish(repo, {**_request(repo, data=data, dataset=result["dataset"]), **result, "related": {}})

    issue(item)
    before = repo.head()
    prior = _pair(repo, before.active)
    assert all(p["facts"] for p in database.serving_pair(prior)["fragments"])
    issue(_limit(item, 1, "unknown"))
    after = repo.head()
    assert after.epoch == before.epoch + 1
    edited = _pair(repo, before.active)
    assert edited["stamp"] != prior["stamp"]
    assert repo.maintenance(knowledge_transfer.REVIEWS)[prior["stamp"]] == [_ID, edited["stamp"], after.epoch]
    assert [p["worksheet"] for p in edited["fragments"]] == [p["worksheet"] for p in prior["fragments"]]
    assert all(p["safety"] == "unknown" for p in edited["fragments"])
    assert not any(p.get("facts") for p in database.serving_pair(edited)["fragments"])
    migrated = _migrate(repo, tmp_path / "异地 复核", version=before.active if single else None)
    if not single:
        migrated.rollback(before.active)
    projected = _pair(migrated, before.active)
    assert projected["stamp"] == database.pair_stamp(projected)
    assert database.serving_pair(projected) == database.serving_pair(edited)
    assert all(p["safety"] == "unknown" for p in projected["fragments"])
    assert not any(p.get("facts") for p in migrated.snapshot().knowledge[_ID]["fragments"])
    assert store.original(migrated, _ID)[0] == data
    with database.reader(migrated.path) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("failure", ["preload", "commit"])
def test_failed_publication_cannot_change_any_reader(repo, monkeypatch, failure):
    data = _picture()
    _publish(repo, _image(repo, data))
    original = repo.head()
    old = _pair(repo, original.active)
    rewrite = store._rewrite

    def interrupted(*args):
        rewrite(*args)
        raise sqlite3.OperationalError("interrupted")

    if failure == "commit":
        monkeypatch.setattr(store, "_rewrite", interrupted)
    with pytest.raises(CancelledError if failure == "preload" else sqlite3.OperationalError):
        _publish(repo, _limit(_image(repo, data)), fail=failure == "preload")
    now = repo.head()
    assert now.pending is None and (now.active, now.epoch) == (original.active, original.epoch)
    assert _pair(repo, now.active) == old
    assert old["stamp"] not in repo.maintenance(knowledge_transfer.REVIEWS)
    repo.initialize(repo.path.parent / "unused")
    assert _pair(repo, now.active) == old


@pytest.mark.parametrize("active_is_old", [True, False])
def test_opening_old_database_seals_only_matching_issued_pairs_once(repo, monkeypatch, active_is_old):
    data = _picture()
    _publish(repo, _image(repo, data), _image(repo, data, _OTHER))
    before = repo.head()
    source = repo.sources()[_PATH]
    other = store.entry(repo, _OTHER)["stamp"]
    with monkeypatch.context() as old_writer:
        old_writer.setattr(store, "propagate_safety", lambda *_: None)
        _publish(repo, _limit(_image(repo, data), verdict="unknown"))
    latest = repo.head().active
    if active_is_old:
        repo.rollback(before.active)
    published = repo.head()
    assert _pair(repo, before.active)["fragments"][0]["safety"] == "allowed"
    repo.initialize(repo.path.parent / "unused")
    repaired = repo.head()
    assert repaired.active == published.active and repaired.epoch == published.epoch + 1
    for version in (before.active, latest):
        assert _pair(repo, version)["fragments"][0]["safety"] == "unknown"
        assert repo.snapshot(version).knowledge[_OTHER]["fragments"][0]["facts"] == [_SHORT]
    assert store.entry(repo, _OTHER)["stamp"] == other
    repo.initialize(repo.path.parent / "unused")
    assert repo.head() == repaired
    with pytest.raises(ValueError, match="安全限制"):
        repo.stage(repaired.active, {_PATH: database.pair_raw(source["knowledge"])}, sources={_PATH: source})
    assert repo.head() == repaired


def test_strongest_confirmation_survives_replacement_and_independent_page_stays_visible(repo):
    pytest.importorskip("PySide6.QtPdf")
    name = "分页.pdf"
    original, changed = _pdf([_PAGE, _EXTRA]), _pdf([_EXTRA])

    def pages(data):
        return _copy(repo, data, {}, name=name)

    _publish(repo, pages(original))
    first = repo.head().active
    _publish(repo, _limit(pages(original), 1, "unknown"))
    second = repo.head().active
    _publish(repo, pages(changed))
    third = repo.head().active
    replacement = _pair(repo, third)
    _publish(repo, pages(original))
    assert store.entry(repo, _ID)["fragments"][1]["safety"] == "unknown"
    _publish(repo, _limit(pages(original), 1))
    for version in (first, second, repo.head().active):
        record = _pair(repo, version)
        assert [p["safety"] for p in record["fragments"]] == ["allowed", "blocked"]
        assert database.serving_pair(record)["fragments"][0]["facts"] == [_SHORT]
    assert _pair(repo, third) == replacement


def test_approved_observation_indices_and_manual_decisions_survive_resealing(repo, monkeypatch):
    data = _picture()
    image = _image(repo, data)
    part = image["fragments"][0]
    part.pop("automatic")
    part.update(observations=["必须核验原件的附图"], observationModel="first")
    reviewed(image)
    part.pop("observationCandidates")
    _publish(repo, image)
    old = repo.head().active
    _publish(repo, _limit(_image(repo, data)))
    sealed = _pair(repo, old)
    prior = sealed["fragments"][0]
    assert prior["proofs"] == part["proofs"] and prior["approved"] == [_SHORT]
    assert "observations" not in prior and prior["observationCandidates"] == part["observations"]
    for field in ("facts", "observations", "records"):
        assert not database.serving_pair(sealed)["fragments"][0].get(field)
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    _publish(repo, _image(repo, data))
    assert repo.confirmed_versions() == (repo.head().active,)
    assert store.entry(repo, _ID)["fragments"][0]["safety"] == "blocked"


def test_unpublished_frame_never_supplies_a_limit_and_an_issued_gap_does(repo):
    data = _picture()
    _publish(repo, _image(repo, data))
    old = repo.head().active
    desired = _pair(repo, old)
    pending = _limit(desired)
    staged = repo.stage(old, {_PATH: database.pair_raw(pending)}, sources={_PATH: store._source(pending)})
    try:
        with database.reader(repo.path) as db:
            assert not knowledge_decisions.history(db, owners=[_ID]).safety
        assert _pair(repo, old) == desired
    finally:
        repo.discard(staged)
    gap = _image(repo, data)
    location = gap["fragments"][0]["location"]
    gap.update(state="skipped", fragments=[], overview="", model="", skipped=[location],
               skipDetails=[dict(location=location, reason="missing", attempts=3, safety="unknown")])
    _publish(repo, gap)
    assert _pair(repo, old)["fragments"][0]["safety"] == "unknown"
    _publish(repo, _limit(_image(repo, data)))
    saved = repo.sources(repo.head().previous)[_PATH]["knowledge"]
    assert saved["skipDetails"][0]["safety"] == "blocked"
    assert saved["skipDetails"][0]["attempts"] == 3


def test_cross_version_limits_bind_exact_ordered_links_and_never_a_name_alone(repo):
    data = b'<img src="one.png"><img src="two.png">'
    links = {"one.png": _picture(), "two.png": _picture(width=90)}
    _publish(repo, _limit(_copy(repo, data, links)))
    old = repo.head().active
    for changed in (dict(reversed(links.items())), {**links, "one.png": _picture(width=66)}):
        _publish(repo, _copy(repo, data, changed))
        assert _pair(repo, repo.head().active)["fragments"][0]["safety"] == "allowed"
    _publish(repo, _copy(repo, data, links))
    assert _pair(repo, repo.head().active)["fragments"][0]["safety"] == "blocked"
    assert _pair(repo, old)["fragments"][0]["safety"] == "blocked"
