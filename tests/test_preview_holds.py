"""A visual veto follows the physical source even when a rollback restores the old proof."""

from time import time_ns

import pytest

from tests.document_inputs import mock_upload
from tests.portable_materials import localize
from tests.preview_upgrade import _legacy_rollback, _sample_image as _image
from tests.fixtures.manual_inputs import _pdf, _picture
from tests.fixtures.manual_store import _ID, _OTHER, _PATH, _publish, _request, _withdraw, repo
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager import state
from vastarmorai_service_manager.materials_sync import (
    backup, catalog, knowledge_store as store, knowledge_worker, ownership, preview_refs as refs, preview_store as previews,
    repository, schema, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _review(repo, action, fragment, index):
    item = store.entry(repo, _ID)
    knowledge_worker.review(item, dict(action=action, fragment=fragment, kind="fact", fact=index))
    _publish(repo, dict(item, expected=item["digest"], expectedStamp=item["stamp"], baseRevision=item["revision"]))


@pytest.mark.parametrize("action", ["revoke", "reject"])
@pytest.mark.parametrize("same_layout", [True, False])
def test_later_veto_blocks_earlier_reference_and_alias_but_preserves_text(repo, action, same_layout):
    data = _picture()
    _publish(repo, _image(repo, data), _image(repo, data, _OTHER))
    queue = Intake(repo)
    original = repo.head()
    old_marker = ownership.registration(repo.path)
    candidates = []
    for target in previews.targets(queue, original.revision, "model"):
        previews.save_review(queue, original.revision, "model", target, 1, "allowed")
        owner = target["owner"]
        stamp = repo.snapshot().knowledge[owner]["stamp"]
        candidates.append({"owner": owner, "index": 0, "kind": "image", "proof": {"stamp": stamp, "fact": 0}})
    issued = refs.register(queue, "instance", "model", original.revision, candidates)
    assert len(issued) == 2
    reader = refs.Renderer()
    for row in issued:
        assert reader.read(queue, "instance", "model", row["ref"], "info", 0, 0)["width"] == 30

    later = _image(repo, data)
    if not same_layout:
        later["fragments"].append(dict(location="图片 局部 0,0,10,10", visual=True, facts=["另一处"]))
    part = later["fragments"][0]
    if action == "revoke":
        part["approved"].append("事实乙")
        part["facts"].append("事实乙")
    else:
        part["pending"].append("事实乙")
    _publish(repo, later)
    _review(repo, action, 0, 1)
    repo.rollback(original.active)
    state.write_json(repo.path.with_suffix(".registration.json"), old_marker)
    for candidate in candidates:
        item = repo.snapshot().knowledge[candidate["owner"]]
        held = same_layout and candidate["owner"] == _ID
        assert (item["stamp"] != candidate["proof"]["stamp"]) == held
        assert bool(item["fragments"][0].get("frameBlocked")) == held
        assert item["fragments"][0]["facts"] == ["事实甲"]
        assert "事实乙" not in str(item)
        private = store.entry(repo, candidate["owner"])["fragments"][0]
        assert private.get("rejected", []) == (["事实乙"] if held else [])
    for current in (queue, Intake(repo)):
        assert not refs.register(current, "instance", "model", repo.head().revision, candidates)
        for row in issued:
            with pytest.raises(catalog.StaleRevision):
                reader.read(current, "instance", "model", row["ref"], "info", 0, 0)
    repo.initialize(repo.path.parent / "absent")
    assert ownership.registration(repo.path)["knowledgeHolds"] == repo.maintenance(store.HOLD_RECORD)
    for row in issued:
        with pytest.raises(catalog.StaleRevision):
            reader.read(Intake(repo), "instance", "model", row["ref"], "info", 0, 0)


def test_later_pdf_segment_only_vetoes_the_same_page(repo):
    item = dict(_request(repo, data=_pdf()), name="report.pdf", related={})
    item.update(mock_upload(item["name"], item["data"]))
    item["fragments"] = [
        {"location": f"PDF 第 {n} 页", "text": "测试", "facts": ["事实甲"], "visual": True} for n in (1, 2)
    ]
    _publish(repo, item)
    original = repo.head()
    later = dict(_request(repo, data=_pdf()), name="report.pdf", related={})
    later.update(mock_upload(later["name"], later["data"]))
    later["fragments"] = [*item["fragments"], {"location": "PDF 第 2 页 第 3 段", "text": "补充",
                                               "facts": ["事实乙"], "approved": ["事实乙"]}]
    _publish(repo, later)
    _review(repo, "revoke", 2, 0)
    repo.rollback(original.active)
    state = previews.view(Intake(repo), repo.head().revision, "model")
    assert state.frames[_ID, 0].key not in state.blocked
    assert state.frames[_ID, 1].key in state.blocked
    holds = store.preview_holds(repo.path, original.uuid)
    assert store.preview_blocked(holds, item["digest"], "")
    assert not store.preview_blocked(holds, "0" * 64, "PDF 第 2 页")


def test_withdrawal_covers_older_alias_of_html_attachment(repo, tmp_path):
    from tests.fixtures.website_review import _export

    data = _picture()
    _publish(repo, _image(repo, data, _OTHER))
    original = repo.head()
    item = _request(repo, data=b'<img src="../image.png">')
    item["related"]["../image.png"] = data
    _publish(repo, item)
    _withdraw(repo)
    repo.rollback(original.active)
    assert list(repo.snapshot().knowledge) == [_OTHER]
    assert previews.stats(Intake(repo), "model")["denied"] == 1
    moved = _export(repo, tmp_path, version=original.active)
    assert list(moved.snapshot().knowledge) == [_OTHER]
    assert previews.stats(Intake(moved), "model")["denied"] == 1


def test_veto_precedes_cutover_and_invalidates_cached_view(repo):
    item = _image(repo, _picture())
    _publish(repo, item)
    queue = Intake(repo)
    head = repo.head()
    assert not store.preview_holds(repo.path, head.uuid)
    with pytest.raises(ValueError):
        store.preview_holds(repo.path, "0" * 32)
    assert not previews.view(queue, head.revision, "model").blocked
    store._record(repo, head.revision, store.preview_keys(item["digest"], ""))
    assert repo.head() == head
    assert previews.view(queue, head.revision, "model").blocked


@pytest.mark.parametrize("replayed", [False, True])
def test_upgrade_indexes_legacy_hold_on_non_active_version(repo, replayed):
    key, digest = _legacy_rollback(repo)
    if replayed:
        # The old process completed its SQLite commit. The remaining case simulates interruption.
        with schema.writer(repo.path) as db:
            store.apply_holds(db, ownership.registration(repo.path)["knowledgeHolds"])
    assert set(ownership.registration(repo.path)["knowledgeHolds"]) == {key}
    repo.initialize(repo.path.parent / "absent")
    first = ownership.registration(repo.path)["knowledgeHolds"]
    assert key in first and store.preview_keys(digest, "图片 总览") <= first.keys()
    assert all(item["fragments"][0]["facts"] == ["事实甲"] for item in repo.snapshot().knowledge.values())
    latest = max(repo.confirmed_versions())
    assert repo.sources(latest)[_PATH]["knowledge"]["fragments"][0]["rejected"] == ["事实乙"]
    assert "事实乙" not in str(repo.snapshot(latest).knowledge[_ID])
    assert previews.stats(Intake(repo), "model")["denied"] == 2
    repo.initialize(repo.path.parent / "absent")
    assert ownership.registration(repo.path)["knowledgeHolds"] == first
    assert not store.preview_blocked(store.preview_holds(repo.path, repo.head().uuid), "0" * 64, "图片 总览")


def test_untraceable_legacy_key_disables_visuals_only(repo):
    _publish(repo, _image(repo, _picture()))
    marker = ownership.registration(repo.path)
    marker["knowledgeHolds"] = {store._hash("removed edition"): 1}
    state.write_json(repo.path.with_suffix(".registration.json"), marker)
    for _ in range(2):
        repo.initialize(repo.path.parent / "absent")
        assert previews.stats(Intake(repo), "model")["denied"] == 1
        assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == ["事实甲"]


def test_later_pruning_does_not_turn_indexed_vetoes_into_orphan_claims(repo):
    key, digest = _legacy_rollback(repo)
    old_marker = ownership.registration(repo.path)
    rejected = max(repo.confirmed_versions())
    repo.initialize(repo.path.parent / "absent")
    for width in range(31, 37):
        _publish(repo, _image(repo, _picture(width=width)))
    assert rejected not in repo.confirmed_versions()
    state.write_json(repo.path.with_suffix(".registration.json"), old_marker)
    assert previews.stats(Intake(repo), "model")["denied"] == 1
    repo.initialize(repo.path.parent / "absent")
    holds = store.preview_holds(repo.path, repo.head().uuid)
    assert key in holds and store.preview_blocked(holds, digest, "图片 总览")
    assert not store.preview_blocked(holds, repo.snapshot().knowledge[_ID]["digest"], "图片 总览")


@pytest.mark.parametrize("legacy_only,missing", [(False, False), (True, False), (False, True)])
def test_mixed_registration_only_needs_to_locate_new_legacy_claims(repo, legacy_only, missing):
    previous, original = _legacy_rollback(repo)
    rejected = max(repo.confirmed_versions())
    repo.initialize(repo.path.parent / "absent")
    for width in range(31, 37):
        _publish(repo, _image(repo, _picture(width=width)))
    assert rejected not in repo.confirmed_versions()
    sibling = _image(repo, _picture(width=40), "3" * 32)
    _publish(repo, sibling)
    current = repo.snapshot().knowledge[_ID]
    extra = store._claim(current, "图片 总览", "不存在的旧事实" if missing else "事实甲")
    marker = ownership.registration(repo.path)
    if legacy_only:
        marker["knowledgeHolds"] = {}
    marker["knowledgeHolds"][extra] = 1
    state.write_json(repo.path.with_suffix(".registration.json"), marker)
    for _ in range(2):
        repo.initialize(repo.path.parent / "absent")
        holds = store.preview_holds(repo.path, repo.head().uuid)
        assert {previous, extra} <= holds
        assert store.preview_keys(original, "图片 总览") <= holds
        assert store.preview_blocked(holds, current["digest"], "图片 总览")
        assert store.preview_blocked(holds, sibling["digest"], "图片 总览") is missing
        assert (store._UNKNOWN_ORIGIN in holds) is missing
        assert previews.stats(Intake(repo), "model")["denied"] == (3 if missing else 2)


@pytest.mark.parametrize("scenario", ["withdraw", "image-swap", "related-fact", "renewed", "indexed"])
@pytest.mark.parametrize("prune", [False, True])
def test_legacy_owner_or_linked_bytes_cannot_attest_to_the_original(repo, scenario, prune):
    first, second = _picture(width=41), _picture(width=42)
    alias, unrelated = _image(repo, second, _OTHER), _image(repo, _picture(width=43), "3" * 32)

    def edition(data):
        if scenario not in {"image-swap", "related-fact"}:
            return _image(repo, data)
        # The HTML and fact stay identical when its linked image is replaced.
        item = _request(repo, data=b'<img src="../image.png">')
        item["related"]["../image.png"] = data
        item["fragments"][0].update(location="网页插图 1 总览", visual=True, pending=[])
        return item

    _publish(repo, edition(first), alias, unrelated)
    initial = repo.head().active
    if scenario == "renewed":
        _withdraw(repo)
    replacement = edition(second)
    _publish(repo, replacement)
    if scenario == "indexed":
        _withdraw(repo)
    else:
        marker = ownership.registration(repo.path)
        holds = marker.setdefault("knowledgeHolds", {})
        key = (store._claim(replacement, "网页插图 1 总览", "核准事实") if scenario == "related-fact"
               else store._hash(_ID))
        holds[key] = time_ns()
        state.write_json(repo.path.with_suffix(".registration.json"), marker)
        with schema.writer(repo.path) as db:
            store.apply_holds(db, holds)
    repo.rollback(initial)
    if prune:
        version = repo.stage(initial, {})
        repo.activate(version, initial, max_versions=2)
        assert set(repo.confirmed_versions()) == {2, 4}
    for _ in range(2):
        repo.initialize(repo.path.parent / "absent")
        held = store.preview_holds(repo.path, repo.head().uuid)
        assert store.preview_blocked(held, alias["digest"], "图片 总览")
        assert store.preview_blocked(held, unrelated["digest"], "图片 总览") is (scenario != "indexed")
        assert repo.snapshot().knowledge[_OTHER]["fragments"][0]["facts"] == ["事实甲"]


def _issue_alias(repo, queue):
    revision = repo.head().revision
    alias = repo.snapshot().knowledge[_OTHER]
    target, = [item for item in previews.targets(queue, revision, "model") if item["owner"] == _OTHER]
    previews.save_review(queue, revision, "model", target, 1, "allowed")
    candidate = {"owner": _OTHER, "index": 0, "kind": "image", "proof": {"stamp": alias["stamp"], "fact": 0}}
    issued, = refs.register(queue, "instance", "model", revision, [candidate])
    reader = refs.Renderer()

    def read():
        return reader.read(queue, "instance", "model", issued["ref"], "info", 0, 0)

    assert read()["width"] > 0

    def check_revoked():
        assert not refs.register(queue, "instance", "model", repo.head().revision, [candidate])
        with pytest.raises(catalog.StaleRevision):
            read()

    return check_revoked


def test_legacy_owner_does_not_bind_replacement_in_restored_database(repo):
    def withdraw_legacy():
        marker = ownership.registration(repo.path)
        holds = marker["knowledgeHolds"] = {store._hash(_ID): time_ns()}
        state.write_json(repo.path.with_suffix(".registration.json"), marker)
        with schema.writer(repo.path) as db:
            store.apply_holds(db, holds)

    replacement = _picture(width=40)
    _publish(repo, _image(repo, _picture()), _image(repo, replacement, _OTHER))
    check_revoked = _issue_alias(repo, Intake(repo))
    withdraw_legacy()
    older = repo.path.read_bytes()
    _publish(repo, _image(repo, replacement))
    withdraw_legacy()
    repo.path.write_bytes(older)
    repo.initialize(repo.path.parent / "absent")
    assert set(repo.confirmed_versions()) == {1, 2}
    check_revoked()


@pytest.mark.parametrize("scenario", ["withdraw", "linked-withdraw", "linked-fact"])
def test_revocation_collects_all_restricted_editions_before_the_next_read(repo, scenario):
    def edition(data):
        if scenario == "withdraw":
            return _image(repo, data)
        item = _request(repo, data=b'<img src="../image.png">')
        item["related"]["../image.png"] = data
        item["fragments"][0].update(location="网页插图 1 总览", visual=True, pending=[])
        return item

    first, second = _picture(width=41), _picture(width=42)
    alias = _image(repo, first, _OTHER)
    sibling = _image(repo, _picture(width=43), "3" * 32)
    _publish(repo, edition(first), alias, sibling)
    _publish(repo, edition(second))
    check_revoked = _issue_alias(repo, Intake(repo))
    if scenario == "linked-fact":
        _review(repo, "revoke", 0, 0)
    else:
        _withdraw(repo)
    check_revoked()
    persisted = repo.maintenance(store.HOLD_RECORD)
    assert store.preview_keys(alias["digest"], "") <= persisted.keys()
    assert ownership.registration(repo.path)["knowledgeHolds"] == persisted
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}), parent, max_versions=1)
    repo.initialize(repo.path.parent / "absent")
    check_revoked()
    holds = store.preview_holds(repo.path, repo.head().uuid)
    assert not store.preview_blocked(holds, sibling["digest"], "图片 总览")
    assert repo.snapshot().knowledge[_OTHER]["fragments"][0]["facts"] == ["事实甲"]


def test_legacy_owner_key_alone_does_not_identify_withdrawn_bytes(repo):
    # A database backup may predate a replacement and its withdrawal, even without a sequence gap.
    _publish(repo, _image(repo, _picture()))
    marker = ownership.registration(repo.path)
    marker["knowledgeHolds"] = {store._hash(_ID): time_ns()}
    state.write_json(repo.path.with_suffix(".registration.json"), marker)
    repo.initialize(repo.path.parent / "absent")
    assert store._UNKNOWN_ORIGIN in store.preview_holds(repo.path, repo.head().uuid)


def test_retained_withdrawal_applies_to_related_image_without_local_fact_keys(repo):
    data = _picture()
    _publish(repo, _image(repo, data, _OTHER))
    first = repo.head().active
    item = _request(repo, data=b'<img src="../image.png">')
    item["related"]["../image.png"] = data
    _publish(repo, item)
    _withdraw(repo)
    repo.rollback(first)
    restored = repository.Repository(repo.path.parent / "portable.sqlite3")
    backup.export_database(repo.path, restored.path)
    assert not restored.maintenance(store.HOLD_RECORD) and not ownership.registration(restored.path)
    localize(restored.path)
    restored.initialize(repo.path.parent / "absent")
    assert previews.stats(Intake(restored), "model")["denied"] == 1


def test_startup_rechecks_registration_after_waiting_for_writer(repo, monkeypatch):
    item = _image(repo, _picture())
    _publish(repo, item)
    writer = repository._writer

    def interleave(path):
        monkeypatch.setattr(repository, "_writer", writer)
        _withdraw(repo)
        return writer(path)

    monkeypatch.setattr(repository, "_writer", interleave)
    repo.initialize(repo.path.parent / "absent")
    holds = store.preview_holds(repo.path, repo.head().uuid)
    assert store._hash(_ID) in holds
    assert store.preview_blocked(holds, item["digest"], "图片 总览")
    assert not store.preview_blocked(holds, "0" * 64, "图片 总览")


def test_old_valid_marker_does_not_undo_an_intervening_veto(repo):
    first, second, third = (store.preview_keys(value * 64, "图片 总览") for value in "123")
    head = repo.head()
    store._record(repo, head.revision, first)
    stale = ownership.registration(repo.path)
    store._record(repo, head.revision, second)
    state.write_json(repo.path.with_suffix(".registration.json"), stale)
    assert second <= store.preview_holds(repo.path, head.uuid)
    store._record(repo, head.revision, third)
    holds = store.preview_holds(repo.path, head.uuid)
    assert first | second | third <= holds
    assert not store.preview_blocked(holds, "4" * 64, "图片 总览")
    assert ownership.registration(repo.path)["knowledgeHolds"] == repo.maintenance(store.HOLD_RECORD)


@pytest.mark.parametrize("single", [True, False])
def test_only_the_bound_denial_leaves_the_local_hold_record(repo, single, tmp_path):
    legacy, _ = _legacy_rollback(repo)
    repo.initialize(repo.path.parent / "absent")
    assert legacy in repo.maintenance(store.HOLD_RECORD)
    output = tmp_path / "portable.sqlite3"
    backup.export_database(repo.path, output, version=repo.head().active if single else None)
    with database.reader(output) as db:
        assert not db.execute("SELECT content FROM maintenance WHERE name=?", (store.HOLD_RECORD,)).fetchone()
        veto.validate(db, portable=True)
        assert any(legacy in keys for keys in veto.index(db).manual.values())
    assert "事实乙".encode() not in output.read_bytes()


def test_partial_local_record_cannot_restore_a_preview(repo):
    head = repo.head()
    store._record(repo, head.revision, store.preview_keys("1" * 64, "图片 总览"))
    with schema.writer(repo.path) as db:
        db.execute("UPDATE maintenance SET content='{}' WHERE name=?", (store.HOLD_RECORD,))
    with pytest.raises(ValueError, match="撤销记录不完整"):
        store.preview_holds(repo.path, head.uuid)
