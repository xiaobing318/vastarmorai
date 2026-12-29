"""Portable review denials never carry a proposal, a grant or a private cache."""

from contextlib import contextmanager

import pytest

from tests.test_knowledge_files import _picture
from tests.test_knowledge_published_safety import _image as manual_image, _limit
from tests.test_knowledge_reapply import FAST, FULL, SHORT, _pair, _review
from tests.test_knowledge_store import _ID, _KEY, _PATH, _publish, _withdraw, repo
from tests.test_knowledge_veto_history import _LABEL, _copy as linked_document
from tests.test_materials_reviews import (
    KEY, TRANSCRIPT, _body, _copy, _export, _image, _legacy_publish, _publish as publish_review, _request, site,
)
from tests.test_official_previews import _approve, _site
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.fragment_scope import frame_key
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_retained, knowledge_store, preview_store, repository, reviews, schema, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


@pytest.mark.parametrize("single", [True, False])
def test_official_rejection_survives_recognition_after_move(site, tmp_path, single):
    source, _ = site
    _image(source)
    row, = reviews.listing(source)["items"]
    publish_review(source, _request(source, "reject", row["id"]))
    moved = _export(source, tmp_path, source.head().active if single else None)
    assert TRANSCRIPT.encode() not in moved.path.read_bytes()
    assert not reviews.listing(moved)["items"]
    moved.vision_model = "new-model"
    _image(moved)
    same, = reviews.listing(moved)["items"]
    assert same["status"] == "rejected"
    with pytest.raises(catalog.StaleRevision):
        reviews.validate(moved, **_request(moved, "approve", same["id"]))


def test_rejection_restricts_previously_accepted_editions(site):
    repo, _ = site
    _image(repo)
    row, = reviews.listing(repo)["items"]
    approved = _legacy_publish(repo, _request(repo, "approve", row["id"]))
    assert TRANSCRIPT in _body(repo)
    repo.rollback(2)
    before = repo.head()
    publish_review(repo, _request(repo, "reject", row["id"]))
    assert repo.head().epoch > before.epoch
    assert KEY in repo.snapshot(approved).restrictions
    repo.rollback(approved)
    assert TRANSCRIPT not in _body(repo)


def test_revoke_before_reader_capture_and_direct_stage(repo):
    _pair(repo)
    old = repo.sources()[_PATH]
    request = _review(repo, "revoke", FULL)
    before = repo.head()

    class BrokenReader:
        def capture(self):
            raise RuntimeError("读端不可用")

    with pytest.raises(RuntimeError, match="读端不可用"):
        knowledge_store.publish(repo, BrokenReader(), [request], lambda: False)
    assert repo.head().epoch > before.epoch
    assert FULL not in str(repo.snapshot().knowledge[_ID])
    with pytest.raises(ValueError):
        repo.stage(before.active, {_PATH: database.pair_raw(old["knowledge"])}, sources={_PATH: old})
    assert repo.head().pending is None


def _merge(current, incoming):
    with database.reader(current.path) as db:
        target = veto.project(db, target=True)
    with schema.writer(incoming.path) as db:
        veto.reconcile(db, target)
        repository._validate(db, full=True)


@pytest.mark.parametrize("single", [True, False])
def test_destination_revoke_removes_only_matching_manual_approval(repo, tmp_path, single):
    _pair(repo)
    incoming = _export(repo, tmp_path, repo.head().active if single else None)
    _publish(repo, _review(repo, "revoke", FULL))
    assert FULL in str(incoming.snapshot().knowledge[_ID])
    before = incoming.head()
    _merge(repo, incoming)
    assert incoming.head().epoch == before.epoch + 1
    public = incoming.snapshot().knowledge[_ID]
    assert FULL not in str(public) and SHORT not in str(public) and FAST in str(public)
    (tmp_path / "again").mkdir()
    again = _export(incoming, tmp_path / "again")
    assert FULL.encode() not in again.path.read_bytes()
    assert again.snapshot().knowledge[_ID] == public


def test_destination_rejection_closes_official_claim_across_all_editions(site, tmp_path):
    repo, _ = site
    _image(repo)
    row, = reviews.listing(repo)["items"]
    _legacy_publish(repo, _request(repo, "approve", row["id"]))
    incoming = _export(repo, tmp_path)
    assert TRANSCRIPT in _body(incoming)
    repo.rollback(2)
    publish_review(repo, _request(repo, "reject", row["id"]))
    _merge(repo, incoming)
    assert TRANSCRIPT not in _body(incoming)
    assert TRANSCRIPT not in str(incoming.sources()[KEY])
    before = incoming.head()
    _merge(repo, incoming)
    assert incoming.head() == before
    incoming.rollback(2)
    incoming.vision_model = "different"
    _image(incoming)
    assert reviews.listing(incoming)["items"][0]["status"] == "rejected"


def test_destination_safety_raises_weaker_decisions_and_preserves_page_limits(repo, tmp_path):
    data = _picture()
    _publish(repo, _limit(manual_image(repo, data), verdict="unknown"))
    incoming = _export(repo, tmp_path)
    _publish(repo, _limit(manual_image(repo, data)))
    repo.restrict({_KEY: "目标已下架"})
    _merge(repo, incoming)
    assert _KEY in incoming.snapshot().restrictions
    assert knowledge_store.entry(incoming, _ID)["fragments"][0]["safety"] == "blocked"


def test_destination_frame_hold_replaces_an_approved_official_view(repo, tmp_path):
    _site(repo)
    row, = _approve(repo)
    incoming = _export(repo, tmp_path, repo.head().active)
    _copy(repo, processor="changed", name="poster.png", location="图片 总览", safety="blocked")
    _merge(repo, incoming)
    migrated = incoming.sources()[KEY]
    assert migrated["understanding"]["fragments"][0]["safety"] == "blocked"
    assert row["text"] not in str(migrated)
    assert KEY in incoming.snapshot().restrictions


@pytest.mark.parametrize("mapped", [True, False])
def test_retained_destination_safety_requires_the_specific_frame(repo, tmp_path, mapped):
    _publish(repo, manual_image(repo, _picture()))
    incoming = _export(repo, tmp_path)
    item = knowledge_store.entry(repo, _ID)
    key = knowledge_retained._original(item)
    frame = knowledge_retained._frame(item["skipLayout"], frame_key(item["fragments"][0]))
    with schema.writer(repo.path) as db:
        repository._update_observations(db, knowledge_retained.RECORD, {key: {frame if mapped else "a" * 64: "blocked"}})
    if mapped:
        _merge(repo, incoming)
        assert knowledge_store.entry(incoming, _ID)["fragments"][0]["safety"] == "blocked"
    else:
        with pytest.raises(ValueError, match="无法对应"):
            _merge(repo, incoming)


@pytest.mark.parametrize("operation", ["withdraw", "reject", "safety"])
def test_unmappable_destination_limits_do_not_change_incoming(repo, tmp_path, operation):
    incoming = _export(repo, tmp_path)
    if operation == "safety":
        _publish(repo, _limit(manual_image(repo, _picture())))
    elif operation == "withdraw":
        _pair(repo)
        _withdraw(repo)
    else:
        _pair(repo, "reject")
        _publish(repo, _review(repo, "reject", FULL))
    before = incoming.path.read_bytes()
    with pytest.raises(ValueError, match="无法对应"):
        _merge(repo, incoming)
    assert incoming.path.read_bytes() == before


def test_invalid_or_unbound_denial_cannot_enter_portable_library(repo):
    with schema.writer(repo.path) as db:
        invalid = ["reject", "1" * 64, "2" * 64]
        repository._update_observations(db, veto.RECORD, {"3" * 64: invalid})
        with pytest.raises(ValueError, match="否决记录"):
            veto.validate(db)
        records = {"3" * 64: False}
        veto._add(records, *invalid)
        repository._update_observations(db, veto.RECORD, records)
        with pytest.raises(ValueError, match="否决记录"):
            veto.validate(db, portable=True)


def test_repeated_image_opt_out_advances_one_epoch_and_moves_with_the_original(repo, tmp_path):
    _site(repo)
    _approve(repo)
    queue = Intake(repo)
    before = repo.head()
    for _ in range(2):
        revision = repo.head().revision
        row, = preview_store.official_images(queue, revision)
        preview_store.disable_official(queue, revision, row["key"])
        assert repo.head().epoch == before.epoch + 1
    moved = _export(repo, tmp_path)
    revision = moved.head().revision
    assert preview_store.official_images(Intake(moved), revision)[0]["blocked"]
    assert not preview_store.targets(Intake(moved), revision, "new-model")


def test_unfinished_image_opt_out_blocks_replacement(repo, tmp_path):
    _site(repo)
    row, = _approve(repo)
    incoming = _export(repo, tmp_path)
    with preview_store.connection(Intake(repo), update=True) as db:
        db.execute("INSERT INTO preview_disabled VALUES(?)", (row["sha256"],))
    with pytest.raises(ValueError, match="无法对应"):
        _merge(repo, incoming)


@pytest.mark.parametrize("after", [False, True])
def test_image_opt_out_survives_interruption_between_databases(repo, tmp_path, monkeypatch, after):
    _site(repo)
    _approve(repo)
    queue = Intake(repo)
    revision = repo.head().revision
    original, = preview_store.official_images(queue, revision)
    connect = preview_store.connection

    @contextmanager
    def interrupt(queue, **options):
        if not after and options.get("update"):
            raise InterruptedError
        with connect(queue, **options) as db:
            yield db
        if after and options.get("update"):
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(preview_store, "connection", interrupt)
        with pytest.raises(InterruptedError):
            preview_store.disable_official(queue, revision, original["key"])
    assert repo.head().revision != revision
    assert preview_store.official_images(queue, repo.head().revision)[0]["blocked"]
    moved = _export(repo, tmp_path)
    assert preview_store.official_images(Intake(moved), moved.head().revision)[0]["blocked"]


def test_unmapped_local_registration_cannot_be_ignored_on_replace(repo, tmp_path):
    incoming = _export(repo, tmp_path)
    knowledge_store._record(repo, repo.head().revision, knowledge_store.preview_keys("a" * 64, "第 7 页"))
    with pytest.raises(ValueError, match="无法对应"):
        _merge(repo, incoming)


def test_unmatched_private_rejection_on_the_destination_aborts_replacement(repo, tmp_path):
    incoming = _export(repo, tmp_path)
    with preview_store.connection(Intake(repo), update=True) as db:
        db.execute("INSERT INTO preview_rejections VALUES(?,?)", ("1" * 64, "a" * 64))
    with pytest.raises(ValueError, match="否决记录|无法对应"):
        _merge(repo, incoming)


def test_manual_exact_denial_is_bound_to_the_ordered_original_inputs(repo):
    data = b'<img src="a.png"><img src="b.png">'
    images = {"a.png": _picture(), "b.png": _picture(width=60)}
    _publish(repo, linked_document(repo, data, images, prior=True))
    _publish(repo, _review(repo, "reject", _LABEL))
    other = dict(reversed(images.items()))
    _publish(repo, linked_document(repo, data, other, prior=True))
    assert _LABEL in knowledge_store.entry(repo, _ID)["fragments"][0]["pending"]
    _publish(repo, linked_document(repo, data, images, prior=True))
    assert _LABEL in knowledge_store.entry(repo, _ID)["fragments"][0]["rejected"]
