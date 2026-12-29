"""A pruned safety decision can be proved against the exact original in an incoming library."""

import pytest

from tests import test_review_manual as manual
from tests.test_knowledge_files import _picture
from tests.test_knowledge_frames import _item
from tests.test_knowledge_store import _ID, _OTHER, _publish, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_materials_reviews import IMAGE, KEY, _body, _publish as _review, _request
from tests.test_official_pending_safety import (
    _CLAIM, _PROSE, _attachment, _interpret_text, _read, _site, _text_attachment,
)
from tests.test_official_previews import _approve
from tests.test_pending_safety import _denied, _pending, _reading
from tests.test_product_images import package
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import knowledge_retained, portable, repository, reviews, schema, veto
from vastarmorai_service_manager.materials_sync.repository import Repository


def _one(repo, monkeypatch):
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))


def _replace(repo, path):
    files = repo.path, repo.path.with_suffix(".registration.json")
    before = [p.read_bytes() for p in files]
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert [p.read_bytes() for p in files] == before
    restored = Repository(path)
    restored.initialize(path.parent / "unused")
    return restored


def _refuse(repo, path):
    files = repo.path, repo.path.with_suffix(".registration.json"), path
    before = [p.read_bytes() for p in files]
    with pytest.raises(ValueError, match="无法对应|不匹配"):
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert [p.read_bytes() for p in files] == before


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
def test_incoming_manual_original_proves_a_pruned_frame_limit(repo, tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, b"recording A"))
    older = repo.head().active
    _publish(repo, _reading(repo, b"recording A", model="second-processor"))
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    _publish(repo, _reading(repo, b"recording A", verdict, gap=verdict == "unknown"))
    _publish(repo, _reading(repo, b"recording B"))
    assert repo.head().previous is None and repo.snapshot().knowledge[_ID]["fragments"][0]["facts"]
    restored = _replace(repo, path)
    _denied(restored, verdict)
    restored.rollback(older)
    _denied(restored, verdict)
    _publish(restored, _reading(restored, b"recording A", model="second-processor"))
    _denied(restored, verdict)


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
def test_incoming_website_original_proves_a_pruned_picture_limit(repo, tmp_path, monkeypatch, verdict):
    _site(repo)
    _read(repo, "reader-A")
    older = repo.head().active
    _read(repo, "reader-A2")
    assert _CLAIM in _body(repo)
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    _read(repo, "reader-B", verdict)
    _attachment(repo, _picture(width=121))
    assert repo.head().previous is None
    restored = _replace(repo, path)
    assert _CLAIM not in _body(restored) and _CLAIM not in str(restored.sources()[KEY])
    assert KEY not in restored.snapshot().restrictions and "实际工作环境记录" in _body(restored)
    assert restored.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict
    restored.rollback(older)
    assert _CLAIM not in _body(restored)
    _read(restored, "reader-C")
    assert _CLAIM not in _body(restored)
    assert restored.sources()[KEY]["understanding"]["fragments"][0]["safety"] == verdict


@pytest.mark.parametrize("invalid", [False, True])
def test_pruning_after_an_earlier_replacement_checks_every_retained_hash(repo, tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, b"recording A"))
    first = _export(repo, tmp_path / "first")
    second = _export(repo, tmp_path / "second")
    _publish(repo, _reading(repo, b"recording A", "blocked"))
    moved = _replace(repo, first)
    _denied(moved, "blocked")
    _one(moved, monkeypatch)
    _publish(moved, _reading(moved, b"recording B"))
    assert moved.head().previous is None and moved.maintenance(knowledge_retained.RECORD)
    if invalid:
        inherited = moved.maintenance(knowledge_retained.RECORD)
        original, = inherited
        inherited[original]["a" * 64] = "unknown"
        with schema.writer(moved.path) as db:
            repository._update_observations(db, knowledge_retained.RECORD, inherited)
        _refuse(moved, second)
    else:
        _denied(_replace(moved, second), "blocked")


@pytest.mark.parametrize("shift", [True, False])
def test_a_pruned_manual_limit_checks_the_source_only_editions_exact_timestamp(
        repo, tmp_path, monkeypatch, shift):
    monkeypatch.setattr(manual, "PNG", _png())
    with monkeypatch.context() as context:
        movie = _item()
        movie["frameSet"]["frames"][1]["atUs"] += int(shift)
        context.setattr(manual, "_video", lambda: movie)
        path = _export(repo, tmp_path / "stage", _pending(repo, movie=True))
    _one(repo, monkeypatch)
    denied = _reading(repo, b"synthetic original")
    denied["fragments"][1]["safety"] = "unknown"
    _publish(repo, denied)
    _publish(repo, _reading(repo, b"replacement"))
    if shift:
        _refuse(repo, path)
    else:
        moved = _replace(repo, path)
        _publish(moved, _reading(moved, b"synthetic original"))
        first, second = moved.snapshot().knowledge[_ID]["fragments"]
        assert first["facts"] and not second.get("facts")


@pytest.mark.parametrize("fault", ["different-bytes", "other-owner", "preview", "manual"])
def test_pruned_decision_never_excuses_an_unbound_original_or_human_denial(
        repo, tmp_path, monkeypatch, fault):
    monkeypatch.setattr(manual, "PNG", _png())
    data = b"recording A"
    sample = manual._graphic(repo, movie=True, uid=_OTHER if fault == "other-owner" else _ID,
                              data=b"other" if fault == "different-bytes" else data)
    if fault == "other-owner":
        sample["dataset"] = "另一组"
    _publish(repo, sample)
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    if fault == "manual":
        manual._begin(repo, {manual._view(repo)[0]["itemId"]: "original"})
    _publish(repo, _reading(repo, data, "blocked"))
    if fault == "preview":
        veto.disable_image(repo, repo.head().revision, schema.fingerprint(data))
    _publish(repo, _reading(repo, b"recording B"))
    _refuse(repo, path)


@pytest.mark.parametrize("fault", ["other-member", "invalid-location", "unbound-global", "preview"])
def test_a_pruned_website_limit_requires_the_exact_incoming_member_and_location(
        repo, tmp_path, monkeypatch, fault):
    url = IMAGE.replace(".png", ".zip")
    data = package(("a.png", _picture()), ("b.png", _picture()))
    _site(repo, name="b.png" if fault == "other-member" else "a.png", url=url, data=data)
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    _read(repo, "reader-A", "unknown", name="a.png", url=url)
    digest = schema.fingerprint(data)
    if fault == "preview":
        veto.disable_image(repo, repo.head().revision, digest)
    if fault in ("invalid-location", "unbound-global"):
        records = {}
        veto.add_unsafe(records, dict(sha256=digest, name="a.png", url=url, visual=True,
                                      location="PDF 第 7 页" if fault == "invalid-location" else "",
                                      safety="blocked"))
        with schema.writer(repo.path) as db:
            repository._update_observations(db, veto.RECORD, records)
    _attachment(repo, _picture(width=121))
    assert repo.head().previous is None
    _refuse(repo, path)


def test_a_pruned_website_limit_reopens_the_unprocessed_archive_and_keeps_other_members(repo, tmp_path, monkeypatch):
    url = IMAGE.replace(".png", ".zip")
    data = package(("a.png", _picture()), ("b.png", _picture()))
    _site(repo, name="a.png", url=url, data=data)
    path = _export(repo, tmp_path / "stage", repo.head().previous)
    _one(repo, monkeypatch)
    _read(repo, "reader-A", "unknown", name="a.png", url=url)
    _attachment(repo, _picture(width=121))
    moved = _replace(repo, path)
    _read(moved, "reader-B", name="a.png", url=url)
    assert _CLAIM not in _body(moved)
    _read(moved, "reader-C", name="b.png", url=url)
    assert _CLAIM in _body(moved)


def test_a_pruned_website_text_hold_keeps_the_separately_verified_body(repo, tmp_path, monkeypatch):
    attachment = _text_attachment(repo, "txt")
    assert _interpret_text(repo, attachment)
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    assert not _interpret_text(repo, attachment, verdict="unknown")
    _attachment(repo, _picture(width=121))
    moved = _replace(repo, path)
    assert _PROSE in _body(moved) and not _interpret_text(moved, attachment)


def test_a_pruned_website_hold_never_silently_releases_a_manually_approved_page(repo, tmp_path, monkeypatch):
    _site(repo)
    row, = _approve(repo)
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    _read(repo, "reader-A", "blocked")
    _attachment(repo, _picture(width=121))
    restored = _replace(repo, path)
    assert KEY in restored.snapshot().restrictions
    assert restored.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"
    assert row["text"] not in str(restored.sources()[KEY])


@pytest.mark.parametrize("action", ["reject", "revoke"])
def test_an_explicit_website_denial_cannot_use_the_pruned_safety_exception(repo, tmp_path, monkeypatch, action):
    _site(repo)
    if action == "revoke":
        row, = _approve(repo)
    else:
        row, = [r for r in reviews.listing(repo)["items"] if r["method"] == "understanding"]
    path = _export(repo, tmp_path / "stage")
    _one(repo, monkeypatch)
    _review(repo, _request(repo, action, row["id"]))
    _attachment(repo, _picture(width=121))
    assert repo.head().previous is None
    _refuse(repo, path)


@pytest.mark.parametrize("keep_manual", [False, True])
@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
def test_a_manual_asset_is_not_an_incoming_website_attachment(repo, tmp_path, monkeypatch, keep_manual, verdict):
    _publish(repo, manual._graphic(repo, data=_picture()))
    path = _export(repo, tmp_path / "stage", repo.head().active)
    _one(repo, monkeypatch)
    if not keep_manual:
        _publish(repo, manual._graphic(repo, data=_picture(width=122)))
    _site(repo)
    _read(repo, "reader-A", verdict)
    _attachment(repo, _picture(width=121))
    _refuse(repo, path)


def test_manual_only_export_keeps_preview_holds_without_claiming_an_official_source(repo, tmp_path, monkeypatch):
    _publish(repo, manual._graphic(repo, data=_picture()))
    _one(repo, monkeypatch)
    _site(repo)
    _read(repo, "reader-A", "unknown")
    _attachment(repo, _picture(width=121))
    with database.reader(repo.path) as db:
        _, holds = veto.previews(db)
        assert holds and veto.index(db).unsafe
    path = _export(repo, tmp_path / "stage", repo.head().active)
    with database.reader(path) as db:
        assert veto.previews(db)[1] == holds
        assert not veto.index(db).unsafe
