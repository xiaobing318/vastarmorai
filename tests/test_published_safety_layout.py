"""A safety restriction follows its original page, independent of the whole rendering."""

from copy import deepcopy

import pytest

from tests import test_published_safety_embedded as embedded, test_review_manual
from tests.test_knowledge_frames import _item
from tests.test_knowledge_published_safety import _limit
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_review_manual import _AUTO, _begin, _graphic, _view
from tests.test_veto_layout import _CLAIM, _incoming, _issue
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.fragment_scope import frame_key
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_decisions, knowledge_retained, knowledge_store, knowledge_transfer, portable,
    review_manual, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


def _deny(repo, verdict):
    first, second = _view(repo)
    assert first["itemId"] != second["itemId"] and "guide" in first["choices"]
    uid = first["itemId"]
    review_manual.unsafe(repo, _begin(repo, {uid: "guide"}), uid, verdict)


def _restricted(repo, verdict, version=None):
    one, two, *duplicates = repo.snapshot(version).knowledge[_ID]["fragments"]
    assert all(not p.get("facts") for p in [one, *duplicates])
    assert two["facts"] == [_CLAIM]
    one, two, *duplicates = repo.sources(version)[_PATH]["knowledge"]["fragments"]
    assert all(p["safety"] == verdict and not p.get("automatic") for p in [one, *duplicates])
    assert two["safety"] == "allowed"


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("case", ["identical", "new-layout", "published"])
def test_import_preserves_exact_frame_across_all_confirmed_layouts(repo, tmp_path, verdict, case):
    if case != "identical":
        _issue(repo, (40, 42))
    target = _issue(repo, (40, 40))
    if case == "published":
        parent = repo.head().active
        limited = _limit(repo.sources()[_PATH]["knowledge"], verdict=verdict)
        source = knowledge_store._source(limited)
        version = repo.stage(parent, {_PATH: database.pair_raw(limited)}, sources={_PATH: source})
        repo.activate(version, parent, max_versions=5)
    else:
        _deny(repo, verdict)
    _restricted(repo, verdict)
    if case == "identical":
        path = _export(repo, tmp_path / "stage")
    else:
        incoming, path = _incoming(tmp_path, (40, 44), single=False, old=(43, 45))
        assert incoming["digest"] == target["digest"] and incoming["skipLayout"] != target["skipLayout"]
    before = repo.path.read_bytes()
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert repo.path.read_bytes() == before
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    _restricted(restored, verdict)
    if case != "identical":
        _restricted(restored, verdict, restored.head().previous)
        restored.rollback(restored.head().previous)
        _restricted(restored, verdict)
    if case != "published":
        with database.reader(restored.path) as db:
            _, holds = veto.previews(db)
        assert knowledge_store.preview_blocked(holds, target["digest"], "幻灯片 1 整页")
        assert not knowledge_store.preview_blocked(holds, target["digest"], "幻灯片 2 整页")
    _issue(restored, (40, 46))
    _restricted(restored, verdict)


def _refuse_replacement(repo, path):
    files = (repo.path, repo.path.with_suffix(".registration.json"), path)
    before = [p.read_bytes() for p in files]
    with pytest.raises(ValueError, match="无法对应"):
        portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    assert [p.read_bytes() for p in files] == before


@pytest.mark.parametrize("matching", [False, True])
def test_an_identical_image_is_not_a_substitute_for_the_held_owner(repo, tmp_path, matching):
    same = _graphic(repo, uid=_OTHER)
    original = _graphic(repo)
    same.update(name=original["name"], dataset="另一组")
    assert original["digest"] == same["digest"]
    _publish(repo, same)
    alias = repo.head().active
    _publish(repo, original)
    path = _export(repo, tmp_path / "stage", repo.head().active if matching else alias)
    first = next(r for r in _view(repo) if r["document"] == _ID)
    uid = first["itemId"]
    review_manual.unsafe(repo, _begin(repo, {uid: "guide"}), uid, "blocked")
    if not matching:
        return _refuse_replacement(repo, path)
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    assert not restored.snapshot().knowledge[_ID]["fragments"][0].get("facts")
    assert restored.snapshot().knowledge[_OTHER]["fragments"][0]["facts"] == [_AUTO]
    # A public picture may be accessed through another reference to the same bytes.
    with database.reader(path) as db:
        _, holds = veto.previews(db)
    assert knowledge_store.preview_blocked(holds, same["digest"], "图片 总览")


def test_same_frame_number_at_another_time_in_one_rollback_copy_aborts_import(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(test_review_manual, "PNG", _png())
    sample = _item()
    sample["frameSet"]["frames"][1]["atUs"] += 1
    with monkeypatch.context() as context:
        context.setattr(test_review_manual, "_video", lambda: sample)
        _publish(repo, _graphic(repo, (_CLAIM,), movie=True))
    _publish(repo, _graphic(repo, (_CLAIM,), movie=True))
    path = _export(repo, tmp_path / "stage")
    second = _view(repo)[1]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {second: "guide"}), second, "unknown")
    _refuse_replacement(repo, path)


@pytest.mark.parametrize("known", [False, True])
def test_private_retained_hold_requires_a_confirmed_location_before_crossing_layouts(repo, tmp_path, known):
    item = _issue(repo, (40, 40))
    incoming, path = _incoming(tmp_path, (40, 44), single=False, old=(40, 45))
    frame = frame_key(item["fragments"][0])
    key = knowledge_retained._original(item)
    token = knowledge_retained._frame(incoming["skipLayout"] if known else "a" * 64, frame)
    with Intake(repo)._db() as db:
        knowledge_retained.store(db, [(key, token, "unknown")])
    if not known:
        return _refuse_replacement(repo, path)
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    _restricted(restored, "unknown")
    _restricted(restored, "unknown", restored.head().previous)
    again = _export(repo, tmp_path / "again", repo.head().active)
    portable.prepare_import(again, restored.path, sha256=portable.inspect_file(again).sha256)
    moved = Repository(again)
    moved.initialize(tmp_path / "unused")
    _restricted(moved, "unknown")


def test_only_the_held_embedded_picture_is_redacted_after_import(repo, tmp_path):
    embedded._issue(repo, 42)
    path = _export(repo, tmp_path / "stage", repo.head().active)
    embedded._issue(repo, 40)
    first = _view(repo)[0]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {first: "guide"}), first, "blocked")
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    embedded._check(restored, "blocked")


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("operation", ["query", "rollback", "reread", "single", "restage"])
def test_safety_follows_first_page_when_only_another_rendering_changed(repo, tmp_path, verdict, operation):
    old = _issue(repo, (40, 42))
    earlier = repo.head().active
    stale = repo.sources()[_PATH]
    current = _issue(repo, (40, 40))
    assert old["digest"] == current["digest"] and old["skipLayout"] != current["skipLayout"]
    assert old["frameSet"]["frames"][0] == current["frameSet"]["frames"][0]
    _deny(repo, verdict)
    _restricted(repo, verdict)
    if operation == "query":
        return _restricted(repo, verdict, earlier)
    if operation == "restage":
        with pytest.raises(ValueError, match="安全限制"):
            repo.stage(repo.head().active, {_PATH: database.pair_raw(stale["knowledge"])}, sources={_PATH: stale})
        assert repo.head().pending is None
        return
    if operation == "rollback":
        repo.rollback(earlier)
    elif operation == "reread":
        _issue(repo, (40, 44))
    else:
        path = _export(repo, tmp_path / "single", earlier)
        portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
        repo = Repository(path)
        repo.initialize(tmp_path / "unused")
    _restricted(repo, verdict)
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(repo, repo.head().revision, _ID, 0)
    assert review_manual.preview(repo, repo.head().revision, _ID, 1).startswith(b"\x89PNG")


@pytest.mark.parametrize("duplicate", [False, True])
def test_a_changed_or_repeated_denied_page_cannot_reveal_the_automatic_fact(repo, duplicate):
    _issue(repo, (43, 40), ambiguous=duplicate)
    earlier = repo.head().active
    _issue(repo, (40, 40))
    _deny(repo, "blocked")
    _restricted(repo, "blocked", earlier)


def test_publication_updates_sibling_editions_only_on_activation_and_never_weakens_a_hold(repo):
    old = _issue(repo, (40, 42))
    earlier = repo.head().active
    _issue(repo, (40, 40))
    _deny(repo, "unknown")
    prior = repo.sources(earlier)[_PATH]["knowledge"]
    assert prior["stamp"] != old["stamp"]
    parent = repo.head()
    stronger = _limit(repo.sources()[_PATH]["knowledge"])
    source = knowledge_store._source(stronger)
    staged = repo.stage(parent.active, {_PATH: database.pair_raw(stronger)}, sources={_PATH: source})
    _restricted(repo, "unknown", earlier)
    repo.activate(staged, parent.active, max_versions=5)
    _restricted(repo, "blocked", earlier)
    after = repo.sources(earlier)[_PATH]["knowledge"]
    assert repo.maintenance(knowledge_transfer.REVIEWS)[prior["stamp"]] == [_ID, after["stamp"], repo.head().epoch]
    _issue(repo, (40, 45))
    _restricted(repo, "blocked")


@pytest.mark.parametrize("extension", ["pdf", "pptx", "gif", "mp4", "webm"])
def test_frame_binding_uses_issued_page_or_timed_frame_without_crossing_owners(extension):
    original = _item(extension)
    rows = [dict(location=f["location"], safety="allowed") for f in original["frameSet"]["frames"]]
    original.update(id=_ID, dataset="第一组", relatedDigests=[], skipLayout="1" * 64, fragments=rows)
    copy = deepcopy(original)
    copy["skipLayout"] = "2" * 64
    copy["frameSet"]["frames"][0]["digest"] = "e" * 64
    rows[1]["safety"] = "blocked"
    limits = knowledge_decisions.PublishedSafety(None)
    assert limits.add(original)
    assert not limits.missing(dict(copy, id=_OTHER))
    if "atUs" in copy["frameSet"]["frames"][1]:
        shifted = deepcopy(copy)
        shifted["frameSet"]["frames"][1]["atUs"] += 1
        assert not limits.missing(shifted)
    assert limits.apply(copy)
    assert [p["safety"] for p in copy["fragments"]] == ["allowed", "blocked"]
    assert not limits.apply(copy)
