"""A safety restriction follows its original page, independent of the whole rendering."""

from copy import deepcopy

import pytest

from tests.test_knowledge_frames import _item
from tests.test_knowledge_published_safety import _limit
from tests.test_knowledge_store import _ID, _OTHER, _PATH, repo
from tests.test_materials_portable import _export
from tests.test_review_manual import _begin, _view
from tests.test_veto_layout import _CLAIM, _issue
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_decisions, knowledge_store, knowledge_transfer, portable, review_manual,
)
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
