"""A safety denial outlives the reading, including editions that contain only the original."""

import pytest

from tests import test_review_manual as manual
from tests.test_knowledge_frames import _item
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, _request, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_published_safety_layout import _deny as _deny_slide, _refuse_replacement, _restricted
from tests.test_review_manual import _AUTO, _begin, _graphic, _view
from tests.test_veto_layout import _issue, _slides
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    knowledge_frames, knowledge_retained, knowledge_worker, portable, repository, review_manual, schema, veto,
)
from vastarmorai_service_manager.materials_sync.repository import Repository


def _pending(repo, movie=False):
    item = _graphic(repo, movie=movie)
    item.pop("skipLayout")
    item.update(knowledge_worker.initial(item, lambda: False))
    _publish(repo, item)
    issued = repo.sources()[_PATH]["knowledge"]
    assert issued["state"] == "pending" and not issued["fragments"] and not issued.get("skipLayout")
    return repo.head().active


def _denied(repo, verdict):
    first, *others = repo.sources()[_PATH]["knowledge"]["fragments"]
    assert first["safety"] == verdict and not first.get("facts")
    for part in others:
        assert part["safety"] == "allowed" and part["facts"] == [_AUTO]


def _deny(repo, verdict):
    uid = _view(repo)[0]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {uid: "guide"}), uid, verdict)
    _denied(repo, verdict)


@pytest.mark.parametrize("operation", ["single", "same-library", "replace-with-pending"])
@pytest.mark.parametrize("movie", [False, True])
def test_pending_edition_keeps_independent_safety_on_rereading(repo, tmp_path, monkeypatch, operation, movie):
    monkeypatch.setattr(manual, "PNG", _png())
    first = _pending(repo, movie)
    if operation == "replace-with-pending":
        path = _export(repo, tmp_path / "stage", first)
    _publish(repo, _graphic(repo, movie=movie))
    _deny(repo, "blocked")
    if operation != "replace-with-pending":
        path = _export(repo, tmp_path / "stage", first if operation == "single" else None)
    target = None if operation == "single" else repo.path
    portable.prepare_import(path, target, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    if operation == "same-library":
        _denied(restored, "blocked")
        restored.rollback(first)
    assert restored.sources()[_PATH]["knowledge"]["state"] == "pending"
    _publish(restored, _graphic(restored, movie=movie))
    _denied(restored, "blocked")


@pytest.mark.parametrize("operation", ["same-original", "different-original", "remove"])
def test_pruning_the_last_interpretation_cannot_restore_an_unsafe_page(repo, monkeypatch, operation):
    _pending(repo)
    _publish(repo, _graphic(repo))
    stale = repo.sources()[_PATH]
    _deny(repo, "unknown")
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    if operation == "different-original":
        _publish(repo, _graphic(repo, data=_png(47)))
        assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == [_AUTO]
    elif operation == "remove":
        parent = repo.head().active
        removed = repo.stage_removal(parent, {_PATH: None}, expected_revision=repo.head().revision,
                                     datasets={_PATH: "第一组"}, restrictions={}, sources={}, assets={}, links={})
        repo.activate(removed, parent)
        assert _ID not in repo.snapshot().knowledge
    else:
        _pending(repo)
    assert repo.head().previous is None
    parent = repo.head().active
    with pytest.raises(ValueError, match="安全限制"):
        repo.stage(parent, {_PATH: database.pair_raw(stale["knowledge"])}, sources={_PATH: stale})
    assert repo.head().pending is None
    _publish(repo, _graphic(repo), _graphic(repo, uid=_OTHER))
    assert repo.snapshot().knowledge[_OTHER]["fragments"][0]["facts"] == [_AUTO]
    _denied(repo, "unknown")


def test_pending_only_import_cannot_substitute_the_same_frame_number_at_another_time(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(manual, "PNG", _png())
    earlier = _item()
    earlier["frameSet"]["frames"][1]["atUs"] += 1
    with monkeypatch.context() as context:
        context.setattr(manual, "_video", lambda: earlier)
        path = _export(repo, tmp_path / "stage", _pending(repo, movie=True))
    _publish(repo, _graphic(repo, movie=True))
    uid = _view(repo)[2]["itemId"]
    review_manual.unsafe(repo, _begin(repo, {uid: "guide"}), uid, "blocked")
    _refuse_replacement(repo, path)


def test_an_unverifiable_destination_scope_cannot_hide_in_an_original_only_edition(repo, tmp_path):
    path = _export(repo, tmp_path / "stage", _pending(repo))
    item = repo.sources()[_PATH]["knowledge"]
    records = {}
    veto.add_safety(records, knowledge_retained._original(item), "9" * 64, "blocked")
    with schema.writer(repo.path) as db:
        repository._update_observations(db, veto.RECORD, records)
    _refuse_replacement(repo, path)


def test_pending_slide_redaction_survives_pruning_export_and_a_new_rendering(repo, tmp_path, monkeypatch):
    first = _issue(repo, (40, 40))
    frames = knowledge_frames.open_reader(repo, first)
    _deny_slide(repo, "blocked")
    item = dict(_request(repo, data=_slides()), name=first["name"], related={}, _frames=frames,
                frameSet=first["frameSet"])
    item.update(knowledge_worker.initial(item, lambda: False))
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    _publish(repo, item)
    assert repo.head().previous is None
    path = _export(repo, tmp_path / "stage", repo.head().active)
    portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    _issue(restored, (43, 42))
    _restricted(restored, "blocked")
