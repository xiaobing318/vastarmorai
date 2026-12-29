"""A stopped replacement must settle the old queue's restrictions before changing UUID."""

import pytest

from tests import test_review_manual as manual
from tests.test_knowledge_frames import _item
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, _withdraw, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_pending_safety import _pending, _reading
from tests.test_pruned_transfer_safety import _one, _refuse, _replace
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_retained as retained, knowledge_store, portable, review_manual, veto,
)
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


_A = b"synthetic original"


def _retain(repo, verdict="blocked"):
    """The published copy did not change when the second frame failed its private recheck."""
    issued = knowledge_store.entry(repo, _ID)
    capture = retained.Capture(issued, _reading(repo, _A))
    capture.observe(issued["fragments"][1], verdict)
    rows = capture.flush(repo, issued["skipLayout"])
    with Intake(repo)._db() as db:
        retained.store(db, rows)
    assert repo.snapshot().knowledge[_ID]["fragments"][1]["facts"]
    return retained._original(issued)


def _check(repo, first="allowed"):
    left, right = repo.sources()[_PATH]["knowledge"]["fragments"]
    assert (left["safety"], right["safety"]) == (first, "blocked")
    one, two = repo.snapshot().knowledge[_ID]["fragments"]
    assert bool(one.get("facts")) == (first == "allowed") and not two.get("facts")
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(repo, repo.head().revision, _ID, 1)


@pytest.mark.parametrize("published", [None, "unknown"])
def test_private_frame_survives_pruning_replacement_rollback_and_reread(repo, tmp_path, monkeypatch, published):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, _A))
    older = repo.head().active
    _publish(repo, _reading(repo, _A, model="second-processor"))
    path = _export(repo, tmp_path / "before")
    _one(repo, monkeypatch)
    if published:
        _publish(repo, _reading(repo, _A, published))
    original = _retain(repo)
    _publish(repo, _reading(repo, b"replacement"))
    assert repo.head().previous is None
    with database.reader(repo.path) as db:
        assert (original in veto.index(db).safety) == bool(published)
    # Exporting only B must never carry the private restrictions of A.
    selected = _export(repo, tmp_path / "selected", repo.head().active)
    with database.reader(selected) as db:
        assert original not in veto._read(db, retained.RECORD) and original not in veto.index(db).safety
    moved = _replace(repo, path)
    _check(moved, published or "allowed")
    moved.rollback(older)
    _check(moved, published or "allowed")
    _publish(moved, _reading(moved, _A, model="fresh-reader"))
    _check(moved, published or "allowed")


@pytest.mark.parametrize("fault", ["missing", "same-name", "other-owner", "shifted", "unproven"])
def test_unproven_private_frame_cannot_be_replaced(repo, tmp_path, monkeypatch, fault):
    monkeypatch.setattr(manual, "PNG", _png())
    if fault == "other-owner":
        _publish(repo, dict(manual._graphic(repo, movie=True, uid=_OTHER, data=_A), dataset="另一组"))
    elif fault == "shifted":
        with monkeypatch.context() as context:
            video = _item()
            video["frameSet"]["frames"][1]["atUs"] += 1
            context.setattr(manual, "_video", lambda: video)
            _pending(repo, movie=True)
    elif fault != "missing":
        _publish(repo, _reading(repo, b"other" if fault == "same-name" else _A))
    path = _export(repo, tmp_path / "stage", repo.head().active)
    _one(repo, monkeypatch)
    _publish(repo, _reading(repo, _A))
    original = _retain(repo)
    if fault == "unproven":
        with Intake(repo)._db() as db:
            retained.store(db, [(original, "e" * 64, "unknown")])
    _publish(repo, _reading(repo, b"replacement"))
    assert repo.head().previous is None
    _refuse(repo, path)


def test_private_frame_does_not_weaken_an_explicit_withdrawal(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, _A))
    path = _export(repo, tmp_path / "stage", repo.head().active)
    original = _retain(repo)
    _withdraw(repo)
    moved = _replace(repo, path)
    assert knowledge_store.entry(moved, _ID)["restriction"] and _ID not in moved.snapshot().knowledge
    with database.reader(moved.path) as db:
        assert "blocked" in veto.index(db).safety[original].values()


def test_pruned_private_frame_can_be_proved_by_an_original_only_edition(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(manual, "PNG", _png())
    path = _export(repo, tmp_path / "stage", _pending(repo, movie=True))
    _publish(repo, _reading(repo, _A))
    _retain(repo)
    _one(repo, monkeypatch)
    _publish(repo, _reading(repo, b"replacement"))
    moved = _replace(repo, path)
    _publish(moved, _reading(moved, _A))
    _check(moved)


@pytest.mark.parametrize("inherited,local", [("blocked", None), ("unknown", "blocked"), ("blocked", "unknown")])
def test_inherited_private_only_limits_are_reconciled_after_pruning(repo, tmp_path, monkeypatch, inherited, local):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, _A))
    path = _export(repo, tmp_path / "before", repo.head().active)
    original = _retain(repo, inherited)
    previous = _export(repo, tmp_path / "after", repo.head().active)
    portable.prepare_import(previous, None, sha256=portable.inspect_file(previous).sha256)
    moved = Repository(previous)
    moved.initialize(tmp_path / "unused")
    assert original in moved.maintenance(retained.RECORD)
    if local:
        _retain(moved, local)
    _one(moved, monkeypatch)
    _publish(moved, _reading(moved, b"replacement"))
    _check(_replace(moved, path))


def test_only_an_export_covering_the_held_original_can_take_its_private_verdict(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(manual, "PNG", _png())
    _publish(repo, _reading(repo, _A))
    earlier = repo.head().active
    original = _retain(repo)
    _publish(repo, _reading(repo, b"replacement"))
    assert repo.head().previous == earlier
    for name, version in (("active", repo.head().active), ("earlier", earlier), ("all", None)):
        path = _export(repo, tmp_path / name, version)
        with database.reader(path) as db:
            rows = veto._read(db, retained.RECORD)
            if version == repo.head().active:
                assert not rows
            else:
                assert set(rows) == {original} and list(rows[original].values()) == ["blocked"]
