"""A safety denial outlives the reading, including editions that contain only the original."""

from concurrent.futures import CancelledError

import pytest

from tests import test_published_safety_embedded as embedded, test_review_manual as manual
from tests.test_knowledge_frames import _item
from tests.test_knowledge_markdown import _CR_TABLE, _read_edition, _write_edition
from tests.test_knowledge_store import _ID, _OTHER, _PATH, _publish, _request, repo
from tests.test_manual_preview_frames import _png
from tests.test_materials_portable import _export
from tests.test_published_safety_layout import _deny as _deny_slide, _refuse_replacement, _restricted
from tests.test_review_manual import _AUTO, _begin, _graphic, _view
from tests.test_veto_layout import _issue, _slides
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    catalog, knowledge_frames, knowledge_retained, knowledge_worker, portable, repository, review_manual, schema, veto,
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


def _reading(repo, data, verdict=None, *, gap=False, model="initial-processor"):
    item = _graphic(repo, movie=True, data=data)
    item["model"] = model
    if gap:
        label = item["fragments"].pop(0)["location"]
        item.update(skipped=[label], skipDetails=[dict(location=label, reason="missing", attempts=2, safety=verdict)])
    elif verdict:
        item["fragments"][0]["safety"] = verdict
    return item


@pytest.mark.parametrize("verdict", ["blocked", "unknown"])
@pytest.mark.parametrize("gap", [False, True])
def test_automatic_replacement_limit_survives_pruning_restart_and_a_new_processor(
        repo, tmp_path, monkeypatch, verdict, gap):
    monkeypatch.setattr(manual, "PNG", _png())
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    _publish(repo, _reading(repo, b"first"))
    _publish(repo, _reading(repo, b"second", verdict, gap=gap))
    if gap:
        assert repo.sources()[_PATH]["knowledge"]["skipDetails"][0]["safety"] == verdict
    else:
        _denied(repo, verdict)
    _publish(repo, _reading(repo, b"third"))
    assert repo.head().previous is None
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == [_AUTO]
    assert review_manual.preview(repo, repo.head().revision, _ID, 0).startswith(b"\x89PNG")
    restarted = Repository(repo.path)
    restarted.initialize(tmp_path / "unused")
    _publish(restarted, _reading(restarted, b"second", model="next-processor"))
    _denied(restarted, verdict)
    with pytest.raises(catalog.StaleRevision):
        review_manual.preview(restarted, restarted.head().revision, _ID, 0)
    assert review_manual.preview(restarted, restarted.head().revision, _ID, 1).startswith(b"\x89PNG")


@pytest.mark.parametrize("operation", ["single", "library", "rollback"])
def test_an_automatic_limit_applies_to_the_first_pending_edition_on_any_machine(
        repo, tmp_path, monkeypatch, operation):
    monkeypatch.setattr(manual, "PNG", _png())
    first = _pending(repo, movie=True)
    _publish(repo, _reading(repo, b"synthetic original", "blocked"))
    _denied(repo, "blocked")
    if operation != "rollback":
        path = _export(repo, tmp_path / "stage", first if operation == "single" else None)
        portable.prepare_import(path, None, sha256=portable.inspect_file(path).sha256)
        repo = Repository(path)
        repo.initialize(tmp_path / "unused")
    if operation != "single":
        repo.rollback(first)
    _publish(repo, _reading(repo, b"synthetic original", model="next-processor"))
    _denied(repo, "blocked")


def test_failed_preload_cannot_issue_an_automatic_limit(repo):
    _publish(repo, _reading(repo, b"first"))
    before = repo.head()
    with pytest.raises(CancelledError):
        _publish(repo, _reading(repo, b"second", "blocked"), fail=True)
    assert before.active == repo.head().active and not repo.head().pending
    with database.reader(repo.path) as db:
        assert not veto.index(db).safety
    _publish(repo, _reading(repo, b"second"))
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == [_AUTO]


def test_a_failed_cutover_rolls_back_the_new_limit_together_with_the_pointer(repo, monkeypatch):
    _publish(repo, _reading(repo, b"first"))
    before = repo.head()

    def abort(db, editions, limit):
        assert len(veto.index(db).safety) == 1
        raise RuntimeError("模拟裁剪失败")

    with monkeypatch.context() as context:
        context.setattr(repository, "_retain", abort)
        with pytest.raises(RuntimeError, match="模拟裁剪失败"):
            _publish(repo, _reading(repo, b"second", "unknown", gap=True))
    assert repo.head().revision == before.revision and not repo.head().pending
    with database.reader(repo.path) as db:
        assert not veto.index(db).safety
    _publish(repo, _reading(repo, b"second"))
    assert repo.snapshot().knowledge[_ID]["fragments"][0]["facts"] == [_AUTO]


@pytest.mark.parametrize("held", ["幻灯片 1 整页", "幻灯片 1 插图 1 总览", "幻灯片 1 图表 3"])
def test_automatic_slide_hold_after_an_intervening_original_stays_on_its_physical_position(
        repo, tmp_path, monkeypatch, held):
    activate = repo.activate
    monkeypatch.setattr(repo, "activate", lambda *a, **kw: activate(*a, **{**kw, "max_versions": 1}))
    original = embedded._deck(43, note=True)
    embedded._issue(repo, 40, original=embedded._deck(41, note=True))
    embedded._issue(repo, 40, original=original, gap=held)
    embedded._issue(repo, 40, original=embedded._deck(45, note=True))
    assert repo.head().previous is None
    assert all(p["safety"] == "allowed" for p in repo.snapshot().knowledge[_ID]["fragments"])
    restarted = Repository(repo.path)
    restarted.initialize(tmp_path / "unused")
    embedded._issue(restarted, 46, original=original)
    parts = restarted.snapshot().knowledge[_ID]["fragments"]
    assert [p["location"] for p in parts if p["safety"] == "blocked"] == [held]
    assert all(bool(p.get("facts")) == (p["location"] != held) for p in parts)
    second = next(i for i, p in enumerate(parts) if p["location"] == "幻灯片 2 整页")
    assert review_manual.preview(restarted, restarted.head().revision, _ID, second).startswith(b"\x89PNG")


@pytest.mark.parametrize("phrase,second_status,unmatched", [
    ("相同短语", "allowed", False),
    ("相同短语。", "blocked", False),
    ("相同短语", "allowed", True),
])
async def test_only_a_proven_overlapping_range_of_the_same_markdown_original_inherits_the_limit(
        repo, tmp_path, phrase, second_status, unmatched):
    # The full stop moves the prose cut past the second occurrence. The
    # Markdown cut still falls immediately after the table in both cases.
    text = _CR_TABLE.replace("甲" * len(phrase), phrase, 1).replace("丙" * len(phrase), phrase, 1)
    current = _write_edition(repo, await _read_edition(text))
    assert all(phrase in p["text"] for p in current["fragments"])
    path = _export(repo, tmp_path / "stage", repo.head().active)
    alternate = await _read_edition(text, legacy=True)
    assert current["digest"] == alternate["digest"] and current["skipLayout"] != alternate["skipLayout"]
    alternate["fragments"][0]["safety"] = "blocked"
    _write_edition(repo, alternate)
    prior = repo.snapshot(current["version"]).knowledge[current["id"]]["fragments"]
    assert [p["safety"] for p in prior] == ["blocked", second_status]
    if second_status == "blocked":
        with database.reader(repo.path) as db:
            denied = veto.index(db).safety[knowledge_retained._original(current)]
        assert len(denied) == 1
        sites = knowledge_retained.sites(current, load_original=None)
        for subset in ({}, dict([next(iter(sites.items()))])):
            _, missing = veto.safety_holds(current, denied, subset, lambda _: text.encode())
            assert missing == denied.keys()
    if unmatched:
        records = {}
        veto.add_safety(records, knowledge_retained._original(current), "9" * 64, "unknown")
        with schema.writer(repo.path) as db:
            repository._update_observations(db, veto.RECORD, records)
        return _refuse_replacement(repo, path)
    portable.prepare_import(path, repo.path, sha256=portable.inspect_file(path).sha256)
    restored = Repository(path)
    restored.initialize(tmp_path / "unused")
    first, second = restored.snapshot().knowledge[current["id"]]["fragments"]
    assert first["safety"] == "blocked" and not first.get("facts")
    assert second["safety"] == second_status
    if second_status == "allowed":
        assert any(phrase in fact for fact in second["facts"])
    else:
        assert not second.get("facts")
