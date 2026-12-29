"""A private limit survives a different edition at the same URL, even after pruning."""

import pytest

from tests import test_supplement_holds
from tests.test_destination_website_drafts import _checkpoint, _save
from tests.test_import_materials import profile
from tests.test_knowledge_files import _picture
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import service
from tests.test_materials_portable import _export
from tests.test_materials_reviews import KEY, _body
from tests.test_official_pending_safety import _CLAIM, _read, _site
from tests.test_official_roundtrip import _draft, _switch
from tests.test_official_stale_holds import _editions, _finish, _retry
from tests.test_official_understanding import worker
from tests.test_pruned_transfer_safety import _one, _refuse, _replace
from tests.test_supplement_holds import _install
from vastarmorai_service_manager.materials_sync import official_history, official_store, official_understanding as official


async def test_selection_cannot_compact_a_checkpoint_after_another_window_switches_version(
        repo, worker, monkeypatch):
    engine, _, ready, _ = await _editions(repo, worker, monkeypatch, "blocked")
    current = repo.head()
    official.request(engine.scheduler, current.revision)
    before = _draft(engine, KEY)
    pending = official_store.pending

    def switch(*args, **kwargs):
        selection = pending(*args, **kwargs)
        repo.rollback(ready)
        return selection

    monkeypatch.setattr(official_store, "pending", switch)
    with pytest.raises(official.StaleRevision):
        _switch(engine, "new")._reset(current.revision, True)
    assert _draft(engine, KEY) == before


@pytest.mark.parametrize("verdict", ["blocked", "unknown", "allowed"])
async def test_return_to_the_first_of_two_images_restores_only_its_own_holds(repo, worker, monkeypatch, verdict):
    engine, probe, ready, calls = await _editions(repo, worker, monkeypatch, verdict)
    _retry(engine)
    with monkeypatch.context() as replacement:
        replacement.setattr(test_supplement_holds, "_picture", lambda: _picture(width=97))
        _install(repo)
    official.request(engine.scheduler, repo.head().revision)
    await _finish(repo, engine, probe, "allowed")
    calls.clear()
    repo.rollback(ready)
    official.request(engine.scheduler, repo.head().revision)
    await _finish(repo, engine, probe, verdict)
    assert [stage for _, stage in calls if stage != "read"] == (["verify", "align"] if verdict == "allowed" else [])


@pytest.mark.parametrize("single", [False, True])
def test_pruned_private_website_hold_is_proved_against_the_incoming_original(profile, tmp_path, monkeypatch, single):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _read(repo, "reader-A")
    draft = _checkpoint(repo)
    sent = _export(repo, tmp_path / "incoming", repo.head().active if single else None)
    _save(repo, draft)
    _one(repo, monkeypatch)
    _site(repo, data=_picture(width=97))
    _refuse(repo, _export(repo, tmp_path / "different-content"))
    moved = _replace(repo, sent)
    assert _CLAIM not in _body(moved)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "unknown"


@pytest.mark.parametrize("other_limit", [None, "unknown"])
def test_all_parked_originals_must_be_accounted_for_at_the_same_path(profile, tmp_path, other_limit):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _read(repo, "reader-A")
    first = repo.head().active
    queue = _save(repo, _checkpoint(repo, verdict="blocked"))
    with queue._db() as db:
        official_history.select(db, KEY, None)
        row, = db.execute("SELECT data FROM official_source_holds")
        assert "_proofs" not in row[0] and "summary" not in row[0]
    _site(repo, data=_picture(width=97))
    _read(repo, "reader-B")
    if other_limit:
        _save(repo, _checkpoint(repo, verdict=other_limit))
        _refuse(repo, _export(repo, tmp_path / "only-first", first))
    _refuse(repo, _export(repo, tmp_path / "only-second", repo.head().active))
    moved = _replace(repo, _export(repo, tmp_path / "all-editions"))
    assert (_CLAIM in _body(moved)) == (not other_limit)
    moved.rollback(first)
    assert _CLAIM not in _body(moved)
    assert moved.sources()[KEY]["understanding"]["fragments"][0]["safety"] == "blocked"


@pytest.mark.parametrize("field", ["origin", "path", "checksum", "member"])
def test_inconsistent_archived_hold_is_never_silently_dropped(profile, tmp_path, field):
    _, repo, _, seed = profile
    repo.initialize(seed)
    _site(repo)
    _read(repo, "reader-A")
    queue = _save(repo, _checkpoint(repo))
    with queue._db() as db:
        official_history.select(db, KEY, None)
        data, = db.execute("SELECT data FROM official_source_holds").fetchone()
        if field == "origin":
            db.execute("UPDATE official_source_holds SET origin=?", ("3" * 64,))
        elif field == "path":
            db.execute("UPDATE official_source_holds SET path='changed.md'")
        else:
            if field == "checksum":
                data = data.replace("unknown", "blocked")
            else:
                item = official._restore(data)
                item["_holds"][0]["name"] = "different.png"
                data = official._checkpoint(item)
            db.execute("UPDATE official_source_holds SET data=?", (data,))
    _refuse(repo, _export(repo, tmp_path / "intact"))
