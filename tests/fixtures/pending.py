"""Pending entries and denials preserved through a database transfer."""
import pytest

from tests.fixtures.manual_review import _AUTO, _copy, _graphic
from tests.fixtures.manual_store import _ID, _OTHER, _PATH, _publish

from vastarmorai_service_manager.materials_sync import knowledge_worker, portable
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


def _reading(repo, data, verdict=None, *, gap=False, model="initial-processor"):
    item = _graphic(repo, movie=True, data=data)
    item["model"] = model
    if gap:
        label = item["fragments"].pop(0)["location"]
        item.update(skipped=[label], skipDetails=[dict(location=label, reason="missing", attempts=2, safety=verdict)])
    elif verdict:
        item["fragments"][0]["safety"] = verdict
    return item


def _seed(repo):
    _publish(repo, _copy(repo))
    _publish(repo, _copy(repo, claims=[], uid=_OTHER, source="同一库的另一条原文"))
    assert _AUTO in repo.snapshot().knowledge[_ID]["fragments"][0]["facts"]
    return repo.head()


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
