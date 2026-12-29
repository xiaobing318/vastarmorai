"""An indexed veto follows a sealed occurrence across retries, rollback and portable export."""

from concurrent.futures import CancelledError

import pytest

from tests.evidence_fixtures import reviewed
from tests.portable_materials import localize
from tests.fixtures.manual_search import _record
from tests.fixtures.manual_store import _ID, _publish, _request, repo
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import backup, knowledge_store as store, knowledge_worker
from vastarmorai_service_manager.materials_sync.repository import Repository


def _pair(repo, kind):
    request = _request(repo)
    part = request["fragments"][0]
    if kind == "record":
        part.update(records=[_record(), _record(), _record(median=50)], visual=True)
    else:
        part.update(facts=["同一读数"] * 2, candidates=["同一读数"] * 2, rows=[4, 8],
                    approved=["同一读数"] * 2, pending=[])
    return reviewed(request)


def _assert_filtered(repo, kind):
    item = store.entry(repo, _ID)
    part = database.serving_pair(item)["fragments"][0]
    if kind == "record":
        assert [ref["index"] for ref in part["recordRefs"]] == [1, 2]
    else:
        assert [ref["row"] for ref in part["factRefs"]] == [8]
    assert part["frameBlocked"] is True
    assert "reviewPositions" not in database.serving_pair(item)


@pytest.mark.parametrize("kind", ["record", "fact"])
@pytest.mark.parametrize("fail", [True, False])
def test_revoke_only_the_first_duplicate(repo, tmp_path, kind, fail):
    _publish(repo, _pair(repo, kind))
    first = repo.head().active
    request = _pair(repo, kind)
    knowledge_worker.review(request, dict(action="revoke", kind=kind, fragment=0, fact=0))
    if fail:
        with pytest.raises(CancelledError):
            _publish(repo, request, fail=True)
    else:
        _publish(repo, request)
    _assert_filtered(repo, kind)
    _publish(repo, _pair(repo, kind))
    _assert_filtered(repo, kind)
    repo.rollback(first)
    _assert_filtered(repo, kind)
    for version in (first, None):
        copied = Repository(tmp_path / f"导出 副本 {version}.sqlite3")
        backup.export_database(repo.path, copied.path, version=version)
        localize(copied.path)
        copied.initialize(tmp_path / "no seed available")
        _assert_filtered(copied, kind)
        _publish(copied, _pair(copied, kind))
        _assert_filtered(copied, kind)
