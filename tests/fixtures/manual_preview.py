"""Searchable previews and explicit pixel permissions."""
import json

import pytest

from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_search import HEAD, SETTINGS, _entry
from tests.fixtures.manual_store import _ID, _publish, _request

from vastarmorai_mcp_materials import database, knowledge, knowledge_previews as previews, preview_candidates
from vastarmorai_service_manager.materials_sync import catalog, preview_store as store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


def _library(*items):
    result = {}
    for number, entry in enumerate(items, 1):
        owner = f"{number:032x}"
        entry.update(id=owner, digest=f"{number:064x}")
        if "skipLayout" not in entry or any("proofs" not in part for part in entry["fragments"]):
            reviewed(entry)
        entry["stamp"] = database.pair_stamp(entry)
        result[owner] = entry
    return result


def _search(entries, query, *, limit=5, settings=SETTINGS):
    with preview_candidates.capture() as candidates:
        reply = knowledge.search(settings, HEAD, entries, query, limit)
    for candidate in candidates:
        assert previews.resolve(entries, json.loads(json.dumps(candidate))) is not None
        assert query not in json.dumps(candidate, ensure_ascii=False)
    assert all(set(row) == {"content"} for row in reply["results"])
    assert "private.pdf" not in json.dumps([reply, candidates])
    return reply, candidates


def _add(repo, *, pending=False):
    item = _request(repo, data=b'<img src="../image.png">')
    item["related"]["../image.png"] = _picture(width=1048)
    part = item["fragments"][0]
    part.update(location="网页插图 1 总览", visual=True, pending=[])
    item["fragments"].append(dict(part, location="网页插图 1 局部 0,0,512,512", pending=["待审"] if pending else []))
    item["fragments"].append(dict(part, location="第二段", visual=False, facts=["正常摘要"], approved=[]))
    _publish(repo, item)
    return Intake(repo)


def _candidate(repo, text=False):
    stamp = repo.snapshot().knowledge[_ID]["stamp"]
    proof = {"stamp": stamp, "fact": 0}
    if text:
        proof["parts"] = [0]
    return {"owner": _ID, "index": 2 if text else 0, "kind": "text" if text else "image", "proof": proof}


def _allow(queue):
    rev = queue.repository.head().revision
    target, = store.targets(queue, rev, "model")
    store.save_review(queue, rev, "model", target, 1, "pending")
    with pytest.raises(catalog.StaleRevision):
        store.save_review(queue, rev, "model", target, 3, "allowed")
    target, = store.targets(queue, rev, "model")
    store.save_review(queue, rev, "model", target, 3, "allowed")


_FULL = "ORIOLE · QUIET · 排量: +18.60 L/min"

_OTHER_VALUE = "ORIOLE QUIET 排量 = 18.61 L/min"
_QUERY = "ORIOLE 排量"


def _image(*facts, location="图片 总览", manual=False, **fields):
    return _entry(facts, location=location, approved=list(facts), automatic=[] if manual else list(facts), **fields)
