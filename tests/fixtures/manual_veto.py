"""Persisted restrictions on previously published manual entries."""
from copy import deepcopy
from hashlib import sha256

from tests.document_inputs import mock_upload
from tests.fixtures.manual_readings import _LABEL, _reading
from tests.fixtures.manual_store import _ID, _request

from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_projection, review_safety
from vastarmorai_service_manager.materials_sync.knowledge_understand import visual_fact


_NAME = "设备.png"
_SHORT = visual_fact(_reading(condition=""))
_FAST = visual_fact(_reading(condition="FAST"))


def _copy(repo, data, related, *, name="https://example.invalid/doc", owner=_ID, prior=False):
    item = _request(repo, identifier=owner, dataset=owner, data=data)
    item.update(mock_upload(name, data))
    frames = item.get("_frames")
    links = [{"name": key, "digest": sha256(blob).hexdigest()} for key, blob in related.items()]
    layout = list(knowledge_files.iter_fragments(name, data, related, outline=True, outline_text=True,
                                                 manual=True, frames=frames))
    parts = [dict(location=row["location"], visual=row["visual"], text=row["text"], facts=[],
                  pending=[], summary="测量记录", safety="allowed") for row in layout]
    if prior:
        parts[0].update(pending=[_LABEL], approved=[_FAST], facts=[_FAST])
    else:
        parts[0].update(automatic=[_SHORT], approved=[_SHORT], facts=[_SHORT])
    item.update(name=name, related=related, fragments=parts, hasVisual=True,
                skipLayout=knowledge_projection.layout_id(item["digest"], links, layout, frames))
    return item


def _limit(item, index=0, verdict="blocked"):
    changed = deepcopy(item)
    changed["fragments"][index]["safety"] = verdict
    review_safety.apply(changed["fragments"], manual=True)
    return changed


def _image(repo, data, owner=_ID):
    return _copy(repo, data, {}, name=_NAME, owner=owner)
