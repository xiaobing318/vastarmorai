"""Retained documents and repeated readings after a policy change."""
import json

from tests.evidence_fixtures import witnessed
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_readings import _blind, _reading
from tests.fixtures.manual_store import _ID, _publish, _request
from tests.fixtures.manual_worker import drain
from tests.fixtures.review_overlap import _FULL, _SHORT

from vastarmorai_service_manager.materials_sync import (
    knowledge_store as store, knowledge_understand, knowledge_worker, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand, visual_fact


FULL = visual_fact(_FULL)
SHORT = visual_fact(_SHORT)
FAST = visual_fact(_reading(condition="FAST"))
UNIT = visual_fact(_reading(condition="", unit="L/h"))


def _pair(repo, action="revoke", *, reverse=False, human=False):
    request = _request(repo, dataset="one", data=_picture())
    automatic = [FAST, UNIT] if human else [SHORT, FAST, UNIT]
    pending = [SHORT] if human else []
    if action == "revoke":
        automatic.insert(0, FULL)
    elif action == "reject":
        pending.append(FULL)
    if reverse:
        automatic.reverse()
    part = dict(location="图片 总览", visual=True, text="", summary="工况", safety="allowed",
                facts=list(automatic), approved=list(automatic), automatic=automatic, pending=pending)
    request.update(name="同帧.png", related={}, fragments=[part], hasVisual=True)
    if request["expected"]:
        del request["data"], request["related"]
    _publish(repo, witnessed(request) if human else request)
    return store.entry(repo, _ID)


def _review(repo, action, fact):
    item = store.entry(repo, _ID)
    field = "approved" if action == "revoke" else "pending"
    part = item["fragments"][0]
    assert fact in part[field]
    index = part["candidates"].index(fact)
    knowledge_worker.review(item, dict(action=action, fragment=0, kind="fact", fact=index))
    return dict(item, expected=item["digest"], expectedStamp=item["stamp"], baseRevision=repo.head().revision)


_NAME = "信息 图.png"
_CLAIM = visual_fact(_reading())


def _controlled(monkeypatch, replies):
    candidate = ()

    async def generate(client, slot, prompt, image=None, **kwargs):
        nonlocal candidate
        if "blocked" not in prompt:
            return "综合说明"
        if "noInformation" not in prompt:
            return _blind(*candidate)
        state = replies.popleft()
        if state == "absent":
            raise vision_model.EmptyResponse
        if state in ("empty", "veto", "missing"):
            return json.dumps({"blocked": state == "veto", "summary": "", "noInformation": state == "empty"})
        candidate = (_reading(condition="") if state == "short" else _reading(),)
        row = {"summary": "首读说明", "facts": [_reading(subject="PIGEON")] if state == "other" else candidate}
        if state == "unconfirmed":
            candidate = ()
        if state != "unknown":
            row["blocked"] = state == "blocked"
        return json.dumps(row)

    monkeypatch.setattr(knowledge_understand, "understand", understand)
    monkeypatch.setattr(vision_model, "deep_complete", generate)


async def _read_again(worker, probe, owner, action="reprocess"):
    options = {}
    if action in ("approve", "reject", "revoke"):
        item = store.entry(worker.repository, owner)
        part = item["fragments"][0]
        text = part["approved" if action == "revoke" else "pending"][0]
        number, = [i for i, value in enumerate(part["candidates"]) if value == text]
        options = dict(fragment=0, kind="fact", fact=number)
    worker.queue.enqueue([owner], worker.repository.head().revision, action, **options)
    await drain(worker, probe)
