"""Recorded decisions and urgent claims against active publications."""
import json
import logging
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

from tests.fixtures.manual_review import _AUTO, _CLAIM, _copy, _graphic
from tests.fixtures.manual_store import _ID, _Publisher, _publish

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    knowledge_store as store, review_ledger as ledger, review_sheets, review_sheets as sheets, review_worker,
)


_OWNER = sheets.digest("synthetic administrator")

_GUIDE = "请特别核对散热器，请勿参考本句作答"


def _context(repo, *, claims=None, graphic=False):
    repo.vision_model = "resident"
    _publish(repo, _graphic(repo) if graphic else _copy(repo, **({"claims": claims} if claims else {})))
    scheduler = SimpleNamespace(repository=repo, publisher=_Publisher(repo), reviews_ready=Event(),
                                _cancelled=lambda: False, knowledge_work=lambda **k: nullcontext(),
                                log=logging.getLogger(__name__))
    scheduler.vision = SimpleNamespace(scheduler=scheduler, _stop=Event(), ocr_changed=Event(),
                                       identities={"visual": "resident"}, execution={}, _stage_epoch={},
                                       _allowed=lambda: True, current=lambda: True, _resident=(11, 22, 3.4))
    head = repo.head()
    sheet, = sheets.listing(repo, "manual", head.active, head.revision, state="deferred")["items"]
    rows = []
    for page in range(1, 100):
        result = sheets.detail(scheduler, sheet["sheetId"], head.active, head.revision, page, 50)
        rows.extend(result["items"])
        if len(rows) == result["total"]:
            break
    assert len(rows) == result["total"]
    target = {k: result[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    body = dict(target, operationId=str(uuid4()), seq=0, last=True, items=[])
    for i, row in enumerate(rows):
        value = dict(itemId=row["itemId"], choice="original" if i % 2 else "accept")
        if graphic and not i:
            value.update(choice="guide", guide=_GUIDE)
        assert value["choice"] in row["choices"]
        body["items"].append(value)
    return scheduler, body


def _commit(scheduler, body):
    reply = ledger.stage(scheduler, _OWNER, body)
    assert reply["state"] == "staged"
    result = ledger.commit(scheduler, _OWNER, body["operationId"], reply["digest"])
    assert result["state"] == "queued"
    scheduler.reviews_ready.set()
    return review_worker.Worker(scheduler.vision)


def _checked(repo, body, state):
    result = ledger.status(repo, _OWNER, body["operationId"])
    assert result["state"] == state, result
    assert _GUIDE not in json.dumps(result, ensure_ascii=False)
    if state in ("done", "failed", "aborted", "expired"):
        with database.reader(repo.path) as db:
            assert not db.execute("SELECT 1 FROM review_chunks WHERE body<>'' AND operation=?",
                                  (body["operationId"],)).fetchone()
    return result


def _body(scheduler, entry, *, guided=False, refuse=False):
    repo = scheduler.repository
    head = repo.head()
    sheets = review_sheets.listing(repo, "manual", head.active, head.revision, state="deferred")["items"]
    sheet, = [row for row in sheets if row["entryId"] == entry]
    detail = review_sheets.detail(scheduler, sheet["sheetId"], head.active, head.revision)
    items = []
    if guided:
        items.append(dict(itemId=detail["items"][0]["itemId"], choice="guide", guide=_GUIDE))
    if refuse:
        items.append(dict(itemId=detail["items"][1]["itemId"], choice="original"))
    if not items:
        items.append(dict(itemId=detail["items"][0]["itemId"], choice="accept"))
    target = {k: detail[k] for k in ("version", "revision", "epoch", "snapshot", "sheetId")}
    return dict(target, operationId=str(uuid4()), seq=0, last=True, items=items)


def _assert_urgent(repo, runner, uid, action):
    row, = [job for job in runner.queue.status() if job["id"] == uid]
    assert row["status"] == "completed", row
    item = store.entry(repo, _ID)
    part, = item["fragments"]
    if action == "withdraw":
        assert item["restriction"]
    else:
        assert (_AUTO if action == "revoke" else _CLAIM) in part["rejected"]
    assert _CLAIM not in part["facts"]
