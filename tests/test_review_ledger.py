"""A private chunk manifest must authorize at most one, whole document cutover."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import logging
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tests.test_review_manual import _copy, _graphic, _suggestion, _ID, _LITERAL, _Publisher, _publish, repo
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import (
    catalog, import_idle, knowledge_intake, knowledge_store, knowledge_undo,
    review_guidance as guidance, review_ledger as ledger, review_sheets as sheets,
    review_worker, schema, vision,
)

_OWNER = sheets.digest("synthetic administrator")
_OTHER = sheets.digest("another administrator")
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
    sheet, = sheets.listing(repo, "manual", head.active, head.revision)["items"]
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


def test_two_pages_racing_final_requests_and_receipt_replay(repo):
    claims = [f"此设备具有防护结构 {i} 型" for i in range(62)]
    scheduler, request = _context(repo, claims=claims)
    key = request["operationId"]
    first = dict(request, items=request["items"][:50], last=False)
    last = dict(request, items=request["items"][50:-1], seq=1)
    with pytest.raises(ValueError):
        ledger.stage(scheduler, _OWNER, last)
    reply = ledger.stage(scheduler, _OWNER, first)
    assert reply["state"] == "staging" and reply["seq"] == 0
    assert ledger.stage(scheduler, _OWNER, first) == reply
    with pytest.raises(ledger.Missing):
        ledger.stage(scheduler, _OTHER, first)
    with pytest.raises(catalog.StaleRevision):
        ledger.stage(scheduler, _OWNER, dict(first, items=first["items"][1:]))
    with pytest.raises(ValueError):
        ledger.stage(scheduler, _OWNER, dict(last, seq=2))
    with pytest.raises(catalog.StaleRevision):
        ledger.commit(scheduler, _OWNER, key, "0" * 64)
    seal = ledger.stage(scheduler, _OWNER, last)["digest"]
    with pytest.raises(ledger.Missing):
        ledger.commit(scheduler, _OTHER, key, seal)
    with pytest.raises(ledger.Missing):
        ledger.status(repo, _OTHER, key)
    with pytest.raises(ledger.Missing):
        ledger.abort(repo, _OTHER, key)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: ledger.commit(scheduler, _OWNER, key, seal), range(8)))
    assert all(r == results[0] and r["state"] == "queued" for r in results)
    with pytest.raises(catalog.StaleRevision):
        ledger.abort(repo, _OWNER, key)
    worker = review_worker.Worker(scheduler.vision)
    scheduler.reviews_ready.set()
    before = repo.head()
    assert asyncio.run(worker.step(None))
    receipt = _checked(repo, request, "done")
    assert receipt["accepted"] == 31 and receipt["original"] == 30 and not receipt["guided"]
    assert repo.head().epoch == before.epoch + 2
    assert receipt["version"] == repo.head().active and receipt["revision"] == repo.head().revision
    assert ledger.commit(scheduler, _OWNER, key, seal) == receipt
    assert ledger.stage(scheduler, _OWNER, last) == {**receipt, "seq": 1}
    assert not asyncio.run(worker.step(None))
    assert knowledge_store.entry(repo, _ID)["fragments"][0]["facts"] == [_LITERAL, *claims[::2], claims[-1]]


def test_foreign_item_wrong_snapshot_duplicate_across_pages_and_replay(repo):
    scheduler, body = _context(repo)
    for changed in (dict(snapshot="0" * 64), dict(items=[dict(itemId="foreign", choice="accept")]),
                    dict(items=[dict(body["items"][1], choice="accept")])):
        invalid = dict(body, **changed, operationId=str(uuid4()))
        key = invalid["operationId"]
        with pytest.raises(catalog.StaleRevision):
            _commit(scheduler, invalid)
        with pytest.raises(ledger.Missing):
            ledger.status(repo, _OWNER, key)
    ledger.stage(scheduler, _OWNER, dict(body, items=body["items"][:1], last=False))
    with pytest.raises(ValueError):
        _commit(scheduler, dict(body, seq=1))
    assert repo.head().revision == body["revision"] and ledger.take(repo) is None


def test_stage_checks_width_types_unicode_control_and_bytes_before_saving(repo):
    scheduler, body = _context(repo)
    row = body["items"][0]
    for override in (dict(seq=True), dict(version=False), dict(last=1), dict(epoch=-1), dict(operationId=""),
                     dict(items=[]), dict(items=[row] * 51), dict(items=[row, row]),
                     dict(items=[dict(row, guide="private")]), dict(items=[dict(row, itemId="\ud800")]),
                     dict(items=[dict(row, choice="guide", guide="\u200e误导")]),
                     dict(items=[dict(row, choice="guide", guide=" ")]),
                     dict(items=[dict(itemId=str(i), choice="guide", guide="意" * 1000) for i in range(12)])):
        with pytest.raises(ValueError):
            ledger.stage(scheduler, _OWNER, dict(body, **override))
    with database.reader(repo.path) as db:
        assert not db.execute("SELECT 1 FROM review_operations").fetchone()


def test_stage_rejects_unknown_items_prior_to_any_persistent_allocation(repo):
    scheduler, body = _context(repo)
    with pytest.raises(catalog.StaleRevision):
        ledger.stage(scheduler, _OWNER, dict(body, last=False, items=[dict(itemId="invented", choice="accept")]))
    with database.reader(repo.path) as db:
        assert not db.execute("SELECT 1 FROM review_operations").fetchone()


def test_stage_cannot_collect_an_unbounded_number_of_chunks(repo):
    scheduler, body = _context(repo)
    first = dict(body, items=body["items"][:1], last=False)
    ledger.stage(scheduler, _OWNER, first)
    with pytest.raises(ValueError):
        ledger.stage(scheduler, _OWNER, dict(first, seq=1))
    with pytest.raises(ValueError):
        ledger.stage(scheduler, _OWNER, dict(first, seq=1, items=body["items"][1:]))
    assert ledger.stage(scheduler, _OWNER, dict(body, seq=1, items=body["items"][1:]))["state"] == "staged"


def test_stage_rejects_reused_id_even_when_the_document_has_more_items(repo):
    scheduler, body = _context(repo, claims=[f"文档所示颜色为 {i} 号" for i in range(8)])
    first = dict(body, items=body["items"][:1], last=False)
    ledger.stage(scheduler, _OWNER, first)
    ledger.stage(scheduler, _OWNER, dict(first, seq=1, items=body["items"][1:2]))
    with pytest.raises(ValueError):
        ledger.stage(scheduler, _OWNER, dict(first, seq=2, last=True))
    assert ledger.status(repo, _OWNER, body["operationId"])["seq"] == 1


def test_sweep_only_expires_abandoned_drafts_and_does_not_touch_queued_work(repo):
    scheduler, body = _context(repo, graphic=True)
    ready = dict(body, operationId=str(uuid4()))
    draft = dict(body, operationId=str(uuid4()), last=False, items=body["items"][:1])
    ledger.stage(scheduler, _OWNER, body)
    ledger.stage(scheduler, _OWNER, draft)
    _commit(scheduler, ready)
    with schema.writer(repo.path) as db:
        db.execute("UPDATE review_operations SET changed=0")
    ledger.sweep(repo)
    for older in (body, draft):
        _checked(repo, older, "expired")
    _checked(repo, ready, "queued")
    assert ledger.take(repo).id == ready["operationId"]


@pytest.mark.parametrize("end", ["abort", "idle"])
@pytest.mark.parametrize("prior_queue", [False, True])
def test_failed_receipt_releases_import_without_another_write_or_restart(repo, end, prior_queue):
    scheduler, body = _context(repo, graphic=True)
    scheduler.intake = queue = knowledge_intake.Intake(repo)
    if prior_queue:
        with queue._db():
            pass
        knowledge_undo.recover(queue)
    worker = _commit(scheduler, body)
    assert not worker.urgent()
    worker.current = ledger.take(repo)
    worker._begin()
    worker._fail("independent reading failed")
    _checked(repo, body, "failed")
    before = repo.head()
    with pytest.raises(RuntimeError, match="审核"):
        import_idle.busy(repo.path, before.uuid)
    with pytest.raises(ledger.Missing):
        ledger.abort(repo, _OTHER, body["operationId"])
    if end == "abort":
        ledger.abort(repo, _OWNER, body["operationId"])
        _checked(repo, body, "aborted")
    else:
        with schema.writer(repo.path) as db:
            db.execute("UPDATE review_operations SET changed=0")
        scheduler.reviews_ready.clear()
        assert not asyncio.run(worker.step(None))
        _checked(repo, body, "expired")
    knowledge_undo.recover(queue)
    assert not import_idle.busy(repo.path, before.uuid)
    assert repo.head() == before and not knowledge_store.entry(repo, _ID)["fragments"][0]["facts"]


def test_corrupt_staged_body_and_policy_change_never_publish(repo):
    scheduler, body = _context(repo)
    stamp = ledger.stage(scheduler, _OWNER, body)["digest"]
    scheduler.vision._stage_epoch["align"] = 2
    with pytest.raises(catalog.StaleRevision):
        ledger.commit(scheduler, _OWNER, body["operationId"], stamp)
    scheduler.vision._stage_epoch.clear()
    with schema.writer(repo.path) as db:
        db.execute("UPDATE review_chunks SET body='[]'")
    with pytest.raises(ValueError):
        ledger.commit(scheduler, _OWNER, body["operationId"], stamp)
    assert ledger.take(repo) is None and repo.head().revision == body["revision"]


def test_receipt_failure_rolls_back_only_positive_publication(repo, monkeypatch):
    scheduler, body = _context(repo)
    worker = _commit(scheduler, body)
    previous = repo.head()

    def fail(*args):
        raise RuntimeError("injected failure inside the final transaction")

    monkeypatch.setattr(ledger, "finish", fail)
    assert asyncio.run(worker.step(None))
    _checked(repo, body, "failed")
    assert repo.head().epoch == previous.epoch + 1 and repo.head().active == previous.active
    assert not repo.head().pending and knowledge_store.entry(repo, _ID)["fragments"][0]["facts"] == [_LITERAL]


def test_lost_process_discards_guidance_and_keeps_recorded_veto(repo):
    scheduler, body = _context(repo, graphic=True)
    worker = _commit(scheduler, body)
    worker.current = ledger.take(repo)
    worker._begin()
    _checked(repo, body, "processing")
    before = repo.head()
    with schema.writer(repo.path) as db:
        ledger.recover(db)
    _checked(repo, body, "aborted")
    assert not ledger.take(repo) and repo.head() == before
    assert knowledge_store.entry(repo, _ID)["fragments"][0]["facts"] == []


def test_pause_then_three_transient_retries_uses_same_revision_and_clean_receipt(repo, monkeypatch):
    scheduler, body = _context(repo, graphic=True)
    worker = _commit(scheduler, body)
    attempts = []
    result = "外壳有三处散热开孔"

    async def generate(runtime, probe, read, guide, position, cancelled):
        assert guide == _GUIDE and not cancelled() and read()["image"]
        attempts.append(position["guideRevision"])
        if len(attempts) == 1:
            raise vision._Pause
        if len(attempts) < 5:
            raise guidance.Retry
        return _suggestion(position, result)

    monkeypatch.setattr(guidance, "generate", generate)
    with pytest.raises(vision._Pause):
        asyncio.run(worker.step(None))
    assert not worker.attempts
    for n in (1, 2, 3):
        assert asyncio.run(worker.step(None)) and worker.attempts == n
        assert not asyncio.run(worker.step(None))
        worker.next_attempt = 0
    assert asyncio.run(worker.step(None))
    assert len(set(attempts)) == 1
    _checked(repo, body, "done")
    item = knowledge_store.entry(repo, _ID)
    assert _GUIDE not in str(item) and item["fragments"][0]["facts"] == [result]


@pytest.mark.parametrize("event", ["pause-policy", "first-binding", "shutdown-unsafe", "exhausted"])
def test_rebinding_shutdown_and_failure_never_release_earlier_veto(repo, monkeypatch, event):
    scheduler, body = _context(repo, graphic=True)
    runtime = scheduler.vision
    worker = _commit(scheduler, body)
    calls = []

    async def prepare(probe):
        runtime.identities["visual"] = "replacement"

    async def generate(runtime, probe, read, guide, position, cancelled):
        calls.append(position["location"])
        if event == "shutdown-unsafe":
            runtime._stop.set()
            raise guidance.Unsafe(position["location"], "blocked")
        if event == "pause-policy":
            runtime._stage_epoch["verify"] = 7
            cancelled()
        raise guidance.Retry

    if event == "first-binding":
        runtime.prepare = prepare
        runtime.current = lambda: False
    monkeypatch.setattr(guidance, "generate", generate)
    for _ in range(4 if event == "exhausted" else 1):
        worker.next_attempt = 0
        assert asyncio.run(worker.step(None))
    _checked(repo, body, "failed")
    assert len(calls) == {"first-binding": 0, "exhausted": 4}.get(event, 1)
    assert repo.head().active == body["version"] and not repo.head().pending
    assert repo.head().epoch == body["epoch"] + (2 if event == "shutdown-unsafe" else 1)
    assert not knowledge_store.entry(repo, _ID)["fragments"][0]["facts"]
