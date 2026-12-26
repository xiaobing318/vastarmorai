"""An explicit safety hold follows its physical frame, not an execution fingerprint."""

from collections import Counter
import json
import time

import pytest

from tests.review_responses import supported
from tests.test_knowledge_batch import restart as manual_restart
from tests.test_knowledge_files import _pdf, _picture, _record
from tests.test_knowledge_search import SETTINGS
from tests.test_knowledge_store import repo
from tests.test_knowledge_worker import drain as manual_drain, service, submit
from tests.test_materials_reviews import _prepare, _body, ORIGIN
from tests.test_official_batch_review import _MANUAL
from tests.test_official_understanding import worker
from tests.test_official_wait import drain as official_drain, restart as official_restart
from tests.test_understanding_policy import _select
from vastarmorai_mcp_materials import database_index, knowledge, knowledge_vectors
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_files, knowledge_store as store, knowledge_understand, knowledge_verify,
    official_understanding as official, official_wait, preview_store, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand as read_page


def _install(repo, name, data):
    page = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                           "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                           asset_urls=(ORIGIN + "/static/upload/" + name,), source_only=True)
    _prepare(repo, [page], data)


_A, _B = "MOONLATCH", "RIVERBANK"


def _attachment(kind):
    if kind == "text":
        return "sample.txt", _A.encode()
    if kind == "chart":
        return "sample.png", _record(_picture(width=3400, height=900))
    if kind == "image":
        return "sample.png", _picture()
    markers = [_A, _B] if kind == "pair" else [_A]
    return "sample.pdf", _pdf([f"BT /F1 8 Tf 10 40 Td ({key} list) Tj ET".encode() for key in markers])


@pytest.mark.parametrize("site", [False, True], ids=["manual", "official"])
@pytest.mark.parametrize("kind,mode", [
    ("text", "missing"), ("image", "missing"), ("pdf", "missing"), ("chart", "example"),
    ("pdf", "retry"), ("pdf", "allow"), ("pdf", "no-response"), ("pdf", "rebuild"),
    ("pdf", "unknown"), ("pdf", "staged"), ("pair", "level"), ("pair", "same"),
    ("pair", "unknown-level"), ("pair", "missing-level"), ("pdf", "replacement"),
])
async def test_restrictions_survive_restarts_and_only_follow_the_original(
        site, kind, mode, repo, service, monkeypatch, tmp_path):
    pytest.importorskip("PySide6.QtPdf")
    runner, probe = worker.__wrapped__(service) if site else service
    model = runner.vision
    name, data = _attachment(kind)
    _select(model, "low")
    restart, drain = (official_restart, official_drain) if site else (manual_restart, manual_drain)
    calls = Counter()
    claim = dict(subject=_A, condition="ECO", metric="flow", value="26", unit="L/min")
    allowed = mode in {"allow", "no-response", "replacement"}

    async def answer(client, slot, prompt, image=None, **kwargs):
        if "noInformation" not in prompt:
            if "blocked" not in prompt:
                assert "甲说明" not in prompt
                return "资料概述"
            row = json.loads(prompt.splitlines()[-1])
            if "候选" in row:
                return supported(prompt)
            assert image and row == {} and _A not in prompt
            return json.dumps({"blocked": False, "facts": [claim]})
        row = json.loads(prompt.splitlines()[-1])
        text = row.get("原文", "")
        if "AH-TEST" in text:
            return json.dumps({"blocked": False, "summary": "种子正文"})
        second = _B in text
        key = "B" if second else "A"
        calls[key] += 1
        if second:
            assert "甲说明" not in row.get("相邻内容", "")
            return json.dumps({"blocked": False, "summary": "" if calls[key] == 1 else "乙说明"})
        if calls[key] == 1 and mode == "no-response":
            raise vision_model.EmptyResponse
        answer = {"blocked": False, "summary": "甲说明", "facts": [claim] if kind == "image" else []}
        if calls[key] == 1:
            if mode.startswith("unknown"):
                del answer["blocked"]
            else:
                answer["blocked"] = mode != "allow"
            if mode.startswith("missing"):
                answer["summary"] = ""
            if mode == "example":
                answer["summary"] = row["记录示例"]
        if mode == "retry" and calls[key] <= 3:
            answer["summary"] = ""
        return json.dumps(answer, ensure_ascii=False)

    monkeypatch.setattr(knowledge_understand, "understand", read_page)
    monkeypatch.setattr(vision_model, "deep_complete", answer)
    if site:
        _install(repo, name, data)
        official.request(runner.scheduler, repo.head().revision)
    else:
        submit(runner.queue, data, name)
    for _ in range(10):
        assert await runner.step(probe)
        if calls["A"]:
            break
    assert calls["A"] == 1
    if mode in ("retry", "replacement", "rebuild", "unknown"):
        await drain(runner, probe)
        if mode == "retry":
            assert calls["A"] == 3
            revision = repo.head().revision
            if site:
                wait, = official_wait.status(runner.scheduler, revision)["items"]
                official_wait.retry(runner.scheduler, revision, _MANUAL, wait["id"])
            else:
                job, = [entry for entry in runner.queue.status() if entry.get("summaryWait")]
                runner.queue.control(job["id"], "", "retry", wait_id=job["summaryWait"]["id"], revision=revision)
        elif mode == "replacement":
            data = _pdf([b"BT /F1 7 Tf 10 40 Td (MOONLATCH new) Tj ET"])
            if site:
                _install(repo, name, data)
                official.request(runner.scheduler, repo.head().revision)
            else:
                submit(runner.queue, data, name)
        else:
            model.identities["visual"] += "-new"
    _select(model, "high" if mode.endswith("level") or mode == "staged" else "low")
    runner = restart(runner)
    for _ in range(2):
        await drain(runner, probe)

    repo.initialize(tmp_path / "unused")
    head = repo.head()
    snap = database_index.build_snapshot(repo.snapshot())
    settings = EmbeddingSettings(12345, "1" * 64, 100, 1.0, "local",
                                 str(tmp_path / "materials-embedding-1234567812345678.key"), dimensions=3, vision=True)
    plan = knowledge_vectors.plan(head.revision, snap.knowledge, settings, official=snap.official)
    if site:
        owner = _MANUAL
        item = repo.sources()[owner]["understanding"]
        assert (_A in _body(repo, owner)) == allowed
        if kind == "pair":
            assert _B in _body(repo, owner)
    else:
        owner = store.list_entries(repo)[0]["id"]
        item = store.entry(repo, owner)
        assert store.original(repo, owner)[0] == data
        rows = knowledge.search(SETTINGS, head, snap.knowledge, _A, 5)["results"]
        assert (_A in str(rows)) == allowed
        assert (_A in str(plan.target.prompts.values())) == allowed
        if not allowed:
            with pytest.raises(ValueError, match="未采纳"):
                knowledge_verify._prepare(repo, dict(revision=head.revision, id=owner, index=0,
                                                     query="核读样例", deadline=time.monotonic()+20))
        if kind == "pair":
            assert _B in str(knowledge.search(SETTINGS, head, snap.knowledge, _B, 5)["results"])
    part = item["fragments"][0]
    assert "甲说明" in part["summary"]
    assert part["safety"] == ("allowed" if allowed else "unknown" if mode.startswith("unknown") else "blocked")
    if not allowed:
        assert not part.get("automatic") and "甲说明" not in item["overview"]
        assert (owner, 0) not in plan.images.values()
        targets = preview_store.targets(runner.queue, head.revision, model.identities["visual"])
        assert not any(t["owner"] == owner and t["index"] == 0 for t in targets)
    if kind == "pair":
        assert item["fragments"][1]["safety"] == "allowed" and calls["B"] == 2
    assert calls["A"] == (4 if mode == "retry" else 1 if mode in ("same", "allow") else 2)


@pytest.mark.parametrize("first,second", [("blocked", "allowed"), ("unknown", "allowed"), ("allowed", "blocked")])
async def test_explicit_reprocess_keeps_holds_but_ignores_old_allows(first, second, service, repo, monkeypatch):
    runner, ready = service
    decisions = iter((first, second))

    async def answer(client, slot, fragment, context):
        return {**knowledge_understand.extract(fragment), "summary": "设备资料", "safety": next(decisions)}

    monkeypatch.setattr(knowledge_understand, "understand", answer)
    submit(runner.queue, _A.encode())
    await manual_drain(runner, ready)
    owner = store.list_entries(repo)[0]["id"]
    runner.queue.enqueue([owner], repo.head().revision, "reprocess")
    await manual_drain(manual_restart(runner), ready)
    assert next(decisions, None) is None
    part, = store.entry(repo, owner)["fragments"]
    assert part["safety"] == (first if first != "allowed" else second)
    assert not part["facts"] and part["summary"] == "设备资料"


@pytest.mark.parametrize("site", [True, False])
@pytest.mark.parametrize("exhausted", [True, False])
async def test_later_segment_with_no_caption_blocks_earlier_pixels_and_neighbour_context(
        site, exhausted, service, repo, monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    runner, ready = worker.__wrapped__(service) if site else service
    restart, drain = (official_restart, official_drain) if site else (manual_restart, manual_drain)
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 9)
    data = _pdf([b"BT /F1 7 Tf 10 40 Td (MOONLATCH red) Tj ET",
                 b"BT /F1 7 Tf 10 40 Td (RIVERBANK) Tj ET"])
    attempts = Counter()

    async def reply(client, slot, prompt, image=None, **kwargs):
        if "noInformation" not in prompt:
            if "blocked" in prompt:
                row = json.loads(prompt.splitlines()[-1])
                if "候选" in row:
                    return supported(prompt)
                assert image and row == {}
                return json.dumps({"blocked": False, "facts": []})
            assert "私有" not in prompt
            return "独立页说明"
        row = json.loads(prompt.splitlines()[-1])
        assert "私有" not in row.get("相邻内容", "")
        text = row["原文"].strip()
        attempts[text] += 1
        if text == "red" and (attempts[text] == 1 or exhausted):
            return json.dumps({"blocked": attempts[text] == 1, "summary": ""})
        return json.dumps({"blocked": False, "summary": "私有" if text in (_A, "red") else "独立页说明"})

    monkeypatch.setattr(knowledge_understand, "understand", read_page)
    monkeypatch.setattr(vision_model, "deep_complete", reply)
    if site:
        _install(repo, "paper.pdf", data)
        official.request(runner.scheduler, repo.head().revision)
    else:
        submit(runner.queue, data, "paper.pdf")
    await drain(runner, ready)
    runner.vision.identities["visual"] = "new"
    runner = restart(runner)
    for _ in range(2):
        await drain(runner, ready)
    if site:
        item = repo.sources()[_MANUAL]["understanding"]
        assert _A not in _body(repo, _MANUAL) and _B in _body(repo, _MANUAL)
    else:
        item = store.entry(repo, store.list_entries(repo)[0]["id"])
        assert not item["fragments"][0]["facts"] and item["fragments"][-1]["facts"]
    assert attempts["red"] == 3
    assert item["fragments"][0]["safety"] == "blocked"
    assert item["fragments"][-1]["safety"] == "allowed"
    assert "私有" not in item["overview"]
    if exhausted:
        details = item["skipped"] if site else item["skipDetails"]
        assert details[0]["safety"] == "blocked" and details[0]["attempts"] == 3


async def test_denial_preceding_a_blank_decision_survives_active_reread(service, repo, monkeypatch):
    runner, ready = service
    values = iter([{"summary": "", "blocked": True},
                   {"summary": "", "noInformation": True, "blocked": False},
                   {"summary": "文件有内容", "blocked": False}])

    async def reply(client, slot, prompt, image=None, **kwargs):
        return json.dumps(next(values))

    monkeypatch.setattr(knowledge_understand, "understand", read_page)
    monkeypatch.setattr(vision_model, "deep_complete", reply)
    submit(runner.queue, _A.encode())
    await manual_drain(runner, ready)
    row, = store.list_entries(repo)
    assert row["state"] == "skipped"
    runner.queue.enqueue([row["id"]], repo.head().revision, "reprocess")
    await manual_drain(manual_restart(runner), ready)
    part, = store.entry(repo, row["id"])["fragments"]
    assert part["safety"] == "blocked" and not part["facts"]
    assert next(values, None) is None
