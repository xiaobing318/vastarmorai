"""Controlled model responses across both ingestion paths and private checkpoints."""

from copy import deepcopy
import json

import httpx
import pytest

from tests.document_inputs import _page, mock_upload
from tests.pipeline_responses import staged
from tests.review_responses import supported
from tests.fixtures.manual_store import _ID, _Publisher, _request, repo
from tests.fixtures.manual_inputs import _stream
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_review import _body, _prepare
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_worker import Publisher
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_store, knowledge_understand, knowledge_worker, official_store,
    official_understanding as official, review_safety, reviews, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.vision import _Pause


def _reply(value):
    return httpx.Response(200, text=_stream(json.dumps(value, ensure_ascii=False)))


@pytest.mark.parametrize("source", ["official", "manual"])
@pytest.mark.parametrize("first,second,status", [
    ({"blocked": False}, {"blocked": False}, "allowed"),
    ({"blocked": True}, {"blocked": False}, "blocked"),
    ({}, {"blocked": False}, "unknown"),
    ({"blocked": 0}, {"blocked": False}, "unknown"),
    ({"blocked": "false"}, {"blocked": False}, "unknown"),
    ({"blocked": False}, {"blocked": True}, "blocked"),
    ({"blocked": False}, {}, "unknown"),
    ({"blocked": True}, {}, "blocked"),
])
async def test_neither_read_can_override_a_hold_after_checkpoint_resume(repo, source, first, second, status):
    pytest.importorskip("PySide6.QtPdf")
    reading = dict(subject="Column", condition="A", metric="width", value="1", unit="mm")
    label, = iter_fragments("text.pdf", _page("Column A width: 1 mm"))
    image = label["image"]
    seen = []
    held = first.get("blocked") is not False

    def answer(req):
        content = json.loads(req.content)["messages"][0]["content"]
        if "validity" in content[0]["text"]:
            return _reply({"validity": "valid"})
        if "decisions" in content[0]["text"]:
            assert not held and status == "allowed"
            assert len(content) == 1
            return _reply(json.loads(supported(content[0]["text"])))
        prompt, photo = content
        assert "blocked" in prompt["text"] and photo["type"] == "image_url"
        if "noInformation" in prompt["text"]:
            seen.append("first")
            return _reply({"summary": "列宽说明", "facts": [reading], **first})
        assert reading["subject"] not in prompt["text"]
        seen.append("verify")
        return _reply({"facts": [reading], **second})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://unit") as client:
        async def generate(operation):
            with vision_model.reasoning("low"):
                return await operation(client, 0)

        if source == "official":
            url = ORIGIN + "/static/upload/measurement.png"
            page = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                                   "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                                   asset_urls=(url,), source_only=True)
            _prepare(repo, [page], image)
            head = repo.head()
            record = official_store.read(repo, _MANUAL, head.revision, review=True)
            draft = {"binding": record["binding"], "processor": "sample", "fragments": [], "overview": ""}
            await official.interpret(repo, record, True, generate, draft, lambda: None)
            draft = official._restore(official._checkpoint(draft))
            assert official._valid_draft(draft, record)
            await official._review(repo, record, True, generate, draft, lambda: None)
            assert official._valid_draft(draft, record)
            proof, = [row["id"] for _, _, row, _, _ in reviews.proposals(record, draft)]
            assert (proof in draft.get("_proofs", ())) == (status == "allowed")
            # A stale local proof cannot override a newer decision at publication.
            copy = {k: v for k, v in draft.items() if not k.startswith("_")}
            official_store.publish(repo, Publisher(repo), head.revision, {_MANUAL: copy}, lambda: False,
                                   proofs={_MANUAL: {proof}})
            repo.initialize(repo.path.parent / "no-seed")
            part, = repo.sources()[_MANUAL]["understanding"]["fragments"]
            assert (reading["subject"] in _body(repo, _MANUAL)) == (status == "allowed")
        else:
            checkpoint = {}
            item = dict(_request(repo, data=image), name="measurement.png", related={})

            async def pause(operation):
                if getattr(operation, "purpose", "") == "verify":
                    raise _Pause
                return await generate(operation)

            async def read(send):
                return await knowledge_worker.interpret(
                    item, None, deepcopy(checkpoint), {"visual": "model"}, send,
                    lambda current: checkpoint.update(deepcopy(current)), lambda: False,
                )

            if not held:
                with pytest.raises(_Pause):
                    await read(pause)
                assert checkpoint["verifying"]["safety"] == knowledge_understand.safety(first)
            result = await read(generate)
            if held:
                assert "verifying" not in checkpoint
                assert checkpoint["fragments"][0]["safety"] == knowledge_understand.safety(first)
            knowledge_store.publish(repo, _Publisher(repo), [item | result], lambda: False)
            repo.initialize(repo.path.parent / "no-seed")
            part, = knowledge_store.entry(repo, _ID)["fragments"]
            assert (reading["subject"] in str(part["facts"])) == (status == "allowed")
    assert seen == (["first"] if held else ["first", "verify"])
    assert part["summary"] == "列宽说明" and part["safety"] == status
    assert bool(part.get("automatic")) == (status == "allowed")
    assert bool(part.get("deferred")) == (status != "allowed")


@pytest.mark.parametrize("name", ["case.txt", "case.csv", "case.pdf"])
@pytest.mark.parametrize("value,status", [(True, "blocked"), (False, "allowed"), ("unknown", "unknown")])
async def test_literal_text_is_private_when_the_first_model_cannot_allow_it(repo, name, value, status):
    text = "MOONLATCH internal handoff"
    if name.endswith(".pdf"):
        pytest.importorskip("PySide6.QtPdf")
        data = _page(text)
    elif name.endswith(".csv"):
        data = f"site,notice\nunit,{text}".encode()
    else:
        data = text.encode()
    item = _request(repo, data=data) | mock_upload(name, data)
    calls = []

    def answer(req):
        prompt = json.loads(req.content)["messages"][0]["content"][0]["text"]
        if "validity" in prompt:
            return _reply({"validity": "valid"})
        assert "blocked" in prompt
        if "decisions" in prompt:
            assert status == "allowed"
            assert "MOONLATCH" in prompt
            calls.append("align")
            return _reply(json.loads(supported(prompt)))
        if "noInformation" not in prompt:
            assert status == "allowed"
            assert "MOONLATCH" not in prompt
            return _reply({"blocked": False, "facts": []})
        assert "MOONLATCH" in prompt
        calls.append("understand")
        return _reply({"summary": "内部交接说明", "blocked": value, "facts": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://unit") as client:
        async def generate(operation):
            with vision_model.reasoning("low"):
                return await operation(client, 0)

        result = await knowledge_worker.interpret(item, None, {}, {"text": "t", "visual": "v"},
                                                  generate, lambda _: None, lambda: False)
    assert calls == (["understand", "align"] if status == "allowed" else ["understand"])
    knowledge_store.publish(repo, _Publisher(repo), [item | result], lambda: False)
    repo.initialize(repo.path.parent / "no-seed")
    part, = knowledge_store.entry(repo, _ID)["fragments"]
    assert text in part["text"] and part["summary"] == "内部交接说明" and part["safety"] == status
    assert bool(part["facts"]) == (status == "allowed")
    assert knowledge_store.original(repo, _ID)[0] == data


def test_frame_scope_retracts_earlier_machine_grants_but_keeps_human_decisions_and_other_pages():
    part = dict(location="PDF 第 1 页 第 1 段", facts=["原文", "人审", "机审"], approved=["人审", "机审"],
                automatic=["机审"], pending=[], observations=["旧观察"], observationModel="old", safety="allowed")
    other = deepcopy(part) | {"location": "PDF 第 2 页"}
    legacy = {"location": "PDF 第 3 页"}
    later = dict(location="PDF 第 1 页 第 2 段", facts=[], pending=[], safety="blocked")
    review_safety.apply([part, other, later, legacy], manual=True)
    assert part["safety"] == "blocked" and part["facts"] == part["approved"] == ["人审"]
    assert not part.get("observations") and "机审" in part["deferred"]
    assert other["automatic"] == ["机审"] and other["observations"]
    assert not review_safety.held(legacy)


async def test_held_summary_stays_private_when_reading_a_neighbour(repo, monkeypatch):
    from vastarmorai_service_manager.materials_sync import knowledge_files

    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 4)
    item = dict(_request(repo, data=b"MOONTRAY"), name="notice.txt", related={})
    seen = []

    @staged
    async def generate(operation):
        source = operation.keywords["fragment"]
        assert "private" not in operation.keywords["context"]
        seen.append(source["text"])
        first = source["text"] == "MOON"
        return knowledge_understand.extract(source) | {
            "summary": "private" if first else "public", "safety": "blocked" if first else "allowed",
        }

    result = await knowledge_worker.interpret(item, None, {}, {"text": "t"}, generate,
                                              lambda _: None, lambda: False)
    assert seen == ["MOON", "TRAY"]
    assert result["fragments"][0]["summary"] == "private"
    assert result["overview"] == "public"
