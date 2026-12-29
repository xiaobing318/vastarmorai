"""Matching measurements from official and manually supplied sources."""
import json
from dataclasses import replace

from tests.evidence_fixtures import pending_reading
from tests.fixtures.manual_readings import _blind, _proposal, _reading
from tests.fixtures.manual_search import CONFIG
from tests.fixtures.manual_worker import drain, service, submit
from tests.fixtures.website_review import _body, _prepare, _publish, _request
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_worker import Publisher
from tests.review_responses import response, supported

from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_store as store, knowledge_understand, official_store, official_understanding as official,
    reviews, vision_model,
)
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand


_URL = ORIGIN + "/static/upload/review.png"
_PAGE = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                        "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                        asset_urls=(_URL,), source_only=True)
_FULL = _reading()
_SHORT = _reading(condition="")


async def _website(repo, model, data):
    async def generate(operation):
        if getattr(operation, "purpose", "") == "validity":
            return "valid"
        return await operation(None, 0)

    if data:
        page = replace(_PAGE, asset_urls=(_URL.replace(".png", ".pdf"),)) if data.startswith(b"%PDF") else _PAGE
        _prepare(repo, [page], data)
    revision = repo.head().revision
    record = official_store.read(repo, _MANUAL, revision, review=True)
    draft = dict(binding=record["binding"], processor=model, fragments=[], overview="")
    await official.interpret(repo, record, True, generate, draft, lambda: None)
    draft = official._restore(official._checkpoint(draft))
    await official._review(repo, record, True, generate, draft, lambda: None)
    copy = {k: v for k, v in draft.items() if not k.startswith("_")}
    proofs = {_MANUAL: set(draft.get("_proofs", []))}
    official_store.publish(repo, Publisher(repo), revision, {_MANUAL: copy}, lambda: False, proofs=proofs)
    return repo.sources()[_MANUAL]["understanding"]["fragments"][0]


async def _scan(repo, source, monkeypatch, model, candidate, *, data=None, initial=False, witnessed=False):
    async def read(client, slot, prompt, *args, **kwargs):
        if "候选" in prompt.splitlines()[-1]:
            if source == "official" and witnessed:
                data = json.loads(prompt.splitlines()[-1])
                assert data["候选"] == data["证据"]
                return response((0, 0, "uncertain"))
            return supported(prompt)
        if "noInformation" in prompt:
            return _proposal(candidate)
        assert "ORIOLE" not in prompt
        return _blind() if initial and not witnessed else _blind(candidate)

    repo.vision_model = model
    if source == "manual":
        worker, probe = service.__wrapped__(repo, monkeypatch)
        if witnessed:
            pending_reading(worker.vision, lambda: True)
        monkeypatch.setattr(knowledge_understand, "understand", understand)
        worker.vision.identities["visual"] = model
    monkeypatch.setattr(vision_model, "deep_complete", read)
    if source == "official":
        return await _website(repo, model, data)
    if data:
        submit(worker.queue, data, "review.pdf" if data.startswith(b"%PDF") else "review.png")
    await drain(worker, probe)
    await drain(worker, probe)  # An idle pass schedules the reading for the new model.
    row, = store.list_entries(repo)
    assert row["model"] == model
    return store.entry(repo, row["id"])["fragments"][0]


async def _decision(repo, source, monkeypatch, action, fact):
    if source == "official":
        row, = [row for row in reviews.listing(repo)["items"] if row["text"] == fact]
        _publish(repo, _request(repo, action, row["id"]))
    else:
        worker, probe = service.__wrapped__(repo, monkeypatch)
        row, = store.list_entries(repo)
        worker.vision.identities["visual"] = row["model"]
        part = store.entry(repo, row["id"])["fragments"][0]
        position = part["candidates"].index(fact)
        worker.queue.enqueue([row["id"]], repo.head().revision, action, fragment=0, fact=position, kind="fact")
        await drain(worker, probe)


async def _visible(repo, source, fact):
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    tool = "get_service_support_info" if source == "official" else KNOWLEDGE_TOOL
    answer = await mcp.call_tool(tool, {"query": fact.partition(" ")[0]})
    assert json.loads(answer.content[0].text) == answer.structuredContent
    found = any(fact in row["content"] for row in answer.structuredContent["results"])
    if source == "official":
        assert found == (fact in _body(repo, _MANUAL))
    return found
