"""A foreground reader must open exactly the pixels confirmed by the two background reads."""

from copy import deepcopy
import json
import time
from unittest.mock import AsyncMock

import httpx
import pytest

from tests import pixel_permissions
from starlette.applications import Starlette
from vastarmorai_mcp_materials import database

from tests.fixtures import manual_verification as verification
from tests.fixtures.manual_inputs import _pdf
from tests.fixtures.manual_projection import _copy, _PAGE, _resume
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import service, submit
from vastarmorai_service_manager.materials_sync import catalog, knowledge_store as store, knowledge_verify as server
from vastarmorai_service_manager.materials_sync import knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial


@pytest.mark.parametrize("mode", ["restart", "single", "full"])
async def test_foreground_uses_the_same_supplemental_pixels(repo, service, monkeypatch, tmp_path, mode):
    pytest.importorskip("PySide6.QtPdf")
    runner, probe = service
    data = _pdf([_PAGE])
    fact = "柱图共有三根柱子"
    pictures = []

    async def answer(client, slot, fragment, context):
        if not fragment["image"]:
            assert fragment["text"] == "1"
            raise EmptyMaterial
        assert not fragment["text"]
        pictures.append(fragment["image"])
        return {**worker.understand.extract(fragment), "pending": [fact], "safety": "allowed", "summary": "图示说明"}

    async def independent(client, slot, *args, **kwargs):
        pictures.append(kwargs["image"])
        return json.dumps({"blocked": False, "facts": [fact]})

    monkeypatch.setattr(worker.understand, "understand", answer)
    monkeypatch.setattr(worker.evidence_review.vision_model, "deep_complete", independent)
    submit(runner.queue, data, "柱图.pdf")
    runner = await _resume(runner, probe, "")
    runner = await _resume(runner, probe, "A")
    runner = await _resume(runner, probe, "A")
    if mode != "restart":
        repo = _copy(repo, tmp_path, mode)
    row, = store.list_entries(repo)
    entry = store.entry(repo, row["id"])
    part, = entry["fragments"]
    assert part["automatic"] == [fact] and not part["text"] and entry["textOnly"] == {part["location"]: 1}
    assert store.original(repo, row["id"]) == (data, {})

    manager = verification.manager.__wrapped__(monkeypatch)
    manager.materials_sync.repository = repo
    manager.materials_sync.vision._resident = (1, 2, 3.0)
    permits = pixel_permissions.fixture(repo, repo.head().revision)
    monkeypatch.setattr(server.pixel_access, "current", lambda *_: permits)
    monkeypatch.setattr(server, "_authenticate", AsyncMock(return_value=verification.NAME))
    monkeypatch.setattr(server, "_active", lambda *a: True)
    server.model.complete.return_value = '{"selected":[0]}'
    serving = repo.snapshot().knowledge[row["id"]]
    payload = {"revision": repo.head().revision, "id": row["id"], "index": 0,
               "stamp": serving["stamp"], "facts": serving["fragments"][0]["factRefs"],
               "deadline": time.monotonic() + server.BUDGET, "query": "柱图有几根柱子"}
    app = Starlette(routes=[server.verification_route(manager)])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://unit") as client:
        response = await client.post(server.VERIFY_PATH, json=payload)
    assert response.status_code == 200 and response.json() == {"selected": [0]}
    server.model.complete.assert_awaited_once()
    _, _, prompt, image = server.model.complete.await_args.args
    assert pictures == [image, image] and image
    assert json.loads(prompt.rsplit("\n", 1)[1])["原文"] == ""
    with pytest.raises(ValueError):
        server._prepare(repo, {**payload, "index": 1})
    with pytest.raises(catalog.StaleRevision):
        server._prepare(repo, {**payload, "revision": "old"})

    # Repeat with an intact pair stamp but no proof, an inconsistent layout or a different image.
    for field in ("textOnly", "skipLayout", "pixelDigest", "stamp", "restriction"):
        changed = deepcopy(entry)
        if field == "pixelDigest":
            changed["fragments"][0][field] = "f" * 64
        elif field == "restriction":
            changed[field] = "已撤下"
        else:
            del changed[field]
        if field != "stamp":
            changed["stamp"] = database.pair_stamp(
                {k: v for k, v in changed.items() if k not in ("version", "revision", "restriction")})
        with monkeypatch.context() as patch:
            patch.setattr(store, "entry", lambda *a, **kw: changed)
            with pytest.raises(ValueError):
                server._prepare(repo, payload, permits=permits)
    for original in ((data + b"\n", {}), (data, {"extra.png": image})):
        with monkeypatch.context() as patch:
            patch.setattr(store, "original", lambda *a, **kw: original)
            with pytest.raises(ValueError):
                server._prepare(repo, payload, permits=permits)
