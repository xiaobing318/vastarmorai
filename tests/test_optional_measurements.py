"""A visual estimate is optional and never takes the place of a private summary."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import repo
from tests.fixtures.manual_worker import service, submit
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_review import _body, _prepare
from tests.fixtures.website_store import _MANUAL
from tests.fixtures.website_worker import worker
from vastarmorai_mcp_materials import database, fragment_scope, official_copies
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_store, knowledge_understand, official_understanding, reviews_cache, vision_model,
)
from vastarmorai_service_manager.materials_sync.knowledge_understand import understand as read_fragment
from vastarmorai_service_manager.materials_sync.repository import Repository


_SUMMARY = "合成支架示意与固定步骤"
_READING = dict(subject="KESTREL", metric="流量", value="37", unit="L/min")


@pytest.mark.parametrize("fixture", ["service", "worker"], ids=["manual", "official"])
@pytest.mark.parametrize("response,safety,reading", [
    pytest.param({"blocked": False}, "allowed", False, id="no-facts"),
    pytest.param({"blocked": False, "facts": [{}]}, "allowed", False, id="empty-reading"),
    pytest.param({"blocked": False, "facts": [dict(_READING, value=[])]}, "allowed", False, id="bad-value"),
    pytest.param({"blocked": False, "facts": [_READING]}, "allowed", True, id="missing-condition"),
    pytest.param({}, "unknown", False, id="summary-only"),
    pytest.param({"facts": [_READING]}, "unknown", True, id="missing-permission"),
    pytest.param({"blocked": "false", "facts": [_READING]}, "unknown", True, id="invalid-permission"),
    pytest.param({"blocked": True, "facts": [_READING]}, "blocked", True, id="denied"),
])
async def test_optional_measurements_and_private_summary(request, repo, monkeypatch, fixture, response, safety, reading):
    engine, probe = request.getfixturevalue(fixture)
    official = fixture == "worker"
    name, data = "chart.png", _picture()
    digest = sha256(data).hexdigest()
    calls = Counter()

    async def respond(client, slot, prompt, image=None, **options):
        if "noInformation" in prompt:
            if not image:
                assert official
                return json.dumps(dict(summary="对照资料", blocked=False))
            calls["read"] += 1
            return json.dumps(dict(response, summary=_SUMMARY), ensure_ascii=False)
        assert image and _SUMMARY not in prompt and _READING["subject"] not in prompt
        calls["blind"] += 1
        return json.dumps(dict(blocked=False, facts=[]))

    # Retain fixture scheduling and publication, exercise the actual interpretation and review.
    monkeypatch.setattr(knowledge_understand, "understand", read_fragment)
    monkeypatch.setattr(vision_model, "deep_complete", respond)
    if official:
        url = ORIGIN + "/static/upload/" + name
        page = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                               "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                               asset_urls=(url,), source_only=True)
        _prepare(repo, [page], data)
        official_understanding.request(engine.scheduler, repo.head().revision)
    else:
        batch = submit(engine.queue, data, name)
    for _ in range(10):
        if not await engine.step(probe):
            break
    else:
        pytest.fail("受控资料处理未完成")
    # Both ingestion paths retain the private proposal without dispatching a held frame again.
    requested = reading and safety == "allowed"
    assert calls["read"] == 1 and calls["blind"] == int(requested)
    assert repo.head().pending is None
    reopened = Repository(repo.path)
    snapshot = reopened.snapshot()
    if official:
        source = reopened.sources()[_MANUAL]
        pair = source["understanding"]
        with database.reader(reopened.path) as db:
            assert reviews_cache.original(db, digest) == data
            links = database.link_digests(db, snapshot.head.active, _MANUAL)
        assert links == {url: digest}
        raw = snapshot.documents[_MANUAL]
        assert official_copies.current(_MANUAL, raw, source, links, private=True) == pair
        assert not official_copies.current(_MANUAL, raw, source, links)
        assert _MANUAL not in snapshot.official and not _body(reopened, _MANUAL)
        projection = fragment_scope.serving_copy(pair, official=True)
    else:
        assert engine.queue.batch_status(batch)[0]["status"] == "completed"
        owner, = snapshot.knowledge
        assert knowledge_store.original(reopened, owner) == (data, {})
        pair = knowledge_store.entry(reopened, owner)
        assert pair["digest"] == digest
        projection = snapshot.knowledge[owner]

    assert pair["state"] == "ready" and not pair.get("skipped")
    part, = pair["fragments"]
    assert part["summary"] == _SUMMARY and part["safety"] == safety
    assert bool(part.get("pending")) == reading and not part.get("automatic")
    if safety != "allowed":
        assert not part.get("proofs") and not part.get("witnesses")
    projected, = projection["fragments"]
    assert projected["safety"] == safety and projected["location"] == part["location"]
    assert not projected.get("facts") and not projected.get("approved")
    if safety == "allowed":
        assert pair["overview"]
        assert _SUMMARY not in str(projection) and not projection.get("overview")
        assert not any(projected.get(k) for k in ("summary", "pending", "observations", "records"))
    else:
        assert not pair.get("overview") and not projection.get("overview")
        assert not any(projected.get(k) for k in ("summary", "text", "records", "observations", "automatic", "pending"))
        with pytest.raises(ValueError):
            fragment_scope.checked_part(projection, 0)
