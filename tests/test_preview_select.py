"""Only approved statements and the question reach foreground SmartXH image selection."""

import asyncio
import json
import time
from unittest.mock import Mock, call

import pytest

from tests.fixtures.manual_verification import NAME, channel, manager
from vastarmorai_mcp_materials import knowledge_verify as client
from vastarmorai_service_manager.materials_sync import knowledge_verify as server, preview_refs


_REFS = ["c" * 32, "d" * 32]
_QUESTION = "Which image shows a circle to the left of the square?"
_LINES = ["方形位于圆形的左侧", "圆形位于方形的左侧"]


@pytest.fixture
def select(manager, channel, monkeypatch):
    scheduler = manager.materials_sync
    scheduler.intake = object()
    scheduler.vision.identities = {"visual": "private-fingerprint"}
    scheduler.vision.current = lambda purpose: purpose == "public_review"
    scheduler.vision._resident = server.model.resident.return_value
    monkeypatch.setattr(preview_refs, "statements", Mock(return_value=_LINES))

    async def query(**overrides):
        payload = {"revision": "rev", "query": _QUESTION, "refs": _REFS,
                   "deadline": time.monotonic() + client.BUDGET} | overrides
        status, _, raw = await client.post(server.SELECT_PATH, client.encode(payload), time.monotonic() + 16, 1024)
        return status, json.loads(raw) if raw else None

    return query


async def test_select_uses_only_public_observations_and_returns_indices(select, manager, caplog):
    assert await select() == (200, {"selected": [1]})
    expected = call(manager.materials_sync.intake, NAME, "private-fingerprint", "rev", _REFS)
    assert preview_refs.statements.call_args_list == [expected, expected]
    request = server.model.complete.await_args
    connection, slot, prompt, image = request.args
    assert (connection, slot, image) == ("managed-model", 2, None)
    assert request.kwargs == {"max_tokens": 128, "json_object": True}
    _, arguments = prompt.rsplit("\n", 1)
    assert json.loads(arguments) == {"问题": _QUESTION, "候选": {"0": _LINES[0], "1": _LINES[1]}}
    assert all(value not in prompt for value in [*_REFS, NAME, "private-fingerprint"])
    assert all(value not in caplog.text for value in [*_REFS, *_LINES, _QUESTION])
    server.model.released.assert_awaited_once_with("managed-model", 2)
    for indices in ([], [1, 0]):
        server.model.complete.return_value = json.dumps({"selected": indices})
        assert await select() == (200, {"selected": indices})


async def test_reject_malformed_requests_before_reading_statements(select):
    for changes in ({"query": " "}, {"query": _REFS[0]}, {"query": "/private/path.png"},
                    {"refs": []}, {"refs": ["x"]}, {"refs": [_REFS[0]] * 2},
                    {"refs": [{"path": "/tmp/a.png"}]}, {"refs": [f"{i:032x}" for i in range(13)]},
                    {"deadline": time.monotonic() + 40}, {"deadline": time.monotonic() + 4},
                    {"candidates": ["user text"]}, {"image": "private.png"}):
        assert (await select(**changes))[0] == 400
    preview_refs.statements.assert_not_called()
    server.model.complete.assert_not_awaited()


async def test_decline_busy_stale_or_invalid_observations(select, manager):
    scheduler = manager.materials_sync
    assert scheduler.embedding.vision_allowed(reserve=True)
    try:
        assert await select() == (204, None)
    finally:
        scheduler.embedding.release_vision()
    assert await select(revision="old") == (204, None)
    scheduler.vision._resident = (1, 2, 4.0)
    assert await select() == (204, None)
    preview_refs.statements.assert_not_called()
    scheduler.vision._resident = server.model.resident.return_value
    for bad in ([_LINES[0]], [*_LINES, "多余描述"], [_LINES[0], _REFS[0]], [_LINES[0], "/private/image.png"],
                [_LINES[0], "甲" * 801]):
        preview_refs.statements.return_value = bad
        assert await select() == (204, None)
    server.model.complete.assert_not_awaited()


async def test_selection_rejects_free_text_unknown_indices_and_duplicate_keys(select):
    choices = ('{"selected":[2]}', '{"selected":[true]}', '{"selected":[-1]}', '图中是显卡',
               '{"selected":[0],"answer":"推测性能"}', '{"selected":[8],"selected":[0]}')
    for invalid in choices:
        server.model.complete.return_value = invalid
        assert await select() == (204, None)
    assert server.model.released.await_count == len(choices)


async def test_recheck_observations_and_model_after_selection(select, manager):
    for changed in (list(reversed(_LINES)), ValueError("withdrawn")):
        preview_refs.statements.side_effect = [_LINES, changed]
        assert await select() == (204, None)
    preview_refs.statements.side_effect = None

    async def switch(*_args, **_kwargs):
        manager.materials_sync.vision.identities["visual"] = "replaced"
        return '{"selected":[1]}'

    server.model.complete.side_effect = switch
    assert await select() == (204, None)
    assert server.model.released.await_count == 3


async def test_timeout_and_key_rotation_release_the_slot(select, manager):
    async def stalled(*_args, **_kwargs):
        await asyncio.sleep(10)

    server.model.complete.side_effect = stalled
    assert await select(deadline=time.monotonic() + 5.5) == (204, None)

    async def rotate(*_args, **_kwargs):
        server.issue_peer(manager, NAME)
        await asyncio.sleep(10)

    server.model.complete.side_effect = rotate
    async with asyncio.timeout(3):
        assert await select() == (204, None)
    assert server.model.released.await_count == 2
    assert await select() == (403, None)
