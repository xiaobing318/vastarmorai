"""Cutovers and restrictions while the optional preview service is responding."""

import json

from mcp.server.fastmcp.exceptions import ToolError
import pytest

from tests.test_knowledge_search import CONFIG
from tests.test_knowledge_store import _KEY, _OTHER, _PATH, _publish, _request, _withdraw, repo
from tests.test_preview_selection_loopback import _image, _LEFT, _SHARED
from vastarmorai_mcp_materials import knowledge, knowledge_verify as channel, preview_candidates, preview_client
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp


_OLD = "海马计划的标准压力为42千帕"
_NEW = "海马计划的标准压力为68千帕"
_REF = "e" * 32


def _text(repo, fact):
    item = _request(repo, data=fact.encode(), fact=fact)
    item.update(name="conditions.txt", related={})
    item["fragments"][0].update(location="正文", text=fact, facts=[fact], pending=[])
    return item


@pytest.fixture
def reader(repo, monkeypatch):
    _publish(repo, _text(repo, _OLD), _image(repo, _OTHER, _LEFT))
    monkeypatch.setattr(channel, "_peer", {"port": 12345})
    return create_mcp(load_server_config(CONFIG, database=repo.path))


@pytest.mark.parametrize("event", ["normal", "register_timeout", "select_timeout", "restrict", "withdraw", "replace"])
async def test_final_publication_covers_text_and_selected_image(reader, repo, monkeypatch, event):
    mcp, _ = reader
    initial = repo.head()
    calls = []

    async def post(path, body, deadline, limit):
        calls.append(path.rsplit("/", 1)[1])
        if path.endswith("/register"):
            if event == "register_timeout":
                raise TimeoutError
            batch = json.loads(body)["candidates"]
            pos, = [i for i, c in enumerate(batch) if "visual" in c["proof"]]
            data = {"items": [{"kind": "image", "ref": _REF, "source": "knowledge", "caption": _SHARED,
                               "observation": pos, "statement": f"{_SHARED}。{_LEFT}"}]}
        else:
            if event == "select_timeout":
                raise TimeoutError
            if event == "restrict":
                repo.restrict({_PATH: "正文待核对"})
            elif event == "withdraw":
                _withdraw(repo)
            elif event == "replace":
                _publish(repo, _text(repo, _NEW))
            data = {"selected": [0]}
        return 200, "application/json", channel.encode(data)

    monkeypatch.setattr(channel, "post", post)
    reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "海马计划"})
    assert calls == (["register"] if event == "register_timeout" else ["register", "select"])
    latest = repo.head()
    result = reply.structuredContent
    assert json.loads(reply.content[0].text) == result
    assert (result["materialsVersion"], result["materialsEpoch"]) == (latest.active, latest.epoch)
    if event == "normal":
        assert _OLD in reply.content[0].text and _LEFT in reply.content[0].text
        assert reply.meta["vastarmorai/previews"]["items"][0]["ref"] == _REF
        return
    assert not reply.meta and _LEFT not in reply.model_dump_json() and _REF not in reply.model_dump_json()
    if event.endswith("_timeout"):
        assert result["results"] == [{"content": _OLD}]
    elif event == "replace":
        assert latest.active != initial.active and result["results"] == [{"content": _NEW}]
    else:
        if event == "restrict":
            assert initial.active == latest.active and initial.epoch < latest.epoch
        assert not result["results"] and _OLD not in reply.model_dump_json()


async def test_withdrawal_after_registration_preserves_official_safe_answer(repo, monkeypatch):
    monkeypatch.setattr(channel, "_peer", {"port": 12345})
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))

    async def register(index, head, result, *args, **kwargs):
        assert "AH-TEST" in result["results"][0]["content"]
        repo.restrict({_KEY: "官网已撤下"})
        return {"vastarmorai/previews": {"version": 1, "items": [{"ref": _REF}]}}

    monkeypatch.setattr(preview_client, "register", register)
    reply = await mcp.call_tool("get_products_info", {"query": "样例"})
    result = reply.structuredContent
    assert not reply.meta and "AH-TEST" not in reply.model_dump_json()
    assert result["materialsEpoch"] == repo.head().epoch and result["responseMode"] == "source_unverified"
    assert reply.content[0].text.endswith("SAFE_ANSWER:\n" + result["safeAnswer"])


@pytest.mark.parametrize("event", ["replace", "withdraw", "restrict", "repeat", "failure"])
@pytest.mark.parametrize("preview", [True, False])
async def test_revision_changes_inside_knowledge_search(reader, repo, monkeypatch, event, preview):
    mcp, _ = reader
    initial = repo.head()
    search = knowledge.search
    attempts = []

    def changing(*args):
        result = search(*args)
        attempts.append(preview_candidates.enabled())
        if len(attempts) == 1:
            assert result["results"] == [{"content": _OLD}]
            if event == "replace":
                _publish(repo, _text(repo, _NEW))
            elif event == "withdraw":
                _withdraw(repo)
            else:
                repo.restrict({_PATH: "正文待复核"})
                if event == "failure":
                    raise RuntimeError("资料已经变化，请重新查询")
        elif event == "repeat":
            repo.restrict({_KEY: "官网待复核"})
        return result

    async def unexpected(*args, **kwargs):
        pytest.fail("Discarded candidates must never be registered")

    monkeypatch.setattr(knowledge, "search", changing)
    monkeypatch.setattr(channel, "configured", lambda: preview)
    monkeypatch.setattr(preview_client, "register", unexpected)
    query = {"query": "海马计划"}
    if event in {"failure", "repeat"}:
        message = "录入资料暂不可用" if event == "failure" else "资料已变化"
        with pytest.raises(ToolError, match=message) as error:
            await mcp.call_tool(KNOWLEDGE_TOOL, query)
        assert attempts == ([preview] if event == "failure" else [preview, False])
        assert _OLD not in str(error.value)
        return
    reply = await mcp.call_tool(KNOWLEDGE_TOOL, query)
    assert attempts == [preview, False]
    assert not reply.meta and _OLD not in reply.model_dump_json()
    latest = repo.head()
    if event == "restrict":
        assert latest.active == initial.active and latest.epoch > initial.epoch
    result = reply.structuredContent
    assert (result["materialsVersion"], result["materialsEpoch"]) == (latest.active, latest.epoch)
    assert result["results"] == ([{"content": _NEW}] if event == "replace" else [])
    assert json.loads(reply.content[0].text) == result


async def test_second_change_aborts_without_returning_stale_text(reader, repo, monkeypatch):
    mcp, index = reader
    search = index.search_knowledge
    attempts = []

    def changing(query, limit):
        result = search(query, limit)
        attempts.append(result["materialsEpoch"])
        repo.restrict({_KEY: f"重新核验{len(attempts)}"})
        return result

    monkeypatch.setattr(index, "search_knowledge", changing)
    with pytest.raises(ToolError, match="资料已变化") as error:
        await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "海马计划"})
    assert len(attempts) == 2 and attempts[1] > attempts[0]
    assert _OLD not in str(error.value)
