"""Verify the gateway and MCP tool loop on isolated loopback listeners."""
from __future__ import annotations

import pytest

from tests.customer_stack import Chat, check_turn, connect, deployment, tool_arguments


async def test_customer_tool_loop():
    with deployment(model_paths=None) as gateway:
        async with connect(gateway, "tool-loop") as chat:
            chat.tools = [tool for tool in chat.tools if tool["function"]["name"] == "get_products_info"]
            history = []

            async def ask(text, query):
                trace = {"user": text, "steps": []}
                await chat.turn(history, trace)
                assert check_turn(trace, offline=False) is None
                step, = trace["steps"]
                call = step["call"]
                assert call["function"]["name"] == "get_products_info"
                assert tool_arguments(call["function"])["query"] == query == step["result"]["query"]
                user, assistant, tool, reply = history[-4:]
                assert user == {"role": "user", "content": text}
                assert assistant["tool_calls"] == [call]
                assert tool == {"role": "tool", "tool_call_id": call["id"], "content": step["text"]}
                assert reply["content"] == trace["answer"] == step["text"]
                return step

            # Both ends of a long input must survive transport. The next call
            # must retain the previous user turn and return only its own result.
            first = await ask("显卡" + " " * 4096 + "规格", "显卡 规格")
            assert first["result"]["results"]
            source = first["result"]["results"][0]["sourceUrl"]
            assert source and source in first["text"]
            second = await ask("接口", "显卡 规格 接口")
            assert len(history) == 8 and second["call"]["id"] != first["call"]["id"]


async def test_routing_probe_exposes_both_catalogs_without_external_requests(monkeypatch):
    async def unexpected_dispatch(*args, **kwargs):
        pytest.fail("A selection-only batch containing a web tool must not dispatch any call")

    with deployment(model_paths=None, web_tools=True) as gateway:
        async with connect(gateway, "tool-loop") as local, connect(gateway, "tool-loop", web=True) as web:
            monkeypatch.setattr(local.session, "call_tool", unexpected_dispatch)
            products, = [t for t in local.tools if t["function"]["name"] == "get_products_info"]
            search, = [t for t in web.tools if t["function"]["name"] == "web_search"]
            assert "资料服务不可用" in search["function"]["description"]
            for offered in ([products, search], [search]):
                chat = Chat(local.client, local.session, offered, local.model)
                trace = {"user": "目录", "steps": []}
                await chat.turn([], trace, selection_only=True)
                assert trace["selected"] == [t["function"]["name"] for t in offered]
                assert all("result" not in step for step in trace["steps"])


def test_turn_requires_calls_only_when_tools_are_enabled():
    trace = {"steps": []}
    assert check_turn(trace, offline=True) is None
    assert check_turn(trace, offline=False)
    trace["steps"].append({"call": {}})
    assert check_turn(trace, offline=True)
    assert check_turn(trace, offline=False) is None


@pytest.mark.parametrize("arguments", ["null", "[]", "false", "42", '"query"'])
def test_tool_arguments_must_be_an_object(arguments):
    with pytest.raises(ValueError, match="JSON object"):
        tool_arguments({"arguments": arguments})
