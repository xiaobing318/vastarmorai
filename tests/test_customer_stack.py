"""End-to-end customer regressions. No production endpoint or model is used."""
from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager

import pytest

from tests import customer_stack
from tests.customer_stack import CASES, check_turn, connect, deployment, main


async def test_customer_tool_loop():
    with deployment(model_paths=None) as gateway:
        async with connect(gateway, "customer-qa") as chat:
            async def ask(question, tool, *, history=None):
                trace = {"user": question, "steps": []}
                await chat.turn(history if history is not None else [], trace)
                assert check_turn(trace, offline=False) is None
                step, = trace["steps"]
                function = step["call"]["function"]
                assert function["name"] == tool
                assert json.loads(function["arguments"])["query"] == step["result"]["query"]
                if step["result"]["results"]:
                    assert step["result"]["results"][0]["sourceUrl"] in trace["answer"]
                return trace

            support = "get_service_support_info"
            products = "get_products_info"
            repair = await ask("RX 9070 XT 怎么送修", support)
            assert "个人送保流程" in repair["answer"] and "VARMARecord_edit" in repair["answer"]
            dock = await ask("VST3D01 质保多久", support)
            assert "扩展坞" in dock["answer"] and "三年" not in dock["answer"]
            comparison = await ask("RX 9070 XT 与 RX 9999 XT 对比", products)
            assert "9999" in comparison["answer"] and "no_results" in comparison["answer"]
            history = []
            board = await ask("AH-9060XTLP16TSSB3N 规格", products, history=history)
            assert "RX 9060 XT LP" in board["answer"]
            power = await ask("这张卡要多大电源？", products, history=history)
            assert "RX 9060 XT LP" in power["steps"][0]["result"]["query"]
            assert "550W" in power["answer"] and "8 pin x 1" in power["answer"]
            news = await ask("最新发布了哪些显卡", "get_social_media_info")
            assert "2025-02-14" in news["answer"]
            driver = await ask("RX 9060 XT LP Win11 64 驱动", support)
            assert "AH-9060XTLP16TSSB3N" in driver["answer"] and "https://www.amd.com/" in driver["answer"]
            question = next(case.first for case in CASES if len(case.first) > 4096)
            guide = await ask(question, support)
            assert "RX 9060 XT LP" in guide["steps"][0]["result"]["query"]
            assert "输入源" in guide["answer"]


async def test_routing_probe_exposes_both_catalogs_without_external_requests(monkeypatch, capsys):
    with deployment(model_paths=None, web_tools=True) as gateway:
        # The fake peer selects web tools only after the actual local lookup or when it is unavailable.
        original = customer_stack.httpx.AsyncClient.post

        async def post(client, url, **kwargs):
            if url != "/v1/chat/completions":
                return await original(client, url, **kwargs)
            body = kwargs["json"]
            tools = {tool["function"]["name"]: tool["function"]["description"] for tool in body["tools"]}
            assert "资料服务不可用" in tools["web_search"]
            if "get_products_info" in tools and body["messages"][-1]["role"] == "user":
                return await original(client, url, **kwargs)
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"route-{n}", "type": "function",
                "function": {"name": "web_search", "arguments": '{"query":"瀚铠 RX 9999 XT"}'},
            } for n in range(1 if "get_products_info" in tools else 2)]}
            return customer_stack.httpx.Response(
                200, json={"choices": [{"message": message, "finish_reason": "stop"}]},
                request=customer_stack.httpx.Request("POST", client.base_url),
            )

        monkeypatch.setattr(customer_stack.httpx.AsyncClient, "post", post)
        assert await customer_stack.audit_routing(gateway, "customer-qa") == 0
    samples = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert [s["materialsAvailable"] for s in samples] == [True, False]
    assert [s.get("selected") for s in samples] == [["web_search"], ["web_search"] * 2]
    assert samples[0]["steps"][0]["result"]["status"] == "no_results"
    assert all("result" not in step for step in samples[1]["steps"])


def test_real_mode_has_no_simulation_fallback(monkeypatch, capsys):
    assert len(CASES) == 15 and sum(case.offline for case in CASES) == 1
    monkeypatch.setattr(sys, "argv", ["customer_stack", "--llama-install", __file__, "--models-root", __file__])
    with pytest.raises(SystemExit) as outcome:
        main()
    assert outcome.value.code == 2 and "SmartXH 未验证" in capsys.readouterr().err


def test_long_prompt_keeps_model_and_symptom_unless_tools_are_withheld():
    trace = {"user": next(case.first for case in CASES if len(case.first) > 4096), "steps": []}
    assert check_turn(trace, offline=True) is None
    assert check_turn(trace, offline=False)
    for query in ("RX 9060 XT LP", "开机无信号", "RX 9060 XT 无信号"):
        trace["steps"] = [{"call": {"function": {"arguments": json.dumps({"query": query})}}}]
        assert check_turn(trace, offline=False)


def test_long_prompt_can_list_the_catalog_before_searching():
    question = next(case.first for case in CASES if len(case.first) > 4096)
    trace = {"user": question, "steps": [{"call": {"function": {"arguments": "{}"}}}]}
    assert check_turn(trace, offline=False) == "压缩长问题时遗漏显卡型号或无显示现象"
    query = json.dumps({"query": "RX 9060 XT LP 开机无信号"})
    trace["steps"].append({"call": {"function": {"arguments": query}}})
    assert check_turn(trace, offline=False) is None


@pytest.mark.parametrize("arguments", ["null", "[]", "false", "42", '"query"'])
async def test_audit_isolates_conversations_and_reports_incomplete_turns(monkeypatch, capsys, arguments):
    active = peak = 0

    class Example:
        async def turn(self, messages, trace, *, offline):
            await asyncio.sleep(0)
            if trace["user"] == "bad":
                customer_stack.tool_arguments({"arguments": arguments})
            if messages:
                assert messages == [trace["user"].removesuffix("-2")]
            messages.append(trace["user"])
            trace.update(answer="reply", steps=[{"result": {}}])

    @asynccontextmanager
    async def local_connection(*_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            yield Example()
        finally:
            active -= 1

    monkeypatch.setattr(customer_stack, "connect", local_connection)
    monkeypatch.setattr(customer_stack, "CASES", [
        customer_stack.Case(name, name + "-2", "test") for name in ("bad", "a", "b")
    ])
    assert await customer_stack.audit("local", concurrency=2) == 1
    traces = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert peak == 2 and active == 0
    bad = next(item for item in traces if item["user"] == "bad")
    assert bad["incomplete"] and "JSON object" in bad["error"]
    assert {item["user"]: item["status"] for item in traces} == {
        "bad": "FAILED", "a": "NEEDS_REVIEW", "a-2": "NEEDS_REVIEW", "b": "NEEDS_REVIEW", "b-2": "NEEDS_REVIEW",
    }
