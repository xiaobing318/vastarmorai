"""Offline checks for managed knowledge retrieval and public answer boundaries."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from tests.evidence_fixtures import accepted, reviewed
from vastarmorai_mcp_materials import database, knowledge
from vastarmorai_mcp_materials.config import MaterialSettings, load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, TOOL_CATEGORIES, create_mcp
from vastarmorai_service_manager.config import gateway_configuration
from vastarmorai_service_manager.gateway_generation import grounded_chat
from vastarmorai_service_manager.materials_sync import knowledge_store
from vastarmorai_service_manager.materials_sync.repository import Repository


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
SETTINGS = MaterialSettings(Path("."), 5, 10, 6000, 24000)
HEAD = database.Head(2, 1, None, 5, "0" * 32)


def _record(cards=2, median=143.1, **changes):
    return {"source": "A1", "model": "Qwen4-35B-A3B", "quantization": "Q6_K", "gpu": "Radeon AI PRO R9700",
            "mode": "native", "split": "", "channel": "batched", "category": "", "metric": "total_tps",
            "pp": 2048, "tg": 128, "ctx": 98304, "concurrency": 8, "sample_count": 1, "rounds": 1,
            "minimum": median, "median": median, "maximum": median, "cards": cards, **changes}


def _entry(facts=(), *, dataset="本机", records=(), **part):
    return reviewed({"dataset": dataset, "name": "private.pdf", "overview": "未核实概述", "fragments": [
        {"facts": list(facts), "records": list(records), "visual": True, "location": "第一页", **part},
    ]})


def _search(items, query, *, settings=SETTINGS, limit=5):
    result = knowledge.search(settings, HEAD, items, query, limit)
    return "\n".join(row["content"] for row in result["results"])


@pytest.mark.parametrize("address", [
    "support+test@host.example", "工位@例子.公司", "a@xn--fsqu00a.xn--55qx5d",
    "服务＠示例。公司", "office＠ＥＸＡＭＰＬＥ．ＣＯＭ", "service @ host . test",
    "demo@उदाहरण.भारत", "sales=＠示例。公司", "help!@例子.公司", "1920x1080@60Hz.example",
    "1080p@60Hz示例.公司", "1080p@60Hz例子。公司",
    "1080p@60Hz。公司", "1080p@60Hz",
])
def test_no_email_addresses_in_manual_results_or_previews(address):
    private = "晨曦联系方式 " + address
    public = "晨曦供电要求为直流电"
    assert not knowledge._public(private)
    assert not knowledge._public("1080p@60Hz。公司")
    assert knowledge._public("显示设置 1920×1080 @ 60 Hz")
    assert knowledge._public("1920×1080@59.94Hz")
    assert knowledge._public("晨曦显卡支持 1920×1080@60Hz。需开启同步。")
    assert knowledge._public("4K@120Hz，1080p@60Hz")
    assert not knowledge._public("1920×1080@60Hz。联系方式 " + address)
    from vastarmorai_mcp_materials import knowledge_previews

    assert ("entry", 0) in knowledge_previews.blocked({"entry": _entry([private])})
    result = _search({"entry": _entry([private, public])}, "晨曦")
    assert public in result and address not in result and "联系方式" not in result


@pytest.mark.parametrize("separator", ["。", "。  ", "。\n", " 。", ". ", "． ", "  . "])
def test_address_cannot_become_a_display_rate_after_passage_splitting(separator):
    from vastarmorai_mcp_materials import knowledge_previews
    from vastarmorai_service_manager.materials_sync import knowledge_understand

    part = knowledge_understand.extract({"location": "正文", "text": f"晨曦 1080p@60Hz{separator}公司"})
    entries = {"entry": accepted(_entry(**part))}
    assert ("entry", 0) in knowledge_previews.blocked(entries)
    assert not _search(entries, "晨曦")


def test_measurement_preserves_precision_and_guides_the_answer():
    query = "R9700 双卡和三卡运行 Qwen4-35B-A3B Q6_K，输入 2048、生成 128、上下文 98304、并发 8 时的批量总吞吐量分别是多少？"
    rows = [_record(2, 1737.015747), _record(3, 1698.837158)]
    reply = knowledge.search(SETTINGS, HEAD, {"chart": _entry(records=rows)}, query, 5)
    assert "全部小数位" in reply["answerGuidance"]
    assert "同一读数只列一次" in reply["answerGuidance"]
    assert "明确记载的限制" in reply["answerGuidance"]
    content = reply["results"][0]["content"]
    assert "1737.015747 tokens/s" in content and "1698.837158 tokens/s" in content
    assert "全部小数位" not in knowledge.search(SETTINGS, HEAD, {}, query, 5)["answerGuidance"]


def test_single_measurement_does_not_establish_variation_or_cause():
    query = "R9700 双卡和三卡的批量吞吐量为什么有差异"
    data = {"chart": _entry(records=[_record(), _record(3, 142.8)])}
    reply = knowledge.search(SETTINGS, HEAD, data, query, 5)
    assert "原因无法确定" in reply["answerGuidance"]
    content = reply["results"][0]["content"]
    assert "无法判断差异成因、正常波动范围" in content and "143.1" in content and "142.8" in content
    data["chart"]["fragments"][0]["records"][1]["sample_count"] = 8
    reviewed(data["chart"])
    content = _search(data, query)
    assert "142.8" in content and "各组仅一轮" not in content
    assert "正常波动范围" not in _search({"chart": _entry(records=[_record(rounds=2)])}, query)
    assert "原因无法确定" not in knowledge.search(SETTINGS, HEAD, {}, query, 5)["answerGuidance"]


@pytest.mark.parametrize(("limit", "count"), [(256, 1), (400, 2)])
def test_sample_note_never_displaces_measurements_in_small_results(limit, count):
    data = {"chart": _entry(records=[_record(), _record(3, 142.8)])}
    settings = MaterialSettings(Path("."), 5, 10, limit, 24000)
    answer = _search(data, "R9700 双卡和三卡批量吞吐量", settings=settings)
    assert answer.count("中位数") >= count


def test_all_conditions_are_checked_before_merging_projections():
    a, b = _record(), _record(3, 141.8)
    data = {"a": _entry(records=[a, b]), "b": _entry(records=[a, b, _record(1, 0.37, pp=512)]),
            "c": _entry(["R9700 测试环境 Ubuntu"]), "d": _entry(["R9700 测试环境 Windows"], dataset="另一组")}
    overview = _search(data, "是否有 R9700 性能测试数据，详细解释说明一下")
    assert "3 条去重记录" in overview and "3 个硬件与模型组合" in overview
    assert "Ubuntu" in overview and "Windows" not in overview
    assert overview.count("143.1 tokens/s") == 1
    exact = _search(data, "R9700 双卡三卡 Qwen4-35B-A3B Q6_K 2048/128 ctx 98304 并发 8 批量吞吐量", limit=1)
    assert "143.1" in exact and "141.8" in exact and "0.37" not in exact and "缺少" not in exact
    for q in ("R9700 4 卡 并发8", "R9700 Q8_0 批量", "R9600D 总吞吐", "R9700 输入512 并发4", "H100 性能测试",
              "R9700 speed-bench throughput_8k", "R9700 Qwen5 总吞吐"):
        assert not _search(data, q), q
    data["conflict"] = _entry(records=[_record(3, 191.8)])
    assert not _search(data, "R9700 三卡 总吞吐")
    assert "143.1" in _search(data, "R9700 双卡 总吞吐")


def test_chart_entities_do_not_mask_ordinary_answers(monkeypatch):
    data = {"a": _entry(records=[_record()], summary="R9700 性能测试"),
            "b": _entry(["R9700 接口为 HDMI，质保 36 个月。", "电池测试结论为合格。"])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 0.99})
    for query, expected in (("R9700 质保多久", "36 个月"), ("R9700 接口类型", "HDMI"), ("电池测试结论", "合格")):
        answer = _search(data, query)
        assert expected in answer and "143.1" not in answer
        assert not _search({"a": data["a"]}, query)


def test_context_is_qualified_when_more_than_one_platform_is_in_the_dataset():
    data = {"a": _entry(records=[_record()]), "b": _entry(["R9700 测试环境 Ubuntu"])}
    query = "R9700 性能测试"
    assert "同一测试资料集" in _search(data, query)
    data["c"] = _entry(["R9700 测试环境 Windows"])
    answer = _search(data, query)
    assert "Ubuntu" in answer and "Windows" in answer and "无法确定" in answer
    assert "无法确定" in _search(data, "R9700 测试环境")
    data["b"] = _entry(["R9700 测试环境 Ubuntu\nR9700 测试环境 Windows"])
    del data["c"]
    assert "无法确定" in _search(data, query)


def test_record_verification_uses_one_eligible_fragment_and_only_matched_rows(monkeypatch):
    pair = [_record(), _record(3, 141.8)]
    data = {"a": _entry(records=[pair[0], _record(1, 190)]),
            "b": _entry(records=[*pair, _record(2, 8.5, pp=1024), _record(2, 15.8, pp=512)]),
            "c": _entry(records=[_record(2, 13.7, pp=512)]), "d": _entry(["R9700 测试环境 Ubuntu"])}
    query = "请核对原图 R9700 双卡和三卡总吞吐"
    calls = []

    def verify(settings, revision, entry, index, question, *, records):
        calls.append((entry, index, records))
        return [knowledge.metrics.describe(pair[1]), knowledge.metrics.describe(_record(1, 190))]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", verify)
    reply = _search(data, query)
    assert calls == [(database.serving_pair(data["b"]), 0, [0, 1, 2])]
    assert "未核实概述" not in str(calls)
    assert "141.8" in reply and "143.1" not in reply and "190" not in reply
    assert "无法判断差异成因、正常波动范围" in reply
    pair[1]["sample_count"] = 8
    reviewed(data["b"])
    reply = _search(data, query)
    assert "141.8" in reply and "各组仅一轮" not in reply
    pair[1]["sample_count"] = 1
    reviewed(data["b"])
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: [])
    assert not _search(data, query)
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, **kwargs: None)
    reply = _search(data, query)
    assert "141.8" in reply and "143.1" in reply and "15.8" not in reply


def test_verification_receipt_names_only_the_returned_result(monkeypatch):
    query = "核对原件 测试环境 操作系统"
    fact = "测试环境 操作系统 Ubuntu"
    items = {"a": _entry([fact]), "b": _entry(["测试环境 操作系统 Windows"])}
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: [fact])
    response = knowledge.search(SETTINGS, HEAD, items, query, 5)
    assert response["results"] == [{"content": fact}, {"content": "测试环境 操作系统 Windows"}]
    assert "本次原件核读仅确认第 1 项结果" in response["answerGuidance"]
    assert "画面观察" in response["answerGuidance"]
    assert "核读" not in knowledge.search(SETTINGS, HEAD, items, "测试环境 操作系统", 5)["answerGuidance"]

    # A missing reply preserves the original retrieval without a verification claim.
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: None)
    fallback = knowledge.search(SETTINGS, HEAD, items, query, 5)
    assert fallback["results"] == response["results"]
    assert "本次未取得可返回的原件核读确认" in fallback["answerGuidance"]
    # An empty selection must not pass the receipt to the following result.
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: [])
    empty = knowledge.search(SETTINGS, HEAD, items, query, 5)
    assert empty["results"] == response["results"][1:]
    assert "本次未取得可返回的原件核读确认" in empty["answerGuidance"]


def test_verification_header_is_not_a_measurement_when_the_reading_does_not_fit(monkeypatch):
    row = _record()
    data = {"a": _entry(records=[row])}
    query = "请核对原图 R9700 双卡总吞吐"
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: [knowledge.metrics.describe(row)])
    answer = knowledge.search(SETTINGS, HEAD, data, query, 5)
    assert "本次原件核读仅确认第 1 项结果" in answer["answerGuidance"]
    assert "143.1" in answer["results"][0]["content"]
    for key in ("total_character_limit", "per_result_character_limit"):
        trimmed = knowledge.search(replace(SETTINGS, **{key: 45}), HEAD, data, query, 5)
        assert trimmed["truncated"] and not trimmed["results"]
        assert "本次未取得可返回的原件核读确认" in trimmed["answerGuidance"]


@pytest.mark.parametrize("separator", ["\n", "，", "；"])
def test_qualified_rows_cannot_borrow_another_rows_mode_or_value(separator):
    mixed = separator.join(("A1 工位 BOOST 10 L/min", "B2 工位 ECO 99 L/min"))
    data = {"a": _entry([mixed])}
    assert not _search(data, "A1 工位在 ECO 档的流量是多少？")
    assert _search(data, "B2 工位在 ECO 档的流量是多少？") == "B2 工位 ECO 99 L/min"
    assert _search(data, "A1 工位在 BOOST 档的流量是多少？") == "A1 工位 BOOST 10 L/min"
    data = {"a": _entry(["A1 工位流量（L/min）\nECO 25\nBOOST 66\nB2 工位 ECO 99"])}
    focused = _search(data, "A1 工位在 ECO 档的流量是多少？")
    assert "25 L/min" in focused and "66" not in focused and "99" not in focused


def test_no_overlap_vector_match_and_allowed_original_verification(monkeypatch):
    data = {"a": _entry(["机箱内有两个风扇", "待机时停转"], summary="降温", text="散热"),
            "b": _entry(["R9700 适用于推理"])}
    for private in ("散热", "降温", "未核实概述"):
        assert not _search(data, private)
        assert "两个风扇" in _search({"a": _entry([private + "依靠两个风扇"])}, private)
    assert not _search(data, "气流")
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 0.9})
    assert "两个风扇" in _search(data, "气流")
    assert not _search(data, "R9800")
    calls = []

    def review(settings, revision, entry, index, query, *, facts):
        calls.append((revision, entry, index, facts))
        return ["机箱内有两个风扇", "新编的文字"]

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", review)
    assert _search(data, "复核原图中的气流") == "机箱内有两个风扇"
    assert calls == [(HEAD.revision, database.serving_pair(data["a"]), 0, [0, 1])]
    assert all(private not in str(calls) for private in ("散热", "降温", "未核实概述"))
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: None)
    assert "待机时停转" in _search(data, "复核原图中的气流")
    assert not _search(data, "气流", settings=replace(SETTINGS, total_character_limit=3))


@pytest.fixture
def managed():
    with TemporaryDirectory() as directory:
        path = Path(directory)
        seed = path / "seed"
        (seed / "Products").mkdir(parents=True)
        (seed / "Products/demo.md").write_text(
            '+++\ntitle = "测试产品"\nsection = "Products"\nsource_url = "https://example.test/product"\n'
            'source_status = "body_verified"\nverified_at = 2026-12-17\n'
            'transcription_status = "not_required"\n+++\n\n型号：AH-TST', encoding="utf8",
        )
        repo = Repository(path / "profile/materials.sqlite3")
        repo.initialize(seed)
        publisher = SimpleNamespace(capture=repo.head, publish=lambda _, parent, version, *args, **kwargs:
                                    repo.activate(version, parent))
        owner = "f" * 32
        private = ["private.pdf", "private.txt", "/tmp/私有", "D:\\报告", "https://test.test", owner, "a" * 64]
        item = _entry(["海马计划由技术团队发起", *private], summary="仅供检索，不可公开", pending=["推测的补充"])
        payload = b"fixture"
        item.update(id=owner, name="private.txt", digest=sha256(payload).hexdigest(), expected="", data=payload, model="test",
                    baseRevision=repo.head().revision)
        knowledge_store.publish(repo, publisher, [item], lambda: False)
        yield repo, publisher, private


async def test_managed_tool_is_partitioned_and_rechecks_epoch(managed, monkeypatch):
    repo, publisher, private = managed
    mcp, index = create_mcp(load_server_config(CONFIG, database=repo.path))
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert set(tools) == set(TOOL_CATEGORIES) | {KNOWLEDGE_TOOL}
    assert "核对原件" in tools[KNOWLEDGE_TOOL].inputSchema["properties"]["query"]["description"]
    assert "不声称已重新核读" in tools[KNOWLEDGE_TOOL].description
    reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "海马项目"})
    assert json.loads(reply.content[0].text) == reply.structuredContent
    assert reply.structuredContent["results"] == [{"content": "海马计划由技术团队发起"}]
    for value in [*private, "推测", "仅供检索", "第一页", "本机"]:
        assert value not in reply.model_dump_json()
    for category in TOOL_CATEGORIES.values():
        assert "海马" not in str(index.search(category, "技术"))
    owner, = repo.snapshot().knowledge

    def withdraw(*args, facts):
        knowledge_store.withdraw(repo, publisher, owner, repo.head().revision, lambda: False)
        return None

    monkeypatch.setattr(knowledge.knowledge_verify, "verify", withdraw)
    with pytest.raises(RuntimeError, match="变化"):
        index.search_knowledge("核对海马")
    assert not index.search_knowledge("海马")["results"]
    assert not repo.snapshot().knowledge


@pytest.mark.parametrize("question", (
    "Radeon AI PRO R9700 显卡双卡，Qwen4-35B-A3B Q6_K，输入2048 生成128 上下文98304 并发8，原生批量总吞吐的中位数？",
    "RX 7900 XTX 显卡两张 Gemma-3-12B，合计每秒多少 token？",
    "RX 9070 XT 上运行 Llama-3.2 总 TPS 多少",
    "瀚铠显卡跑 DeepSeek R1 预填充中位速度",
    "GLM-4 在双卡上每秒多少个词元",
    "RX 7900 XTX 双卡，模型 Q4_K_M，原生批量 total_tps",
    "R9700 显卡 Qwen3 Q5_K，生成128 上下文256 并发1 原生解码时显存占用是多少？",
    "R9700 显卡 Qwen3 输入 2K 生成 128 GPU 占用率",
    "R9700 显卡 Qwen3 输入 2K 生成 128 CPU 使用率",
    "R9700 显卡 Qwen3 输入 2K 生成 128 GPU 负载率",
    "LLAMA-3.1 pp512 tg128 latency",
    "我想跑 Qwen3，瀚铠显卡上解码速度是多少？",
    "请查 Radeon AI PRO R9700 双卡 Gemma3 的输出延迟",
))
def test_gateway_keeps_inference_readings_with_their_workload(question):
    _assert_first_knowledge_call(question)


@pytest.mark.parametrize("source", [
    "根据录入的实测数据", "请查录入的测试资料", "根据已录入的测试数据", "查看录入的基准测试记录",
    "按我录入的实测表格", "从录入的 实测图表中", "请只查本地录入的测试结果",
])
def test_explicit_test_source_requires_the_intake_tool_even_with_a_product_name(source):
    _assert_first_knowledge_call(f"{source}，单卡和双卡分别测过多少个模型？")
    _assert_first_knowledge_call(f"{source}，瀚铠 RX 7900 XTX 的模型覆盖情况如何？")


def _assert_first_knowledge_call(question):
    tools = [{"type": "function", "function": {"name": name}}
             for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL, "web_search"]]
    body = json.dumps({"tools": tools, "model": "SmartXH",
                       "messages": [{"role": "user", "content": question}]}).encode()
    request = json.loads(grounded_chat(body, 65536))
    assert request["tools"] == tools[-2:-1]
    assert request["tool_choice"] == "required"


@pytest.mark.parametrize("stage,reading", [
    ("原生批量", "总吞吐"), ("固定负载", "延迟"), ("MTP Off 固定负载", "输出吞吐"),
    ("SPEED-Bench throughput_2k", "输出延迟"), ("开启 MTP", "解码速度"), ("MTP On", "输出吞吐"),
    ("SPEED-Bench qualitative", "延迟"), ("MTP Off", "总吞吐"),
])
@pytest.mark.parametrize("join", [" ", "，", ", ", "，请问", "、", "模式下的", "模式", "时，"])
def test_workload_and_measurement_may_be_separated(stage, reading, join):
    settings = "输入2048 生成128 上下文98304 并发8"
    for conditions in (settings + " " + stage, stage + " " + settings):
        _assert_first_knowledge_call(
            f"Radeon AI PRO R9700 显卡双卡，Qwen4-35B-A3B Q6_K，{conditions}{join}{reading}的中位数是多少？"
        )


@pytest.mark.parametrize("join", ["，问一下", "情况下的", "测试，", "配置下的", "，请告诉我", "，这个组合的",
                                  "，帮我查一下", "，能告诉我它的", "，这个模式下的", "设置，麻烦查一下"])
def test_workload_readings_allow_polite_requests(join):
    _assert_first_knowledge_call(
        f"RX 7900 XTX 双卡 Llama Q4_K_M 输入1024 生成256 并发4 原生批量{join}总吞吐是多少？"
    )


def test_gateway_requeries_knowledge_independently_of_official_catalog():
    settings = gateway_configuration(ROOT / "vastarmorai.json")
    assert KNOWLEDGE_TOOL in settings["managedMcpServers"][0]["tools"]
    tools = [{"type": "function", "function": {"name": name}}
             for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL, "web_search"]]
    previous = [{"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": KNOWLEDGE_TOOL}}]},
                {"role": "tool", "tool_call_id": "old", "content": "作废内容"}]

    def select(question, *, offered=tools, history=()):
        body = json.dumps({"tools": offered, "model": "SmartXH",
                           "messages": [*history, {"role": "user", "content": question}]}).encode()
        return json.loads(grounded_chat(body, 65536))

    for text in ("R9700性能测试", "哪些模型适合高并发推理", "根据文档介绍一下"):
        assert select(text)["tools"] == tools[-2:-1]
        assert select(text, offered=tools[-2:])["tool_choice"] == "required"
    answer = select("双卡和三卡差距大吗", history=previous)
    assert answer["tools"] == tools[-2:-1] and "作废内容" not in str(answer)
    current = {"role": "tool", "tool_call_id": "new", "content": "当前应答"}
    messages = [*previous, {"role": "user", "content": "双卡和三卡差距大吗"}, current]
    body = json.dumps({"tools": tools, "model": "SmartXH", "messages": messages}).encode()
    answer = json.loads(grounded_chat(body, 65536))
    assert "作废内容" not in str(answer) and current == answer["messages"][-1]
    assert "每个读数只列一次" in answer["messages"][0]["content"]
    assert "资料预览由界面单独核验" in answer["messages"][0]["content"]
    assert "不能从工具文字判断有无图片" in answer["messages"][0]["content"]
    assert "简短引用说明书读数" in answer["messages"][0]["content"]
    visual = select("仅凭这幅图可以确定用途吗？", history=previous)
    assert visual["tools"] == tools[-2:-1] and "不得提前回答" in visual["messages"][0]["content"]
    assert "待推断的问题" in visual["messages"][0]["content"]
    direct = select("请查询录入的图片资料，两扇窗之间悬挂的物体是什么颜色？")
    assert "完整自然语言问句" in direct["messages"][0]["content"]
    website = select("请查询官网图片，两扇窗之间悬挂的物体是什么颜色？")
    assert website["tools"] == tools[:-2] and "完整自然语言问句" in website["messages"][0]["content"]
    assert "完整自然语言问句" not in select("查询后台录入的实测数据")["messages"][0]["content"]
    assert "tool_choice" not in select("这张图画得好吗？")
    assert select("瀚铠官网客服号码", history=previous)["tools"] == tools[:-2]
    assert select("根据官网资料查询瀚铠质保")["tools"] == tools[:-2]
    assert select("根据官网资料查询质保")["tools"] == tools[:-2]
    for bus in ("PCIe 5.0 ×16", "PCI Express 4.0 x8", "PCI-E 4.0 16x", "PCIe Gen5 x16", "显存总线"):
        for direction in ("单向", "双向", "理论单向", "双向峰值"):
            for context in ("", "准备跑 Qwen3，"):
                question = f"{context}瀚铠 RX 9070 XT 的 {bus} 的{direction}总吞吐量是多少？"
                assert select(question)["tools"] == tools[:-2]
    for text in ("瀚铠 RX 9070 XT 显卡视频解码支持哪些格式？", "官网上瀚铠显卡跑 Qwen3 的总 TPS？",
                 "瀚铠显卡的 PCIe 总吞吐", "想跑 Qwen3，瀚铠显卡的质保多长？"):
        assert select(text, history=previous)["tools"] == tools[:-2]
    for text in ("瀚铠 RX 7900 XTX 支持 AV1 硬件解码吗？", "瀚铠显卡的 PCIe 总吞吐是多少？",
                 "瀚铠显卡的 PCIe 总吞吐量是多少？", "瀚铠显卡的视频输出延迟会影响游戏吗？",
                 "瀚铠 RX 9070 XT 的 PCIe 5.0 ×16 总吞吐量是多少？", "瀚铠显卡 PCIe 4.0 x8 总吞吐量",
                 "瀚铠显卡支持哪些视频解码格式？", "瀚铠 RX 9070 XT 送修延迟了几天还有保修吗？",
                 "瀚铠显卡低延迟游戏设置怎么开？", "输入 2048 生成 128，我想问瀚铠客服热线"):
        for question in ("准备跑 Qwen3，" + text, "Qwen3 输入2048生成128，" + text, text + " 用于 Llama。"):
            assert select(question)["tools"] == tools[:-2]
    for text in ("请翻译 Qwen4 每秒多少令牌", "写一首关于 Qwen 模型解码速度的诗",
                 "翻译录入的实测数据", "根据录入的测试资料写一篇小说", "数据录入测试怎么做？", "数据录入测试结果如何",
                 "银行系统每秒 TPS 可以有多少", "解码视频时网络延迟大"):
        assert "tool_choice" not in select(text)
    assert "tool_choice" not in select("根据微软官网资料查询驱动")
    assert select("官网呢？", history=previous)["tools"] == tools[:-2]
    mixed = "对照官网资料和后台录入资料核对 R9700 参数与性能"
    assert select(mixed, history=previous)["tools"] == tools[:-2]
    assert select("对照官网资料与录入的实测数据")["tools"] == tools[:-2]
    turns = [*previous, {"role": "user", "content": mixed},
             {"role": "assistant", "tool_calls": [{"id": "web", "function": {"name": "get_products_info"}}]},
             {"role": "tool", "tool_call_id": "web", "content": "本轮官网结果"}]

    def next_step():
        body = json.dumps({"tools": tools, "model": "SmartXH", "messages": turns}).encode()
        return json.loads(grounded_chat(body, 65536))

    required = next_step()
    assert required["tools"] == tools[-2:-1] and required["tool_choice"] == "required"
    assert "本轮官网结果" in str(required) and "作废内容" not in str(required)
    turns.extend([{"role": "assistant", "tool_calls": [{"id": "local", "function": {"name": KNOWLEDGE_TOOL}}]},
                  {"role": "tool", "tool_call_id": "local", "content": "本轮录入结果"}])
    ready = next_step()
    assert ready["tools"] == tools and "tool_choice" not in ready
    assert "仅问录入读数且已完整作答时" in ready["messages"][0]["content"]
    assert "末尾列出已用的官网链接" in ready["messages"][0]["content"]
    assert "本轮官网结果" in str(ready) and "本轮录入结果" in str(ready)
    assert select("具体的性能测试呢？", history=turns)["tools"] == tools[-2:-1]
    assert select("给我写首诗").get("tool_choice") is None


@pytest.mark.parametrize("tool", ["get_products_info", "get_service_support_info", KNOWLEDGE_TOOL])
@pytest.mark.parametrize("question", [
    "仅凭这幅图能确认设备的型号、性能和实际用途吗？", "用途呢？", "它是做什么用的？", "那它是什么型号？",
    "请根据这张图片判断用途", "有什么用途？", "能确定用途吗", "仅凭外观能确认用途吗？", "What is it used for?",
])
def test_visual_followup_reloads_original_service_before_answer(tool, question):
    from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX

    tools = [{"type": "function", "function": {"name": name}} for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL]]

    def call(name, identifier):
        return {"role": "assistant", "tool_calls": [{"id": identifier, "function": {"name": name}}]}

    def route(history):
        request = {"tools": tools, "model": "SmartXH", "messages": history}
        return json.loads(grounded_chat(json.dumps(request).encode(), 65536))

    other = "get_service_support_info" if tool == KNOWLEDGE_TOOL else KNOWLEDGE_TOOL
    content = json.dumps({"results": [{"content": OBSERVATION_PREFIX + "旧标识"}]}, ensure_ascii=tool == KNOWLEDGE_TOOL)
    history = [{"role": "user", "content": "查资料"}, call(tool, "photo"),
               {"role": "tool", "tool_call_id": "photo", "content": [{"type": "text", "text": content}]},
               call(other, "extra"), {"role": "tool", "tool_call_id": "extra", "content": "先前无图结果"},
               {"role": "assistant", "content": "此处是画面说明"}]
    asked = [*history, {"role": "user", "content": question}]
    lookup = route(asked)
    assert [t["function"]["name"] for t in lookup["tools"]] == [tool]
    assert lookup["tool_choice"] == "required" and "不得提前回答" in lookup["messages"][0]["content"]
    answer = route([*asked, call(tool, "now"), {"role": "tool", "tool_call_id": "now", "content": "本轮结果"}])
    assert "tool_choice" not in answer and "本轮结果" in str(answer)
    assert answer["messages"][-3] == asked[-1]
    if "仅凭" in question:
        last = lookup["messages"][-1]
        assert last["role"] == "user" and last["content"].endswith(json.dumps(question, ensure_ascii=False))
        assert "多幅图分别描述" in last["content"] and "多幅图分别描述" not in str(answer)
        parts = [{"type": "text", "text": question}]
        assert route([*history, {"role": "user", "content": parts}])["messages"][-1] == last
    assert "禁止猜测" in answer["messages"][0]["content"] and "举例" in answer["messages"][0]["content"]
    for sent in (lookup, answer):
        assert sent["messages"][3]["content"] != history[2]["content"] and "先前无图结果" not in str(sent)
    new_topic = [*history, {"role": "user", "content": "说明如何在电脑上截图"}]
    assert "tool_choice" not in route(new_topic)
    intervening = [*new_topic, {"role": "assistant", "content": "已答"}]
    neutral = route([*intervening, {"role": "user", "content": "用途呢？"}])
    assert "tool_choice" not in neutral and "先前无图结果" not in str(neutral)
    assert "tool_choice" not in route([*intervening, {"role": "user", "content": "为什么电视剧的画面发黄？"}])
    older = route([*intervening, {"role": "user", "content": "前面那张图中的物体在什么位置？"}])
    assert older["tool_choice"] == "required" and [t["function"]["name"] for t in older["tools"]] == [tool]
    assert older["messages"][3]["content"] != history[2]["content"] and "先前无图结果" not in str(older)
    history[4]["content"] = content
    both = route([*history, {"role": "user", "content": "这两张图分别能看出什么用途？"}])
    assert both["tool_choice"] == "required" and {t["function"]["name"] for t in both["tools"]} == {tool, other}
    plural = {"role": "user", "content": "两幅图有没有相同的用途？"}
    comparison = route([*history, plural])
    assert comparison["tools"] == both["tools"]
    assert "分开描述每幅图" in comparison["messages"][0]["content"]
    assert "tool_choice" not in route([*intervening, plural])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("same_turn", [False, True])
@pytest.mark.parametrize("chart", [False, True])
def test_picture_followup_keeps_unmarked_chart_or_pdf_alongside_ordinary_photo(reverse, same_turn, chart):
    from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX

    tools = [{"type": "function", "function": {"name": name}} for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL]]
    official = "get_products_info"
    query = "这张图的吞吐量是多少？" if chart else "这张图的文档内容是什么？"
    if chart:
        result = knowledge.search(SETTINGS, HEAD, {"chart": _entry(records=[_record(), _record(3)])}, "R9700 的吞吐量", 5)
        assert result["results"]
    else:
        result = {"category": "Products", "results": [{"content": "PDF 证据"}]}

    def exchange(name, payload):
        return [{"role": "assistant", "tool_calls": [{"id": name, "function": {"name": name}}]},
                {"role": "tool", "tool_call_id": name, "content": json.dumps(payload, ensure_ascii=False)}]

    photo = exchange(official if chart else KNOWLEDGE_TOOL, {"results": [{"content": OBSERVATION_PREFIX + "旧观察"}]})
    other = exchange(KNOWLEDGE_TOOL if chart else official, result)
    first, last = (other, photo) if reverse else (photo, other)
    history = [{"role": "user", "content": "先查资料"}, *first]
    if not same_turn:
        history.append({"role": "user", "content": "再查其他资料"})
    messages = [*history, *last, {"role": "user", "content": query}]
    request = {"tools": tools, "model": "SmartXH", "messages": messages}
    lookup = json.loads(grounded_chat(json.dumps(request).encode(), 65536))
    assert lookup["tool_choice"] == "required"
    assert {t["function"]["name"] for t in lookup["tools"]} == {official, KNOWLEDGE_TOOL}
    assert all("重新查询" in m["content"] for m in lookup["messages"] if m["role"] == "tool")


@pytest.mark.parametrize("ext", ["txt", "md", "csv", "png", "jpg"])
def test_neighbor_hit_cannot_bypass_approval_subject_or_mode(monkeypatch, ext):
    from tests.test_knowledge_files import _picture
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
    from vastarmorai_service_manager.materials_sync.knowledge_understand import extract

    entries = {}
    for index, label in enumerate(("甲泵", "乙泵")):
        lines = [f"{label} ECO 流量 {11 + index} L/min", f"{label} BOOST 流量 {41 + index} L/min"]
        if ext in ("png", "jpg"):
            data = _picture(ext.upper(), width=30 + index)
        elif ext == "csv":
            data = ("工位,档位,流量\n" + "\n".join(row.replace(" 流量 ", ",").replace(" ", ",", 1)
                                               for row in lines)).encode()
        else:
            data = "\n".join(lines).encode()
        name = f"{index}.{ext}"
        raw, = iter_fragments(name, data)
        part = extract(raw)
        assert not part["facts"]
        if ext in ("png", "jpg"):
            assert not part["candidates"]
            part.update(pending=lines.copy(), candidates=lines, rows=[0, 0], summary="，".join(lines))
        entries[name] = {"dataset": "测试", "digest": sha256(data).hexdigest(), "fragments": [part]}

    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {(k, 0): 0.99 for k in entries})
    query = "甲泵在 ECO 档的流量是多少？"
    assert not _search(entries, query)
    for item in entries.values():
        accepted(item)
    result = _search(entries, query)
    assert "11 L/min" in result and "12 L/min" not in result and "41 L/min" not in result
    assert not _search(entries, "丙泵在 ECO 档的流量是多少？")


@pytest.mark.parametrize("name", ["甲泵", "板卡A", "Unit-12", "Rotor"])
@pytest.mark.parametrize("prefix", ["", "请问", "查询 "])
@pytest.mark.parametrize("mode", ["QUIET", "静音"])
def test_explicit_subject_before_mode_selects_only_that_subject(monkeypatch, name, prefix, mode):
    facts = [f"{name} {mode} 功耗 7 W", f"备用{name} {mode} 功耗 13 W",
             f"{name}二号 {mode} 功耗 15 W", f"另一台 {mode} 功耗 19 W", f"{name} 超静音 功耗 16 W"]
    entries = {"a": _entry(facts)}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 0.99})
    assert _search(entries, f"{prefix}{name}在 {mode} 模式下功耗是多少？") == facts[0]
    assert not _search(entries, f"{prefix}未登记在 {mode} 模式下功耗是多少？")
    assert "19 W" in _search(entries, f"请问在 {mode} 模式下功耗是多少？")


@pytest.mark.parametrize("price", ["3820 元/台", "47.5元／件", "单价,492,元/张", "包装（元 / 箱）"])
def test_retrieval_keeps_price_units_but_still_withholds_private_locations(price):
    approved = "星桥渠道含税价 " + price
    assert knowledge._public(approved)
    assert approved in _search({"entry": _entry([approved])}, "星桥渠道")
    for path in ("报价元/张", "元/台账", "元/件.pdf", "预案/元/箱", "元/箱/报价", "元/件-库存",
                 "万元/月份", "file:元/台", "元/张\\草稿", "元/台 资料/报价"):
        assert not knowledge._public(approved + " " + path)


def test_public_units_and_snapshot_verification(managed):
    for text in ("12.3 m/s", "1 L/min", "44 km/h", "流量（m³/h）", "1.5 GiB/s", "转速 2 t/s"):
        assert knowledge._public(text)
    for text in ("test.pdf", "D:/test.txt", "file:///tmp", "L/min.png", "/km/h", "a/b"):
        assert not knowledge._public(text)
    repo, _, _ = managed
    from vastarmorai_service_manager.materials_sync.schema import writer

    with writer(repo.path) as db:
        db.execute("UPDATE documents SET raw=raw||'changed' WHERE section='Knowledge'")
    with pytest.raises(ValueError, match="不一致"):
        repo.snapshot()


def test_conflicting_literal_measurements_do_not_block_other_conditions():
    original = "工作台低速实测流量 31 L/min。"
    repeated = "工作台低速实测流量 31.0 L/min。"
    other = "工作台高速实测流量 46 L/min。"
    rows = {"a": _entry([original, other]), "b": _entry([repeated])}
    assert not knowledge._conflicts(rows)
    rows["c"] = _entry(["工作台低速实测流量 24 L/min。"])
    answer = _search(rows, "工作台流量")
    assert "31" not in answer and "24" not in answer and "46" in answer


@pytest.mark.parametrize("table", [
    "工位\t模式\t流量(L/min)\t温度(℃)\nA1\tECO\t\t26\nA1\tBOOST\t52\t39",
    "A1=工位\tB1=模式\tC1=流量(L/min)\tD1=温度(℃)\nA2=A1\tB2=ECO\tD2=26\nA3=A1\tB3=BOOST\tC3=52\tD3=39",
])
def test_empty_or_omitted_cells_cannot_borrow_from_next_column(table, monkeypatch):
    data = {"a": _entry([table])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 1})
    assert not _search(data, "A1 工位 ECO 模式的流量")
    assert not _search(data, "A1 ECO 流量")
    assert "26 ℃" in _search(data, "A1 工位 ECO 模式的温度")
    assert "52 L/min" in _search(data, "A1 工位 BOOST 模式的流量")
    assert "39" not in _search(data, "A1 工位 BOOST 模式的流量")
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *args, facts: [table])
    assert "26" not in _search(data, "核对原件 A1 工位 BOOST 模式的流量")


@pytest.mark.parametrize("separator", ["\n", "，", "；"])
def test_metric_conditions_must_agree_within_one_row(separator):
    data = {"a": _entry([separator.join(["A1 工位 BOOST 延迟 10 ms", "B2 工位 ECO 延迟 99 ms"])])}
    assert not _search(data, "A1 工位 ECO 模式延迟是多少")
    assert _search(data, "A1 工位 BOOST 模式延迟是多少") == "A1 工位 BOOST 延迟 10 ms"
    data = {"a": _entry([separator.join(["R9700 双卡总吞吐 20 tokens/s", "R9600 三卡总吞吐 10 tokens/s"])])}
    assert not _search(data, "R9700 三卡总吞吐")
    assert _search(data, "R9700 双卡总吞吐") == "R9700 双卡总吞吐 20 tokens/s"
    data = {"a": _entry([separator.join(["R9700 双卡吞吐量 10", "R9700 三卡延迟 99 秒"])])}
    assert not _search(data, "R9700 双卡延迟")


def test_semantic_rank_applies_to_matching_chart_groups_before_result_limit(monkeypatch):
    data = {"a": _entry(dataset="甲", records=[_record()]),
            "b": _entry(dataset="乙", records=[_record(median=89)]),
            "c": _entry(dataset="丙", records=[_record(3, 123)])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                        lambda *args: {("a", 0): 0.72, ("b", 0): 0.95, ("c", 0): 1})
    assert "89 tokens/s" in _search(data, "R9700 双卡总吞吐", limit=1)


@pytest.mark.parametrize(("left", "right", "question"), [
    ("R9700 Q4_K 性能测试", "R9600 Q6_K 性能测试", "R9700 Q6_K 性能测试"),
    ("R9700 使用 GLM4", "R9600 使用 Qwen4", "R9700 使用 Qwen4 吗"),
    ("R9700 DeepSeek 测试 12 ms", "H100 Qwen4 测试 48 ms", "R9700 Qwen4 测试"),
    ("GLM4 Q4_K 性能测试", "Qwen4 Q6_K 性能测试", "GLM4 Q6_K 性能测试"),
])
def test_unnumbered_identifiers_cannot_be_combined_across_rows(left, right, question, monkeypatch):
    data = {"a": _entry([left + "\n" + right])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 1})
    assert not _search(data, question)
    assert _search(data, left) == left
    assert _search(data, right) == right


@pytest.mark.parametrize("table", [
    "显卡\t卡数\t并发\t总吞吐量(tokens/s)\nR9700\t2\t8\t300\nR9700\t3\t4\t24",
    "A1=显卡\tB1=卡数\tD1=并发\tE1=总吞吐量(tokens/s)\nA2=R9700\tB2=2\tD2=8\tE2=300\n"
    "A3=R9700\tB3=3\tD3=4\tE3=24",
])
def test_table_conditions_bind_column_names_before_filtering(table):
    data = {"a": _entry([table])}
    for query in ("R9700 双卡总吞吐", "R9700 并发8 总吞吐量", "R9700 双卡 并发8 总吞吐量"):
        answer = _search(data, query)
        assert "300 tokens/s" in answer and "24 tokens/s" not in answer
    assert not _search(data, "R9700 三卡 并发8 总吞吐量")
    assert not _search(data, "R9700 双卡 并发4 总吞吐量")


def test_platform_heading_is_retained_without_appending_other_hardware():
    data = {"a": _entry(["测试环境\n操作系统 Ubuntu\n显卡配置 处理器\nR9700 × 2 Ryzen\nH100 × 3 Xeon"])}
    answer = _search(data, "R9700 测试环境使用什么操作系统和处理器？")
    assert "Ubuntu" in answer and "Ryzen" in answer and "Xeon" not in answer


def test_abbreviated_labels_apply_to_all_chunks_and_collections(monkeypatch):
    head = "工位\t模式\t流量(L/min)\t温度(℃)\n"
    data = {"a": _entry([head + "A1\tECO\t\t26", head + "B2\tECO\t99\t20"]),
            "b": _entry([head + "A1\tBOOST\t31\t29"], dataset="另一组")}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score",
                        lambda *args: {("a", 0): 0.96, ("b", 0): 1.0})
    assert not _search(data, "A1 ECO 流量")
    assert not _search(data, "Z9 ECO 流量")
    assert "99 L/min" in _search(data, "B2 ECO 流量")
    assert "31 L/min" in _search(data, "A1 BOOST 流量")
    assert "26 ℃" in _search(data, "A1 ECO 温度")


def test_incidental_overview_word_does_not_publish_a_whole_technical_page():
    data = {"a": _entry(["Ubuntu 测试平台"])}
    data["a"]["overview"] = "不同设备之间的关系和趋势"
    assert not _search(data, "珊瑚礁生态恢复与海水酸化之间的关系")
    assert not _search(data, "不同设备")
    assert "Ubuntu" in _search(data, "测试平台")


@pytest.mark.parametrize("semantic", [0, 1])
def test_station_code_cannot_match_a_percentile_header_or_comment(monkeypatch, semantic):
    head = "工位\t模式\t流量(L/min)\tP95温度(℃)\t备注\n"
    data = {"a": _entry([head + "A1\tECO\t\t\t未采集"]),
            "b": _entry([head + "B2\tECO\t99\t26\tA1", head + "B2\tBOOST\t33\t40\tECO"])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("b", 0): semantic})
    for query in ("Z9 ECO P95温度", "A1 ECO 流量", "A1 工位 ECO 模式的流量", "Z9 工位 ECO 模式 P95温度"):
        assert not _search(data, query)
    assert "26 ℃" in _search(data, "B2 ECO P95温度")
    answer = _search(data, "B2 ECO 流量")
    assert "99 L/min" in answer and "33 L/min" not in answer


def test_unrelated_station_table_does_not_hide_device_rows():
    data = {"measures": _entry(["工位\t模式\t温度(℃)\nA1\tECO\t25"]),
            "hardware": _entry(["显卡\t接口\nR9700\tHDMI"])}
    assert "HDMI" in _search(data, "R9700 的接口")


@pytest.mark.parametrize(("title", "code"), [("型号", "MX1"), ("产品型号", "X100"), ("订单编号", "Z9")])
def test_station_codes_are_scoped_to_the_table_and_original_column(monkeypatch, title, code):
    data = {"a": _entry(["工位\t模式\t流量(L/min)\nB100\tECO\t\nB100\tBOOST\t33"]),
            "b": _entry([f"{title}\t金额\t备注\n{code}\t123\tB100\nX99\t388\t{code}"])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): 1, ("b", 0): 1})
    answer = _search(data, f"{code} 金额")
    assert "123" in answer and "388" not in answer and "33 L/min" not in answer
    assert not _search(data, "B100 ECO 流量")
    assert not _search(data, "B100 SLOW 流量")
    assert "33 L/min" in _search(data, "B100 BOOST 流量")
    assert not _search(data, "Z999 金额")


def test_chart_comparison_does_not_imply_verification_of_a_single_image(monkeypatch):
    data = {"chart": _entry(records=[_record(2, 1.23, metric="latency_s", channel="fixed")])}
    calls = []
    monkeypatch.setattr(knowledge.knowledge_verify, "verify", lambda *a, **kw: calls.append(kw) or [])
    assert "1.23 秒" in _search(data, "对比输出延迟的图表，单位为秒")
    assert not calls
    assert not _search(data, "核对原图 R9700 双卡延迟")
    assert calls == [{"records": [0]}]


@pytest.mark.parametrize("semantic", [0, 1])
def test_full_product_names_and_order_codes_match_on_the_requested_column(monkeypatch, semantic):
    data = {"a": _entry(["显卡型号\t接口\nRadeon AI PRO R9700\tHDMI\nRadeon AI PRO R9700D\tDP"])}
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): semantic})
    answer = _search(data, "R9700 的接口")
    assert "HDMI" in answer and "DP" not in answer
    assert not _search(data, "R9600 的接口")
    data["a"] = _entry(["模型型号\t量化\nQwen4-35B-A3B\tQ6_K\nGLM5\tQ8_0"])
    assert "Q6_K" in _search(data, "Qwen4 的量化")
    data["a"] = _entry(["订单编号\t产品型号\t金额\nZ9\tMX1\t50\nX12\tZ9\t80"])
    assert "50" in _search(data, "订单编号 Z9 金额") and "80" not in _search(data, "订单编号 Z9 金额")
    assert "80" in _search(data, "产品型号 Z9 金额") and "50" not in _search(data, "产品型号 Z9 金额")
    assert not _search(data, "订单编号 Z9 产品型号 Z9 金额")
    data["a"] = _entry(["订单编号\t金额\n1001\t50\n1002\t80\n01001\t90"])
    for query in ("1001 金额", "订单编号1001金额", "订单编号为 1001 的金额"):
        answer = _search(data, query)
        assert "1001" in answer and "50" in answer and "80" not in answer and "90" not in answer
    assert not _search(data, "1003 金额")
    assert "90" in _search(data, "01001 金额")


@pytest.mark.parametrize("semantic", [0, 1])
def test_table_filters_keep_the_requested_field_across_documents(monkeypatch, semantic):
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): semantic, ("b", 0): semantic})
    data = {"a": _entry(["订单编号\t金额\nZ9\t50"]), "b": _entry(["产品型号\t金额\nZ9\t80"])}
    assert _search(data, "订单编号 Z9 金额") == "订单编号 Z9\t金额 50"
    assert _search(data, "产品型号 Z9 金额") == "产品型号 Z9\t金额 80"
    assert not _search(data, "订单编号 Z9 产品型号 Z9 金额")
    assert not _search({"b": data["b"]}, "订单编号 Z9 金额")
    data = {"a": _entry(["订单编号\t延迟(秒)\n1001\t50\n01001\t80"])}
    assert "50 秒" in _search(data, "1001 延迟") and "80 秒" not in _search(data, "1001 延迟")
    assert not _search(data, "1002 延迟")
    data = {"a": _entry(["显卡型号\t接口\nRadeon RX 9070 XT\tHDMI\nRadeon RX 9070\tDP"])}
    for name in ("RX 9070 XT", "RX-9070-XT", "RX9070XT"):
        result = _search(data, f"{name} 的接口")
        assert "HDMI" in result and "DP" not in result
    result = _search(data, "RX 9070 的接口")
    assert "DP" in result and "HDMI" not in result


@pytest.mark.parametrize("semantic", [0, 1])
def test_device_spans_do_not_rewrite_order_or_station_codes(monkeypatch, semantic):
    monkeypatch.setattr(knowledge.knowledge_vectors, "score", lambda *args: {("a", 0): semantic, ("b", 0): semantic})
    for title in ("工位", "订单编号"):
        data = {"a": _entry([f"{title}\t金额\nA-100\t50\nA100\t80"])}
        for prefix in ("", title + " "):
            assert _search(data, f"{prefix}A-100 金额") == f"{title} A-100\t金额 50"
            assert _search(data, f"{prefix}A100 金额") == f"{title} A100\t金额 80"
    data = {"a": _entry(["产品型号\t接口\nRX9070XT\tDP"]), "b": _entry(["兼容型号\t接口\nRX9070XT\tHDMI"])}
    for name in ("RX 9070 XT", "RX-9070-XT", "RX9070XT"):
        assert _search(data, f"产品型号 {name} 接口") == "产品型号 RX9070XT\t接口 DP"
        assert _search(data, f"兼容型号 {name} 接口") == "兼容型号 RX9070XT\t接口 HDMI"
