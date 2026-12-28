"""Distinguish an uploaded website file from a request to consult two sources."""

import json

import pytest

from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, TOOL_CATEGORIES
from vastarmorai_service_manager.gateway_generation import grounded_chat


_TOOLS = [{"type": "function", "function": {"name": name}}
          for name in [*TOOL_CATEGORIES, KNOWLEDGE_TOOL, "web_search"]]
_PRODUCT = "get_products_info"


def _request(text, *calls, **options):
    messages = [{"role": "user", "content": text}]
    for i, name in enumerate(calls):
        call = {"id": str(i), "function": {"name": name}}
        messages.extend([{"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": str(i), "content": f"本轮结果{i}"}])
    body = {"tools": _TOOLS, "model": "SmartXH", "messages": messages, "max_tokens": 3197, **options}
    raw = grounded_chat(json.dumps(body).encode(), 65536)
    if raw is None:
        return body
    reply = json.loads(raw)
    assert next(m for m in reply["messages"] if m["role"] == "user")["content"] == text
    return reply


@pytest.mark.parametrize("text", [
    "查已录入的官网产品参数表，AH-65XT4DSBR 尺寸是多少",
    "只查已录入的瀚铠官网表格，AH-55XH4SSNR 的基础频率是多少？",
    "只查后台录入的 VASTARMOR 官方网站参数表，AH-65XT4DSBR 的尺寸",
    "只查从官网下载并录入的官网参数表，AH-65XT4DSBR 的尺寸",
    "只查从官网下载后录入的官网表格，AH-55XH4SSNR 的基础频率",
    "只查从官网下载并录入的官方资料，AH-65XT4DSBR 的显卡尺寸是多少？",
    "只查自瀚鎧官网下载后录入的官网文件，AH-65XT4DSBR 的尺寸",
    "只查后台录入的官网参数表，不要从官网补充",
    "只查从瀚铠官网下载并录入后台的官网表格，AH-55XH4SSNR 的基础频率是多少？",
    "只查已录入的官网表格，不能再从 Vastarmor 官方网站补充",
    "只查后台录入的官网表格，AH-55XH4SSNR 的基础频率是多少？原表留空或用短横线表示缺项时，不能改用官网其他数值填补。",
    "只看从官网导入的表格，AH-65XT4DSBR 尺寸是多少",
    "请核对从官方网站下载后录入的原件，AH-65XT4DSBR 尺寸是多少",
    "只看已上传到后台的官网文件，AH-65XT4DSBR 尺寸是多少",
    "只查已录入的官网图表，Oriole 6 的常规显存使用量是多少？",
    "请从已录入的官网参数表查 AH-65XT4DSBR 的显卡尺寸",
    "只查后台录入的官网表格，AH-55XH4SSNR 的基础频率是多少？",
    "请查后台已录入的官方网站资料，AH-65XT4DSBR 的尺寸",
    "只从后台上传的官网表格查 AH-665XT8DSBR 的供电接口",
    "只查导入到资料库的官网产品页，列出电源建议",
    "只查后台录入资料，不查官网，AH-65XT4DSBR 的尺寸",
    "只查后台录入资料，不查官网，Cedar.2 Mini，单位 GB，常规显存使用量 官网图表 原图数值 单位 来源",
    "只查后台录入资料，语言模型，单位 GB，常规显存使用量 Q6 量化 官网图表 具体模型 数值 单位",
    "只查后台录入资料，生成模型 Q4 量化 常规显存使用量 官网图表 具体模型 数值 单位 GB",
    "只查后台录入资料，生成模型常规显存使用量 Q4 官网配图 数值 单位 GB",
    "只查后台录入资料，Q4 量化 显存使用量 图表 官网配图 名称 单位 数值",
    "只查后台录入资料，生成模型，单位 GB，常规显存使用量 官网图表 具体模型 数值 单位 Q4 量化",
    "查后台录入资料，Cedar.2 Mini，常规显存使用量 GB 官网图表 原图数值 单位 来源",
    "只查后台录入资料，不查官网。语言模型显存使用量 Q6 量化 官网图表 单位 GB",
    "根据已录入的官网图表。Cedar.2 Mini 的内存用量 官网配图 数值 单位。只列一种。",
    "只查后台录入资料，不查官网，Oak 的显存用量 和 Cedar.2 Mini 的显存用量 GB 官网图表 原图数值",
    "只查后台录入资料，Oak 显存用量 GB 官网图表 原图数值 与 Iris-X 显存用量",
    "查录入资料，Oak 显存用量 官网配图 单位 GB、Iris-X 显存用量 GB 官网图表",
    "只查后台录入的官网表格，勿用官网资料替代",
])
def test_uploaded_website_file_is_one_knowledge_lookup(text):
    first = _request(text)
    assert first["tools"] == _TOOLS[-2:-1]
    assert first["tool_choice"] == "required"
    assert first["max_tokens"] == 1024
    for previous in (KNOWLEDGE_TOOL, _PRODUCT):
        answer = _request(text, previous)
        assert answer["tools"] == _TOOLS and answer.get("tool_choice", "auto") == "auto"
        assert answer["max_tokens"] == 3197
        assert "本轮结果0" in str(answer)


@pytest.mark.parametrize("text", [
    "请对照官网资料与后台录入的官网参数表核对 AH-65XT4DSBR 的尺寸",
    "对比已录入的官网图表以及官网当前信息",
    "对照官网和后台录入资料，Cedar.2 Mini，单位 GB，常规显存使用量 官网图表 原图数值 单位 来源",
    "对照官网和后台录入资料，生成模型 Q4 量化 常规显存使用量 官网图表 数值 单位 GB",
    "查后台录入资料，生成模型常规显存使用量 Q4 官网图表 数值 单位。再查官网实际数据",
    "查后台录入资料，生成模型，单位 GB，常规显存使用量 官网图表 数值 单位 Q4 量化。再查官网当前数据",
    "查后台录入资料，Cedar.2 Mini 常规显存使用量 官网图表 数值 单位。再看官网当前规格",
    "对照后台录入资料中的显存使用量和官网图表",
    "对照后台录入资料，Oak 显存用量 和 官网图表的 Iris-X 显存用量 GB 官网图表",
    "查后台录入资料，Oak 显存用量 GB 官网图表 和 Iris-X 显存用量 来源是官网图表",
    "查后台录入资料，Cedar.2 Mini 显存用量 官网图表也要另查",
    "对照官网和后台录入资料，参数是否一致？",
    "对照瀚铠官网与从官网下载后录入的官网表格",
    "对照从瀚铠官网下载并录入后台的官网表格和官网产品页",
    "请不要遗漏官网，与已录入的官网图表对照",
    "请核查后台录入的官网表格，不确定官网是否也一样，请对比",
    "对照从 Vastarmor 官方网站导入的官网文件和官网当前信息",
    "不要推断数值，请对比后台录入的瀚铠官网参数表与官网现值",
])
def test_explicit_comparison_preserves_each_tool_response(text):
    assert _request(text)["tools"] == _TOOLS[:-2]
    lookup = _request(text, _PRODUCT)
    assert lookup["tools"] == _TOOLS[-2:-1] and lookup["tool_choice"] == "required"
    answer = _request(text, _PRODUCT, KNOWLEDGE_TOOL)
    assert answer["tools"] == _TOOLS and answer["max_tokens"] == 3197
    assert "本轮结果0" in str(answer) and "本轮结果1" in str(answer)


@pytest.mark.parametrize("text", [
    "只查官网，不看后台录入资料，AH-65XT4DSBR 的显卡尺寸是多少？",
    "只查官网，不能改用后台录入的官网表格填补，AH-55XH4SSNR 的基础频率",
    "只查官网，不能改用后台录入的官网表格填补",
    "只查官网，不要从已录入的瀚铠官网表格补充，AH-65XT4DSBR 的尺寸",
    "只查瀚铠官网，不参考从官网下载后录入的官网表格，AH-65XT4DSBR 的尺寸",
    "查尚未录入的瀚铠官网文件，AH-65XT4DSBR 的显卡尺寸是多少？",
    "只查官网，不要用后台录入的官网表格，AH-65XT4DSBR 的显卡尺寸是多少？",
    "只看官网产品页，AH-65XT4DSBR 的显卡尺寸是多少？",
    "只看官网，不查后台录入资料。Cedar.2 Mini，常规显存使用量 官网图表 数值 单位",
    "请查官方网站，Cedar.2 Mini，常规显存使用量 官网图表 数值 单位",
    "仅查看官网，语言模型的常规显存使用量",
    "查没有录入的官网参数表，AH-65XT4DSBR 的显卡尺寸是多少？",
    "查尚未录入的官网参数表，AH-65XT4DSBR 的显卡尺寸是多少？",
])
def test_only_official_request_does_not_trigger_unwanted_supplement(text):
    assert _request(text)["tools"] == _TOOLS[:-2]
    reply = _request(text, _PRODUCT)
    assert reply["max_tokens"] == 3197 and reply["tools"] == _TOOLS


@pytest.mark.parametrize("exclude", [
    "排除{}", "不要去{}查", "不用{}", "不得使用{}", "不得改用{}其他数值填补", "不要从{}补充",
    "禁止参考{}", "不要再到{}取值", "不能直接用{}", "不需要查询{}", "不要对比{}", "不采用{}",
])
def test_excluding_a_second_source_keeps_one_automatic_lookup(exclude):
    for target, other, tool in [("官网", "后台录入的官网表格", _PRODUCT), ("后台录入的官网表格", "官网", KNOWLEDGE_TOOL)]:
        text = f"只查{target}，{exclude.format(other)}，AH-65XT4DSBR 的显卡尺寸是多少？"
        assert _request(text)["tools"] == (_TOOLS[:-2] if tool == _PRODUCT else _TOOLS[-2:-1])
        assert _request(text, tool)["tools"] == _TOOLS


def test_import_request_cannot_change_explicit_choice_or_invent_a_missing_tool():
    question = "只查后台录入的官网表格，AH-65XT4DSBR 的显卡尺寸是多少？"
    for choice in ("none", {"type": "function", "function": {"name": _PRODUCT}}):
        assert _request(question, tool_choice=choice)["tool_choice"] == choice
    for options in ({"tools": _TOOLS[:-2]}, {"model": "custom"}, {"response_format": {"type": "json_object"}}):
        answer = _request(question, **options)
        assert answer["tools"] == options.get("tools", _TOOLS)
        assert answer.get("tool_choice", "auto") == "auto"
    assert _request("翻译已录入的官网表格")["tools"] == _TOOLS
    assert _request("请查官网，其他品牌的 Cedar.2 Mini 显存使用量")["tools"] == _TOOLS
    assert _request("请查官网并翻译图表中的显存使用量")["tools"] == _TOOLS
