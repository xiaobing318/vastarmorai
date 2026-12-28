"""Validate real-corpus search responses against the declared MCP output contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest

from vastarmorai_mcp_materials.contract import SearchResponse
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, MaterialIndex
from vastarmorai_mcp_materials.query import MAX_QUERY_SEGMENTS, _prepare_query
from vastarmorai_mcp_materials.retrieval import hybrid_hits
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES, TOOL_SPECS
from vastarmorai_mcp_materials.support import hotline_line, hotline_value, official_hotline

from .helpers import make_config, write_material


OUTPUT_SCHEMA = SearchResponse.model_json_schema()


@pytest.fixture(scope="module")
def corpus() -> MaterialIndex:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    return MaterialIndex(make_config(root).materials)


def _validated(response: dict[str, Any]) -> SearchResponse:
    # The low-level MCP server validates structuredContent with jsonschema and
    # FastMCP validates it with the Pydantic model. Mirror both checks here.
    jsonschema.validate(instance=response, schema=OUTPUT_SCHEMA)
    return SearchResponse.model_validate(response)


@pytest.mark.parametrize("category,query,limit,expected_type", [
    ("Products", "", None, "catalog"),
    ("Products", "RX 9070 XT 显卡长度", None, "product_detail"),
    ("Products", "AH-9060XT16DCBR4N 建议电源", None, "product_detail"),
    ("Products", "AI PRO R9700 显存", None, "product_detail"),
    ("Products", "eGPU Dock VST3D01 接口", None, "product_detail"),
    ("Products", "RX 9060 XT 16GB 白色", None, "product_detail"),
    ("Products", "RX 9070 XT 与 RX 9060 XT 的区别", 10, "product_detail"),
    ("ServiceSupport", "", None, "catalog"),
    ("ServiceSupport", "RX 9070 XT 驱动下载", None, "driver_entry"),
    ("ServiceSupport", "质保多久", None, "warranty_policy"),
    ("ServiceSupport", "如何安装显卡", None, "user_manual"),
    ("ServiceSupport", "壁纸", None, "wallpaper"),
    ("ServiceSupport", "智能问答", None, "smart_qa_entry"),
    ("SocialMedia", "", None, "catalog"),
    ("SocialMedia", "服务热线", None, "official_channels"),
    ("SalesNetwork", "", None, "catalog"),
    ("SalesNetwork", "京东旗舰店", None, "partner_stores"),
    ("SalesNetwork", "从哪些网购平台能下单？", None, "partner_stores"),
    ("SalesNetwork", "电商平台有哪些？", None, "partner_stores"),
    ("SalesNetwork", "显卡在哪里买？", None, "partner_stores"),
    ("SalesNetwork", "官方购买入口", None, "partner_stores"),
    ("SalesNetwork", "你们的产品在哪儿买？", None, "partner_stores"),
    ("SalesNetwork", "哪里可以买到显卡？", None, "partner_stores"),
    ("SalesNetwork", "线上购买渠道", None, "partner_stores"),
    ("SalesNetwork", "广东经销商电话", None, "distributor_contacts"),
    ("AboutVASTARMOR", "", None, "catalog"),
    ("AboutVASTARMOR", "品牌愿景", None, "brand_vision"),
    ("AboutVASTARMOR", "隐私政策", None, "website_terms"),
])
def test_real_corpus_results_match_output_contract(
    corpus: MaterialIndex, category: str, query: str, limit: int | None, expected_type: str,
) -> None:
    response = _validated(corpus.search(category, query=query, limit=limit))
    assert response.status == "ok", query
    assert response.category == category
    assert response.query == query
    assert response.results, query
    assert any(expected_type == result.pageType for result in response.results), query
    for result in response.results:
        assert result.relativePath.startswith(f"{CATEGORY_DIRECTORIES[category]}/")
        assert result.sourceUrl.startswith("https://"), result.relativePath
        assert all(isinstance(url, str) for url in result.relatedUrls)
        assert result.coverageNotes is None or all(isinstance(note, str) for note in result.coverageNotes)
    if response.responseMode == "source_unverified":
        assert response.safeAnswer
    else:
        assert response.safeAnswer is None


@pytest.mark.parametrize("category,query", [
    ("Products", "RX 5090 XT 参数"),
    ("ServiceSupport", "RX 5090 XT 驱动下载"),
])
def test_real_corpus_no_results_match_output_contract(corpus: MaterialIndex, category: str, query: str) -> None:
    response = _validated(corpus.search(category, query=query))
    assert response.status == "no_results"
    assert response.results == []
    assert response.message
    assert response.recoveryHints
    assert all(isinstance(hint, str) and hint for hint in response.recoveryHints)
    assert response.responseMode is None
    assert response.safeAnswer is None


@pytest.mark.parametrize("query", [
    "客服电话", "客服热线", "官方电话", "客服号码", "如何打电话联系售后", "官网首页底部的联系电话",
    "瀚铠的服务热线是多少", "人工客服怎么联系，官网页脚有号码吗", "官网列出的客服热线是多少？",
])
def test_official_hotline_queries_use_the_exact_footer_from_the_corpus(corpus, query):
    response = _validated(corpus.search("SocialMedia", query))
    result, = response.results
    assert result.pageType == "official_channels"
    source = Path(__file__).resolve().parents[2] / "vastarmorai-materials" / result.relativePath
    expected, = (line.removeprefix("- ") for line in source.read_text().splitlines() if line.startswith("- 官网页脚服务热线"))
    assert result.content == expected and response.responseMode is None
    assert "原样引用" in response.answerGuidance


@pytest.mark.parametrize("category", ["Products", "ServiceSupport", "SalesNetwork", "AboutVASTARMOR"])
def test_other_tools_redirect_company_hotline_to_the_homepage_source(corpus, category):
    result = _validated(corpus.search(category, "官网首页底部的客服电话"))
    assert not result.results
    assert "get_social_media_info" in result.nextStep and "服务热线" in result.nextStep
    assert "web_search" not in result.nextStep


@pytest.mark.parametrize(("category", "query"), [
    ("SalesNetwork", "新西兰地区的经销电话"), ("SalesNetwork", "安徽经销电话"),
    ("SalesNetwork", "官方网店的代理客服电话"), ("AboutVASTARMOR", "隐私条款中的联络电话"),
    ("ServiceSupport", "品牌维修中心的电话"), ("ServiceSupport", "官网公示的维修中心服务热线"),
    ("AboutVASTARMOR", "官网公布的电话会议通知"),
])
def test_other_phone_topics_do_not_redirect_to_the_service_hotline(corpus, category, query):
    assert not official_hotline(query)
    response = _validated(corpus.search(category, query))
    assert "get_social_media_info" not in (response.nextStep or "")
    assert "官网客服电话请调用" not in response.answerGuidance


@pytest.mark.parametrize("value", [
    "400-123-4567", "800 1234 567", "4001234567", "021-87654321", "0755-87654321",
    "(010) 87654321", "139 1234 5678", "+86 13912345678",
])
def test_one_complete_hotline_field_keeps_the_printed_format(value):
    field = f"官网页脚服务热线：{value}"
    assert hotline_value(value)
    assert hotline_line("- " + field) == field
    assert not hotline_line(field + "\n" + field)
    assert not hotline_line(field + "\n官网页脚服务热线：维护中")


@pytest.mark.parametrize("value", [
    "", "400-", "400-***-4567", "400123456", "维护至2027年", "400-123-4567 转 123",
    "400-123-4567 800-123-4567", "4001234567/8001234567", "400-123-4567\n800-123-4567",
])
def test_reject_masked_partial_annotated_or_multiple_hotlines(value):
    assert not hotline_value(value)


@pytest.mark.parametrize("query", ["官网客服热线和安徽经销电话", "安徽经销电话，客服电话"])
def test_hotline_and_regional_phone_keep_separate_sources(corpus, query):
    service = corpus.search("SocialMedia", query)
    sales = corpus.search("SalesNetwork", query)
    assert [row["pageType"] for row in service["results"]] == ["official_channels"]
    assert [row["pageType"] for row in sales["results"]] == ["distributor_contacts"]
    assert "get_sales_network_info" in service["nextStep"] and "get_social_media_info" in sales["nextStep"]
    assert "安徽" in sales["results"][0]["content"]
    assert "官网页脚服务热线" not in sales["results"][0]["content"]


@pytest.mark.parametrize("query", ["广东经销商购买渠道电话", "安徽经销商 哪里买", "购买渠道 江苏 经销商"])
def test_generic_purchase_request_does_not_displace_an_explicit_distributor(corpus, query):
    response = corpus.search("SalesNetwork", query)
    assert response["results"] and response["results"][0]["pageType"] == "distributor_contacts"


@pytest.mark.parametrize("query", [
    "华硕显卡在哪里买？", "NVIDIA 显卡在哪里买？", "其他厂牌的网购平台", "电源在哪买", "哪里买键盘",
    "网购平台个人送保", "网购平台驱动怎么下载", "电商平台能不能办理保修", "维修件在哪买",
    "体检卡线上购买渠道", "手机在哪儿购买", "线下店在哪里买", "网购平台客服热线",
])
def test_general_channel_hint_does_not_identify_an_unrelated_shop_or_service(corpus, query):
    assert not corpus.search("SalesNetwork", query)["results"]


@pytest.mark.parametrize("query", [
    "人工服务热线 接听时间", "什么时候能打客服电话？", "售后电话几点下班，周六有人接听吗？",
    "打电话给售后，星期几能接通？", "客服电话和工作时间", "请告诉我售后热线及咨询时段",
])
def test_calling_hours_and_phone_number_use_independent_sources(corpus, query):
    service = _validated(corpus.search("ServiceSupport", query))
    assert [row.pageType for row in service.results] == ["warranty_policy"]
    assert "咨询时间" in service.results[0].content
    assert "节假日" in service.answerGuidance
    assert "get_social_media_info" in service.answerGuidance
    social = _validated(corpus.search("SocialMedia", query))
    number, = social.results
    assert number.content == hotline_line(number.content)
    assert "get_service_support_info" in social.answerGuidance


@pytest.mark.parametrize("query", [
    "经销商客服热线的值班时间", "扩展坞客服电话的工作时间", "客服热线号码是多少？",
    "售后电话要拨几次？", "旗舰店售后客服电话几点接通？",
])
def test_store_and_dock_hours_are_not_graphics_card_policy(corpus, query):
    result = _validated(corpus.search("ServiceSupport", query))
    assert all(row.pageType != "warranty_policy" for row in result.results)


@pytest.mark.parametrize("query", ["经销商客服热线的值班时间", "门店客服电话和接听时间", "旗舰店售后工作时间"])
def test_hybrid_contact_hours_cannot_expand_to_card_policy(corpus, query):
    policy = next(d for d in corpus._current_snapshot().documents if d.metadata["page_type"] == "warranty_policy")
    assert not hybrid_hits([policy], _prepare_query(query), [], {policy.relative_path: 0.95})


def test_hybrid_shop_contact_order_keeps_unrelated_channel_evidence(corpus):
    channels = next(d for d in corpus._current_snapshot().documents if d.metadata["page_type"] == "official_channels")
    for subject in ("经销商", "本地代理商", "线下门店"):
        query = subject + "的售后热线和接听时段"
        assert not hybrid_hits([channels], _prepare_query(query), [], {channels.relative_path: 0.99})
        reply = corpus.search("SocialMedia", query + "，另问官网微信二维码")
        assert any(r["pageType"] == "official_channels" and "微信" in r["content"] for r in reply["results"])
        assert not any("官网页脚服务热线" in r["content"] + r["excerpt"] for r in reply["results"])


@pytest.mark.parametrize("query", [
    "显卡坞的售后电话和接听时间，显卡保修多久？",
    "经销商售后电话的工作时间和 RX 9070 XT 保修几年",
    "显卡质保期，另外问扩展坞售后电话的接听时间",
])
def test_card_warranty_does_not_verify_another_contacts_hours(corpus, query):
    reply = corpus.search("ServiceSupport", query)
    assert any(r["pageType"] == "warranty_policy" for r in reply["results"])
    assert not any(s["topic"] == "consultation_hours" and s["returned"] for s in reply.get("evidenceScopes", ()))
    assert "按本轮显卡政策中完整的咨询时间" not in reply["answerGuidance"]


@pytest.mark.parametrize("subject,related,independent,allowed", [
    ("京东旗舰店", "售后咨询时间", "显卡质保多久", "warranty"),
    ("维修网点", "接听时间", "普通显卡的送保流程", "warranty"),
    ("显卡坞", "售后咨询时间", "显卡保修几年", "warranty"),
    ("外置显卡盒", "质保期", "官方客服接听时间", "consultation_hours"),
    ("VST3D01", "送修流程", "普通显卡的售后咨询时间", "consultation_hours"),
    ("VST3D01", "送修流程", "官方客服电话和工作时间", "consultation_hours"),
    ("门店", "工作时间", "显卡的售后电话和送保流程", "warranty"),
])
def test_mixed_policy_receipts_keep_each_contact(corpus, subject, related, independent, allowed):
    for a, b in [(related, "客服电话"), ("售后热线", related)]:
        first = f"{subject}的{a}和{b}"
        for query in [first + "，" + independent, independent + "，" + first]:
            reply = corpus.search("ServiceSupport", query)
            assert reply.get("responseMode") == "partial_evidence", query
            assert {s["topic"]: s["returned"] for s in reply["evidenceScopes"]} == {
                "consultation_hours": allowed == "consultation_hours", "warranty": allowed == "warranty",
            }


@pytest.mark.parametrize("contact,other,company,topic", [
    ("显卡坞", "送保流程", "显卡保修政策", "warranty"),
    ("经销商", "质保期", "显卡质保多久", "warranty"),
    ("官方旗舰店", "售后咨询时间", "官网客服接听时间", "consultation_hours"),
])
def test_mixed_policy_receipts_separate_owners_of_same_topic(corpus, contact, other, company, topic):
    first = contact + "的客服电话和" + other
    for query in (first + "，" + company, company + "，" + first):
        reply = corpus.search("ServiceSupport", query)
        assert reply.get("responseMode") == "partial_evidence"
        denied, allowed = sorted(reply["evidenceScopes"], key=lambda s: s["returned"])
        assert denied["topic"] == allowed["topic"] == topic
        assert contact in denied["query"] and not denied["returned"]
        assert contact not in allowed["query"] and allowed["returned"]


@pytest.mark.parametrize("other", ["显卡扩展坞", "显卡坞", "eGPU Dock", "外接显卡盒", "京东旗舰店", "安徽经销商"])
@pytest.mark.parametrize("topic,label", [("warranty", "质保期"), ("consultation_hours", "售后咨询时间")])
def test_mixed_policy_receipts_for_shared_and_repeated_questions(corpus, other, topic, label):
    for card in ("普通显卡", "RX 7900 XTX"):
        for a, b in ((card, other), (other, card)):
            for sep in ("和", "以及", "、"):
                for first in (a, a + "的" + label):
                    query = f"{first}{sep}{b}的{label}分别是什么？"
                    reply = corpus.search("ServiceSupport", query)
                    assert reply.get("responseMode") == "partial_evidence", query
                    negative, positive = sorted(reply["evidenceScopes"], key=lambda s: s["returned"])
                    assert negative["topic"] == positive["topic"] == topic
                    assert other.casefold() in negative["query"] and not negative["returned"]
                    assert card.casefold() in positive["query"] and positive["returned"]


@pytest.mark.parametrize("seller", ["旗舰店", "天猫", "经销商", "京东自营", "代理商"])
def test_policy_scope_distinguishes_seller_from_purchase_background(corpus, seller):
    for word in ("买的", "购买的", "下单的"):
        result = corpus.search("ServiceSupport", f"我在{seller}{word}显卡能个人送保吗？")
        assert result["results"][0]["pageType"] == "warranty_policy"
    result = corpus.search("ServiceSupport", f"{seller}的质保期是多久？")
    assert not any(r["pageType"] == "warranty_policy" for r in result["results"])


@pytest.mark.parametrize("seller", ["京东旗舰店", "天猫", "线下门店", "经销商"])
@pytest.mark.parametrize("product", ["显卡", "RX 7900 XTX", "瀚铠 R9700", "瀚铠 RX 9070 XT 显卡"])
def test_policy_scope_when_purchase_precedes_seller(corpus, seller, product):
    for action in ("我购买了", "入手了", "刚买了", "想买"):
        card = f"{action}{seller}的 {product}，能个人送保吗？"
        result = corpus.search("ServiceSupport", card)
        assert result["results"][0]["pageType"] == "warranty_policy", card
    for local in (f"我购买{product}的{seller}的工作时间", f"购买前请问{seller}的{product}店方质保多久"):
        result = corpus.search("ServiceSupport", local)
        assert not any(r["pageType"] == "warranty_policy" for r in result["results"]), local


@pytest.mark.parametrize("background", [
    "我购买了京东旗舰店的 RX 7900 XTX", "我在天猫下单的显卡", "我买了经销商的瀚铠 R9700",
])
@pytest.mark.parametrize("shop", ["京东旗舰店", "经销商", "店方", "卖家", "该店"])
def test_policy_scope_purchase_is_not_a_parallel_question(corpus, background, shop):
    for sep, question in [
        ("，", "客服电话和工作时间"), ("。", "售后咨询时间及质保期"), ("？", "质保期和售后电话"),
    ]:
        query = background + sep + "请问" + shop + "的" + question
        service = corpus.search("ServiceSupport", query)
        assert not any(r["pageType"] == "warranty_policy" for r in service["results"]), query
        assert not any(s["returned"] for s in service.get("evidenceScopes", ()))
        assert "get_social_media_info" not in service.get("nextStep", "")
        social = corpus.search("SocialMedia", query)
        assert not any("官网页脚服务热线" in r["content"] for r in social["results"]), query

    mixed = background + "，能个人送保吗？" + shop + "的咨询时间和客服电话是什么？"
    result = corpus.search("ServiceSupport", mixed)
    assert sorted((s["topic"], s["returned"]) for s in result["evidenceScopes"]) == [
        ("consultation_hours", False), ("warranty", True),
    ]
    assert not official_hotline(mixed)
    assert official_hotline(mixed + "另问官网客服电话")


def test_policy_scope_budget_applies_to_parallel_contacts(corpus):
    stores = [f"第{i}家门店" for i in range(MAX_QUERY_SEGMENTS)]
    question = "和".join([*stores, "普通显卡"]) + "的质保期分别是多久？"
    with pytest.raises(ValueError, match="segments"):
        corpus.search("ServiceSupport", question)

    paired = "的售后咨询时间和送保流程分别是什么？"
    boards = [*stores[:MAX_QUERY_SEGMENTS // 2 - 1], "普通显卡"]
    exact = corpus.search("ServiceSupport", "和".join(boards) + paired)
    assert len(exact["evidenceScopes"]) == MAX_QUERY_SEGMENTS
    with pytest.raises(ValueError, match="segments"):
        corpus.search("ServiceSupport", "和".join([*boards, "显卡坞"]) + paired)


@pytest.mark.parametrize("prefix", ["购买前请问", "我购买显卡的", "当初买显卡的", "下单前想知道", "我购卡的"])
@pytest.mark.parametrize("shop", ["门店", "京东旗舰店", "经销商", "线下代理商"])
def test_shop_contact_order_when_purchase_is_not_the_subject(corpus, shop, prefix):
    for topics in ["客服电话和工作时间", "工作时间和客服电话", "店方质保多久", "售后电话、接听时间"]:
        query = prefix + shop + "的" + topics
        service = corpus.search("ServiceSupport", query)
        assert not any(r["pageType"] == "warranty_policy" for r in service["results"])
        assert "get_social_media_info" not in service.get("nextStep", "")
        assert not official_hotline(query)
        social = corpus.search("SocialMedia", query)
        assert not any("官网页脚服务热线" in r["content"] for r in social["results"])


@pytest.mark.parametrize("other", ["显卡坞", "外接显卡盒", "VST3D01", "经销商", "线下门店"])
@pytest.mark.parametrize("topics", [
    "售后咨询时间和质保期", "个人送保流程与售后咨询时间", "客服电话、工作时间和送修流程",
    "售后热线、送保流程和接听时间",
])
def test_mixed_policy_receipts_share_all_following_topics(corpus, other, topics):
    for a, b in (("普通显卡", other), (other, "普通显卡")):
        shared = corpus.search("ServiceSupport", f"{a}和{b}的{topics}分别是什么？")
        explicit = corpus.search("ServiceSupport", f"{a}的{topics}，{b}的{topics}")
        for response in (shared, explicit):
            assert response.get("responseMode") == "partial_evidence"
            rows = response["evidenceScopes"]
            assert sorted((r["topic"], r["returned"]) for r in rows) == [
                (topic, allowed) for topic in ("consultation_hours", "warranty") for allowed in (False, True)
            ]
            assert all(("普通显卡" if r["returned"] else other.casefold()) in r["query"] for r in rows)


@pytest.mark.parametrize("contact", ["京东旗舰店", "安徽维修中心", "线下门店", "本地经销商", "服务网点"])
def test_shop_contact_order_cannot_select_company_phone(corpus, contact):
    for join in ("和", "以及", "，"):
        for left, right in [("客服电话", "工作时间"), ("上班时间", "售后电话")]:
            query = contact + "的" + left + join + right
            assert not official_hotline(query)
            service = corpus.search("ServiceSupport", query)
            assert "get_social_media_info" not in service.get("nextStep", "")
            social = corpus.search("SocialMedia", query)
            assert not any("官网页脚服务热线" in r["content"] for r in social["results"])
            explicit = corpus.search("SocialMedia", query + "，另问官方客服电话")
            assert hotline_line(explicit["results"][0]["content"])


@pytest.mark.parametrize("query", ["联系售后，咨询时间？", "显卡售后和工作时间", "问一下客服，几点上班？"])
def test_contact_hours_survive_separate_clauses(corpus, query):
    index = MaterialIndex(make_config(corpus.settings.root, per_result_limit=90).materials)
    result = index.search("ServiceSupport", query)
    assert not result.get("responseMode")
    assert "咨询时间" in result["results"][0]["content"]


@pytest.mark.parametrize("limit", [19, 25, 50, 800])
@pytest.mark.parametrize("lines", [0, 1, 2])
def test_contact_hours_need_one_complete_returned_field(tmp_path, limit, lines):
    hours = "- 咨询时间：周二至周六 08:45–16:15，午间暂停"
    write_material(tmp_path, "ServiceSupport/Policy/contact.md", title="显卡质保政策",
                   source_url="https://www.vastarmor.com.cn/policy/", page_type="warranty_policy",
                   body="## 申请\n" + "售后审核通知时间为三个工作日。\n" * 10 + (hours + "\n") * lines)
    index = MaterialIndex(make_config(tmp_path, per_result_limit=limit).materials)
    result = _validated(index.search("ServiceSupport", "显卡质保政策中的客服电话接听时间"))
    row, = result.results
    if lines == 1 and limit >= len(hours):
        assert hours in row.content and not result.responseMode
    else:
        assert result.responseMode == "partial_evidence"
        assert not result.evidenceScopes[0].returned
        if limit < len(hours):
            assert not row.content


def test_hotline_hours_do_not_replace_a_separate_driver_request(corpus):
    result = corpus.search("ServiceSupport", "人工服务热线工作时间，以及 RX 9070 XT 的驱动下载")
    assert {r["pageType"] for r in result["results"]} == {"warranty_policy", "driver_entry"}
    wallpaper = corpus.search("ServiceSupport", "官方热线服务时间，壁纸")
    assert {row["pageType"] for row in wallpaper["results"]} >= {"warranty_policy", "wallpaper"}


@pytest.mark.parametrize("subject,related,independent", [
    ("显卡坞", "质保多久", "RX 9070 XT 显卡质保多久"),
    ("外接显卡盒", "售后咨询时间", "普通显卡的送保流程"),
    ("VST3D01", "送修流程", "显卡保修几年"),
    ("京东旗舰店", "接听时间", "官方售后咨询时间"),
    ("经销商", "工作时间", "官网客服的上班时间"),
    ("本地维修中心", "售后咨询时段", "瀚铠官方客服的工作时间"),
])
def test_policy_scope_survives_separate_phone_clauses(corpus, subject, related, independent):
    for phone in ("客服电话", "售后热线"):
        for sep in ("和", "以及", "，"):
            for a, b in ((phone, related), (related, phone)):
                result = corpus.search("ServiceSupport", subject + "的" + a + sep + b)
                assert all(r["pageType"] != "warranty_policy" for r in result["results"])
            switched = corpus.search("ServiceSupport", subject + "的" + phone + sep + independent)
            assert any(r["pageType"] == "warranty_policy" for r in switched["results"])


@pytest.mark.parametrize("policy", ["个人送保流程", "显卡保修几年", "质保期"])
@pytest.mark.parametrize("per,total", [(90, 24000), (6000, 90), (800, 24000), (6000, 24000)])
def test_hours_and_other_policy_receipts_are_independent(corpus, policy, per, total):
    index = MaterialIndex(make_config(corpus.settings.root, per_result_limit=per, total_limit=total).materials)
    for hours in ("售后咨询时间", "客服热线接听时间"):
        for a, b in ((hours, policy), (policy, hours)):
            result = index.search("ServiceSupport", a + "和" + b)
            full = min(per, total) >= 6000
            assert result.get("responseMode") == (None if full else "partial_evidence")
            assert {s["topic"]: s["returned"] for s in result["evidenceScopes"]} == {
                "consultation_hours": True, "warranty": full,
            }
            assert "咨询时间" in result["results"][0]["content"]


def test_hotline_does_not_discard_other_requested_topics(corpus):
    social = corpus.search("SocialMedia", "客服热线和最近的产品新闻")
    assert [row["pageType"] for row in social["results"][:2]] == ["official_channels", "news_article"]
    assert all(scope["returned"] for scope in social["evidenceScopes"])
    assert corpus.search("ServiceSupport", "客服热线与质保政策")["results"][0]["pageType"] == "warranty_policy"
    assert corpus.search("Products", "客服电话和 RX 9070 XT 显卡尺寸")["results"][0]["pageType"] == "product_detail"


@pytest.mark.parametrize("query", ["客服电话和微信产品评测专辑最新一篇文章", "产品视频专辑最新视频链接，官网热线"])
def test_hotline_requests_a_separate_date_lookup_instead_of_ranked_articles(corpus, query):
    response = corpus.search("SocialMedia", query)
    assert [row["pageType"] for row in response["results"]] == ["official_channels"]
    assert "单独调用 get_social_media_info" in response["nextStep"]


def test_album_lookup_preserves_the_regional_contact_step(corpus):
    result = corpus.search("SocialMedia", "客服电话、安徽经销商电话和微信产品评测最新一篇")
    assert [row["pageType"] for row in result["results"]] == ["official_channels"]
    assert "get_sales_network_info" in result["nextStep"] and "get_social_media_info" in result["nextStep"]


@pytest.mark.parametrize(("query", "name", "folder"), [
    ("官方微信 产品评测 入口", "产品评测", "ProductReviews"),
    ("瀚铠官方微信的产品评测专辑入口在哪里？", "产品评测", "ProductReviews"),
    ("官方微信产品视频专辑链接", "产品视频", "ProductVideos"),
])
def test_official_album_entrance_resolves_legacy_homepage_by_label(corpus, query, name, folder):
    response = _validated(corpus.search("SocialMedia", query))
    result, = response.results
    expected = Path(__file__).parents[2] / "vastarmorai-materials" / "SocialMedia" / folder / "index.md"
    key, = (line for line in expected.read_text().splitlines() if line.startswith("source_url = "))
    exact = key.split('"')[1]
    assert result.pageType == "catalog" and result.sourceUrl.startswith("https://www.vastarmor.com/")
    assert result.relatedUrls == [exact] and f"[{name}]({exact})" in result.content
    assert "不要猜测公众号菜单" in response.answerGuidance


@pytest.mark.parametrize("query,limit,mode", [
    ("掉驱动怎么办，质保多久", 2, "partial_evidence"),
    ("RX 9070 XT 驱动下载，质保多久，掉驱动怎么办", None, "partial_evidence"),
    ("RX9070XT掉驱动排查步骤清单", None, "source_unverified"),
])
def test_evidence_modes_match_output_contract(
    incomplete_support_index: MaterialIndex, query: str, limit: int | None, mode: str,
) -> None:
    response = _validated(incomplete_support_index.search("ServiceSupport", query=query, limit=limit))
    assert response.responseMode == mode
    assert response.evidenceScopes
    returned = {result.relativePath for result in response.results}
    for scope in response.evidenceScopes:
        if scope.status != "no_results":
            assert scope.sourceUrl and scope.relativePath
            assert scope.returned is (scope.relativePath in returned)
    if mode == "source_unverified":
        assert response.safeAnswer
        assert all(scope.status != "verified" for scope in response.evidenceScopes)
    else:
        assert response.safeAnswer is None
        assert any(scope.status == "verified" for scope in response.evidenceScopes)
        assert "status=verified 且 returned=true" in response.answerGuidance


def test_tool_specs_cover_every_category_once() -> None:
    assert {name: spec.category for name, spec in TOOL_SPECS.items()} == TOOL_CATEGORIES
    assert set(TOOL_CATEGORIES.values()) == set(CATEGORY_DIRECTORIES)
    assert len(set(TOOL_CATEGORIES.values())) == len(TOOL_CATEGORIES)
    for name, spec in TOOL_SPECS.items():
        assert spec.title and spec.description and spec.query_examples, name
