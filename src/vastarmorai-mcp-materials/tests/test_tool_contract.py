"""Validate real-corpus search responses against the declared MCP output contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest

from vastarmorai_mcp_materials.contract import SearchResponse
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, MaterialIndex
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES, TOOL_SPECS
from vastarmorai_mcp_materials.support import hotline_line, hotline_value, official_hotline

from .helpers import make_config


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
