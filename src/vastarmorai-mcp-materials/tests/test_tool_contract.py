"""Validate real-corpus search responses against the declared MCP output contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest

from vastarmorai_mcp_materials.contract import SearchResponse
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, MaterialIndex
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES, TOOL_SPECS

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
