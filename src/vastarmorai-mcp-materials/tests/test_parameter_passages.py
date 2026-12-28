"""The excerpt must show the requested parameter audit within the result budget."""
from __future__ import annotations

import pytest

from .test_product_content_view import AUDIT, DOWNLOAD, ROW, attachment_index


def _long_page():
    intro, section = AUDIT.split("## 参数附件核验")
    return (intro + "| 供电接口 | 8 pin |\n\n## 产品介绍\n\n" + "配图说明。\n" * 1300
            + "\n## 参数附件核验" + section + "\n### 网页与附件的差异\n\n只限当前批次。\n"
            + "\n## 来源与检查状态\n\n参数附件核验记录及参数附件来源已检查。\n")


@pytest.mark.parametrize("request_text", [
    "参数附件 TBP", "参数表 热管", "参数表", "完整参数附件核验记录", "Excel 热管和TBP",
])
def test_long_product_keeps_the_audit_and_its_qualifications(tmp_path, request_text):
    response = attachment_index(tmp_path, _long_page()).search("Products", f"AH-SAMPLE1 {request_text}")
    item, = response["results"]
    content = item["content"]
    assert response["truncated"] and len(content) <= 6000
    assert "responseMode" not in response
    assert "## 参数附件核验" in content and "匹配：AH-SAMPLE1" in content
    assert ROW in content.splitlines() and "只限当前批次。" in content
    assert "来源与检查状态" not in content
    assert ("该型号的官网参数表" in response["answerGuidance"]) == (" " in request_text)


def test_long_audit_keeps_web_fields_for_other_requests(tmp_path):
    response = attachment_index(tmp_path, _long_page()).search(
        "Products", "AH-SAMPLE1 供电接口，AH-SAMPLE1 参数附件 TBP",
    )
    assert [s["returned"] for s in response["evidenceScopes"]] == [True, True]
    content = response["results"][0]["content"]
    assert "8 pin" in content and ROW in content.splitlines()


@pytest.mark.parametrize("request_text", ["完整参数附件核验记录", "参数表"])
def test_audit_excerpt_requires_the_entire_record_when_asked(tmp_path, request_text):
    body = AUDIT + "\n### 适用范围\n\n" + "限安装说明列出的批次。\n" * 60
    response = attachment_index(tmp_path, body, limit=550).search("Products", f"AH-SAMPLE1 {request_text}")
    assert response["truncated"]
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert len(response["results"][0]["content"]) <= 550


def test_a_footer_alone_is_not_a_parameter_audit(tmp_path):
    body = AUDIT.partition("## 参数附件核验")[0] + "## 来源与检查状态\n\n参数附件核验记录另行提供。"
    response = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 完整参数附件核验记录")
    assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("name", ["Radeon RX 7800 XT", "瀚铠 Radeon AI PRO R9700"])
@pytest.mark.parametrize("request_text", ["参数表", "完整参数附件核验记录", "官网参数表下载", "官方 Excel 附件链接"])
@pytest.mark.parametrize(("limit", "expected"), [(150, False), (700, True), (6000, True)])
def test_gpu_download_requires_the_actual_returned_record(tmp_path, name, request_text, limit, expected):
    body = f"# {name}\n\n" + _long_page()
    index = attachment_index(tmp_path, body, title=name, limit=limit)
    result = index.search("Products", f"{name} 的{request_text}")
    assert result["truncated"]
    assert (DOWNLOAD in result["results"][0]["content"]) == expected
    assert ("responseMode" not in result) == expected
    if not expected:
        assert not result["evidenceScopes"][0]["returned"]
    for suffix in ("参数表 热管", "官网参数表 TBP", "官方 Excel 价格"):
        limited = index.search("Products", f"{name} 的{suffix}")
        assert limited["responseMode"] == "partial_evidence"
        assert not limited["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("source", ["官网参数表", "官方参数附件", "官方 Excel 附件"])
def test_official_source_modifier_keeps_the_specific_field(tmp_path, source):
    index = attachment_index(tmp_path, _long_page())
    assert "responseMode" not in index.search("Products", f"AH-SAMPLE1 的{source} TBP")
    assert index.search("Products", f"AH-SAMPLE1 的{source} 价格")["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("name", ["Radeon RX 7800 XT", "AH-SAMPLE1"])
def test_parameter_link_does_not_confirm_a_missing_audit(tmp_path, name):
    body = f"# {name}\n\n" + AUDIT.partition("## 参数附件核验")[0]
    index = attachment_index(tmp_path, body, title=name)
    assert "responseMode" not in index.search("Products", name + " 官网参数表下载")
    for query in ("完整参数附件核验记录", "下载完整参数附件核验记录", "参数表 TBP"):
        assert index.search("Products", name + " " + query)["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("extra", ["", "不在本轮核验范围", "参考其他页的 [官网来源](https://example.org/a.xlsx)"])
def test_unavailable_link_is_not_substituted_with_an_attachment_heading(tmp_path, extra):
    body = f"- 产品编号：AH-SAMPLE1\n\n## 参数附件核验\n\n{extra}"
    result = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 参数表下载")
    assert result["responseMode"] == "partial_evidence"
    assert not result["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("separator", ["和", "与", "及", "以及", "、"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [150, 700, 14000])
def test_link_and_record_require_both_in_either_order(tmp_path, separator, reverse, limit):
    gpu = "Radeon AI PRO R9700"
    body = f"# {gpu}\n\n" + _long_page()
    index = attachment_index(tmp_path, body, title=gpu, limit=limit)
    parts = ["下载链接", "完整核验记录"]
    if reverse:
        parts.reverse()
    for name in (gpu, "AH-SAMPLE1"):
        query = f"{name} 的参数表" + separator.join(parts)
        result = index.search("Products", query)
        returned = result["results"][0]["content"]
        assert ("responseMode" not in result) == (limit >= 700)
        if limit >= 700:
            assert DOWNLOAD in returned and "只限当前批次。" in returned
        for extra in ("价格", "热管", "未知限定条件"):
            mixed = index.search("Products", query + separator + extra)
            assert mixed["responseMode"] == "partial_evidence"
            assert not mixed["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("question", [
    "参数表下载链接和参数附件核验记录", "参数附件核验记录及参数表下载链接", "参数表原件链接与完整的核验记录",
])
def test_repeated_source_nouns_in_a_compound_request(tmp_path, question):
    index = attachment_index(tmp_path, _long_page())
    query = f"AH-SAMPLE1 的{question}"
    assert "responseMode" not in index.search("Products", query)
    assert index.search("Products", query + "及出厂定价")["responseMode"] == "partial_evidence"
