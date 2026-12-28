"""Exercise product answers and the full evidence view through material search."""
from __future__ import annotations

from pathlib import Path

import pytest

from vastarmorai_mcp_materials import database, database_index
from vastarmorai_mcp_materials.materials import MaterialIndex
from vastarmorai_mcp_materials.query import _prepare_query

from .helpers import make_config, write_material


PRODUCT_SOURCE = "https://example.com/products/sample"
PRODUCT_BODY = """- 产品编号：AH-SAMPLE1、AH-SAMPLE2

## 规格与机箱兼容性

| 显卡尺寸 | 220 x 98 x 42 mm |

## 新增的散热说明

散热器占用两个扩展槽。

## 参数附件核验

维护记录：附件编号 SAMPLE-SHEET。

### 网页与附件的差异

网页和参数表按不同顺序列出三个方向的尺寸。

### 附件处理记录

这是内部下载记录。

## 驱动下载

本页的驱动下载说明。
"""


def product_index(tmp_path: Path, driver_skus: tuple[str, ...] = ()) -> MaterialIndex:
    write_material(
        tmp_path, "Products/catalogue/new-card.md", title="示例显卡",
        source_url=PRODUCT_SOURCE, page_type="product_detail", body=PRODUCT_BODY,
    )
    for sku in driver_skus:
        write_material(
            tmp_path, f"ServiceSupport/DriverDownload/{sku}.md", title=f"{sku} 驱动下载",
            source_url=f"https://example.com/drivers/{sku}", body=f"- 产品编号：{sku}", page_type="driver_entry",
        )
    return MaterialIndex(make_config(tmp_path).materials)


def test_product_query_keeps_specifications_new_sections_and_attachment_caveats(tmp_path: Path) -> None:
    result, = product_index(tmp_path).search("Products", "AH-SAMPLE1 尺寸", limit=1)["results"]
    assert result["sourceUrl"] == PRODUCT_SOURCE
    assert result["pageType"] == "product_detail"
    assert "220 x 98 x 42 mm" in result["content"]
    assert "散热器占用两个扩展槽" in result["content"]
    assert "按不同顺序列出三个方向的尺寸" in result["content"]
    assert "SAMPLE-SHEET" not in result["content"]
    assert "内部下载记录" not in result["content"]
    assert "参数附件核验" in result["omittedSections"]


@pytest.mark.parametrize(
    ("driver_skus", "driver_block_omitted"),
    [((), False), (("AH-SAMPLE1",), False), (("AH-SAMPLE1", "AH-SAMPLE2"), True)],
)
def test_driver_details_remain_available_until_all_product_skus_have_driver_cards(
    tmp_path: Path, driver_skus: tuple[str, ...], driver_block_omitted: bool,
) -> None:
    result, = product_index(tmp_path, driver_skus).search("Products", "AH-SAMPLE1 尺寸", limit=1)["results"]
    assert ("驱动下载" in result["omittedSections"]) is driver_block_omitted
    assert ("本页的驱动下载说明" in result["content"]) is not driver_block_omitted


@pytest.mark.parametrize("query", ["参数附件", "参数表", "xlsx", "核验记录", "SHA"])
def test_attachment_or_verification_query_returns_the_full_body(tmp_path: Path, query: str) -> None:
    result, = product_index(tmp_path).search("Products", f"AH-SAMPLE1 {query}", limit=1)["results"]
    assert result["sourceUrl"] == PRODUCT_SOURCE
    assert "omittedSections" not in result
    assert PRODUCT_BODY.strip() in result["content"]


ARCHIVE = "../../_assets/parameters/" + "1" * 64 + ".xlsx"
DOWNLOAD = "https://www.vastarmor.com/static/upload/file/example.xlsx"
ROW = "| TBP | 205W | 样卡!B31 | 附件新增字段 |"
AUDIT = f"""- 产品编号：AH-SAMPLE1

## 产品资料下载

- [产品参数]({DOWNLOAD})

## 参数附件核验

[保存的官网原始参数表]({ARCHIVE}) · [官网来源]({DOWNLOAD})

附件工作表为“样卡”，匹配列为 B，按完整 SKU 匹配：AH-SAMPLE1。

| 参数 | 附件原文 | 单元格 | 与本页规格的关系 |
| --- | --- | --- | --- |
| 热管 | 3根 | 样卡!B27 | 附件新增字段 |
{ROW}
"""


def attachment_index(tmp_path, body=AUDIT, *, metadata="", limit=6000, title="样卡"):
    page = write_material(
        tmp_path, "Products/cards/sample/test.md", title=title, page_type="product_detail",
        source_url="https://www.vastarmor.com/cards/sample.html", body=body,
    )
    header = f'asset_urls = ["{DOWNLOAD}", "{ARCHIVE}"]\n{metadata}\n'
    page.write_text(page.read_text(encoding="utf-8").replace("+++\n", "+++\n" + header, 1), encoding="utf-8")
    return MaterialIndex(make_config(tmp_path, per_result_limit=limit).materials)


SHARED_CLOCK = "| 基础频率 | Up to 1320 MHz | 样卡!B5 | 与网页一致（忽略空格和单位排版） |"
WEB_CLOCK = "| 基础频率 | Up to 1320MHz |"
MATCHING = AUDIT.replace("## 产品资料下载", f"## 规格\n\n{WEB_CLOCK}\n\n## 产品资料下载").replace(
    "| 热管 |", f"{SHARED_CLOCK}\n| 热管 |"
)


@pytest.mark.parametrize("question", [
    "参数表 厂家定价", "Excel 出厂日期", "XLSX 热管", "参数表 基础频率", "参数表 基础频率和风扇直径",
])
def test_gpu_name_cannot_replace_the_workbook_identifier(tmp_path, question):
    body = "- 型号：Radeon RX 7800 XT\n" + MATCHING
    index = attachment_index(tmp_path, body, metadata='invalidated_fields = ["风扇直径"]')
    result = index.search("Products", "RX 7800 XT " + question)
    assert result["responseMode"] == "partial_evidence"
    assert not any(s["status"] == "verified" and s["returned"] for s in result["evidenceScopes"])
    assert "完整产品编号" in result["answerGuidance"]
    assert "responseMode" not in index.search("Products", "RX 7800 XT 基础频率")


@pytest.mark.parametrize("name", ["Radeon RX 7800 XT", "瀚铠 Radeon AI PRO R9700"])
@pytest.mark.parametrize("request_text", ["参数表", "参数表下载", "Excel 附件链接"])
def test_gpu_name_still_locates_parameter_downloads(tmp_path, name, request_text):
    index = attachment_index(tmp_path, f"- 型号：{name}\n" + MATCHING, title=name)
    result = index.search("Products", f"{name} 的{request_text}")
    assert "responseMode" not in result
    assert DOWNLOAD in result["results"][0]["content"]


@pytest.mark.parametrize("source", ["参数表", "Excel", "参数附件", "XLSX"])
@pytest.mark.parametrize("limit", [620, 6000])
def test_matching_web_and_workbook_spec_survives_excerpt(tmp_path, source, limit):
    index = attachment_index(tmp_path, MATCHING + "\n## 介绍\n\n" + "简介。" * 500, limit=limit)
    for prefix in ("", "AH-SAMPLE1 参数表 热管 TBP；"):
        response = index.search("Products", prefix + f"AH-SAMPLE1 {source} 基础频率")
        assert response["truncated"] is (limit == 620)
        assert all(line in response["results"][0]["content"] for line in (WEB_CLOCK, SHARED_CLOCK))
        assert "responseMode" not in response
        assert all(item["returned"] for item in response.get("evidenceScopes", []))
        assert ("附件新增字段" in response["answerGuidance"]) == bool(prefix)


@pytest.mark.parametrize("body", [
    MATCHING.replace("Up to 1320 MHz", "1320 MHz"),
    MATCHING.replace("Up to 1320MHz", "Up to 1340MHz"),
    MATCHING.replace("与网页一致（忽略空格和单位排版）", "网页与附件的限定词不同"),
    MATCHING.replace("样卡!B5", "样卡!C5"),
    MATCHING.replace("样卡!B5", "样卡!B31"),
    MATCHING.replace(SHARED_CLOCK, ""),
    MATCHING.replace(WEB_CLOCK, ""),
    MATCHING.replace(SHARED_CLOCK, SHARED_CLOCK + "\n" + SHARED_CLOCK.replace("B5", "B6")),
    MATCHING.replace(WEB_CLOCK, WEB_CLOCK + "\n| 基础频率 | 1200MHz |"),
])
def test_workbook_query_requires_a_unique_matching_returned_pair(tmp_path, body):
    result = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 Excel 基础频率")
    assert result["responseMode"] == "partial_evidence"
    assert not result["evidenceScopes"][0]["returned"]


def test_parameter_query_cannot_borrow_a_shared_field_or_an_unreturned_value(tmp_path):
    index = attachment_index(tmp_path, MATCHING)
    for fields in ("基础频率和未知项", "基础频率和显存容量", "基础频率 峰值"):
        result = index.search("Products", "AH-SAMPLE1 参数表 " + fields)
        assert not result["evidenceScopes"][0]["returned"]
    limit = len(MATCHING[MATCHING.index("## 参数附件核验"):]) + 10
    result = attachment_index(tmp_path, MATCHING, limit=limit).search("Products", "AH-SAMPLE1 Excel 基础频率")
    assert WEB_CLOCK not in result["results"][0]["content"]
    assert not result["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize(("query", "label", "value", "summary", "matches"), [
    ("显存容量", "显存大小", "12 GB", "| 显存配置 | 12GB GDDR6 |", True),
    ("显存大小", "显存大小", "12 GB", "| 显存配置 | 16GB GDDR6 |", False),
    ("显存大小", "显存大小", "12 GB", "| 显存配置 | 12GBGDDR6 |", True),
    ("显存容量", "显存大小", "12 GB", "| 显存配置 | 16GBGDDR6 |", False),
    ("显存大小", "显存大小", "12 GB", "| 显存容量 | 1 2GB |", False),
    ("显存位宽", "显存位宽", "192 bit", "| 显存位宽 | 192bit |", True),
    ("显存位宽", "显存位宽", "192 bit", "| 显存位宽 | 256bit |", False),
    ("Infinity Cache", "Infinity Cache", "64 MB", "| Infinitycache | 64MB |", True),
    ("Infinity Cache", "Infinity Cache", "64 MB", "| Infinitycache | 64M |", False),
])
def test_workbook_spec_preserves_consistent_summary_and_refuses_conflicting_units(
    tmp_path, query, label, value, summary, matches,
):
    body = MATCHING.replace("基础频率", label).replace("Up to 1320 MHz", value)
    body = body.replace("Up to 1320MHz", value).replace("## 规格", summary + "\n\n## 规格")
    index = attachment_index(tmp_path, body + "\n## 介绍\n\n" + "简介。" * 500, limit=670)
    result = index.search("Products", "AH-SAMPLE1 Excel " + query)
    assert result["truncated"] and ("responseMode" not in result) is matches


@pytest.mark.parametrize(("ports", "agrees"), [
    ("DP x 1 HDMI x 2 DVI x 1", True),
    ("DP x 1 HDMI x 1 DVI x 2", False),
    ("DP x 1 HDMI x 2", False),
])
def test_port_groups_require_all_connectors_and_counts(tmp_path, ports, agrees):
    body = MATCHING.replace("基础频率", "输出接口").replace("Up to 1320MHz", ports)
    body = body.replace("Up to 1320 MHz", "DP x 1，HDMI x 2、DVI x 1")
    body = body.replace("忽略空格和单位排版", "接口分隔符不同")
    result = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 参数表 输出接口")
    assert ("responseMode" not in result) is agrees


@pytest.mark.parametrize("fields", [
    "Base Clock", "基础频率 Base Clock", "Base Clock（基础频率）", "基础频率 (Base Clock)",
    "总板功耗 TBP", "TBP 总板功耗", "典型板卡功耗（TBP）", "TBP（总板功耗）",
    "TBP (典型板卡功耗) 和基础频率 Base Clock", "Base Clock及TBP", "热管及Base Clock",
])
def test_workbook_name_and_bilingual_gloss_identify_one_checked_cell(tmp_path, fields):
    response = attachment_index(tmp_path, MATCHING).search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert "responseMode" not in response
    content = response["results"][0]["content"]
    if "Clock" in fields:
        assert SHARED_CLOCK in content
    if "TBP" in fields:
        assert ROW in content and "附件新增字段" in response["answerGuidance"]


@pytest.mark.parametrize("fields", [
    "Base", "基础频率 Clock", "基础频率（Boost Clock）", "基础频率和Base Clock", "Base Clock Base Clock",
    "TBP TBP", "TBP 和总板功耗", "功耗 TBP", "TDP TBP", "TBP（峰值功耗）", "典型板卡功耗",
    "TBP（总板功耗）出厂定价", "总板功耗 TBP 和热管长度", "总板功耗（TBP）和不存在的字段",
])
def test_workbook_gloss_does_not_cover_additional_or_duplicate_fields(tmp_path, fields):
    response = attachment_index(tmp_path, MATCHING).search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("field,line", [
    ("基础频率", SHARED_CLOCK), ("TBP", ROW), ("热管", "| 热管 | 3根 | 样卡!B27 | 附件新增字段 |"),
])
@pytest.mark.parametrize("phrase", [
    "参数附件 {field} 原文", "参数附件里的{field}原文是什么？", "官网参数表 {field} 的原文",
    "参数附件 核验 {field}", "参数附件 核验 {field} 原文", "Excel {field}原文",
])
def test_original_cell_wording_preserves_the_request(tmp_path, phrase, field, line):
    index = attachment_index(tmp_path, MATCHING)
    response = index.search("Products", "AH-SAMPLE1 " + phrase.format(field=field))
    assert "responseMode" not in response
    assert line in response["results"][0]["content"]
    assert ("附件新增字段" in response["answerGuidance"]) is (line != SHARED_CLOCK)


@pytest.mark.parametrize("field", [
    "基础频率 原文 和 出厂定价", "热管长度 原文", "基础频率和出厂价格的原文", "核验 TBP 总板功耗 功耗",
    "基础频率 译文", "核验 热管 和 未知列", "核验 核验 TBP", "附件新增价 原文", "热管原文和热管",
    "总板功耗 原文", "TBP 和原文", "原文", "基础频率 原文 原文", "完整核验记录 热管 原文",
])
def test_original_cell_wording_does_not_drop_extra_conditions(tmp_path, field):
    result = attachment_index(tmp_path, MATCHING).search("Products", "AH-SAMPLE1 参数附件 " + field)
    assert result["responseMode"] == "partial_evidence"
    assert not result["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("field,extra", [
    ("基础频率原文", "基础频率原文"), ("基础频率 原文", "原文"), ("核验 热管", "核验"),
])
def test_literal_workbook_title_is_not_a_modifier(tmp_path, field, extra):
    body = MATCHING + f"| {extra} | 未知 | 样卡!B42 | 附件新增字段 |\n"
    response = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 参数附件 " + field)
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("body,confirmed", [
    (MATCHING, True),
    (MATCHING.replace(WEB_CLOCK, ""), False),
    (MATCHING.replace("Up to 1320 MHz", "1320 MHz"), False),
    (MATCHING.replace("样卡!B5", "样卡!C5"), False),
    (MATCHING.replace(SHARED_CLOCK, SHARED_CLOCK + "\n" + SHARED_CLOCK.replace("B5", "B6")), False),
])
def test_cell_wording_still_requires_the_page_and_one_complete_cell(tmp_path, body, confirmed):
    index = attachment_index(tmp_path, body + "\n## 介绍\n\n" + "简介。" * 500, limit=620)
    response = index.search("Products", "AH-SAMPLE1 参数附件 核验 基础频率 原文")
    assert response["truncated"]
    assert ("responseMode" not in response) is confirmed
    if confirmed:
        assert all(row in response["results"][0]["content"] for row in (WEB_CLOCK, SHARED_CLOCK))
    else:
        assert not response["evidenceScopes"][0]["returned"]


def test_requested_original_cell_must_fit_in_the_returned_passage(tmp_path):
    limit = len(AUDIT[AUDIT.index("## 参数附件核验"):AUDIT.index(ROW)]) + 5
    result = attachment_index(tmp_path, limit=limit).search("Products", "AH-SAMPLE1 Excel TBP 原文")
    assert result["truncated"] and ROW not in result["results"][0]["content"]
    assert not result["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("question,confirmed", [
    ("请查瀚铠 AH-SAMPLE1 官网参数附件的总板功耗 TBP，标注来源。", True),
    ("请核对 VASTARMOR AH-SAMPLE1 参数表 Base Clock，附上来源", True),
    ("请查瀚铠 AH-SAMPLE1 参数表的总板功耗 TBP 与出厂定价，标注来源", False),
    ("请查其他品牌 AH-SAMPLE1 官网参数附件的总板功耗 TBP，标注来源。", False),
    ("请查瀚铠 AH-SAMPLE1 参数表的 TBP，标注来源和检测机构", False),
])
def test_citation_instruction_keeps_the_brand_and_all_workbook_conditions(tmp_path, question, confirmed):
    response = attachment_index(tmp_path, MATCHING).search("Products", question)
    assert ("responseMode" not in response) is confirmed
    if confirmed:
        assert DOWNLOAD in response["results"][0]["content"]
    else:
        assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("label,alias", [
    ("基础频率", "Base Clock"), ("游戏频率", "Game Clock"), ("加速频率", "Boost Clock"),
    ("流处理器", "Stream Processors"),
])
def test_workbook_only_fields_require_the_original_title_even_with_a_known_alias(tmp_path, label, alias):
    index = attachment_index(tmp_path, AUDIT.replace("TBP", label))
    prefix = "AH-SAMPLE1 参数表 "
    assert index.search("Products", prefix + alias)["responseMode"] == "partial_evidence"
    assert "responseMode" not in index.search("Products", prefix + label + " " + alias)


@pytest.mark.parametrize("fields", ["热管和基础频率", "基础频率、TBP", "基础频率 Base Clock 和 TBP（总板功耗）"])
def test_shared_and_additional_fields_both_have_to_match(tmp_path, fields):
    index = attachment_index(tmp_path, MATCHING)
    good = index.search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert "responseMode" not in good and "附件新增字段" in good["answerGuidance"]
    index = attachment_index(tmp_path, MATCHING.replace("Up to 1320 MHz", "1400 MHz"))
    bad = index.search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert bad["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("limit", [700, 6000])
@pytest.mark.parametrize("fields", [
    "Infinity Cache 和 TBP", "TBP、Infinity Cache", "Infinity Cache 热管", "热管与Infinity Cache",
    "Infinity Cache，基础频率", "基础频率 Infinity Cache", "TBP 和 Infinity Cache 以及热管",
    "接口和线材 和 Infinity Cache", "Infinity Cache 接口和线材",
])
def test_compound_titles_in_a_field_list_preserve_all_columns(tmp_path, limit, fields):
    body = MATCHING.replace("## 规格", "## 规格\n\n| Infinity Cache | 32 MB |").replace(
        SHARED_CLOCK, SHARED_CLOCK + "\n| Infinity Cache | 32 MB | 样卡!B7 | 与网页一致（忽略空格和单位排版） |"
    ).replace(ROW, ROW + "\n| 接口和线材 | 1 根 | 样卡!B33 | 附件新增字段 |")
    index = attachment_index(tmp_path, body + "\n## 介绍\n\n" + "简介。" * 500, limit=limit)
    result = index.search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert result["truncated"] is (limit == 700)
    assert "responseMode" not in result
    assert "| Infinity Cache | 32 MB | 样卡!B7 |" in result["results"][0]["content"]


@pytest.mark.parametrize("fields", [
    "Infinity Cache 和未知字段", "Infinity Cache 和 TBP 未知", "Infinity Cache 和 Infinity Cache",
    "Infinity 和 TBP", "Cache 和热管", "Infinity Cache 和其余字段", "Infinity Cache 和 TBP2",
])
def test_partial_or_unknown_columns_still_fail_closed(tmp_path, fields):
    body = MATCHING.replace("基础频率", "Infinity Cache")
    response = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 参数表 " + fields)
    assert response["responseMode"] == "partial_evidence"


@pytest.mark.parametrize(("field", "excel", "web", "summary", "matches"), [
    ("最大显存带宽", "640 GB/s", "640 Gb/s", "", False),
    ("最大显存带宽", "640 GB/s", "640 GB/s", "| 最大显存带宽 | 640 Gb/s |", False),
    ("显存大小", "8 GB", "8 Gb", "", False),
    ("显存类型", "GDDR6", "GDDR6", "| 显存配置 | 8GB GDDR5 |", False),
    ("显存类型", "GDDR6", "GDDR6", "| 显存配置 | 8GB GDDR6 |", True),
    ("显存类型", "GDDR6", "GDDR6", "| 显存配置 | 8GBGDDR6 |", True),
    ("显存类型", "GDDR6", "GDDR6", "| 显存配置 | 8 GB |", True),
    ("基础频率", "Up to 1520MHZ", "Up to 1520 MHz", "", True),
    ("基础频率", "Up to 1520MHz", "Up to 1520 mHz", "", False),
])
def test_web_and_workbook_units_and_summary_type_must_agree(tmp_path, field, excel, web, summary, matches):
    body = MATCHING.replace("基础频率", field).replace("Up to 1320 MHz", excel)
    body = body.replace("Up to 1320MHz", web).replace("## 规格", summary + "\n\n## 规格")
    response = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 Excel " + field)
    assert ("responseMode" not in response) is matches


@pytest.mark.parametrize("summary", ["8GBGDDR5", "8 GB GDDR5", "8GB GDDR6X", "8GB GDDR5 / GDDR6"])
@pytest.mark.parametrize("limit", [700, 6000])
def test_memory_type_cannot_ignore_a_compact_or_ambiguous_configuration(tmp_path, summary, limit):
    body = MATCHING.replace("基础频率", "显存类型").replace("Up to 1320 MHz", "GDDR6")
    body = body.replace("Up to 1320MHz", "GDDR6").replace("## 规格", f"| 显存配置 | {summary} |\n\n## 规格")
    index = attachment_index(tmp_path, body + "\n## 介绍\n\n" + "简介。" * 500, limit=limit)
    result = index.search("Products", "AH-SAMPLE1 Excel 显存类型；AH-SAMPLE1 参数表 TBP")
    assert result["truncated"] is (limit == 700)
    assert result["responseMode"] == "partial_evidence"
    assert [s["returned"] for s in result["evidenceScopes"]] == [False, True]


@pytest.mark.parametrize("intent", ["附件", "参数表", "产品参数表", "参数附件核验", "xlsx"])
@pytest.mark.parametrize(("field", "line"), [("TBP", ROW), ("热管", "| 热管 | 3根 | 样卡!B27 | 附件新增字段 |")])
def test_only_returned_attachment_fields_support_an_explicit_request(tmp_path, intent, field, line):
    response = attachment_index(tmp_path).search("Products", f"AH-SAMPLE1 {field} {intent}")
    assert line in response["results"][0]["content"]
    assert "responseMode" not in response and "evidenceScopes" not in response
    assert "该型号的官网参数表" in response["answerGuidance"]


@pytest.mark.parametrize("source", ["参数表", "XLSX", "Excel 附件", "Excel"])
@pytest.mark.parametrize("fields", ["热管 TBP", "TBP 和热管", "热管、TBP", "TBP与热管", "TBP，热管"])
def test_parameter_list_requires_every_additional_cell(tmp_path, source, fields):
    query = f"AH-SAMPLE1 的{source}里{fields}分别是多少？"
    response = attachment_index(tmp_path).search("Products", query)
    assert "responseMode" not in response
    assert "该型号的官网参数表" in response["answerGuidance"]
    content = response["results"][0]["content"]
    assert ROW in content and "| 热管 | 3根 | 样卡!B27 | 附件新增字段 |" in content


@pytest.mark.parametrize("body", [
    AUDIT.replace("3根", "—"),
    AUDIT.replace("样卡!B27", "样卡!C27"),
    AUDIT.replace("样卡!B27", "样卡!B31"),
    AUDIT.replace("205W", "未知"),
    AUDIT.replace("样卡!B31", "其他卡!B31"),
    AUDIT + ROW.replace("B31", "B32") + "\n",
    AUDIT.replace("## 产品资料下载", "## 完整规格\n\n| 典型板卡功耗 | 215W |\n\n## 产品资料下载"),
])
def test_one_invalid_cell_cannot_confirm_a_parameter_list(tmp_path, body):
    index = attachment_index(tmp_path, body)
    for phrase in ("参数表 TBP 和热管", "Excel 热管 TBP"):
        response = index.search("Products", f"AH-SAMPLE1 {phrase}")
        assert response["responseMode"] == "partial_evidence"
        assert not response["evidenceScopes"][0]["returned"]
        assert "该型号的官网参数表" not in response["answerGuidance"]


@pytest.mark.parametrize("fields", ["热管 TBP 未知字段", "热管与灯效", "热管和TBP以及出厂定价", "热管 TBP 峰值"])
def test_extra_unresolved_field_keeps_the_attachment_scope_incomplete(tmp_path, fields):
    response = attachment_index(tmp_path).search("Products", f"AH-SAMPLE1 参数表 {fields}")
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


def test_only_one_of_two_additional_cells_fits_in_the_passage(tmp_path):
    limit = len(AUDIT[AUDIT.index("## 参数附件核验"):AUDIT.index(ROW)]) + 5
    index = attachment_index(tmp_path, limit=limit)
    for fields in ("热管和TBP", "TBP 热管"):
        response = index.search("Products", f"AH-SAMPLE1 Excel 附件 {fields}")
        text = response["results"][0]["content"]
        assert response["truncated"] and "样卡!B27" in text and "样卡!B31" not in text
        assert response["responseMode"] == "partial_evidence"
        assert not response["evidenceScopes"][0]["returned"]


def test_whole_column_title_wins_over_list_punctuation(tmp_path):
    audit = AUDIT.replace("热管", "接口和线材").replace("3根", "HDMI 线缆 2 根")
    result = attachment_index(tmp_path, audit).search("Products", "AH-SAMPLE1 参数表 接口和线材")
    assert "接口和线材" in result["results"][0]["content"]
    assert "该型号的官网参数表" in result["answerGuidance"]


def test_excel_inside_a_different_word_does_not_request_the_audit(tmp_path):
    result = attachment_index(tmp_path).search("Products", "AH-SAMPLE1 excellent")
    assert "参数附件核验" in result["results"][0]["omittedSections"]


@pytest.mark.parametrize("body", [
    AUDIT.replace("匹配：AH-SAMPLE1", "匹配：AH-SAMPLE2"),
    AUDIT.replace(ARCHIVE, ARCHIVE.replace("1", "2")),
    AUDIT.replace(f"[官网来源]({DOWNLOAD})", "[官网来源](https://example.com/other.xlsx)"),
    AUDIT.replace("样卡!B31", "样卡!C31"),
    AUDIT.replace("样卡!B31", "另一张卡!B31"),
    AUDIT.replace("样卡!B31", "样卡!B27"),
    AUDIT.replace("205W", "暂无"),
    AUDIT.replace("附件新增字段", "网页与附件的限定词不同"),
    AUDIT + ROW.replace("205W", "211W").replace("B31", "B32") + "\n",
    AUDIT + "\n## 官方来源差异\n\n待核对。",
    AUDIT.replace("## 参数附件核验", "## 补充说明"),
    AUDIT.replace("## 产品资料下载", "## 完整规格\n\n| 典型板卡功耗 | 210W |\n\n## 产品资料下载"),
])
def test_unbound_or_conflicting_rows_do_not_supply_a_missing_product_spec(tmp_path, body):
    response = attachment_index(tmp_path, body).search("Products", "AH-SAMPLE1 TBP 参数表")
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


@pytest.mark.parametrize("query", ["AH-SAMPLE1 TBP", "AH-SAMPLE1 TBP TDP 附件"])
def test_additional_field_never_substitutes_for_a_missing_field_or_hidden_attachment(tmp_path, query):
    response = attachment_index(tmp_path).search("Products", query)
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


@pytest.mark.parametrize("field", ["TBP", "TBP（总板功耗）", "典型板卡功耗 TBP"])
def test_clipped_attachment_does_not_prove_a_field(tmp_path, field):
    response = attachment_index(tmp_path, limit=100).search("Products", f"AH-SAMPLE1 {field} 附件")
    assert response["truncated"]
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


@pytest.mark.parametrize("metadata", [
    'invalidated_fields = ["tbp"]',
    'invalidated_sections = ["参数附件核验"]',
    """revoked_fields = ['{"scope":"AH-SAMPLE1","label":"TBP"}']""",
])
def test_a_withdrawn_field_or_section_cannot_be_reopened_by_attachment_intent(tmp_path, metadata):
    response = attachment_index(tmp_path, metadata=metadata).search("Products", "AH-SAMPLE1 TBP 参数表")
    assert response["responseMode"] in {"source_unverified", "partial_evidence"}
    assert not any(row["status"] == "verified" and row["returned"] for row in response["evidenceScopes"])
    assert "该型号的官网参数表" not in response["answerGuidance"]


def published_attachment_index(tmp_path, changes, body=AUDIT):
    index = attachment_index(tmp_path, body)
    path = "Products/cards/sample/test.md"
    raw = (tmp_path / path).read_text(encoding="utf-8")
    current = DOWNLOAD.replace(".com/", ".com.cn/")
    raw = raw.replace(f'"{DOWNLOAD}", "{ARCHIVE}"', f'"{current}"').replace(
        f"[产品参数]({DOWNLOAD})", f"[产品参数]({current})"
    )
    source = {"url": "https://www.vastarmor.com/cards/sample.html",
              "identityKey": "product_detail:AH-SAMPLE1", **changes}
    snapshot = database_index.build_snapshot(database.Snapshot(
        database.Head(1, None, None, 1), 1, {path: raw}, {}, {}, official_sources={path: source},
    ))
    index._current_snapshot = lambda: snapshot
    return index


@pytest.mark.parametrize(("changes", "usable"), [
    ({}, True),
    ({"identityKey": "product_detail:AH-SAMPLE2"}, False),
    ({"url": "https://www.vastarmor.com/cards/other.html"}, False),
    ({"conflicts": ["附件适用范围有冲突"]}, False),
    ({"retiredFields": [{"label": "TBP"}]}, False),
])
def test_published_attachment_requires_the_matching_unrestricted_product(tmp_path, changes, usable):
    index = published_attachment_index(tmp_path, changes)
    response = index.search("Products", "AH-SAMPLE1 TBP 附件")
    assert ROW in response["results"][0]["content"]
    assert ("responseMode" not in response) is usable
    assert ("该型号的官网参数表" in response["answerGuidance"]) is usable
    if not usable:
        assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize(("question", "value"), [
    ("AH-SAMPLE1 的参数表里TBP是多少？", "205W"),
    ("请问 AH-SAMPLE1 参数附件中的热管有几根？", "3根"),
    ("AH-SAMPLE1 参数表 热管？", "3根"),
    ("AH-SAMPLE1 的 XLSX 里，热管呢?", "3根"),
])
def test_a_question_can_identify_the_exact_returned_field(tmp_path, question, value):
    index = attachment_index(tmp_path, AUDIT + "\n## 其他内容\n\n" + "占位。" * 500, limit=550)
    response = index.search("Products", question)
    assert response["truncated"] and value in response["results"][0]["content"]
    assert "responseMode" not in response and "该型号的官网参数表" in response["answerGuidance"]


@pytest.mark.parametrize(("changes", "body"), [
    ({"conflicts": ["附件适用范围有冲突"]}, AUDIT),
    ({"retiredFields": [{"label": "热管"}]}, AUDIT),
    ({}, AUDIT.replace("附件工作表为", "未知工作表为")),
    ({}, AUDIT.replace("附件新增字段", "待核验")),
    ({}, AUDIT.replace("| 热管 | 3根 | 样卡!B27 | 附件新增字段 |\n", "")),
    ({}, AUDIT.replace("样卡!B27", "其他型号!C27")),
    ({}, AUDIT.partition("## 参数附件核验")[0]),
    ({"conflicts": ["原件有冲突"]}, AUDIT.replace("附件新增字段", "待核验") + "\n| 热管 | 2根 |\n"),
])
def test_no_unverified_attachment_field_on_a_complete_page_even_with_punctuation(tmp_path, changes, body):
    index = published_attachment_index(tmp_path, changes, body)
    for phrase in ("参数表 热管", "参数表 热管？", "的参数表里的热管有几根？", "附件里 热管 和其他指标"):
        response = index.search("Products", f"AH-SAMPLE1 {phrase}")
        assert not response["truncated"]
        assert response["responseMode"] == "partial_evidence"
        assert not response["evidenceScopes"][0]["returned"]
        assert "该型号的官网参数表" not in response["answerGuidance"]


def test_requesting_the_audit_record_does_not_assert_an_individual_field(tmp_path):
    response = published_attachment_index(tmp_path, {}).search("Products", "AH-SAMPLE1 的完整参数附件核验记录")
    assert ROW in response["results"][0]["content"]
    assert "responseMode" not in response and "该型号的官网参数表" not in response["answerGuidance"]


def comparison_index(tmp_path, conflicts=(), count=2):
    pages, sources = {}, {}
    body = AUDIT.replace("## 产品资料下载", "| 供电接口 | 8 pin |\n\n## 产品资料下载")
    index = attachment_index(tmp_path, body)
    template = (tmp_path / "Products/cards/sample/test.md").read_text(encoding="utf-8")
    for number in range(1, count + 1):
        sku = f"AH-SAMPLE{number}"
        data = template.replace("AH-SAMPLE1", sku).replace("样卡", f"样卡{number}")
        if number == 2:
            data = data.replace("3根", "4根").replace("TBP", "另一字段")
        name = f"Products/cards/sample/{number}.md"
        url = f"https://www.vastarmor.com/cards/{number}.html"
        pages[name] = data.replace("https://www.vastarmor.com/cards/sample.html", url)
        sources[name] = {"url": url, "identityKey": f"product_detail:{sku}",
                         "conflicts": ["参数有争议"] if number in conflicts else []}
    snapshot = database_index.build_snapshot(database.Snapshot(
        database.Head(1, None, None, 1), 1, pages, {}, {}, official_sources=sources,
    ))
    index._current_snapshot = lambda: snapshot
    return index


@pytest.mark.parametrize("conflicts", [(), (1,), (2,), (1, 2)])
@pytest.mark.parametrize("query", [
    "AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管？",
    "请问 AH-SAMPLE1、AH-SAMPLE2 的参数表里热管分别有几根？",
    "参数表 AH-SAMPLE1 与 AH-SAMPLE2 的热管",
    "AH-SAMPLE1 参数表 热管，AH-SAMPLE2 的附件中热管有几根？",
])
def test_shared_attachment_field_must_be_verified_for_each_sku(tmp_path, conflicts, query):
    response = comparison_index(tmp_path, conflicts).search("Products", query)
    assert not response["truncated"]
    assert [s["returned"] for s in response["evidenceScopes"]] == [n not in conflicts for n in (1, 2)]
    assert response.get("responseMode") == ("partial_evidence" if conflicts else None)


@pytest.mark.parametrize(("query", "expected"), [
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 TBP", [True, False]),
    ("AH-SAMPLE1 参数表 TBP 和 AH-SAMPLE2 附件 另一字段", [True, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 未知字段", [False, False]),
    ("AH-SAMPLE1 参数表 热管和未知字段，AH-SAMPLE2 供电接口", [False, True]),
    ("AH-SAMPLE1 供电接口，AH-SAMPLE1 参数表 未知字段？", [True, False]),
    ("AH-SAMPLE1 参数表 热管，AH-SAMPLE1 未知字段？", [True, False]),
    ("AH-SAMPLE1 参数表 热管，AH-SAMPLE2 供电接口和未知字段", [True, False]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 供电接口和热管", [False, False]),
])
def test_attachment_fields_do_not_cross_scopes_or_cover_unknown_requests(tmp_path, query, expected):
    response = comparison_index(tmp_path).search("Products", query)
    assert [s["returned"] for s in response["evidenceScopes"]] == expected


@pytest.mark.parametrize("fields", ["热管与TBP", "TBP 热管"])
def test_parameter_lists_are_proved_per_board(tmp_path, fields):
    answer = comparison_index(tmp_path).search("Products", f"AH-SAMPLE1 和 AH-SAMPLE2 的参数表 {fields}")
    assert answer["responseMode"] == "partial_evidence"
    assert [s["returned"] for s in answer["evidenceScopes"]] == [True, False]


@pytest.mark.parametrize(("query", "expected"), [
    ("AH-SAMPLE1 和 AH-SAMPLE2 供电接口", [True, True]),
    ("AH-SAMPLE1 参数表 热管 和 AH-SAMPLE2 供电接口", [False, True]),
    ("AH-SAMPLE1 供电接口 和 AH-SAMPLE2 参数表 热管", [True, False]),
    ("AH-SAMPLE1 供电接口；AH-SAMPLE1 参数表 热管", [True, False]),
])
def test_attachment_conflict_cannot_disqualify_an_independent_web_spec(tmp_path, query, expected):
    response = comparison_index(tmp_path, (1, 2)).search("Products", query)
    assert [s["returned"] for s in response["evidenceScopes"]] == expected


def test_shared_attachment_scope_requires_each_result_to_be_returned(tmp_path):
    response = comparison_index(tmp_path).search("Products", "AH-SAMPLE1 和 AH-SAMPLE2 附件 热管", limit=1)
    assert response["responseMode"] == "partial_evidence"
    assert [s["returned"] for s in response["evidenceScopes"]] == [True, False]


@pytest.mark.parametrize("request_text", ["完整参数附件核验记录", "核验记录", "SHA"])
@pytest.mark.parametrize("reverse", [True, False])
def test_displaying_one_audit_does_not_publish_another_products_extra_field(tmp_path, request_text, reverse):
    parts = [f"AH-SAMPLE1 {request_text}", "AH-SAMPLE2 的热管？"]
    query = "；".join(reversed(parts) if reverse else parts)
    response = comparison_index(tmp_path, (1, 2)).search("Products", query)
    assert response["responseMode"] == "partial_evidence"
    scopes = response["evidenceScopes"]
    assert [s["returned"] for s in scopes] == ([False, True] if reverse else [True, False])
    by_path = {item["relativePath"]: item for item in response["results"]}
    assert "样卡1!B27" in by_path["Products/cards/sample/1.md"]["content"]
    separate = by_path["Products/cards/sample/2.md"]
    assert "样卡2!B27" not in separate["content"] and "参数附件核验" in separate["omittedSections"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


@pytest.mark.parametrize(("query", "expected"), [
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE2 供电接口", [True, True]),
    ("AH-SAMPLE1 供电接口；AH-SAMPLE2 完整参数附件核验记录", [True, True]),
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE2 参数表 热管", [True, False]),
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE2 热管核验记录", [True, False]),
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE2 核验热管", [True, False]),
    ("参数表 AH-SAMPLE1 完整核验记录；AH-SAMPLE2 热管", [True, False]),
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE2 SHA 热管", [True, False]),
    ("AH-SAMPLE1 原图 SHA-256；AH-SAMPLE2 核验记录", [True, True]),
    ("AH-SAMPLE1 完整参数附件核验记录；AH-SAMPLE1 的热管", [True, False]),
    ("AH-SAMPLE1 的热管；AH-SAMPLE1 完整参数附件核验记录", [False, True]),
])
def test_a_record_request_is_distinct_from_the_field_request(tmp_path, query, expected):
    response = comparison_index(tmp_path, (1, 2)).search("Products", query)
    assert [s["returned"] for s in response["evidenceScopes"]] == expected
    assert "该型号的官网参数表" not in response["answerGuidance"]


def test_record_suffix_can_request_both_records_without_asserting_a_field(tmp_path):
    response = comparison_index(tmp_path).search("Products", "AH-SAMPLE1 和 AH-SAMPLE2 的完整参数附件核验记录")
    assert len(response["results"]) == 2
    assert all("附件新增字段" in r["content"] for r in response["results"])
    assert all(s["returned"] for s in response["evidenceScopes"])
    assert "该型号的官网参数表" not in response["answerGuidance"]


def test_partial_comparison_attributes_only_the_returned_supplemental_field(tmp_path):
    response = comparison_index(tmp_path).search("Products", "AH-SAMPLE1 和 AH-SAMPLE2 参数表 TBP")
    assert response["responseMode"] == "partial_evidence"
    assert [s["returned"] for s in response["evidenceScopes"]] == [True, False]
    guidance = response["answerGuidance"]
    assert "该型号的官网参数表" in guidance and "AH-SAMPLE1" in guidance and "AH-SAMPLE2" not in guidance


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(("field", "expected", "audit"), [
    ("热管", [False, False], False),
    ("供电接口", [True, True], False),
    ("参数表 TBP", [True, False], True),
])
def test_separate_audit_does_not_replace_a_shared_field_request(tmp_path, first, field, expected, audit):
    record = "AH-SAMPLE3 完整参数附件核验记录"
    shared = f"AH-SAMPLE1 和 AH-SAMPLE2 {field}"
    query = f"{record}；{shared}" if first else f"{shared}；{record}"
    response = comparison_index(tmp_path, (2, 3), count=3).search("Products", query)
    assert [s["returned"] for s in response["evidenceScopes"]] == ([True, *expected] if first else [*expected, True])
    for item in response["results"]:
        assert ("附件新增字段" in item["content"]) == (audit or item["relativePath"].endswith("/3.md"))


@pytest.mark.parametrize("source", ["参数表", "产品参数表", "参数附件核验", "附件", "xlsx"])
@pytest.mark.parametrize("reverse", [False, True])
def test_each_shared_parameter_belongs_to_each_model_before_deduplication(tmp_path, source, reverse):
    fields = ["热管", "tbp"]
    expected = [True, True, False, True]
    if reverse:
        fields.reverse()
        expected = [False, True, True, True]
    query = "；".join(f"AH-SAMPLE2 和 AH-SAMPLE1 的{source}里{field}是多少？" for field in fields)
    response = comparison_index(tmp_path).search("Products", query)
    assert response["responseMode"] == "partial_evidence"
    scopes = response["evidenceScopes"]
    assert [s["returned"] for s in scopes] == expected
    for scope, (field, sku) in zip(scopes, [(f, n) for f in fields for n in (2, 1)], strict=True):
        assert field in scope["query"] and f"ah-sample{sku}" in scope["query"]
        assert f"ah-sample{3 - sku}" not in scope["query"]
        assert scope["relativePath"].endswith(f"/{sku}.md")
    assert [r["relativePath"] for r in response["results"]] == [s["relativePath"] for s in scopes[:2]]


@pytest.mark.parametrize(("query", "expected"), [
    ("参数表 AH-SAMPLE2 和 AH-SAMPLE1 的热管；参数表 AH-SAMPLE2 和 AH-SAMPLE1 的TBP", [True, True, False, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 TBP；AH-SAMPLE1 和 AH-SAMPLE2 参数表 另一字段", [True, False, False, True]),
    ("AH-SAMPLE2 和 AH-SAMPLE1 供电接口；AH-SAMPLE2 和 AH-SAMPLE1 参数表 TBP", [True, True, False, True]),
    ("AH-SAMPLE2 和 AH-SAMPLE1 供电接口；AH-SAMPLE2 和 AH-SAMPLE1 显存类型", [True, True, False, False]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 完整参数附件核验记录；AH-SAMPLE1 和 AH-SAMPLE2 热管", [True, True, False, False]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE2 和 AH-SAMPLE1 参数表 热管", [True, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE1 参数表 热管", [True, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE2 和 AH-SAMPLE1 产品参数表 热管", [True, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE1 参数附件核验 热管", [True, True]),
    ("AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE1 和 AH-SAMPLE2 参数表 加长版热管", [True, True, False, False]),
])
def test_deduplication_distinguishes_the_actual_product_requests(tmp_path, query, expected):
    response = comparison_index(tmp_path).search("Products", query)
    assert [s["returned"] for s in response["evidenceScopes"]] == expected
    assert len(response["results"]) == 2


def test_a_limited_comparison_keeps_every_field_of_the_omitted_product(tmp_path):
    query = "AH-SAMPLE1 和 AH-SAMPLE2 参数表 热管；AH-SAMPLE1 和 AH-SAMPLE2 参数表 TBP"
    response = comparison_index(tmp_path).search("Products", query, limit=1)
    assert len(response["results"]) == 1
    assert [s["returned"] for s in response["evidenceScopes"]] == [True, False, True, False]
    assert "AH-SAMPLE1" in response["answerGuidance"] and "AH-SAMPLE2" not in response["answerGuidance"]


def test_expanded_product_parameter_budget_is_checked_before_scan(tmp_path, monkeypatch):
    index = comparison_index(tmp_path)
    pairs = [f"AH-SAMPLE1 和 AH-SAMPLE2 参数表 字段{i}" for i in range(9)]
    at_limit = "；".join(pairs[:8] * 2)
    assert len(index.search("Products", at_limit)["evidenceScopes"]) == 16
    monkeypatch.setattr(index, "_current_snapshot", lambda: pytest.fail("oversized query scanned materials"))
    with pytest.raises(ValueError, match="segments"):
        index.search("Products", "；".join(pairs))


def test_sharing_parameter_conditions_does_not_rewrite_other_queries():
    boards = "AH-SAMPLE1 和 AH-SAMPLE2"
    question = f"{boards} 参数表 TBP；{boards} 参数表 热管"
    assert len(_prepare_query(question).targets) == 3
    assert len(_prepare_query(question, products=True).targets) == 4
    for first, second in [("质保", "新闻"), ("Win10 驱动", "Win7 驱动")]:
        ordinary = f"{boards} {first}；{boards} {second}"
        assert _prepare_query(ordinary, products=True) == _prepare_query(ordinary)
