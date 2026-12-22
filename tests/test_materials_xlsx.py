"""Exercise the packaged parameter tables and small in-memory counterexamples."""

from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from vastarmorai_service_manager.materials_sync import xlsx


ROOT = Path(__file__).resolve().parents[1] / "src/vastarmorai-materials"
LINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def workbook(*, code="AH-01", summary="", sheets=1, extra=None, label="散热", value="涡轮散热",
             cell=None, sheet_prefix="", row_attrs="", value_row=7):
    """Reverse worksheet targets so a parser that assumes tab order will misidentify the source."""
    parts = {"[Content_Types].xml": "<Types/>"}
    rels, names = [], []
    for i in range(1, sheets + 1):
        part = f"worksheets/sheet{sheets + 1 - i}.xml"
        names.append(f'<sheet name="参数{i}" sheetId="{i}" r:id="r{i}"/>')
        rels.append(f'<Relationship Id="r{i}" Type="{LINK}/worksheet" Target="{part}"/>')
        sku = code[i - 1] if isinstance(code, tuple) else code
        data = f'<is><t>{value}</t></is>' if cell is None else cell
        parts["xl/" + part] = (
            f'{sheet_prefix}<worksheet xmlns="{MAIN}"><sheetData>'
            '<row r="1"><c r="B1" t="inlineStr"><is><t>官网产品</t></is></c></row>'
            f'<row r="4"><c r="B4" t="inlineStr"><is><t>型号：\n{sku}\n{summary}</t></is></c></row>'
            f'<row r="6" {row_attrs}><c r="B6" t="inlineStr"><is><r><t>{label}</t></r></is></c></row>'
            f'<row r="{value_row}"><c r="B{value_row}" t="inlineStr">{data}</c></row>'
            '</sheetData></worksheet>'
        )
    parts["xl/workbook.xml"] = (
        f'<workbook xmlns="{MAIN}" xmlns:r="{LINK}"><sheets>{"".join(names)}</sheets></workbook>'
    )
    parts["xl/_rels/workbook.xml.rels"] = f'<Relationships>{"".join(rels)}</Relationships>'
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        for path, payload in (parts | (extra or {})).items():
            archive.writestr(path, payload)
    return out.getvalue()


def test_packaged_workbooks_reproduce_the_historical_parameter_audit():
    manifest = json.loads((ROOT / "_maintenance/source-manifest.json").read_bytes())
    products = {item["source_url"]: item for item in manifest["products"]}
    attachments = manifest["parameter_attachments"]
    fields, statuses = Counter(), Counter()
    incomplete, absent, differences = set(), set(), set()
    assert len({entry["sha256"] for entry in attachments["items"]}) == 39
    for entry in attachments["items"]:
        data = (ROOT / entry["document_path"]).read_bytes()
        for product in entry["products"]:
            row = products[product["url"]]
            body = (ROOT / row["document_path"]).read_text(encoding="utf-8")
            overview = body.partition("## 官网概览")[2].partition("## 完整规格")[0]
            facts = {
                "skus": row["model"].split("/"),
                "overview": re.findall(r"^\| (.+?) \| (.+?) \|$", overview, re.M)[2:],
                "specifications": [(f["name"], f["value"]) for f in row["specifications"]],
            }
            if row["model"] == "AH-9070XT16TVCCBRG8R":
                with pytest.raises(ValueError, match="未匹配"):
                    xlsx.candidates(data, facts)
                absent.add(row["model"])
                continue
            for fact in xlsx.candidates(data, facts):
                assert fact["scope"] in facts["skus"] and fact["method"] == "xlsx"
                assert fact["condition"] == ("短背板" if fact["scope"] == "AH-9060XTLP16TSSB3N" else "")
                statuses[fact["status"]] += 1
                if fact["text"].startswith("参数表未覆盖"):
                    incomplete.add(fact["scope"])
                else:
                    assert re.fullmatch(r".+![A-Z]+\d+", fact["locator"])
                    if "有差异" in fact["basis"]:
                        fields[fact["text"].split("：")[0]] += 1
                        if "完整规格" in fact["basis"]:
                            differences.add(row["model"])
    assert absent == {"AH-9070XT16TVCCBRG8R"}
    assert incomplete == {"AH-907016DC5PRW4R", "AH-907016DC5PR4R"}
    assert statuses == {"matched": 1440, "pending": 5, "conflict": 34}
    assert fields == {"显卡尺寸": 21, "建议电源": 5, "基础频率": 1, "游戏频率": 1, "加速频率": 1, "Infinity cache": 1}
    assert len(differences) == attachments["summary"]["products_with_differences"]


def test_unknown_parameter_is_pending_and_shared_sku_must_match_exactly():
    data = workbook(code="AH-01  长背板\nAH-02  短背板", summary="显存位宽：\n256bit")
    facts = {"skus": ["AH-02", "AH-010"], "overview": [["显存位宽", "256 bit"]]}
    width, heat, missing = xlsx.candidates(data, facts)
    assert width["locator"] == "参数1!B4" and width["status"] == "matched"
    assert heat["locator"] == "参数1!B7" and heat["text"] == "散热：涡轮散热"
    assert heat["scope"] == "AH-02" and "短背板" in heat["basis"] and heat["status"] == "pending"
    assert width["condition"] == heat["condition"] == "短背板"
    assert missing["status"] == "conflict" and missing["scope"] == "AH-010"
    with pytest.raises(ValueError, match="未匹配"):
        xlsx.candidates(data, {"skus": ["AH-010"]})


@pytest.mark.parametrize("official", [[], [["TBP", "300W"]]])
def test_conflicting_summary_and_detail_are_both_ineligible(official):
    data = workbook(code="AH-01 短背板", summary="T bP：\n300 W\n灯效：\n无", label="TBP", value="310W")
    summary, unrelated, detail = xlsx.candidates(data, {"skus": ["AH-01"], "specifications": official})
    assert unrelated["status"] == "pending"
    assert summary["condition"] == detail["condition"] == unrelated["condition"] == "短背板"
    assert summary["status"] == detail["status"] == "conflict"
    assert "不一致" in summary["basis"] and "不一致" in detail["basis"]
    assert summary["locator"] == "参数1!B4" and detail["locator"] == "参数1!B7"


def test_matching_fields_keep_conditions_separate_for_each_product():
    data = workbook(code="AH-01 长背板\nAH-02 短背板", summary="散 热：\n涡轮 散热")
    facts = xlsx.candidates(data, {"skus": ["AH-01", "AH-02"]})
    assert len(facts) == 4 and all(row["status"] == "pending" for row in facts)
    assert {(row["scope"], row["condition"]) for row in facts} == {("AH-01", "长背板"), ("AH-02", "短背板")}


def test_relationships_choose_sheet_and_conflicts_include_the_other_panel():
    data = workbook(code=("AH-01", "AH-02"), sheets=2)
    fact, = xlsx.candidates(data, {"skus": ["AH-02"], "overview": [["散热", "被动散热"]]})
    assert fact["locator"] == "参数2!B7"
    assert fact["status"] == "conflict" and "被动散热" in fact["basis"]


def test_truncated_package_does_not_supply_partial_facts():
    with pytest.raises(ValueError, match="压缩包"):
        xlsx.candidates(workbook()[:-32], {"skus": ["AH-01"]})


@pytest.mark.parametrize(("label", "attached", "page", "status"), [
    ("输出接口", "DP x 2，HDMI x 1", "DP x 2 HDMI x 1", "matched"),
    ("显存频率", "Up to 1550MHZ", "Up to 1550 MHz", "matched"),
    ("显卡尺寸", "100 x 10 mm", "10 x 100 mm", "conflict"),
    ("显存频率", "Up to 1550MHZ", "1550 MHz", "conflict"),
    ("建议电源", "800W以上", "800W", "conflict"),
    ("建议电源", "80  0 W", "800 W", "conflict"),
    ("显存大小", "16 Gb", "16 GB", "conflict"),
])
def test_official_values_keep_conditions_and_units(label, attached, page, status):
    fact, = xlsx.candidates(workbook(label=label, value=attached),
                            {"skus": ["AH-01"], "specifications": [[label, page]]})
    assert fact["status"] == status and page in fact["basis"]


@pytest.mark.parametrize(("options", "error"), [
    ({"sheets": 2}, "多列"),
    ({"cell": "<f>1+1</f><v>2</v>"}, "公式"),
    ({"sheet_prefix": "<!DOCTYPE worksheet>"}, "DTD"),
    ({"extra": {"xl/vbaProject.bin": b""}}, "宏"),
    ({"extra": {"xl/externalLinks/externalLink1.xml": "<xml/>"}}, "外部引用"),
    ({"extra": {"_rels/.rels": '<Relationship TargetMode="External" Target="other.xlsx"/>'}}, "外部引用"),
    ({"extra": {"[Content_Types].xml": '<Override ContentType="macroEnabled"/>'}}, "宏"),
    ({"extra": {"xl/sharedStrings.xml": "<sst>"}}, "XML"),
    ({"row_attrs": 'hidden="1"'}, "隐藏"),
    ({"value_row": 8}, "不相邻"),
    ({"code": "AH-01\nAH-01"}, "型号重复"),
    ({"label": "型号"}, "字段重复"),
])
def test_reject_ambiguity_and_nonstatic_parts(options, error):
    with pytest.raises(ValueError, match=error):
        xlsx.candidates(workbook(**options), {"skus": ["AH-01"]})


@pytest.mark.parametrize(("limit", "error"), [
    ("_MAX_INPUT", "输入过大"), ("_MAX_ENTRIES", "条目"), ("_MAX_EXPANDED", "展开大小"),
    ("_MAX_NODES", "节点"), ("_MAX_CELLS", "单元格"),
])
def test_limits_are_global_and_fail_before_returning_partial_results(monkeypatch, limit, error):
    data = workbook(sheets=2)
    monkeypatch.setattr(xlsx, limit, 5 if limit == "_MAX_CELLS" else 2)
    with pytest.raises(ValueError, match=error):
        xlsx.candidates(data, {"skus": ["AH-01"]})
