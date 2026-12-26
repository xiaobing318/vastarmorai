"""Long tables keep measurement names, units and sparse addresses at both split boundaries."""

from io import BytesIO
from zipfile import ZipFile

import pytest

from tests.evidence_fixtures import accepted
from tests.pipeline_responses import staged

from tests.test_knowledge_files import _office, _R
from tests.test_knowledge_search import _search
from vastarmorai_service_manager.materials_sync import knowledge_worker as worker
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.knowledge_understand import extract


def _sheet(rows):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", '<workbook xmlns:r="http://schemas.openxmlformats.org/'
                        'officeDocument/2006/relationships"><sheet name="记录" r:id="s"/></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<rels><r Id="s" Target="worksheets/a.xml"/></rels>')
        xml = []
        for index, row in enumerate(rows, 1):
            cells = "".join(f'<c r="{col}{index}" t="inlineStr"><is><t>{value}</t></is></c>'
                            for col, value in zip("ABCD", row) if value)
            xml.append(f'<row r="{index}">{cells}</row>')
        archive.writestr("xl/worksheets/a.xml", "<worksheet>" + "".join(xml) + "</worksheet>")
    return buf.getvalue()


def _fragments(suffix, rows):
    data = _sheet(rows) if suffix == "xlsx" else "\n".join(",".join(row) for row in rows).encode()
    return [extract(part) for part in iter_fragments("long." + suffix, data)]


def _document(suffix, rows):
    word = suffix == "docx"
    p = "w" if word else "a"

    def paragraph(value):
        return f"<{p}:p><{p}:r><{p}:t>{value}</{p}:t></{p}:r></{p}:p>"

    def table(values, merged=False):
        output = []
        for i, row in enumerate(values):
            cells = []
            for j, value in enumerate(row):
                span = merged and i == 1 and j == 2
                attr = ' gridSpan="2"' if span and not word else ""
                content = paragraph(value)
                if span and word:
                    content = '<w:tcPr><w:gridSpan w:val="2"/></w:tcPr>' + content
                if not word:
                    content = f"<a:txBody>{content}</a:txBody>"
                cells.append(f"<{p}:tc{attr}>{content}</{p}:tc>")
            output.append(f"<{p}:tr>{''.join(cells)}</{p}:tr>")
        body = f"<{p}:tbl>{''.join(output)}</{p}:tbl>"
        return body if word else f"<p:graphicFrame><a:graphic><a:graphicData>{body}</a:graphicData></a:graphic></p:graphicFrame>"

    content = (paragraph("测试计划") + table(rows) + paragraph("另一条产线")
               + table([rows[0], ("A98", "ECO", "37", "54")])
               + table([rows[0], ("A97", "ECO", "59", "31")], merged=True))
    if word:
        return _office({"word/document.xml": '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                                              f'<w:body>{content}</w:body></w:document>'})
    return _office({
        "ppt/presentation.xml": f'<presentation {_R}><sldId r:id="s"/></presentation>',
        "ppt/_rels/presentation.xml.rels": '<rl><Relationship Id="s" Target="slides/a.xml"/></rl>',
        "ppt/slides/a.xml": '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                            f'<p:cSld><p:spTree>{content}</p:spTree></p:cSld></p:sld>',
    })


@pytest.mark.parametrize("suffix", ["docx", "pptx"])
def test_office_multiple_tables_are_independent_and_merged_cells_are_not_facts(suffix):
    rows = [("工位", "模式", "流量(L/min)", "P95温度(℃)")]
    rows += [(f"B{i}", "ECO", "42", "38") for i in range(390)]
    rows += [("A99", "ECO", "", "26"), ("A99", "BOOST", "61", "44")]
    parts = [extract(part) for part in iter_fragments("plan." + suffix, _document(suffix, rows))]
    assert parts[0]["text"] == "测试计划" and parts[-3]["text"] == "另一条产线"
    assert len(parts) >= 6 and len({p["location"] for p in parts}) == len(parts)
    assert not parts[-1]["candidates"] and "59" in parts[-1]["text"]
    head = "\t".join(rows[0])
    assert all(p["text"].startswith(head) and p["pending"] and all(f.startswith(head) for f in p["pending"])
               for p in parts[1:-3])
    entries = {"test": accepted({"dataset": "计量", "fragments": parts})}
    assert not _search(entries, "A99 工位 ECO 模式的流量")
    assert "61 L/min" in _search(entries, "A99 工位 BOOST 模式的流量")
    assert "37 L/min" in _search(entries, "A98 工位 ECO 模式的流量")
    assert not _search(entries, "A97 工位 ECO 模式的流量")


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("flow", ["", "57"])
def test_long_sparse_table_preserves_units_in_every_fragment_and_fact(suffix, flow):
    rows = [("工位", "模式", "流量(L/min)", "温度(℃)")]
    rows += [(f"B{i}", "ECO", "42", "38") for i in range(430)]
    rows += [("A99", "ECO", flow, "26"), ("A99", "BOOST", "61", "44")]
    parts = _fragments(suffix, rows)
    assert len(parts) >= 2
    head = parts[0]["text"].splitlines()[0]
    assert "流量(L/min)" in head
    assert all(p["text"].startswith(head + "\n") and len(p["text"]) <= 4096 for p in parts)
    facts = [f for p in parts for f in p["pending"]]
    assert len(facts) == len(rows) - 1 and all(not p["facts"] for p in parts)
    assert [r for p in parts for r in p["rows"]] == list(range(2, len(rows) + 1))
    assert all(f.startswith(head + "\n") and len(f) <= 384 for f in facts)
    entries = {"test": accepted({"dataset": "计量", "fragments": parts})}
    answer = _search(entries, "A99 工位 ECO 模式的流量")
    assert ("57 L/min" in answer if flow else not answer) and "26" not in answer
    assert "26 ℃" in _search(entries, "A99 工位 ECO 模式的温度")
    assert "61 L/min" in _search(entries, "A99 工位 BOOST 模式的流量")


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_raw_rows_never_approve_a_broken_row_or_invent_headers(suffix):
    head = ("工位", "模式", "流量(L/min)", "温度(℃)")
    for rows in ([head, ("A99", "ECO", "x" * 390, "26")],
                 [head, ("A99", "ECO", "x" * 4500, "26")],
                 [("A99", "ECO", "", "26")] * 510,
                 [("工位", "模式", "流量" * 300, "温度"), ("A99", "ECO", "", "26")]):
        parts = _fragments(suffix, rows)
        assert any("26" in p["text"] for p in parts)
        assert not any(p["facts"] for p in parts)
    short, = _fragments(suffix, [("A99", "ECO", "57 L/min", "26 ℃")])
    assert short["location"] and short["pending"] == [short["text"]] and not short["facts"]


async def test_table_reader_invalidates_old_layout_only_for_tabular_formats():
    for name in ("image.png", "SystemInfo.pdf", "https://example.org/a.csv", "doc.txt"):
        assert worker._processor(name, "v1") == "v1"
    for name in ("a.XLSX", "a.docx", "a.pptx"):
        assert worker._processor(name, "v1") != "v1"
    source = {"name": "a.csv", "data": b"place,flow\nA99,57\n", "related": {}}
    prior = {"processor": "v1", "hasVisual": False, "fragments": [{"location": "old", "text": "A99"}]}

    @staged
    async def generate(request):
        return {**extract(request.keywords["fragment"]), "summary": "工位流量表"}

    result = await worker.interpret(source, prior, {"processor": "v1", "fragments": prior["fragments"]},
                                    {"text": "v1"}, generate, lambda _: None, lambda: False)
    assert result["model"] == "v1" and result["processor"] == worker._processor("a.csv", "v1") != "v1"
    assert result["fragments"][0]["facts"] == ["place\tflow\nA99\t57"]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_a_long_complete_row_retains_its_header_and_final_unit(suffix):
    header = ("工位", "流量" * 210 + "(L/min)", "备注")
    value = ("C19", "12", "整行限定条件" * 170 + "不超过 45 kg")
    part, = _fragments(suffix, [header, value])
    text, = part["candidates"]
    assert text == part["text"] and "(L/min)" in text and text.endswith("45 kg")
    assert part["rows"] == [2] and part["literalCount"] == 1
    oversized = _fragments(suffix, [header, ("C19", "12", "x" * 4200 + "45 kg")])
    assert not any(p["candidates"] for p in oversized)


async def test_long_original_passages_are_verified_whole_and_never_as_cut_numbers():
    from tests.pipeline_responses import matching
    from vastarmorai_service_manager.materials_sync.knowledge_files import _MAX_TEXT

    long = "运行条件" * 261 + "连续压力上限 21 kPa"
    clipped = "x" * (_MAX_TEXT - 1) + "34.9 kPa"
    item = dict(name="limits.txt", data=(long + "\n" + clipped + "\n另一条完整数据").encode(), related={})
    witnesses = []

    async def generate(operation):
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "synthesize":
            return "测试数据"
        if operation.purpose == "align":
            witnesses.append(operation)
            return matching(operation)
        return {**extract(operation.keywords["fragment"]), "summary": "测试说明", "safety": "allowed"}

    result = await worker.interpret(item, {}, {}, dict(text="m", visual="v"), generate,
                                    lambda value: None, lambda: False)
    assert len(witnesses) == 2
    assert [text for p in result["fragments"] for text in p["candidates"]] == [long, "另一条完整数据"]
    assert [text for p in result["fragments"] for text in p["facts"]] == [long, "另一条完整数据"]
