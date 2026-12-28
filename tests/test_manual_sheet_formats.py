"""Display values must agree in original fragments, review candidates and rereads."""

import pytest

from tests.scenario_fixtures_office import _Package, _R, _X
from vastarmorai_service_manager.materials_sync import knowledge_files, xlsx


_FORMATS = """
<numFmts count="4"><numFmt numFmtId="164" formatCode=";;;"/>
<numFmt numFmtId="165" formatCode="0.0%"/><numFmt numFmtId="166" formatCode="yyyy-mm-dd hh:mm:ss"/>
<numFmt numFmtId="167" formatCode="0.0&quot; Hz&quot;"/></numFmts>
<cellStyleXfs><xf numFmtId="0"/><xf numFmtId="164"/></cellStyleXfs>
<cellXfs><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="9"/><xf numFmtId="10"/>
<xf numFmtId="14"/><xf numFmtId="165"/><xf numFmtId="166"/><xf numFmtId="167"/>
<xf xfId="1" applyNumberFormat="0" numFmtId="0"/><xf numFmtId="22"/><xf numFmtId="49"/></cellXfs>"""


def _book(rows, *, formats=_FORMATS, properties="", before="", shared=False):
    main = "xl/workbook.xml"
    package = _Package(main)
    package.part(main, "spreadsheetml.sheet.main",
                 f'<workbook xmlns="{_X}" xmlns:r="{_R}">{properties}<sheets>'
                 '<sheet name="测试" sheetId="1" r:id="sheet"/></sheets></workbook>')
    package.part("xl/worksheets/sheet1.xml", "spreadsheetml.worksheet",
                 f'<worksheet xmlns="{_X}">{before}<sheetData>{rows}</sheetData></worksheet>')
    links = [("sheet", "worksheet", "worksheets/sheet1.xml")]
    if formats is not None:
        package.part("xl/format.xml", "spreadsheetml.styles",
                     f'<styleSheet xmlns="{_X}">{formats}</styleSheet>')
        links.append(("formats", "styles", "format.xml"))
    if shared:
        package.part("xl/sharedStrings.xml", "spreadsheetml.sharedStrings",
                     f'<sst xmlns="{_X}"><si><t>隐藏共享文字</t></si></sst>')
        links.append(("strings", "sharedStrings", "sharedStrings.xml"))
    package.links(main, *links)
    return package.finish()


def _read(data, **opts):
    part, = knowledge_files.iter_fragments("手工录入.xlsx", data, manual=True, **opts)
    return part


def test_hidden_numbers_text_and_inherited_formats_never_enter_evidence():
    data = _book("""
    <row r="1"><c r="A1" s="1"><v>987654</v></c><c r="B1" s="1" t="s"><v>0</v></c>
    <c r="C1" s="1" t="inlineStr"><is><t>隐藏文字</t></is></c><c r="D1" s="8" t="str"><v>内部</v></c>
    <c r="E1"><v>12345</v></c><c r="F1" s="10" t="inlineStr"><is><t>公开</t></is></c></row>
    <row r="2" s="1" customFormat="1"><c r="A2"><v>999</v></c><c r="B2" s="0"><v>42</v></c></row>
    """, before='<cols><col min="5" max="5" style="1"/></cols>', shared=True)
    for opts in ({}, {"outline": True, "outline_text": True}, {"product_columns": True}):
        assert _read(data, **opts)["text"] == "F1=公开\nB2=42"


def test_percent_and_calendar_formats_replace_storage_values():
    data = _book("""
    <row r="1"><c r="A1" s="2"><v>0.125</v></c><c r="B1" s="3"><v>-0.75</v></c>
    <c r="C1" s="5"><v>0.2095</v></c><c r="D1" s="4"><v>45292</v></c>
    <c r="E1" s="6"><v>45292.5</v></c><c r="F1" s="9"><v>61.25</v></c>
    <c r="G1" s="7"><v>7654</v></c><c r="H1" s="4"><v>60</v></c><c r="I1"><v>27</v></c></row>
    """)
    assert _read(data)["text"] == ("A1=13%\tB1=-75.00%\tC1=21.0%\tD1=2024-01-01\t"
                                    "E1=2024-01-01 12:00:00\tF1=1900-03-01 06:00\tI1=27")
    mac = _book('<row r="1"><c r="A1" s="4"><v>0</v></c></row>', properties='<workbookPr date1904="1"/>')
    assert _read(mac)["text"] == "A1=1904-01-01"


def test_default_style_and_a_sheet_that_hides_zeroes():
    formats = _FORMATS.replace('<cellXfs><xf numFmtId="0"/>', '<cellXfs><xf numFmtId="164"/>')
    book = _book("""
    <row r="1"><c r="A1"><v>999</v></c><c r="B1" s="2"><v>0.0</v></c>
    <c r="C1" s="2"><v>0.25</v></c><c r="D1" t="inlineStr"><is><t>隐藏</t></is></c></row>
    """, formats=formats, before='<sheetViews><sheetView workbookViewId="0" showZeros="0"/></sheetViews>')
    assert _read(book)["text"] == "C1=25%"


def test_ambiguous_inherited_visibility_does_not_fall_back_to_general():
    styles = _FORMATS.replace("</cellXfs>", '<xf xfId="1" numFmtId="0"/>'
                              '<xf numFmtId="164" applyNumberFormat="0"/></cellXfs>')
    book = _book("""
    <row r="1"><c r="A1" s="11"><v>765</v></c><c r="B1" s="12" t="str"><v>私有</v></c>
    <c r="C1" s="3"><v>0.147</v></c></row>
    """, formats=styles)
    assert _read(book)["text"] == "C1=14.70%"


def test_date_style_does_not_publish_a_hidden_time_or_an_invalid_serial():
    data = _book("""
    <row r="1"><c r="A1" s="4" t="d"><v>2024-04-14T17:11:22</v></c>
    <c r="B1" s="4" t="d"><v>80665</v></c><c r="C1" s="4"><v>1</v></c>
    <c r="D1" s="4"><v>59</v></c><c r="E1" s="4"><v>2958466</v></c></row>
    """)
    assert _read(data)["text"] == "A1=2024-04-14\tC1=1900-01-01\tD1=1900-02-28"


@pytest.mark.parametrize("style,fraction,clock,expected", [
    (6, "00001", "00:00:00.864", "2024-01-01 00:00:01"),
    (6, "00015625", "00:00:13.5", "2024-01-01 00:00:14"),
    (6, "999999", "23:59:59.913600", "2024-01-02 00:00:00"),
    (9, "00034375", "00:00:29.7", "2024-01-01 00:00"),
    (9, "003125", "00:04:30", "2024-01-01 00:05"),
    (9, "9997", "23:59:34.080", "2024-01-02 00:00"),
    (4, "999999", "23:59:59.913600", "2024-01-01"),
    (11, "999999", "23:59:59.913600", "00:00:00"),
    (12, "9997", "23:59:34.080", "00:00"),
])
def test_calendar_uses_the_same_display_precision_for_serial_and_iso_dates(style, fraction, clock, expected):
    styles = _FORMATS.replace("</cellXfs>", '<xf numFmtId="21"/><xf numFmtId="20"/></cellXfs>')
    data = _book(f'<row r="1"><c r="A1" s="{style}"><v>45292.{fraction}</v></c>'
                 f'<c r="B1" s="{style}" t="d"><v>2024-01-01T{clock}</v></c></row>', formats=styles)
    assert _read(data)["text"] == f"A1={expected}\tB1={expected}"


def test_calendar_omits_a_carry_beyond_the_last_representable_date():
    data = _book("""
    <row r="1"><c r="A1" s="6"><v>2958465.999999</v></c>
    <c r="B1" s="6" t="d"><v>9999-12-31T23:59:59.913600</v></c>
    <c r="C1" s="4"><v>2958465.999999</v></c></row>
    """)
    assert _read(data)["text"] == "C1=9999-12-31"


def test_calendar_does_not_round_a_serial_up_to_the_halfway_point_before_display():
    data = _book("""
    <row r="1"><c r="A1" s="6"><v>45292.000156249999999999999999999999999999</v></c>
    <c r="B1" s="9"><v>45292.003124999999999999999999999999999999</v></c></row>
    """)
    assert _read(data)["text"] == "A1=2024-01-01 00:00:13\tB1=2024-01-01 00:04"


def test_product_fields_cannot_reintroduce_a_hidden_header():
    rows = """<row r="1"><c r="A1" s="1" t="inlineStr"><is><t>内部机型</t></is></c></row>
    <row r="2"><c r="A2" t="inlineStr"><is><t>型号：&#10;AH-1234</t></is></c></row>
    <row r="3"><c r="A3" t="inlineStr"><is><t>占用率</t></is></c></row>
    <row r="4"><c r="A4"><v>27</v></c></row>"""
    hidden = _book(rows)
    assert "内部机型" not in str(_read(hidden, product_columns=True))
    assert xlsx.local_fields(hidden) == {}
    visible = _book(rows.replace('s="1"', 's="0"').replace('r="A4"', 'r="A4" s="2"').replace('>27<', '>0.27<'))
    field, = _read(visible, product_columns=True)["productCells"]
    assert field["value"] == "27%" and "27%" in field["text"]

    # A removed label and a removed value must not turn the remaining value
    # and next label into a plausible adjacent product field.
    shifted = rows.replace('s="1"', 's="0"').replace('r="A3"', 'r="A3" s="1"') + """
    <row r="5"><c r="A5" t="inlineStr"><is><t>峰值</t></is></c></row>
    <row r="6"><c r="A6" s="1"><v>33</v></c></row>"""
    assert xlsx.local_fields(_book(shifted)) == {}


@pytest.mark.parametrize("formats", [
    None, _FORMATS, _FORMATS.replace('count="4"', 'count="5"'),
    _FORMATS.replace('numFmtId="167"', 'numFmtId="164"', 1), _FORMATS.replace('xfId="1"', 'xfId="19"'),
], ids=["missing", "index", "count", "duplicate", "parent"])
def test_malformed_style_references_do_not_admit_raw_values(formats):
    style = "99" if formats == _FORMATS else "1"
    with pytest.raises(ValueError):
        _read(_book(f'<row r="1"><c r="A1" s="{style}"><v>987</v></c><c r="B1"><v>1</v></c></row>',
                    formats=formats))
