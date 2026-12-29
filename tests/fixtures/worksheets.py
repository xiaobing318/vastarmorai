"""In-memory XLSX workbooks for official document readers."""
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile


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
