"""按用例提供的 XML 和图片在内存中组装最小 Office 文档。"""

from io import BytesIO
import posixpath
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


_BASE = "http://schemas.openxmlformats.org/"
REL = _BASE + "officeDocument/2006/relationships"
SHEET = _BASE + "spreadsheetml/2006/main"
_DRAW = _BASE + "drawingml/2006/main"
_CHART = _BASE + "drawingml/2006/chart"
_PPT = f'xmlns:p="{_BASE}presentationml/2006/main" xmlns:a="{_DRAW}" xmlns:r="{REL}"'


def pack(files: dict[str, str | bytes]) -> bytes:
    # 重读和回滚测试会比对同一原件的摘要，ZIP 时间戳不可随运行时间变化。
    buffer = BytesIO()
    with ZipFile(buffer, "w") as target:
        for path, content in files.items():
            entry = ZipInfo(path)
            entry.create_system = 0
            target.writestr(entry, content, ZIP_DEFLATED)
    return buffer.getvalue()


def office(main: str, parts: dict[str, tuple[str, str]], links: dict[str, list[tuple[str, str, str]]],
           images: dict[str, bytes] | None = None) -> bytes:
    files = dict(images or {})
    types = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>']
    for ext in sorted({name.rsplit(".", 1)[1] for name in files}):
        types.append(f'<Default Extension="{ext}" ContentType="image/{ext}"/>')
    for path, (kind, xml) in parts.items():
        files[path] = xml
        types.append(f'<Override PartName="/{path}" '
                     f'ContentType="application/vnd.openxmlformats-officedocument.{kind}+xml"/>')
    files["[Content_Types].xml"] = f'<Types xmlns="{_BASE}package/2006/content-types">{"".join(types)}</Types>'
    for owner, refs in {"": [("main", "officeDocument", main)], **links}.items():
        if refs:
            parent, name = posixpath.split(owner)
            body = "".join(f'<Relationship Id="{key}" Type="{REL}/{role}" Target="{path}"/>'
                           for key, role, path in refs)
            files[posixpath.join(parent, "_rels", name + ".rels")] = (
                f'<Relationships xmlns="{_BASE}package/2006/relationships">{body}</Relationships>')
    return pack(files)


def docx(body: str, *pictures: bytes, styles: str = "") -> bytes:
    main = "word/document.xml"
    links, images, parts = {main: []}, {}, {}
    for n, data in enumerate(pictures, 1):
        images[f"word/media/{n}.png"] = data
        links[main].append((f"p{n}", "image", f"media/{n}.png"))
        body += (f'<w:p><w:r><w:drawing><wp:inline><wp:docPr id="{n}" name="p{n}"/><a:graphic>'
                 f'<a:graphicData><pic:pic><pic:blipFill><a:blip r:embed="p{n}"/>'
                 '<a:stretch><a:fillRect/></a:stretch></pic:blipFill></pic:pic></a:graphicData>'
                 '</a:graphic></wp:inline></w:drawing></w:r></w:p>')
    parts[main] = ("wordprocessingml.document.main",
                   f'<w:document xmlns:w="{_BASE}wordprocessingml/2006/main" xmlns:r="{REL}" xmlns:a="{_DRAW}" '
                   f'xmlns:pic="{_BASE}drawingml/2006/picture" xmlns:wp="{_BASE}drawingml/2006/wordprocessingDrawing">'
                   f'<w:body>{body}</w:body></w:document>')
    if styles:
        parts["word/styles.xml"] = ("wordprocessingml.styles",
                                    f'<w:styles xmlns:w="{_BASE}wordprocessingml/2006/main">{styles}</w:styles>')
        links[main].append(("styles", "styles", "styles.xml"))
    return office(main, parts, links, images)


def worksheet(rows, *, before="", after=""):
    return (f'<worksheet xmlns="{SHEET}" xmlns:r="{REL}">{before}'
            f'<sheetData>{rows}</sheetData>{after}</worksheet>')


def xlsx(*sheet_xml: str, names: list[str], hidden=(), properties="", formats=None, shared=None,
         drawing=None) -> bytes:
    """工作表使用完整 XML。可选绘图指定工作表、锚点行和 PNG 或图表 XML。"""
    main = "xl/workbook.xml"
    links, images, parts, sheets = {main: []}, {}, {}, []
    for n, (name, xml) in enumerate(zip(names, sheet_xml, strict=True), 1):
        state = ' state="hidden"' if n in hidden else ""
        sheets.append(f'<sheet name={quoteattr(name)} sheetId="{n}" r:id="s{n}"{state}/>')
        parts[f"xl/worksheets/sheet{n}.xml"] = ("spreadsheetml.worksheet", xml)
        links[main].append((f"s{n}", "worksheet", f"worksheets/sheet{n}.xml"))
    parts[main] = ("spreadsheetml.sheet.main", f'<workbook xmlns="{SHEET}" xmlns:r="{REL}">{properties}'
                   f'<sheets>{"".join(sheets)}</sheets></workbook>')
    if formats is not None:
        links[main].append(("style", "styles", "format.xml"))
        parts["xl/format.xml"] = ("spreadsheetml.styles", f'<styleSheet xmlns="{SHEET}">{formats}</styleSheet>')
    if shared is not None:
        links[main].append(("str", "sharedStrings", "actual.xml"))
        parts["xl/actual.xml"] = ("spreadsheetml.sharedStrings",
                                  f'<sst xmlns="{SHEET}"><si><t>{escape(shared)}</t></si></sst>')
    if drawing:
        sheet, row, payload = drawing
        path = "xl/drawings/drawing1.xml"
        links[f"xl/worksheets/sheet{sheet}.xml"] = [("drawing", "drawing", "../drawings/drawing1.xml")]
        if isinstance(payload, bytes):
            images["xl/media/1.png"] = payload
            links[path] = [("pic", "image", "../media/1.png")]
            shape = ('<xdr:pic><xdr:nvPicPr><xdr:cNvPr id="1" name="pic"/></xdr:nvPicPr>'
                     '<xdr:blipFill><a:blip r:embed="pic"/></xdr:blipFill></xdr:pic>')
        else:
            parts["xl/charts/chart1.xml"] = ("drawingml.chart", payload)
            links[path] = [("chart", "chart", "../charts/chart1.xml")]
            shape = f'<xdr:graphicFrame>{_graphic("chart")}</xdr:graphicFrame>'
        parts[path] = ("drawing", f'<xdr:wsDr xmlns:xdr="{_BASE}drawingml/2006/spreadsheetDrawing" '
                       f'xmlns:a="{_DRAW}" xmlns:r="{REL}"><xdr:oneCellAnchor><xdr:from><xdr:col>0</xdr:col>'
                       f'<xdr:row>{row - 1}</xdr:row></xdr:from>{shape}</xdr:oneCellAnchor></xdr:wsDr>')
    return office(main, parts, links, images)


def chart(*points: tuple[str, int]) -> str:
    def values(column):
        items = "".join(f'<c:pt idx="{i}"><c:v>{escape(str(pair[column]))}</c:v></c:pt>'
                        for i, pair in enumerate(points))
        return f'<c:ptCount val="{len(points)}"/>{items}'

    return (f'<c:chartSpace xmlns:c="{_CHART}"><c:chart><c:plotArea><c:pieChart>'
            f'<c:ser><c:idx val="0"/><c:order val="0"/><c:cat><c:strLit>{values(0)}</c:strLit></c:cat>'
            f'<c:val><c:numLit>{values(1)}</c:numLit></c:val></c:ser></c:pieChart></c:plotArea>'
            '</c:chart></c:chartSpace>')


def _graphic(key):
    return (f'<a:graphic><a:graphicData uri="{_CHART}"><c:chart xmlns:c="{_CHART}" r:id="{key}"/>'
            '</a:graphicData></a:graphic>')


def _textbox(number, text, y, *, hidden=False):
    if not text:
        return ""
    flag = ' hidden="1"' if hidden else ""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="t{number}"{flag}/>'
            '<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm>'
            f'<a:off x="300000" y="{y}"/><a:ext cx="8400000" cy="600000"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            '<p:txBody><a:bodyPr/><a:p><a:r><a:rPr lang="zh-CN" sz="2000">'
            '<a:latin typeface="Liberation Sans"/><a:ea typeface="Noto Sans CJK SC"/></a:rPr>'
            f'<a:t>{escape(text)}</a:t></a:r></a:p></p:txBody></p:sp>')


def _contents(shapes):
    return ('<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
            f'<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>{shapes}</p:spTree></p:cSld>')


def _extension(data):
    return "gif" if data.startswith(b"GIF") else "png"


def pptx(*texts: str, hidden=(), notes=None, pictures=None, titles=None, hidden_shapes=None,
         charts=None, tables=None) -> bytes:
    """每个位置参数对应一页正文。各可选部件按从 1 起算的物理页码挂接。"""
    main = "ppt/presentation.xml"
    parts, links, ids, media = {}, {main: []}, [], {}
    for n, text in enumerate(texts, 1):
        ids.append(f'<p:sldId id="{255 + n}" r:id="s{n}"/>')
        links[main].append((f"s{n}", "slide", f"slides/slide{n}.xml"))
        path = f"ppt/slides/slide{n}.xml"
        links[path] = []
        shapes = _textbox(2, (titles or {}).get(n), 120000) + _textbox(3, text, 4190000)
        shapes += _textbox(4, (hidden_shapes or {}).get(n), 700000, hidden=True)
        if tables and n in tables:
            shapes += (f'<p:graphicFrame><a:graphic><a:graphicData>{tables[n]}'
                       '</a:graphicData></a:graphic></p:graphicFrame>')
        if notes and n in notes:
            links[path].append(("note", "notesSlide", f"../notesSlides/notesSlide{n}.xml"))
            note = _contents(_textbox(2, notes[n], 100000))
            parts[f"ppt/notesSlides/notesSlide{n}.xml"] = ("presentationml.notesSlide",
                                                          f'<p:notes {_PPT}>{note}</p:notes>')
        photos = (pictures or {}).get(n, ())
        if isinstance(photos, bytes):
            photos = (photos,)
        for i, data in enumerate(photos, 1):
            # 同一张图只写入一次。重复使用时保留同一关系与不同的形状编号。
            asset = media.setdefault(data, len(media) + 1)
            key = f"pic{asset}"
            link = (key, "image", f"../media/{asset}.{_extension(data)}")
            if link not in links[path]:
                links[path].append(link)
            width = 5400000 // len(photos)
            x = 300000 + (i - 1) * width
            shapes += (f'<p:pic><p:nvPicPr><p:cNvPr id="{5 + i}" name="pic{i}"/><p:cNvPicPr/><p:nvPr/>'
                       f'</p:nvPicPr><p:blipFill><a:blip r:embed="{key}"/><a:stretch><a:fillRect/></a:stretch>'
                       f'</p:blipFill><p:spPr><a:xfrm><a:off x="{x}" y="1000000"/>'
                       f'<a:ext cx="{width}" cy="2800000"/></a:xfrm>'
                       '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
        if charts and n in charts:
            links[path].append(("chart", "chart", f"../charts/chart{n}.xml"))
            parts[f"ppt/charts/chart{n}.xml"] = ("drawingml.chart", charts[n])
            shapes += ('<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="5" name="chart"/>'
                       '<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm>'
                       '<a:off x="300000" y="1000000"/><a:ext cx="5400000" cy="2800000"/></p:xfrm>'
                       f'{_graphic("chart")}</p:graphicFrame>')
        flag = ' show="0"' if n in hidden else ""
        parts[path] = ("presentationml.slide", f'<p:sld {_PPT}{flag}>{_contents(shapes)}</p:sld>')
    parts[main] = ("presentationml.presentation.main",
                   f'<p:presentation {_PPT}><p:sldIdLst>{"".join(ids)}</p:sldIdLst>'
                   '<p:sldSz cx="9144000" cy="5143500"/></p:presentation>')
    return office(main, parts, links, {f"ppt/media/{i}.{_extension(data)}": data for data, i in media.items()})
