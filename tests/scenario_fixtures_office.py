"""OOXML fixtures with internal relationships and deterministic ZIP metadata.

Only generated model identifiers, numbers, captions and artwork are used. The
external-image negative contains an inert .invalid reference and never opens it.
"""
from __future__ import annotations

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

_BASE = "http://schemas.openxmlformats.org/"
_R = _BASE + "officeDocument/2006/relationships"
_A = _BASE + "drawingml/2006/main"
_CHART = _BASE + "drawingml/2006/chart"
_P = _BASE + "presentationml/2006/main"
_X = _BASE + "spreadsheetml/2006/main"
_W = _BASE + "wordprocessingml/2006/main"
_PNS = f'xmlns:p="{_P}" xmlns:a="{_A}" xmlns:r="{_R}"'
EXTERNAL = "https://catalog.invalid/staff-only.png"


class _Package:
    def __init__(self, main):
        self.files = {}
        self.types = {}
        self.links(".rels", ("main", "officeDocument", main))

    def part(self, name, kind, xml):
        self.files[name] = xml.encode("utf-8")
        self.types[name] = kind

    def links(self, owner, *entries):
        path, _, name = owner.rpartition("/")
        rels = f"{path}/_rels/{name}.rels" if path else "_rels/.rels"
        body = ""
        for reference, role, target in entries:
            mode = ' TargetMode="External"' if target == EXTERNAL else ""
            body += f'<Relationship Id="{reference}" Type="{_R}/{role}" Target="{target}"{mode}/>'
        self.files[rels] = f'<Relationships xmlns="{_BASE}package/2006/relationships">{body}</Relationships>'.encode()

    def finish(self):
        overrides = "".join(f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.'
                            f'{kind}+xml"/>' for name, kind in self.types.items())
        self.files["[Content_Types].xml"] = (
            f'<Types xmlns="{_BASE}package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            f'<Default Extension="xml" ContentType="application/xml"/>{overrides}</Types>').encode()
        out = BytesIO()
        with ZipFile(out, "w") as archive:
            for name, value in self.files.items():
                part = ZipInfo(name)
                part.create_system = 0
                archive.writestr(part, value, ZIP_DEFLATED)
        return out.getvalue()


def _chart(package, prefix, sku, eco, boost, *, public=False):
    # The same category and number caches are readable in a standalone slide and a workbook.
    title = f"{sku} · FPS" if public else f"{sku} / FPS"
    package.part(f"{prefix}/charts/chart1.xml", "drawingml.chart", f"""
<c:chartSpace xmlns:c="{_CHART}" xmlns:a="{_A}"><c:chart>
<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{title}</a:t></a:r></a:p></c:rich></c:tx></c:title>
<c:plotArea><c:layout/><c:barChart><c:barDir val="col"/><c:grouping val="clustered"/>
<c:ser><c:idx val="0"/><c:order val="0"/><c:tx><c:v>FPS</c:v></c:tx>
<c:cat><c:strLit><c:ptCount val="2"/><c:pt idx="0"><c:v>ECO</c:v></c:pt><c:pt idx="1"><c:v>BOOST</c:v></c:pt>
</c:strLit></c:cat><c:val><c:numLit><c:formatCode>0</c:formatCode><c:ptCount val="2"/>
<c:pt idx="0"><c:v>{eco}</c:v></c:pt><c:pt idx="1"><c:v>{boost}</c:v></c:pt></c:numLit></c:val></c:ser>
<c:dLbls><c:showVal val="1"/></c:dLbls><c:axId val="1"/><c:axId val="2"/></c:barChart>
<c:catAx><c:axId val="1"/><c:scaling/><c:axPos val="b"/><c:crossAx val="2"/></c:catAx>
<c:valAx><c:axId val="2"/><c:scaling/><c:axPos val="l"/><c:crossAx val="1"/></c:valAx>
</c:plotArea></c:chart></c:chartSpace>""")
    return (f'<a:graphic><a:graphicData uri="{_CHART}"><c:chart xmlns:c="{_CHART}" r:id="chart"/>'
            '</a:graphicData></a:graphic>')


def docx(sku: str, months: int, picture: bytes, private: str, *, external=False, public=False) -> bytes:
    main = "word/document.xml"
    package = _Package(main)
    package.links(main, ("figure", "image", EXTERNAL if external else "media/spec.png"))
    if not external:
        package.files["word/media/spec.png"] = picture
    attr = "link" if external else "embed"
    pic = _BASE + "drawingml/2006/picture"
    table = """<w:tc><w:p><w:r><w:t>返修步骤</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>寄回前</w:t></w:r></w:p><w:tbl><w:tblGrid><w:gridCol w:w="4400"/></w:tblGrid>
<w:tr><w:tc><w:p><w:r><w:t>拍照留存序列号</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl><w:p/></w:tc>"""
    if public:
        table = f"""<w:trPr><w:tblHeader/></w:trPr>
<w:tc><w:p><w:r><w:t>产品型号</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>返修说明</w:t></w:r></w:p></w:tc></w:tr><w:tr>
<w:tc><w:p><w:r><w:t>{sku}</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>寄回前请拍照留存序列号。</w:t></w:r></w:p></w:tc>"""
    package.part(main, "wordprocessingml.document.main", f"""
<w:document xmlns:w="{_W}" xmlns:r="{_R}" xmlns:a="{_A}"
 xmlns:wp="{_BASE}drawingml/2006/wordprocessingDrawing" xmlns:pic="{pic}"><w:body>
<w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>{sku} 产品说明书</w:t></w:r></w:p>
<w:p><w:r><w:t>功耗规格见下图。切换模式前请退出测试程序。</w:t></w:r></w:p>
<w:p><w:r><w:drawing><wp:inline><wp:extent cx="4572000" cy="2286000"/>
<wp:docPr id="1" name="功耗规格"/><a:graphic><a:graphicData uri="{pic}"><pic:pic>
<pic:nvPicPr><pic:cNvPr id="1" name="规格截图"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:{attr}="figure"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="4572000" cy="2286000"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>
</wp:inline></w:drawing></w:r></w:p>
<w:p><w:r><w:br w:type="page"/><w:t>售后政策</w:t></w:r></w:p>
<w:p><w:r><w:t>{sku} 自签收日起保修 {months} 个月。</w:t></w:r>
<w:r><w:rPr><w:vanish/></w:rPr><w:t>{private}</w:t></w:r></w:p>
<w:tbl><w:tblGrid><w:gridCol w:w="2000"/><w:gridCol w:w="4800"/></w:tblGrid><w:tr>
{table}</w:tr></w:tbl>
<w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr></w:body></w:document>""")
    return package.finish()


def xlsx(sku: str, price: int, eco: int, boost: int, private: str, *, public=False) -> bytes:
    main = "xl/workbook.xml"
    package = _Package(main)
    package.part(main, "spreadsheetml.sheet.main", f"""
<workbook xmlns="{_X}" xmlns:r="{_R}"><sheets>
<sheet name="报价" sheetId="1" r:id="price"/><sheet name="性能" sheetId="2" r:id="bench"/>
<sheet name="内部" sheetId="3" state="hidden" r:id="staff"/></sheets></workbook>""")
    package.links(main, *((name, "worksheet", f"worksheets/sheet{i}.xml")
                          for i, name in enumerate(("price", "bench", "staff"), 1)))

    def row(i, values, *, hidden=False, formula=""):
        cells = []
        for col, value in zip("ABCDE", values):
            if value is None:
                continue
            ref = f"{col}{i}"
            if isinstance(value, int):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>')
        return f'<row r="{i}" hidden="{int(hidden)}">{"".join(cells)}{formula}</row>'

    sheets = [
        row(1, ("型号", "含税单价（元）", None, "数量", "合计"))
        + row(2, (sku, price, None, 2), formula=f'<c r="E2"><f>B2*D2</f><v>{price * 2}</v></c>')
        + row(3, (f"{private}-ROW",), hidden=True)
        + row(4, ("报价仅适用于华东地区",)),
        row(1, ("型号", "模式", "帧率（FPS）")) + row(2, (sku, "ECO", eco)) + row(3, (sku, "BOOST", boost)),
        row(1, (f"{private}-SHEET",)),
    ]
    for i, rows in enumerate(sheets, 1):
        extra = {1: '<mergeCells count="1"><mergeCell ref="A4:E4"/></mergeCells>',
                 2: '<drawing r:id="drawing"/>'}.get(i, "")
        package.part(f"xl/worksheets/sheet{i}.xml", "spreadsheetml.worksheet",
                     f'<worksheet xmlns="{_X}" xmlns:r="{_R}"><cols><col min="1" max="5" width="22" customWidth="1"/>'
                     f'</cols><sheetData>{rows}</sheetData>{extra}</worksheet>')
    drawing = "xl/drawings/drawing1.xml"
    package.links("xl/worksheets/sheet2.xml", ("drawing", "drawing", "../drawings/drawing1.xml"))
    package.links(drawing, ("chart", "chart", "../charts/chart1.xml"))
    graphic = _chart(package, "xl", sku, eco, boost, public=public)
    package.part(drawing, "drawing", f"""
<xdr:wsDr xmlns:xdr="{_BASE}drawingml/2006/spreadsheetDrawing" xmlns:a="{_A}" xmlns:r="{_R}"><xdr:oneCellAnchor>
<xdr:from><xdr:col>0</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>4</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>
<xdr:ext cx="4572000" cy="2286000"/><xdr:graphicFrame macro=""><xdr:nvGraphicFramePr>
<xdr:cNvPr id="2" name="性能图表"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr>
<xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm>{graphic}</xdr:graphicFrame>
<xdr:clientData/></xdr:oneCellAnchor></xdr:wsDr>""")
    return package.finish()


def _masters(package):
    """A real slide master, blank layout, notes master and theme keep page geometry portable."""
    master = "ppt/slideMasters/slideMaster1.xml"
    layout = "ppt/slideLayouts/slideLayout1.xml"
    notes = "ppt/notesMasters/notesMaster1.xml"
    package.links(master, ("layout", "slideLayout", "../slideLayouts/slideLayout1.xml"),
                  ("theme", "theme", "../theme/theme1.xml"))
    package.links(layout, ("master", "slideMaster", "../slideMasters/slideMaster1.xml"))
    package.links(notes, ("theme", "theme", "../theme/theme1.xml"))
    names = ("dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6",
             "hlink", "folHlink")
    colors = ("142737", "FFFFFF", "254B68", "EDF2FA", "205CAD", "069374", "BF4343", "8E731C", "155062", "6283C1",
              "194BA1", "804890")
    scheme = "".join(f'<a:{name}><a:srgbClr val="{rgb}"/></a:{name}>' for name, rgb in zip(names, colors, strict=True))
    fill = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    font = '<a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/>'
    package.part("ppt/theme/theme1.xml", "theme", f"""
<a:theme xmlns:a="{_A}" name="Demo"><a:themeElements><a:clrScheme name="Demo">{scheme}</a:clrScheme>
<a:fontScheme name="Demo"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme>
<a:fmtScheme name="Demo"><a:fillStyleLst>{fill * 3}</a:fillStyleLst>
<a:lnStyleLst>{("<a:ln>" + fill + "</a:ln>") * 3}</a:lnStyleLst>
<a:effectStyleLst>{"<a:effectStyle><a:effectLst/></a:effectStyle>" * 3}</a:effectStyleLst>
<a:bgFillStyleLst>{fill * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>""")
    mapping = ('<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
               'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>')
    package.part(master, "presentationml.slideMaster", f'<p:sldMaster {_PNS}>{_tree("")}{mapping}'
                 '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="layout"/></p:sldLayoutIdLst></p:sldMaster>')
    package.part(layout, "presentationml.slideLayout",
                 f'<p:sldLayout {_PNS} type="blank">{_tree("")}</p:sldLayout>')
    package.part(notes, "presentationml.notesMaster", f'<p:notesMaster {_PNS}>{_tree("")}{mapping}</p:notesMaster>')


def _tree(shapes):
    return ('<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name="Group"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            f'<p:grpSpPr/>{shapes}</p:spTree></p:cSld>')


def _shape(i, text, x=400000, y=240000, *, hidden=False, notes=False):
    placeholder = '<p:ph type="body" idx="1"/>' if notes else ""
    return f"""
<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}" hidden="{int(hidden)}"/><p:cNvSpPr txBox="1"/>
<p:nvPr>{placeholder}</p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/>
<a:ext cx="5200000" cy="1000000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="zh-CN" sz="2000">
<a:latin typeface="Fixture Missing Latin"/><a:ea typeface="Fixture Missing CJK"/></a:rPr>
<a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"""


def pptx(sku: str, eco: int, boost: int, days: int, picture: bytes, private: str, *, public=False) -> bytes:
    main = "ppt/presentation.xml"
    package = _Package(main)
    _masters(package)
    package.files["ppt/media/product.png"] = picture
    graphic = _chart(package, "ppt", sku, eco, boost, public=public)
    condition = "测试条件为 1080p · 高画质。" if public else "条件：1080p / 高画质"
    photo = """
<p:pic><p:nvPicPr><p:cNvPr id="3" name="产品正面"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
<p:blipFill><a:blip r:embed="image"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
<p:spPr><a:xfrm><a:off x="500000" y="1300000"/><a:ext cx="7000000" cy="3500000"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>"""
    chart = f"""
<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="3" name="测试结果"/><p:cNvGraphicFramePr/><p:nvPr/>
</p:nvGraphicFramePr><p:xfrm><a:off x="300000" y="1200000"/><a:ext cx="6700000" cy="4600000"/></p:xfrm>
{graphic}</p:graphicFrame>"""
    slides = [
        (_shape(2, f"{sku} 产品演示") + photo, ("image", "image", "../media/product.png")),
        (_shape(2, f"{sku} 游戏性能") + chart + _shape(4, condition, 7400000, 2400000)
         + _shape(5, f"{private}-SHAPE", hidden=True), ("chart", "chart", "../charts/chart1.xml")),
        (_shape(2, f"{private}-SLIDE"), None),
        (_shape(2, f"{sku} 客户服务") + _shape(3, f"收件后 {days} 个工作日内反馈检测结果。", 1200000, 1700000),
         ("notes", "notesSlide", "../notesSlides/notesSlide1.xml")),
    ]
    refs = [("master", "slideMaster", "slideMasters/slideMaster1.xml"),
            ("notes", "notesMaster", "notesMasters/notesMaster1.xml")]
    ids = ""
    for i, (body, link) in enumerate(slides, 1):
        name = f"slides/slide{i}.xml"
        refs.append((f"s{i}", "slide", name))
        ids += f'<p:sldId id="{255 + i}" r:id="s{i}"/>'
        package.part("ppt/" + name, "presentationml.slide",
                     f'<p:sld {_PNS} show="{int(i != 3)}">{_tree(body)}</p:sld>')
        package.links("ppt/" + name, ("layout", "slideLayout", "../slideLayouts/slideLayout1.xml"),
                      *((link,) if link else ()))
    notes = "ppt/notesSlides/notesSlide1.xml"
    package.part(notes, "presentationml.notesSlide",
                 f'<p:notes {_PNS}>{_tree(_shape(2, private + "-NOTE", notes=True))}</p:notes>')
    package.links(notes, ("slide", "slide", "../slides/slide4.xml"),
                  ("master", "notesMaster", "../notesMasters/notesMaster1.xml"))
    package.links(main, *refs)
    package.part(main, "presentationml.presentation.main", f"""
<p:presentation {_PNS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="master"/></p:sldMasterIdLst>
<p:notesMasterIdLst><p:notesMasterId r:id="notes"/></p:notesMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst>
<p:sldSz cx="12192000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>""")
    return package.finish()
