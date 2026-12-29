"""Table fragments, workbook columns and simulated readings."""
from hashlib import sha256

from tests.document_inputs import workbook
from tests.fixtures.manual_inputs import _R, _office
from tests.review_responses import supported

from vastarmorai_service_manager.materials_sync import knowledge_understand, knowledge_worker
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.knowledge_understand import extract


def _sheet(rows):
    return workbook(("记录", rows))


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


def _columns(*columns):
    """Each tuple holds a title, a model header and alternating names and values."""
    return workbook(("参数1", zip(*columns, strict=True)))


def _book():
    return _columns(
        ("Radeon RX 6500 XT", "型号：\nAH-51XT", "显卡尺寸", "225 mm", "游戏频率", "2500 MHz"),
        ("Radeon RX 6600 XT", "型号：\nAH-51XT2", "显卡尺寸", "316 mm", "游戏频率", "2500 MHz"),
    )


def _reply(read, request):
    if request.purpose == "validity":
        return "valid"
    if request.purpose == "understand":
        fragment = request.keywords["fragment"]
        return {**knowledge_understand.extract(fragment), "summary": "规格记录", "safety": "allowed"}
    if request.purpose == "synthesize":
        return "参数概览"
    assert request.purpose == "align"
    return read(request)


async def _read(data, read=supported, previous=None, checkpoint=None, save=lambda _: None):
    async def generate(request):
        return _reply(read, request)

    item = dict(name="设备 表.XLSX", data=data, digest=sha256(data).hexdigest(), related={})
    result = await knowledge_worker.interpret(item, previous, checkpoint, dict(text="v1", visual="image"),
                                              generate, save, lambda: False)
    return dict(result, name=item["name"], digest=item["digest"], relatedDigests=[], dataset="设备")
