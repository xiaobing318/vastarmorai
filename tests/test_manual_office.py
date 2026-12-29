"""用例仅在内存中构造待测 Office 部件，原生转换使用离线工具包。"""

from concurrent.futures import CancelledError
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tests.office_inputs import chart, docx, pack, pptx, worksheet, xlsx
from tests.test_knowledge_intake import _draft, queue
from tests.test_manual_preview_frames import _png
from vastarmorai_mcp_materials import manual_frames
from vastarmorai_service_manager.materials_sync import knowledge_files as files
from vastarmorai_service_manager.materials_sync import knowledge_frames
from vastarmorai_service_manager.materials_sync import knowledge_ooxml as ooxml
from vastarmorai_service_manager.materials_sync import knowledge_slides as slides


QImage = pytest.importorskip("PySide6.QtGui").QImage
_TOOLS = os.getenv("VASTARMORAI_TEST_CONVERTERS")
_SHEET = "xl/worksheets/sheet1.xml"
_SHOW = "ppt/presentation.xml"


def _parts(data):
    with ZipFile(BytesIO(data)) as archive:
        return {path: archive.read(path) for path in archive.namelist()}


def _modify(data, path, old, new):
    parts = _parts(data)
    assert old in parts[path]
    parts[path] = parts[path].replace(old, new, 1)
    return pack(dict(reversed(parts.items())))


def _views(kind, data, **options):
    return list(files.iter_fragments(f"input.{kind}", data, manual=True, **options))


def _frames(order=(1, 2, 4)):
    manifest = {"frames": [{"page": i, "location": f"幻灯片 {i} 整页"} for i in order]}
    return SimpleNamespace(manifest=manifest, read=lambda *, page, native=False: (page, native))


@pytest.fixture
def nested_word():
    return docx("""
        <w:p><w:r><w:t>正文</w:t></w:r><w:r><w:rPr><w:vanish/></w:rPr><w:t>隐藏</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>外层</w:t></w:r></w:p></w:tc>
        <w:tc><w:tbl><w:tr><w:tc><w:p><w:r><w:t>内层</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:tc></w:tr></w:tbl>""", _png())


def test_manual_word_preserves_nested_table_once_and_honours_explicit_visibility(nested_word):
    body, table, image = _views("docx", nested_word)
    assert body["location"] == "文档正文" and "正文" in body["text"]
    assert table["location"] == "文档正文 表 1" and table["text"].count("内层") == 1
    assert "外层" in table["text"] and table["tableHeader"] == ""
    assert "隐藏" not in body["text"]
    assert image["location"] == "文档正文 插图 1 总览" and image["image"].startswith(b"\x89PNG")
    visible = _modify(nested_word, "word/document.xml", b"<w:vanish/>", b'<w:vanish w:val="0"/>')
    assert "隐藏" in _views("docx", visible)[0]["text"]
    hidden = _modify(nested_word, "word/document.xml", b"<wp:docPr ", b'<wp:docPr hidden="true" ')
    assert _views("docx", hidden) == [body, table]


def test_manual_word_rejects_external_links_and_incomplete_zip(nested_word):
    parts = _parts(nested_word)
    parts["word/document.xml"] = parts["word/document.xml"].replace(b"r:embed=", b"r:link=")
    rels = "word/_rels/document.xml.rels"
    external = _modify(pack(parts), rels, b'Target="media/1.png"',
                       b'TargetMode="External" Target="https://example.invalid/"')
    with pytest.raises(ValueError, match="外部引用"):
        _views("docx", external)
    with pytest.raises(ValueError):
        _views("docx", nested_word[:-44])
    # 官网读取器仅跳过无法读取的外部图片。
    assert len(list(files.iter_fragments("input.docx", external))) == 2


def test_hidden_word_styles_only_suppress_their_own_content():
    styles = """
        <w:style w:styleId="hidden"><w:rPr><w:vanish/></w:rPr></w:style>
        <w:style w:styleId="inherited"><w:basedOn w:val="hidden"/></w:style>
        <w:style w:styleId="normal"><w:rPr><w:vanish w:val="false"/></w:rPr></w:style>"""
    body = """<w:p><w:r><w:rPr><w:rStyle w:val="normal"/></w:rPr><w:t>正文</w:t></w:r>
              <w:r><w:rPr><w:rStyle w:val="inherited"/></w:rPr><w:t>隐藏</w:t></w:r></w:p>"""
    visible = docx("<w:p><w:r><w:t>正文</w:t></w:r></w:p>")
    assert _views("docx", docx(body, styles=styles)) == _views("docx", visible)


@pytest.mark.parametrize("kind", ["docx", "pptx"])
def test_cropped_pictures_drop_private_pixels_and_chart_metadata(kind, monkeypatch):
    from tests.test_knowledge_files import _record
    from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes

    whole = QImage(12, 8, QImage.Format.Format_RGB32)
    whole.fill(0xFFCC6600)
    for x in range(3, 9):
        for y in range(2, 6):
            whole.setPixel(x, y, 0xFF203060)
    word = kind == "docx"
    path = "word/document.xml" if word else "ppt/slides/slide1.xml"
    image = "word/media/1.png" if word else "ppt/media/1.png"
    picture = _record(png_bytes(whole))
    source = docx("", picture) if word else pptx("", pictures={1: picture})
    data = _modify(source, path, b"<a:stretch>", b'<a:srcRect l="25000" t="25%" r="25000" b="25%"/><a:stretch>')
    frames = None if word else _frames((1,))
    picture, = [v for v in _views(kind, data, frames=frames) if "插图" in v["location"]]
    expected = whole.copy(3, 2, 6, 4)
    assert not picture["records"] and picture["image"] == png_bytes(expected)
    native, = _views(kind, data, frames=frames, target=picture["location"], native=True)
    assert native["image"] == expected
    if not word:
        if _TOOLS:
            pages = list(slides.iter_frames("input.pptx", data, tools=Path(_TOOLS)))
            slide = QImage.fromData(pages[0]["png"])
            # 两处采样都在原始图片框内，靠近两侧。
            for fraction in (0.1, 0.56):
                pixel = slide.pixelColor(int(slide.width() * fraction), int(slide.height() * 0.4))
                assert pixel.blue() > pixel.red() + 40

        def capture(*args, source, **kwargs):
            visible = _parts(source)
            assert image not in visible and b"srcRect" not in visible[path]
            assert [value for key, value in visible.items() if key.endswith(".png")] == [png_bytes(expected)]
            raise CancelledError

        monkeypatch.setattr(slides.conversion_sandbox, "run_converter", capture)
        with pytest.raises(CancelledError):
            next(slides.iter_frames("input.pptx", data, tools=Path(".")))


@pytest.fixture
def chart_book():
    first = worksheet("""
        <row r="1"><c r="A1" t="str"><v>首列</v></c></row>
        <row r="2"><c r="A2" t="str"><v>甲</v></c><c r="B2"><v>9</v></c><c r="D2"><v>2</v></c>
            <c r="E2"><f>B2*D2</f><v>18</v></c></row>
        <row r="3" hidden="1"><c r="A3" t="str"><v>隐藏行</v></c></row>
        <row r="4"><c r="A4" t="str"><v>合并</v></c><c r="B4" t="str"><v>合并从属格</v></c></row>""",
        before='<cols><col min="1" max="5" width="12"/></cols>',
        after='<mergeCells><mergeCell ref="A4:E4"/></mergeCells>')
    second = worksheet("""
        <row r="3"><c r="A3" t="str"><v>甲</v></c><c r="B3" t="str"><v>乙</v></c><c r="C3"><v>8</v></c></row>""",
        after='<drawing r:id="drawing"/>')
    third = worksheet('<row r="1"><c r="A1" t="str"><v>隐藏表</v></c></row>')
    return xlsx(first, second, third, names=["A", "B", "C"], hidden=(3,),
                drawing=(2, 5, chart(("甲", 9), ("乙", 8))))


def test_workbook_addresses_and_visibility(chart_book):
    first, second, graph = _views("xlsx", chart_book)
    assert [v["location"] for v in (first, second, graph)] == ["工作表 A", "工作表 B", "工作表 B 绘图 1 图表 1"]
    assert "A2=甲\tB2=9\tD2=2" in first["text"] and "A3=甲\tB3=乙\tC3=8" in second["text"]
    assert "A4=合并" in first["text"]
    for value in ("隐藏行", "隐藏表", "B2*D2", "18", "合并从属格"):
        assert all(value not in part["text"] for part in (first, second, graph))
    assert "0=甲 1=乙" in graph["text"] and "0=9 1=8" in graph["text"]
    data = _modify(chart_book, _SHEET, b'<col min="1" max="5"', b'<col hidden="1" min="2" max="3"')
    text = _views("xlsx", data)[0]["text"]
    assert "B2=" not in text and "\tD2=2" in text
    data = _modify(chart_book, _SHEET, b"<f>", b'<f t="array" ref="D2:E2">')
    assert "D2=" not in _views("xlsx", data)[0]["text"]
    data = _modify(chart_book, "xl/worksheets/sheet2.xml", b"</sheetData>", b'<row r="5" hidden="1"/></sheetData>')
    assert _views("xlsx", data) == [first, second]


def test_sheet_picture_and_shared_strings_belong_to_visible_drawing_anchors():
    book = xlsx(worksheet('<row r="1"><c r="A1" t="s"><v>0</v></c></row>'),
                worksheet('<row r="1"><c r="A1"><v>1</v></c></row>', after='<drawing r:id="drawing"/>'),
                names=["A", "B"], shared="共享", drawing=(2, 1, _png()))
    first, second, image = _views("xlsx", book)
    assert "A1=共享" in first["text"]
    assert image["location"] == "工作表 B 绘图 1 插图 1 总览" and image["image"]
    hidden = _modify(book, "xl/drawings/drawing1.xml", b'<xdr:cNvPr ', b'<xdr:cNvPr hidden="1" ')
    assert _views("xlsx", hidden) == [first, second]


@pytest.mark.parametrize("ref", ["A2", "B3", "XFE2", "B1048577", "B02"])
def test_bad_cell_addresses_stop_before_a_visible_row(ref):
    sheet = worksheet(f'<row r="2"><c r="A2"><v>1</v></c><c r="{ref}"><v>2</v></c></row>')
    with pytest.raises(ValueError):
        _views("xlsx", xlsx(sheet, names=["A"]))


@pytest.fixture
def sparse_slides():
    return pptx("首页", "第二页", "隐藏页", "末页", hidden=(3,), pictures={1: _png()}, titles={2: "标题"},
                charts={2: chart(("甲", 1), ("乙", 2))}, hidden_shapes={1: "隐藏框"}, notes={3: "备注", 4: "备注"})


def test_presentation_uses_xml_and_sealed_physical_page_numbers(sparse_slides):
    frames = _frames()
    views = _views("pptx", sparse_slides, frames=frames)
    keys = [part["location"] for part in views]
    assert keys == ["幻灯片 1", "幻灯片 1 插图 1 总览", "幻灯片 1 整页",
                    "幻灯片 2", "幻灯片 2 图表 1", "幻灯片 2 整页", "幻灯片 4", "幻灯片 4 整页"]
    assert views[3]["text"] == "标题\n第二页" and views[-2]["text"] == "末页"
    assert all(marker not in part["text"] for part in views for marker in ("隐藏框", "隐藏页", "备注"))
    images = [part["image"] for part in views if part["location"].endswith(" 整页")]
    assert images == [(1, False), (2, False), (4, False)]
    native = _views("pptx", sparse_slides, frames=frames, target=keys[-1], native=True)
    assert native == [{"location": keys[-1], "image": (4, True)}]
    frames.read = lambda **_: pytest.fail("Outline must not load sealed pixels")
    assert keys == [v["location"] for v in _views("pptx", sparse_slides, frames=frames, outline=True)]
    for invalid in (None, _frames((1, 2, 3)), _frames((2, 1, 4)), _frames((1, 2))):
        with pytest.raises(ValueError, match="封存"):
            _views("pptx", sparse_slides, frames=invalid)


def test_sandbox_input_has_only_visible_parts_and_document_order(sparse_slides, monkeypatch):
    first = b'<p:sldId id="256" r:id="s1"/>'
    second = b'<p:sldId id="257" r:id="s2"/>'
    data = _modify(sparse_slides, _SHOW, first + second, second + first)

    def convert(tool, args, *, source, **options):
        assert tool == "soffice" and options["suffix"] == ".pptx" and options["output"] == "input.pdf"
        assert json.loads(args[1].split(":", 2)[2]) == {
            key: {"type": "boolean", "value": "false"} for key in ("ExportHiddenSlides", "ExportNotesPages")}
        parts = _parts(source)
        assert second + first in parts[_SHOW] and "ppt/slides/slide3.xml" not in parts
        assert not any("notes" in k.lower() for k in parts)
        assert not any(bad.encode() in value for bad in ("隐藏框", "隐藏页", "备注") for value in parts.values())
        return b"fake"

    monkeypatch.setattr(slides.conversion_sandbox, "run_converter", convert)
    pdf = SimpleNamespace(pageCount=lambda: 3)
    monkeypatch.setattr(slides, "_open_pdf", lambda *a, **kw: nullcontext(pdf))

    def render(document, page, *, native):
        assert native and document is pdf  # 刻意省去 getAllText。
        image = QImage(4, 4, QImage.Format.Format_RGB32)
        image.fill(0xFF010200 + page)
        return image

    monkeypatch.setattr(slides, "_render", render)
    frames = list(slides.iter_frames("input.pptx", data, tools=Path(".")))
    assert [(f["page"], QImage.fromData(f["png"]).pixelColor(0, 0).blue()) for f in frames] == [(1, 0), (2, 1), (4, 2)]
    assert "第二页" in _views("pptx", data, frames=_frames())[0]["text"]
    pdf.pageCount = lambda: 4
    with pytest.raises(ValueError, match="可见页数"):
        next(slides.iter_frames("input.pptx", data, tools=Path(".")))
    pdf.pageCount = lambda: 3
    monkeypatch.setattr(slides, "_MAX_PIXELS_TOTAL", 31)
    with pytest.raises(ValueError, match="累计像素"):
        list(slides.iter_frames("input.pptx", data, tools=Path(".")))


@pytest.mark.parametrize("part,old,new", [
    (_SHOW, b'r:id="s2"', b'r:id="s1"'),
    (_SHOW, b'id="257"', b'id="256"'),
    ("ppt/slides/_rels/slide3.xml.rels", b"Target=", b'TargetMode="External" Target='),
    ("ppt/slides/_rels/slide4.xml.rels", b"/notesSlide\"", b"/vbaProject\""),
    ("ppt/slides/_rels/slide1.xml.rels", b"../media/", b"../../../ppt/media/"),
    ("ppt/slides/slide4.xml", b"<p:sld ", b'<!DOCTYPE sld><p:sld '),
    ("ppt/slides/slide1.xml", b"<a:stretch>", b'<a:srcRect r="100000"/><a:stretch>'),
])
def test_non_static_or_ambiguous_slides_never_reach_impress(sparse_slides, part, old, new, monkeypatch):
    monkeypatch.setattr(slides.conversion_sandbox, "run_converter", lambda *a, **kw: pytest.fail("unsafe input"))
    with pytest.raises(ValueError):
        list(slides.iter_frames("input.pptx", _modify(sparse_slides, part, old, new), tools=Path(".")))


def test_limits_and_cancellation(sparse_slides, monkeypatch):
    with pytest.raises(CancelledError):
        next(slides.iter_frames("input.pptx", sparse_slides, lambda: True, tools=Path(".")))
    with pytest.raises(ValueError, match="32 MiB"):
        next(slides.iter_frames("input.pptx", b"\0" * ((32 << 20) + 1), tools=Path(".")))
    with pytest.raises(ValueError, match="展开超限"):
        _views("pptx", pack({f"extra{i}.xml": b"<x/>" for i in range(1025)}))
    monkeypatch.setattr(ooxml, "_MAX_PIXELS", 1)
    with pytest.raises(ValueError, match="尺寸"):
        _views("docx", docx("", _png()))
    monkeypatch.undo()
    monkeypatch.setattr(files, "_MAX_FRAGMENTS", 7)
    with pytest.raises(ValueError, match="512"):
        _views("pptx", sparse_slides, frames=_frames())


@pytest.mark.skipif(not _TOOLS, reason="requires packaged converters")
def test_packaged_reader_reuses_sealed_pages_in_mixed_office_batch(
        queue, monkeypatch, nested_word, chart_book, sparse_slides):
    from vastarmorai_service_manager.materials_sync import knowledge_worker

    monkeypatch.setattr(knowledge_frames, "_tools", lambda *_: Path(_TOOLS))
    plain_sheet = worksheet("""
        <row r="1"><c r="A1" t="inlineStr"><is><t>甲</t></is></c></row>
        <row r="2"><c r="A2" t="inlineStr"><is><t>乙</t></is></c><c r="B2"><f>999</f><v>999</v></c></row>""")
    documents = {
        "plain.docx": docx("<w:p><w:r><w:t>甲 乙</w:t></w:r></w:p>"),
        "plain.xlsx": xlsx(plain_sheet, names=["A"]),
        "plain.pptx": pptx("甲 乙"),
        "nested.docx": nested_word,
        "chart.xlsx": chart_book,
        "sparse.pptx": sparse_slides,
    }
    assert len(documents) == 6
    uid = _draft(queue)
    for name, data in documents.items():
        queue.upload(uid, "owner", name, data)
    queue.commit(uid, "owner")
    job = queue.next_job()
    assert len(job["items"]) == len(documents)
    for index, entry in enumerate(job["items"]):
        item = knowledge_frames.prepare(queue, job, index, queue.load(job, index))
        assert item["data"] == documents[entry["name"]]
        assert knowledge_worker.initial(item, lambda: False)["state"] == "pending"

    monkeypatch.setattr(knowledge_frames, "_convert", lambda *_: pytest.fail("a sealed upload was reconverted"))
    for index, entry in enumerate(job["items"]):
        item = knowledge_frames.prepare(queue, job, index, queue.load(job, index))
        name, data = entry["name"], item["data"]
        reader = item.get("_frames")
        parts = list(files.iter_fragments(name, data, manual=True, frames=reader))
        if name.startswith("plain."):
            text = parts[0]["text"]
            assert "甲" in text and "乙" in text and "999" not in text
        if name.endswith(".pptx"):
            assert [n for n, _ in manual_frames.references(item)] == [
                part["location"] for part in parts if part["location"].endswith(" 整页")]
            expected = [1] if name == "plain.pptx" else [1, 2, 4]
            assert [frame["page"] for frame in item["frameSet"]["frames"]] == expected
            label = parts[-1]["location"]
            assert files.image_at(name, data, label, frames=reader) == parts[-1]["image"]
            native, = files.iter_fragments(name, data, target=label, native=True, frames=reader)
            assert native["image"] == knowledge_frames.image(parts[-1]["image"])
        else:
            assert reader is None and not manual_frames.references(item)


@pytest.mark.skipif(not _TOOLS, reason="requires packaged converters")
def test_packaged_visible_slides_keep_their_xml_and_png_views(sparse_slides):
    frames = list(slides.iter_frames("input.pptx", sparse_slides, tools=Path(_TOOLS)))
    assert [item["page"] for item in frames] == [1, 2, 4]
    assert len({item["png"] for item in frames}) == 3
    for item in frames:
        image = QImage.fromData(item["png"])
        assert 0 < image.height() < image.width() <= 2048 and not image.textKeys()
    first = b'<p:sldId id="256" r:id="s1"/>'
    second = b'<p:sldId id="257" r:id="s2"/>'
    data = _modify(sparse_slides, _SHOW, first + second, second + first)
    reordered = list(slides.iter_frames("input.pptx", data, tools=Path(_TOOLS)))
    assert [f["page"] for f in reordered] == [1, 2, 4]
    assert [f["png"] for f in reordered] == [frames[i]["png"] for i in (1, 0, 2)]
