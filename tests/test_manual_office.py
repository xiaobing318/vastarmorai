"""Exercise only synthetic uploads. The native probe uses the staged offline bundle."""

from concurrent.futures import CancelledError
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from tests import scenario_fixtures
from tests.test_knowledge_intake import _draft, queue
from vastarmorai_mcp_materials import manual_frames
from vastarmorai_service_manager.materials_sync import knowledge_files as files
from vastarmorai_service_manager.materials_sync import knowledge_frames
from vastarmorai_service_manager.materials_sync import knowledge_ooxml as ooxml
from vastarmorai_service_manager.materials_sync import knowledge_slides as slides


QImage = pytest.importorskip("PySide6.QtGui").QImage
_TOOLS = os.getenv("VASTARMORAI_TEST_CONVERTERS")
_PRICE = "xl/worksheets/sheet1.xml"
_SHOW = "ppt/presentation.xml"


@pytest.fixture(scope="module")
def cases():
    return {case.key: case for case in scenario_fixtures.cases(502)
            if case.key in {"docx", "external", "zip", "xlsx", "pptx"}}


def _parts(data):
    with ZipFile(BytesIO(data)) as archive:
        return {path: archive.read(path) for path in archive.namelist()}


def _modify(data, path, old, new):
    parts = _parts(data)
    assert old in parts[path]
    parts[path] = parts[path].replace(old, new, 1)
    return _pack(parts)


def _pack(parts):
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        for key, value in reversed(parts.items()):
            archive.writestr(key, value)
    return out.getvalue()


def _views(case, data=None, **options):
    return list(files.iter_fragments(case.name, data if data is not None else case.data, manual=True, **options))


def _frames(order=(1, 2, 4)):
    manifest = {"frames": [{"page": i, "location": f"幻灯片 {i} 整页"} for i in order]}
    return SimpleNamespace(manifest=manifest, read=lambda *, page, native=False: (page, native))


def test_manual_word_preserves_nested_table_once_and_honours_explicit_visibility(cases):
    case = cases["docx"]
    body, table, image = _views(case)
    assert body["location"] == "文档正文" and case.facts[1].original in body["text"]
    assert table["location"] == "文档正文 表 1" and table["text"].count(case.facts[2].original) == 1
    assert "寄回前" in table["text"] and table["tableHeader"] == ""
    assert case.forbidden[0] not in body["text"]
    assert image["location"] == case.facts[0].location and image["image"].startswith(b"\x89PNG")
    visible = _modify(case.data, "word/document.xml", b"<w:vanish/>", b'<w:vanish w:val="0"/>')
    assert case.forbidden[0] in _views(case, visible)[0]["text"]
    hidden = _modify(case.data, "word/document.xml", b"<wp:docPr ", b'<wp:docPr hidden="true" ')
    assert _views(case, hidden) == [body, table]
    with pytest.raises(ValueError, match="外部引用"):
        _views(cases["external"])
    with pytest.raises(ValueError):
        _views(cases["zip"])
    # The website retains its inert reader, including ignoring an unavailable external image.
    other = cases["external"]
    assert len(list(files.iter_fragments(other.name, other.data))) == 2


def test_hidden_word_styles_only_suppress_their_own_content(cases):
    case = cases["docx"]
    parts = _parts(case.data)
    parts["word/styles.xml"] = f"""<w:styles xmlns:w="{ooxml.WORD[1:-1]}">
    <w:style w:styleId="hidden"><w:rPr><w:vanish/></w:rPr></w:style>
    <w:style w:styleId="inherited"><w:basedOn w:val="hidden"/></w:style>
    <w:style w:styleId="normal"><w:rPr><w:vanish w:val="false"/></w:rPr></w:style></w:styles>""".encode()
    parts["[Content_Types].xml"] = parts["[Content_Types].xml"].replace(
        b"</Types>", f'<Override PartName="/word/styles.xml" ContentType="{ooxml.MIME}wordprocessingml.styles+xml"/>'
                    '</Types>'.encode())
    rels = "word/_rels/document.xml.rels"
    parts[rels] = parts[rels].replace(
        b"</Relationships>", f'<Relationship Type="{ooxml.REL}styles" Id="style" Target="styles.xml"/>'
                            '</Relationships>'.encode())
    parts["word/document.xml"] = parts["word/document.xml"].replace(
        b"<w:vanish/>", b'<w:rStyle w:val="inherited"/>')
    assert _views(case, _pack(parts)) == _views(case)


@pytest.mark.parametrize("kind", ["docx", "pptx"])
def test_cropped_pictures_drop_private_pixels_and_chart_metadata(cases, kind, monkeypatch):
    from tests.test_knowledge_files import _record
    from vastarmorai_service_manager.materials_sync.knowledge_images import png_bytes

    case = cases[kind]
    parts = _parts(case.data)
    whole = QImage(12, 8, QImage.Format.Format_RGB32)
    whole.fill(0xFFCC6600)
    for x in range(3, 9):
        for y in range(2, 6):
            whole.setPixel(x, y, 0xFF203060)
    word = kind == "docx"
    path = "word/document.xml" if word else "ppt/slides/slide1.xml"
    image = "word/media/spec.png" if word else "ppt/media/product.png"
    parts[image] = _record(png_bytes(whole))
    parts[path] = parts[path].replace(
        b"<a:stretch>", b'<a:srcRect l="25000" t="25%" r="25000" b="25%"/><a:stretch>')
    data = _pack(parts)
    frames = None if word else _frames()
    picture, = [v for v in _views(case, data, frames=frames) if "插图" in v["location"]]
    expected = whole.copy(3, 2, 6, 4)
    assert not picture["records"] and picture["image"] == png_bytes(expected)
    native, = _views(case, data, frames=frames, target=picture["location"], native=True)
    assert native["image"] == expected
    if not word:
        if _TOOLS:
            pages = list(slides.iter_frames(case.name, data, tools=Path(_TOOLS)))
            slide = QImage.fromData(pages[0]["png"])
            # Both points are inside the original picture box, close to its sides.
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
            next(slides.iter_frames(case.name, data, tools=Path(".")))


def test_workbook_addresses_and_visibility(cases):
    case = cases["xlsx"]
    price, bench, chart = _views(case)
    assert [v["location"] for v in (price, bench, chart)] == [fact.location for fact in case.facts]
    assert case.facts[0].original in price["text"] and case.facts[1].original in bench["text"]
    assert "A4=报价仅适用于华东地区" in price["text"]
    assert all(value not in price["text"] for value in case.forbidden)
    assert "0=ECO 1=BOOST" in chart["text"]
    data = _modify(case.data, _PRICE, b'<col min="1" max="5"', b'<col hidden="1" min="2" max="3"')
    text = _views(case, data)[0]["text"]
    assert "B2=" not in text and "\tD2=2" in text
    data = _modify(case.data, _PRICE, b"<f>", b'<f t="array" ref="D2:E2">')
    assert "D2=" not in _views(case, data)[0]["text"]
    data = _modify(case.data, "xl/worksheets/sheet2.xml", b"</sheetData>", b'<row r="5" hidden="1"/></sheetData>')
    assert _views(case, data) == [price, bench]


def test_sheet_picture_and_shared_strings_belong_to_visible_drawing_anchors(cases):
    case = cases["xlsx"]
    parts = _parts(case.data)
    parts["xl/media/chart.png"] = _parts(cases["docx"].data)["word/media/spec.png"]
    drawing = "xl/drawings/drawing1.xml"
    rels = "xl/drawings/_rels/drawing1.xml.rels"
    parts[drawing] = parts[drawing].replace(b'<c:chart ', b'<a:blip ').replace(b'r:id="chart"', b'r:embed="chart"')
    parts[rels] = parts[rels].replace(b'/chart"', b'/image"').replace(b'charts/chart1.xml', b'media/chart.png')
    parts["xl/actual.xml"] = f'<sst xmlns="{ooxml.SHEET[1:-1]}"><si><t>示例</t></si></sst>'.encode()
    parts["[Content_Types].xml"] = parts["[Content_Types].xml"].replace(
        b"</Types>", f'<Override PartName="/xl/actual.xml" ContentType="{ooxml.MIME}spreadsheetml.sharedStrings+xml"/>'
                    '</Types>'.encode())
    links = "xl/_rels/workbook.xml.rels"
    parts[links] = parts[links].replace(
        b"</Relationships>", f'<Relationship Type="{ooxml.REL}sharedStrings" Id="str" Target="actual.xml"/>'
                            '</Relationships>'.encode())
    old = '<c r="A1" t="inlineStr"><is><t>型号</t></is></c>'.encode()
    parts[_PRICE] = parts[_PRICE].replace(old, b'<c r="A1" t="s"><v>0</v></c>')
    first, second, image = _views(case, _pack(parts))
    assert "A1=示例" in first["text"]
    assert image["location"] == "工作表 性能 绘图 1 插图 1 总览" and image["image"]
    parts[drawing] = parts[drawing].replace(b'<xdr:cNvPr ', b'<xdr:cNvPr hidden="1" ')
    assert _views(case, _pack(parts)) == [first, second]


@pytest.mark.parametrize("ref", [b"A2", b"B3", b"XFE2", b"B1048577", b"B02"])
def test_bad_cell_addresses_stop_before_a_visible_row(cases, ref):
    case = cases["xlsx"]
    with pytest.raises(ValueError):
        _views(case, _modify(case.data, _PRICE, b'c r="B2"', b'c r="' + ref + b'"'))


def test_presentation_uses_xml_and_sealed_physical_page_numbers(cases):
    case = cases["pptx"]
    frames = _frames()
    views = _views(case, frames=frames)
    keys = [part["location"] for part in views]
    assert keys == ["幻灯片 1", "幻灯片 1 插图 1 总览", "幻灯片 1 整页",
                    "幻灯片 2", "幻灯片 2 图表 1", "幻灯片 2 整页", "幻灯片 4", "幻灯片 4 整页"]
    assert "1080p / 高画质" in views[3]["text"] and case.facts[-1].original in views[-2]["text"]
    assert all(marker not in part["text"] for part in views for marker in case.forbidden)
    images = [part["image"] for part in views if part["location"].endswith(" 整页")]
    assert images == [(1, False), (2, False), (4, False)]
    assert _views(case, frames=frames, target=keys[-1], native=True) == [{"location": keys[-1], "image": (4, True)}]
    frames.read = lambda **_: pytest.fail("Outline must not load sealed pixels")
    assert keys == [v["location"] for v in _views(case, frames=frames, outline=True)]
    for invalid in (None, _frames((1, 2, 3)), _frames((2, 1, 4)), _frames((1, 2))):
        with pytest.raises(ValueError, match="封存"):
            _views(case, frames=invalid)


def test_sandbox_input_has_only_visible_parts_and_document_order(cases, monkeypatch):
    case = cases["pptx"]
    first = b'<p:sldId id="256" r:id="s1"/>'
    second = b'<p:sldId id="257" r:id="s2"/>'
    data = _modify(case.data, _SHOW, first + second, second + first)

    def convert(tool, args, *, source, **options):
        assert tool == "soffice" and options["suffix"] == ".pptx" and options["output"] == "input.pdf"
        assert json.loads(args[1].split(":", 2)[2]) == {
            key: {"type": "boolean", "value": "false"} for key in ("ExportHiddenSlides", "ExportNotesPages")}
        parts = _parts(source)
        assert second + first in parts[_SHOW] and "ppt/slides/slide3.xml" not in parts
        assert not any("notes" in k.lower() for k in parts)
        assert not any(bad.encode() in value for bad in case.forbidden for value in parts.values())
        return b"fake"

    monkeypatch.setattr(slides.conversion_sandbox, "run_converter", convert)
    pdf = SimpleNamespace(pageCount=lambda: 3)
    monkeypatch.setattr(slides, "_open_pdf", lambda *a, **kw: nullcontext(pdf))

    def render(document, page, *, native):
        assert native and document is pdf  # getAllText is deliberately absent.
        image = QImage(4, 4, QImage.Format.Format_RGB32)
        image.fill(0xFF010200 + page)
        return image

    monkeypatch.setattr(slides, "_render", render)
    frames = list(slides.iter_frames(case.name, data, tools=Path(".")))
    assert [(f["page"], QImage.fromData(f["png"]).pixelColor(0, 0).blue()) for f in frames] == [(1, 0), (2, 1), (4, 2)]
    assert "1080p" in _views(case, data, frames=_frames())[0]["text"]
    pdf.pageCount = lambda: 4
    with pytest.raises(ValueError, match="可见页数"):
        next(slides.iter_frames(case.name, data, tools=Path(".")))
    pdf.pageCount = lambda: 3
    monkeypatch.setattr(slides, "_MAX_PIXELS_TOTAL", 31)
    with pytest.raises(ValueError, match="累计像素"):
        list(slides.iter_frames(case.name, data, tools=Path(".")))


@pytest.mark.parametrize("part,old,new", [
    (_SHOW, b'r:id="s2"', b'r:id="s1"'),
    (_SHOW, b'id="257"', b'id="256"'),
    ("ppt/slides/_rels/slide3.xml.rels", b"Target=", b'TargetMode="External" Target='),
    ("ppt/slides/_rels/slide4.xml.rels", b"/notesSlide\"", b"/vbaProject\""),
    ("ppt/slides/_rels/slide1.xml.rels", b"../media/", b"../../../ppt/media/"),
    ("ppt/slides/slide4.xml", b"<p:sld ", b'<!DOCTYPE sld><p:sld '),
    ("ppt/slides/slide1.xml", b"<a:stretch>", b'<a:srcRect r="100000"/><a:stretch>'),
])
def test_non_static_or_ambiguous_slides_never_reach_impress(cases, part, old, new, monkeypatch):
    case = cases["pptx"]
    monkeypatch.setattr(slides.conversion_sandbox, "run_converter", lambda *a, **kw: pytest.fail("unsafe input"))
    with pytest.raises(ValueError):
        list(slides.iter_frames(case.name, _modify(case.data, part, old, new), tools=Path(".")))


def test_limits_and_cancellation(cases, monkeypatch):
    case = cases["pptx"]
    with pytest.raises(CancelledError):
        next(slides.iter_frames(case.name, case.data, lambda: True, tools=Path(".")))
    with pytest.raises(ValueError, match="32 MiB"):
        next(slides.iter_frames(case.name, b"\0" * ((32 << 20) + 1), tools=Path(".")))
    with pytest.raises(ValueError, match="展开超限"):
        _views(case, _pack({f"extra{i}.xml": b"<x/>" for i in range(1025)}))
    monkeypatch.setattr(ooxml, "_MAX_PIXELS", 1)
    with pytest.raises(ValueError, match="尺寸"):
        _views(cases["docx"])
    monkeypatch.undo()
    monkeypatch.setattr(files, "_MAX_FRAGMENTS", 7)
    with pytest.raises(ValueError, match="512"):
        _views(case, frames=_frames())


@pytest.mark.skipif(not _TOOLS, reason="requires packaged converters")
def test_packaged_reader_accepts_both_office_sample_sets(cases, queue, monkeypatch):
    from tests.knowledge_samples import samples
    from vastarmorai_service_manager.materials_sync import knowledge_worker

    # CI also exercises unpacked bundles outside the development cache.
    monkeypatch.setattr(knowledge_frames, "_tools", lambda *_: Path(_TOOLS))
    simple = {name: data for name, data in samples().items() if name.endswith((".docx", ".xlsx", ".pptx"))}
    documents = {**simple, **{cases[k].name: cases[k].data for k in ("docx", "xlsx", "pptx")}}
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
        if name in simple:
            text = parts[0]["text"]
            assert "ECO" in text and "BOOST" in text and "999" not in text
        if name.endswith(".pptx"):
            assert [n for n, _ in manual_frames.references(item)] == [
                part["location"] for part in parts if part["location"].endswith(" 整页")]
            expected = [1] if name in simple else [1, 2, 4]
            assert [frame["page"] for frame in item["frameSet"]["frames"]] == expected
            label = parts[-1]["location"]
            assert files.image_at(name, data, label, frames=reader) == parts[-1]["image"]
            native, = files.iter_fragments(name, data, target=label, native=True, frames=reader)
            assert native["image"] == knowledge_frames.image(parts[-1]["image"])
        else:
            assert reader is None and not manual_frames.references(item)


@pytest.mark.skipif(not _TOOLS, reason="requires packaged converters")
def test_packaged_visible_slides_keep_their_xml_and_png_views(cases):
    case = cases["pptx"]
    frames = list(slides.iter_frames(case.name, case.data, tools=Path(_TOOLS)))
    assert [item["page"] for item in frames] == [1, 2, 4]
    assert len({item["png"] for item in frames}) == 3
    for item in frames:
        image = QImage.fromData(item["png"])
        assert 0 < image.height() < image.width() <= 2048 and not image.textKeys()
    first = b'<p:sldId id="256" r:id="s1"/>'
    second = b'<p:sldId id="257" r:id="s2"/>'
    data = _modify(case.data, _SHOW, first + second, second + first)
    reordered = list(slides.iter_frames(case.name, data, tools=Path(_TOOLS)))
    assert [f["page"] for f in reordered] == [1, 2, 4]
    assert [f["png"] for f in reordered] == [frames[i]["png"] for i in (1, 0, 2)]
