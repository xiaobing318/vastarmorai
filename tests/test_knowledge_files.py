"""Small in-memory fixtures for the multimodal document reader."""

from base64 import b64decode
from concurrent.futures import CancelledError, ThreadPoolExecutor
from io import BytesIO
import json
import struct
from weakref import ref
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import httpx
import pytest

from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_images, knowledge_understand
from vastarmorai_service_manager.materials_sync.knowledge_files import html_image_sources, image_at, iter_fragments


@pytest.mark.parametrize("name,encoding", [("a.txt", "utf-8-sig"), ("x.md", "utf-16"), ("a.markdown", "gb18030")])
def test_paragraphs_preserve_original_text(name, encoding):
    source = "型号 X\n" * 1100 + "散热方式"
    parts = list(iter_fragments(name, source.encode(encoding)))
    assert len(parts) == 2 and "".join(part["text"] for part in parts) == source
    assert all(len(p["text"]) <= 4096 and not p["image"] and not p["records"] for p in parts)
    assert parts[0]["location"] != parts[1]["location"] and parts[0]["text"].endswith("\n")


@pytest.mark.parametrize("name,payload", [
    ("p.txt", b" " * 120), ("p.md", b"\n"), ("p.csv", b'""\r\n'), ("p.html", b"<p>   </p>"),
])
def test_blank_text_units_are_still_model_inputs(name, payload):
    part, = iter_fragments(name, payload)
    assert part["location"] and part["text"] == "" and part["image"] is None


def test_text_fragment_limit_is_inclusive_and_retains_the_last_character():
    source = b"A" * (4096 * 512 - 1) + b"B"
    views = list(iter_fragments("input.txt", source, manual=True))
    assert len(views) == len({row["location"] for row in views}) == 512
    assert "".join(row["text"] for row in views).encode() == source


def test_csv_preserves_quoted_cells():
    part, = iter_fragments("values.CSV", b'GPU,score,condition\r\nA,42,"x,y"\r\n')
    assert part["text"] == "GPU\tscore\tcondition\nA\t42\tx,y"


@pytest.mark.parametrize("ext,payload", [
    ("txt", b"\x00raw"), ("md", b""),
    pytest.param("txt", b"Z" * (4096 * 512 + 1), id="text-over-fragment-limit"),
    ("csv", b'a,b\nk,"unclosed'), ("html", b"<script>abc</script>"),
    ("html", b"<html hidden>abc</html>"),
    pytest.param("html", b"x" * ((5 << 20) + 1), id="html-over-size-limit"), ("xlsx", b"test"),
    ("ppt", b"unsupported"), ("doc", b"unsupported"), ("xls", b"unsupported"), ("zip", b"PK"),
    ("pdf", b"%PDF-1.7\n"), ("png", b"\x89PNG\r\n\x1a\n"), ("webp", b"RIFF"), ("gif", b"GIF89a"),
    ("jpeg", b"not jpeg"), ("bmp", b"BM"),
])
def test_invalid_documents_cannot_claim_a_fragment(ext, payload):
    with pytest.raises(ValueError):
        list(iter_fragments("input." + ext, payload))


def _picture(kind="PNG", width=30, height=20):
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(0x0080FF00)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buf, kind)
    return bytes(buf.data())


def test_static_html_local_and_https_share_only_supplied_images():
    raw = ('<?xml version="1.0" encoding="utf-8"?><html><body>'
           '<script>evil()</script><style>bad</style><div hidden>hidden<img src="ignore"/></div>'
           '<span style="display: none">invisible</span><img src="logo.png" alt="">'
           '<img src="icon.png" role="presentation"><p>数据<!--invisible-->说明</p>'
           '<img src="chart.png" alt="曲线"><img src="data:image/png,inline"><p>条件</p></body></html>').encode()
    assert html_image_sources(raw) == ["logo.png", "icon.png", "chart.png"]
    assert html_image_sources(raw, required_only=True) == ["chart.png"]
    images = {"chart.png": _picture()}
    local = list(iter_fragments("test.htm", raw, images))
    assert local == list(iter_fragments("https://example.org/", raw, images))
    assert len(local) == 2 and local[1]["image"] and local[1]["text"] == ""
    image, = iter_fragments("test.htm", raw, images, skip={"网页正文"})
    assert image == local[1] and knowledge_understand.extract(image)["facts"] == []
    assert local[0]["text"] == "数据说明\n曲线\n条件"


@pytest.mark.parametrize("kind", ["JPEG", "BMP", "WEBP", "PNG", "GIF"])
def test_rasters_are_passed_as_png_and_transparency_is_white(kind):
    raw = b64decode("R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==") if kind == "GIF" else _picture(kind)
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtGui import QImage

    part, = iter_fragments(f"x.{kind}", raw)
    assert part["image"].startswith(b"\x89PNG")
    if kind in ("WEBP", "PNG"):
        assert QImage.fromData(part["image"]).pixelColor(0, 0).name() == "#ffffff"
    with pytest.raises(ValueError):
        list(iter_fragments("bad.jpg" if kind != "JPEG" else "bad.webp", raw))


def _artwork(width=32, height=18, *, hidden=0x00AF3409, accent=None):
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtCore import QBuffer, QIODevice, QRect
    from PySide6.QtGui import QColor, QImage, QPainter

    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(hidden)
    image.setText("secret", "hidden metadata")
    with QPainter(image) as painter:
        painter.fillRect(QRect(2, 0, 6, height), QColor(255, 255, 255))
        painter.fillRect(QRect(8, 0, 6, height), QColor(255, 255, 255, 128))
    if accent is not None:
        image.setPixel(width - 1, height - 1, accent)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buf, "PNG")
    return bytes(buf.data())


def test_white_art_survives_transcription_reread_and_review_without_hidden_pixels():
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtGui import QImage
    from vastarmorai_service_manager.materials_sync import preview_raster

    data = _artwork()
    part, = iter_fragments("art.png", data)
    sent = part["image"]
    assert knowledge_images.raster(data) == image_at("art.png", data, part["location"]) == sent
    assert knowledge_images.raster(_artwork(hidden=0x000045CC)) == sent
    native = preview_raster.from_bytes("art.png", data, part["location"])
    assert preview_raster.overview(native) == preview_raster.tile(native, 0, 0) == sent
    image = QImage.fromData(sent)
    assert not image.hasAlphaChannel() and not image.textKeys()
    assert image.pixel(0, 0) == 0xFF000000 and image.pixel(3, 0) == 0xFFFFFFFF
    assert 125 <= image.pixelColor(9, 0).red() <= 130


@pytest.mark.parametrize("accent", [None, 0xFF123456])
def test_raster_background_uses_the_whole_frame_even_when_resuming_a_crop(accent):
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtGui import QImage
    from vastarmorai_service_manager.materials_sync import preview_raster

    data = _artwork(2276, 343, accent=accent)
    overview, left, right = iter_fragments("wide.png", data)
    native = preview_raster.from_bytes("wide.png", data, left["location"])
    background = 0xFF000000 if accent is None else 0xFFFFFFFF
    assert native.pixel(0, 0) == background
    assert native.pixel(native.width() - 1, native.height() - 1) == (accent or background)
    for part in (overview, left, right):
        image = QImage.fromData(part["image"])
        assert image.pixel(image.width() // 2, 1) == background
        assert image_at("wide.png", data, part["location"]) == part["image"]


def test_uniform_white_alpha_and_cross_band_detail():
    pytest.importorskip("PySide6.QtGui")
    from PySide6.QtGui import QImage

    frame = QImage(1024, 512, QImage.Format.Format_ARGB32)
    frame.fill(0x80FFFFFF)
    assert knowledge_images.opaque(frame, frame=frame).pixel(0, 0) == 0xFFFFFFFF
    # Each band is uniform, but the second one has a different coverage.
    for y in range(256, 512):
        frame.scanLine(y)[:] = b"\xff" * (4 * frame.width())
    rendered = knowledge_images.opaque(frame, frame=frame)
    assert rendered.pixelColor(0, 0).red() == 128
    assert rendered.pixel(0, 511) == 0xFFFFFFFF


def test_jpeg_exif_orientation():
    data = _picture("JPEG")
    from PySide6.QtGui import QImage

    exif = b"Exif\0\0II" + struct.pack("<HIHHHIHI", 42, 8, 1, 0x112, 3, 1, 6, 0) + bytes(2)
    rotated = data[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + data[2:]
    image = QImage.fromData(next(iter_fragments("x.jpg", rotated))["image"])
    assert (image.width(), image.height()) == (20, 30)


def _record(png, changes=None, *, corrupt=False):
    row = dict(source="A", model="Q1", gpu="PRO R1", cards=2, quantization="Q4", channel="batched",
               metric="total_tps", category="", mode="native", split="", pp=1024, tg=128, ctx=8192,
               concurrency=2, rounds=1, sample_count=1, median=42, minimum=42, maximum=42)
    chunk = b"tEXtRecords\0" + json.dumps([row | (changes or {})]).encode()
    check = zlib.crc32(chunk) ^ int(corrupt)
    return png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", check) + png[-12:]


def test_large_image_streams_views_and_keeps_checked_records_on_overview_only():
    raster = _picture(width=3400, height=900)
    from PySide6.QtGui import QImage

    raw = list(iter_fragments("big.png", raster))
    assert len(raw) == 4 and all(not p["records"] for p in raw)
    assert QImage.fromData(raw[0]["image"]).width() == 1536
    image = _record(raster)
    overview, crop = iter_fragments("big.png", image)
    assert overview["records"][0]["median"] == 42 and not crop["records"]
    assert b"Records" not in overview["image"]
    assert image_at("big.png", image, crop["location"]) == crop["image"]
    assert image_at("big.png", image, "wrong") is None


def test_resuming_a_raster_skips_encoding_completed_tiles(monkeypatch):
    data = _picture(width=3400, height=900)
    encoded = []
    monkeypatch.setattr(knowledge_images, "png_bytes", lambda view, **kw: encoded.append(view.width()) or b"image")
    layout = list(iter_fragments("big.png", data, outline=True))
    assert not encoded and len(layout) == 4
    tail = list(iter_fragments("big.png", data, completed=2))
    assert [p["location"] for p in tail] == [p["location"] for p in layout[2:]]
    assert encoded == [1536, 1536]


def test_open_views_do_not_hold_a_decoded_raster(monkeypatch):
    data = _picture(width=3400, height=720)
    original = knowledge_images._views
    decoded = []

    def track(image, *args):
        decoded.append(ref(image))
        yield from original(image, *args)

    monkeypatch.setattr(knowledge_images, "_views", track)
    for fragment in iter_fragments("wide.png", data):
        assert fragment["image"] and decoded
        assert not knowledge_images._RASTER.locked() and not any(view() is not None for view in decoded)


@pytest.mark.parametrize("bad", [{"median": float("nan")}, {"maximum": 30}, {"gpu": "file:///path"},
                                 {"cards": True}, {"pp": -1}, {"tg": "1024"}, {"model": ""}])
def test_invalid_embedded_records_do_not_override_visual_evidence(bad):
    data = _picture()
    for png in (_record(data, bad), _record(data, corrupt=True)):
        part, = iter_fragments("x.png", png)
        assert part["image"] and not part["records"]


def _pdf(content=None):
    # A text page and a scan-like page by default. No desktop app or files required.
    if content is None:
        content = (b"BT /F1 14 Tf 10 40 Td (Hello) Tj ET",
                   b"q 60 0 0 60 10 10 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI Q")
    count = len(content)
    pages = b" ".join(b"%d 0 R" % (i + 3) for i in range(count))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Count %d /Kids [%s] >>" % (count, pages)]
    for i in range(count):
        objects.append(b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 %d 0 R >> >> "
                       b"/MediaBox [0 0 120 80] /Contents %d 0 R >>" % (2 * count + 3, count + 3 + i))
    objects.extend(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(chunk), chunk) for chunk in content)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    data = b"%PDF-1.5\n"
    size = len(objects) + 1
    xref = b"xref\n0 %d\n0000000000 65535 f \n" % size
    for number, obj in enumerate(objects, 1):
        xref += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    return data + xref + b"trailer\n<< /Root 1 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF" % (size, len(data))


def _mixed_pdf():
    # A white page, an inline raster without a text layer and a very light mark.
    return _pdf([b"q Q", b"q 60 0 0 60 10 10 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \0 EI Q",
                 b"0.99 g 10 10 60 60 re f"])


async def test_pdf_white_scan_and_faint_pages_reach_visual_request_in_order():
    pytest.importorskip("PySide6.QtPdf")
    from PySide6.QtGui import QImage

    from tests.test_knowledge_understand import _stream

    data = _mixed_pdf()
    expected = [f"PDF 第 {i} 页" for i in range(1, 4)]
    sent = []

    def request(req):
        body = json.loads(req.content)
        assert body["response_format"] == {"type": "json_object"} and body["reasoning_effort"] == "low"
        prompt, picture = body["messages"][0]["content"]
        assert expected[len(sent)] in prompt["text"] and picture["type"] == "image_url"
        prefix, payload = picture["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        sent.append(b64decode(payload, validate=True))
        return httpx.Response(200, text=_stream(json.dumps({"summary": "模型对当前页的独立说明"})))

    async with httpx.AsyncClient(transport=httpx.MockTransport(request), base_url="http://unit",
                                 params={"model": "test"}) as client:
        with knowledge_understand.vision_model.reasoning("low"):
            for part in iter_fragments("mixed.pdf", data):
                assert not part["text"]
                result = await knowledge_understand.understand(client, 0, part)
                assert result["location"] == part["location"]
    assert sent == [image_at("mixed.pdf", data, location) for location in expected]
    images = [QImage.fromData(png) for png in sent]
    assert all(view.size().toTuple() == (180, 120) for view in images)
    blank, scan, faint = [view.pixelColor(60, 60).red() for view in images]
    assert blank == 255 and scan == 0 and 250 <= faint < 255


def test_sparse_retry_renders_only_requested_gap_and_retains_physical_limit(monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    data = _mixed_pdf()
    rendered = []
    monkeypatch.setattr(knowledge_files, "_render", lambda doc, page: rendered.append(page) or b"scan")
    done = {"PDF 第 1 页", "PDF 第 3 页"}
    layout = list(iter_fragments("a.pdf", data, skip=done, outline=True))
    assert len(layout) == 3 and all(p["visual"] for p in layout) and not rendered
    gap, = iter_fragments("a.pdf", data, skip=done)
    assert gap["location"] == "PDF 第 2 页" and rendered == [1]
    monkeypatch.setattr(knowledge_files, "_MAX_FRAGMENTS", 2)
    with pytest.raises(ValueError, match="片段"):
        list(iter_fragments("a.pdf", data, skip=done))


def test_pdf_both_text_and_scan_pages_in_worker():
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf()
    with ThreadPoolExecutor(1) as workers:
        first, second = workers.submit(lambda: list(iter_fragments("a.pdf", data))).result()
    assert first["text"] == "Hello" and first["image"]
    assert second["text"] == "" and second["image"] != first["image"]
    assert image_at("a.pdf", data, second["location"]) == second["image"]
    assert image_at("a.pdf", data, "PDF 第 3 页") is None


@pytest.mark.parametrize("completed", [1, 2])
def test_pdf_resumes_by_page_without_losing_a_dense_page_tail(monkeypatch, completed):
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf()
    rendered = []
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 3)
    monkeypatch.setattr(knowledge_files, "_render", lambda doc, page: rendered.append(page) or b"scan")
    layout = list(iter_fragments("a.pdf", data, outline=True))
    assert [p["visual"] for p in layout] == [True, False, True] and not rendered
    tail = list(iter_fragments("a.pdf", data, completed=completed, resume_at=layout[completed]["location"]))
    assert rendered == [1]
    assert [p["location"] for p in tail] == [p["location"] for p in layout[completed:]]
    assert [p["text"] for p in tail] == ["Hel", "lo", ""][completed:]
    assert tail[-1]["image"] == b"scan"
    rendered.clear()
    pages = iter_fragments("a.pdf", data, cancelled=lambda: bool(rendered))
    assert next(pages)["image"] == b"scan"
    with pytest.raises(CancelledError):
        next(pages)
    assert rendered == [0]


_R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def _office(parts):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        for name, data in ({"[Content_Types].xml": "<Types/>"} | parts).items():
            archive.writestr(name, data)
    return buf.getvalue()


def test_word_preserves_blank_text_runs_and_paragraph_breaks():
    for body, expected in (("<p><t>  </t></p>", ""), ("<p><t>A</t></p><p/><p><t>B</t></p>", "A\n\nB")):
        data = _office({"word/document.xml": f"<document>{body}</document>"})
        part, = iter_fragments("a.docx", data)
        assert part["text"] == expected


def test_word_text_table_and_anchor_image():
    data = _office({
        "word/document.xml": f'<document {_R}><p><t>正文</t></p><tbl><tr><tc><p><t>型号</t></p></tc>'
                             '<tc><p><t>Q1</t></p></tc></tr></tbl><p><blip r:embed="r1"/></p></document>',
        "word/_rels/document.xml.rels": '<rl><Relationship Id="r1" Target="media/pic.png"/></rl>',
        "word/media/pic.png": _picture(),
    })
    text, table, pic = iter_fragments("x.docx", data)
    assert text["text"] == "正文" and table["text"] == "型号\tQ1"
    assert pic["image"] and pic["text"] == "" and pic["tableHeader"] == ""
    alone, = iter_fragments("x.docx", data, skip={text["location"], table["location"]})
    assert alone == pic and knowledge_understand.extract(alone)["facts"] == []


def test_presentation_uses_slide_order_and_chart_cache():
    data = _office({
        "ppt/presentation.xml": f'<presentation {_R}><sldId r:id="b"/><sldId r:id="a"/></presentation>',
        "ppt/_rels/presentation.xml.rels": '<rl><Relationship Id="a" Target="slides/slide1.xml"/>'
                                           '<Relationship Id="b" Target="slides/slide2.xml"/></rl>',
        "ppt/slides/slide1.xml": '<sld><p><t>最后一页</t></p></sld>',
        "ppt/slides/slide2.xml": f'<sld {_R}><p><t>市场数据</t></p><chart r:id="c"/></sld>',
        "ppt/slides/_rels/slide2.xml.rels": '<rl><Relationship Id="c" Target="../charts/chart1.xml"/></rl>',
        "ppt/charts/chart1.xml": '<chartSpace><ser><val><f>ignore</f><pt idx="2"><v>88</v></pt></val></ser></chartSpace>',
    })
    a, chart, b = iter_fragments("x.pptx", data)
    assert (a["text"], b["text"]) == ("市场数据", "最后一页")
    assert "2=88" in chart["text"] and "ignore" not in chart["text"]


def test_workbook_cells_not_formula_results():
    data = _office({
        "xl/workbook.xml": f'<workbook {_R}><sheet name="价格" r:id="s"/></workbook>',
        "xl/_rels/workbook.xml.rels": '<rl><Relationship Id="s" Target="/xl/worksheets/sheet2.xml"/></rl>',
        "xl/worksheets/sheet2.xml": '<worksheet><row><c r="A1" t="s"><v>0</v></c><c r="B1"><v>12</v></c>'
                                    '<c r="C1"><f>1+2</f><v>3</v></c></row>'
                                    '<row hidden="1"><c r="C2"><v>secret</v></c></row></worksheet>',
        "xl/sharedStrings.xml": "<sst><si><t>价格</t></si></sst>",
    })
    part, = iter_fragments("x.xlsx", data)
    assert part["text"] == "A1=价格\tB1=12" and "价格" in part["location"]


@pytest.mark.parametrize("suffix,extra", [
    ("docx", {"word/vbaProject.bin": b"macro"}),
    ("docx", {"../x": b"bad"}),
    ("docx", {"word/document.xml": '<!DOCTYPE x [<!ENTITY a "ignored">]><document>&a;</document>'}),
    ("pptx", {"ppt/presentation.xml": "<broken>"}),
    ("xlsx", {"xl/workbook.xml": "<workbook/>"}),
])
def test_reject_non_static_or_invalid_office(suffix, extra):
    data = _office({"word/document.xml": "<document><p><t>sample</t></p></document>"} | extra)
    with pytest.raises(ValueError):
        list(iter_fragments("file." + suffix, data))
