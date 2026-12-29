"""Generated source frames for public review and display. No desktop or external samples required."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3

import pytest

from tests.evidence_fixtures import reviewed
from tests.document_inputs import _encode, _gif, _rotated
from tests.fixtures.manual_inputs import _R, _office, _pdf, _picture, _record
from tests.fixtures.manual_store import _ID, _KEY, _publish, _request, _withdraw, repo
from tests.fixtures.website_store import _IMAGE, _asset, _copy, _install
from tests.fixtures.website_sources import package
from vastarmorai_service_manager.materials_sync import catalog, knowledge_files, knowledge_images
from vastarmorai_service_manager.materials_sync import preview_raster as raster

QImage = pytest.importorskip("PySide6.QtGui").QImage


def _canvas(width, height, color):
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(color)
    return image


@pytest.mark.parametrize("width,height", [(7680, 4320), (32768, 1), (1025, 1025), (800, 2048), (100, 1024)])
def test_native_review_covers_edges_and_crossings_with_overlap(width, height):
    tiles = raster.review_tiles(width, height)
    if max(width, height) <= 1024:
        assert not tiles
        return
    cols = sorted({(x, w) for x, y, w, h in tiles})
    rows = sorted({(y, h) for x, y, w, h in tiles})
    assert tiles == [(x, y, w, h) for y, h in rows for x, w in cols]
    for axis, size in [(cols, width), (rows, height)]:
        assert axis[0][0] == 0 and sum(axis[-1]) == size
        assert all(length == min(size, 1024) for _, length in axis)
        assert all(a < b <= a + length - 64 for (a, length), (b, _) in zip(axis, axis[1:]))


def test_8k_chart_recovers_original_corners_and_seams_without_metadata():
    image = _canvas(7680, 4320, 0x0000FF00)
    pixels = {(0, 0): 0xFF872301, (7679, 0): 0xFF899100, (0, 4319): 0xFF198920,
              (7679, 4319): 0xFF221415, (1023, 1023): 0xFF201711, (1024, 1024): 0xFF8137AD}
    for (x, y), color in pixels.items():
        image.setPixel(x, y, color)
    image.setText("private", "hidden-expense-data")
    chart = _record(_encode(image, "PNG"))
    del image
    label = "图片 局部 0,1392,1536,1536"
    assert raster.location(label) == "图片 总览"
    source = raster.from_bytes("chart.png", chart, label)
    assert source.size().toTuple() == (7680, 4320)
    assert not source.hasAlphaChannel() and source.pixel(9, 9) == 0xFFFFFFFF and not source.textKeys()
    preview = raster.overview(source)
    assert QImage.fromData(preview).size().toTuple() == (1024, 576)
    assert b"Records" not in preview and b"hidden-expense-data" not in preview
    for (x, y), color in pixels.items():
        payload = raster.tile(source, x // 1024, y // 1024)
        tile = QImage.fromData(payload)
        assert tile.size().toTuple() == (min(1024, 7680 - x // 1024 * 1024), min(1024, 4320 - y // 1024 * 1024))
        assert tile.pixel(x % 1024, y % 1024) == color
        assert b"Records" not in payload and b"hidden-expense-data" not in payload
    assert not knowledge_images._RASTER.locked()


@pytest.mark.parametrize("kind", ["PNG", "JPEG", "WEBP", "BMP"])
def test_raster_orientation_and_metadata(kind):
    canvas = _canvas(40, 8, 0xFF192D44)
    canvas.setText("note", "secret")
    data = _rotated(canvas) if kind == "JPEG" else _encode(canvas, kind)
    original = raster.from_bytes(f"item.{kind}", data, "图片 总览")
    assert original.size() == canvas.size() and not original.textKeys()
    output = raster.overview(original)
    assert b"Exif" not in output and b"secret" not in output
    assert QImage.fromData(output) == original
    with pytest.raises(ValueError):
        raster.from_bytes(f"item.{kind}", data, "图片 局部 0,0,40,8")


def test_exact_gif_frame_only():
    black = _gif(_canvas(8, 4, 0xFF000000))
    white = _gif(_canvas(8, 4, 0xFFFFFFFF))
    animation = black[:-1] + white[19:]
    for i, color in enumerate([0xFF000000, 0xFFFFFFFF], 1):
        label = f"图片 第 {i} 帧 总览"
        assert raster.location(label) == label
        assert raster.from_bytes("a.gif", animation, label).pixel(2, 1) == color
    for label in ["图片 总览", "图片 第 3 帧 总览"]:
        with pytest.raises(ValueError):
            raster.from_bytes("a.gif", animation, label)


def test_pdf_late_segment_and_page_scan_in_parallel(monkeypatch):
    pytest.importorskip("PySide6.QtPdf")
    data = _pdf()
    monkeypatch.setattr(knowledge_files, "_MAX_TEXT", 3)
    labels = ["PDF 第 1 页", "PDF 第 1 页 第 1 段", "PDF 第 1 页 第 2 段", "PDF 第 2 页"]
    with ThreadPoolExecutor(2) as pool:
        first, part1, part2, scan = pool.map(lambda label: raster.from_bytes("a.pdf", data, label), labels)
    assert first == part1 == part2 and scan != first
    assert raster.location(labels[2]) == labels[0] and first.size().toTuple() == (180, 120)
    for label in ["PDF 第 3 页", "PDF 第 1 页 第 3 段", "PDF 第 1 页 第 0 段", "正文"]:
        with pytest.raises(ValueError):
            raster.from_bytes("a.pdf", data, label)


def test_docx_pptx_xlsx_and_html_embedded_crops(monkeypatch):
    graphic = _picture(width=2050, height=12)
    link = '<rl><Relationship Id="r" Target="media/a.png"/></rl>'
    part = f'<p {_R}><blip r:embed="r"/></p>'
    word = _office({"word/document.xml": f"<document>{part}</document>",
                    "word/_rels/document.xml.rels": link, "word/media/a.png": graphic})
    slides = _office({"ppt/presentation.xml": f'<presentation {_R}><sldId r:id="a"/></presentation>',
                      "ppt/_rels/presentation.xml.rels": '<rl><Relationship Id="a" Target="slides/a.xml"/></rl>',
                      "ppt/slides/a.xml": f"<sld>{part}</sld>",
                      "ppt/slides/_rels/a.xml.rels": link, "ppt/slides/media/a.png": graphic})
    book = _office({"xl/workbook.xml": f'<workbook {_R}><sheet name="A" r:id="a"/></workbook>',
                    "xl/_rels/workbook.xml.rels": '<rl><Relationship Id="a" Target="worksheets/a.xml"/></rl>',
                    "xl/worksheets/a.xml": f'<worksheet {_R}><drawing r:id="b"/></worksheet>',
                    "xl/worksheets/_rels/a.xml.rels": '<rl><Relationship Id="b" Target="../drawings/b.xml"/></rl>',
                    "xl/drawings/b.xml": f"<drawing>{part}</drawing>",
                    "xl/drawings/_rels/b.xml.rels": link, "xl/drawings/media/a.png": graphic})
    decode = knowledge_images._decode
    decoded = []

    def track(data, *args, **kwargs):
        decoded.append(data)
        yield from decode(data, *args, **kwargs)

    monkeypatch.setattr(knowledge_images, "_decode", track)
    for name, raw, prefix, related in [
        ("a.docx", word, "文档正文 插图 1", None), ("a.pptx", slides, "幻灯片 1 插图 1", None),
        ("a.xlsx", book, "工作表 A 绘图 1 插图 1", None),
        ("https://example.invalid/", b'<img src="x"><img src="y">', "网页插图 2", {"x": _picture(), "y": graphic}),
    ]:
        label = prefix + " 局部 514,0,1536,12"
        assert raster.location(label) == prefix + " 总览"
        assert raster.from_bytes(name, raw, label, related).size().toTuple() == (2050, 12)
    assert decoded == [graphic] * 4


def test_ambiguous_sheet_illustrations_are_never_resolved_by_position():
    sheet = '<sheet name="same" r:id="a"/>'
    book = _office({"xl/workbook.xml": f'<workbook {_R}>{sheet}{sheet}</workbook>',
                    "xl/_rels/workbook.xml.rels": '<rl><Relationship Id="a" Target="worksheets/a.xml"/></rl>',
                    "xl/worksheets/a.xml": f'<worksheet {_R}><blip r:embed="r"/></worksheet>',
                    "xl/worksheets/_rels/a.xml.rels": '<rl><Relationship Id="r" Target="media/a.png"/></rl>',
                    "xl/worksheets/media/a.png": _picture()})
    with pytest.raises(ValueError, match="不唯一"):
        raster.from_bytes("sample.xlsx", book, "工作表 same 插图 1 总览")


def test_load_checks_related_digests_and_revision_even_after_decode(repo, monkeypatch):
    request = _request(repo, data=b'<img src="../image.png">')
    request["related"]["../image.png"] = _picture(width=87)
    request["fragments"][0].update(location="网页插图 1 总览", visual=True, pending=[])
    _publish(repo, request)
    revision = repo.head().revision
    assert raster.load(repo, revision, _ID, 0).width() == 87
    for index in [-1, 1, True]:
        with pytest.raises(ValueError):
            raster.load(repo, revision, _ID, index)
    decode = raster.from_bytes

    def change(*args):
        image = decode(*args)
        _withdraw(repo)
        return image

    monkeypatch.setattr(raster, "from_bytes", change)
    with pytest.raises(catalog.StaleRevision):
        raster.load(repo, revision, _ID, 0)
    with pytest.raises(ValueError):
        raster.load(repo, repo.head().revision, _ID, 0)


@pytest.mark.parametrize("zipped", [False, True])
def test_load_current_official_original_and_exact_archive_member(repo, zipped):
    png = _picture(width=91)
    name = "b/chart.png" if zipped else "chart.png"
    url = _IMAGE.replace(".png", ".zip") if zipped else _IMAGE
    data = package(("a/chart.png", _picture(width=34)), (name, png)) if zipped else png
    asset = _asset(repo, data)
    if zipped:
        asset["mime"] = "application/zip"
    repo.refresh(repo.head().active, sources={}, assets={url: asset}, links={_KEY: [url]})
    copy = _copy(repo)
    copy["fragments"].append({"url": url, "location": "图片 总览", "visual": True,
                              "name": name, "sha256": asset["sha256"], "observations": ["图中有矩形"],
                              "observationModel": "viewer"})
    reviewed(copy, official=True)
    _install(repo, copy)
    revision = repo.head().revision
    assert raster.load(repo, revision, _KEY, 1).width() == 91
    with pytest.raises(ValueError):
        raster.load(repo, revision, _KEY, 0)
    with closing(sqlite3.connect(repo.path, autocommit=True)) as db:
        db.execute("UPDATE blobs SET data=? WHERE sha256=?", (_picture(width=103), asset["sha256"]))
    with pytest.raises(ValueError, match="摘要"):
        raster.load(repo, revision, _KEY, 1)


def test_limits_and_coordinates_fail_closed():
    assert not raster.location("正文 第 1 段")
    canvas = _canvas(1, 32768, 0xFFFFFFFF)
    assert QImage.fromData(raster.overview(canvas)).size().toTuple() == (1, 1024)
    for x, y in [(-1, 0), (1, 0), (0, 32), (0, -1), (False, 0), (0, 1.5)]:
        with pytest.raises(ValueError):
            raster.tile(canvas, x, y)
    for width, height in [(1, 32769), (0, 50), (12000, 5000), (False, 1)]:
        with pytest.raises(ValueError):
            raster.review_tiles(width, height)


def test_overview_non_integral_aspect_ratio():
    image = QImage.fromData(raster.overview(_canvas(1536, 1000, 0xFF00FF00)))
    assert (image.width(), image.height()) == (1024, 667)
