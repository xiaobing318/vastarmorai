"""Deterministic, in-memory examples for the live knowledge test. All numbers are synthetic."""

from __future__ import annotations

from io import BytesIO
import struct
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


# Every document measures the same thing on a different rig. Swapping rigs or modes changes the answer.
_CASES = {
    "note.txt": ("白鹭", 23, 41), "spec.md": ("海燕", 34, 52), "log.csv": ("苍鹭", 27, 61),
    "page.html": ("紫燕", 35, 68), "report.docx": ("云雀", 22, 45), "slides.pptx": ("青鸟", 31, 58),
    "meter.xlsx": ("画眉", 28, 55), "manual.pdf": ("BIRCH", 26, 42), "scan.pdf": ("PINE", 36, 64),
    "chart.png": ("CEDAR", 32, 76), "rotated.jpg": ("MAPLE", 24, 51), "panel.webp": ("BEECH", 38, 67),
    "panel.gif": ("OAK", 33, 49), "panel.bmp": ("ELM", 29, 53),
}
QUESTIONS = {
    name: (f"请查录入资料，{rig} 工位在 ECO 档的流量是多少？", f"{eco} L/min", f"{boost} L/min")
    for name, (rig, eco, boost) in _CASES.items()
}


def _pdf(content: str, scan: bytes | None = None) -> bytes:
    """One page, using a standard PDF font or a pre-rendered JPEG with no text layer."""
    commands = content.encode("ascii")
    resource = b"/XObject << /I 5 0 R >>" if scan else b"/Font << /F 5 0 R >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 360 180] /Resources << " + resource +
        b" >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(commands), commands),
        (b"<< /Type /XObject /Subtype /Image /Width 720 /Height 360 /ColorSpace /DeviceRGB "
         b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (len(scan), scan))
        if scan else b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = b"%PDF-1.5\n"
    xref = b"xref\n0 6\n0000000000 65535 f \n"
    for number, obj in enumerate(objects, 1):
        xref += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    return data + xref + b"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n%d\n%%%%EOF" % len(data)


def _picture(rig, eco, boost, *, chart=False):
    from PySide6.QtCore import QBuffer, QIODevice, QSize
    from PySide6.QtPdf import QPdfDocument

    content = f"1 g 0 0 360 180 re f 0 g BT /F 18 Tf 23 148 Td ({rig}   /   FLOW TEST) Tj ET\n"
    if chart:
        content += "28 38 m 336 38 l S\n"
        for x, label, rate in ((80, "ECO", eco), (222, "BOOST", boost)):
            content += (f"0.12 0.35 0.66 rg {x} 38 56 {rate} re f 0 g "
                        f"BT /F 10 Tf {x + 5} {43 + rate} Td ({rate} L/min) Tj ET "
                        f"BT /F 12 Tf {x + 6} 21 Td ({label}) Tj ET\n")
        content += "BT /F 7 Tf 236 151 Td (Water at 20 C) Tj ET"
    else:
        content += ("24 19 312 111 re S 174 19 m 174 130 l S 24 56 m 336 56 l S 24 93 m 336 93 l S "
                    "BT /F 15 Tf 42 106 Td (MODE) Tj 150 0 Td (FLOW L/min) Tj ET "
                    f"BT /F 17 Tf 42 68 Td (ECO) Tj 150 0 Td ({eco}) Tj ET "
                    f"BT /F 17 Tf 42 31 Td (BOOST) Tj 150 0 Td ({boost}) Tj ET")
    buf = QBuffer()
    buf.setData(_pdf(content))
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    doc = QPdfDocument()
    doc.load(buf)
    try:
        result = doc.render(0, QSize(720, 360))
        assert not result.isNull()
        return result
    finally:
        doc.close()


def _gif(image):
    """Qt ships a GIF reader only. Write a two-colour frame with fixed-width LZW codes."""
    from PySide6.QtGui import QImage

    frame = image.convertToFormat(QImage.Format.Format_Grayscale8)
    # Clear the dictionary after each pixel, packing four three-bit pairs in three bytes.
    pixels = bytes(frame.constBits()).translate(bytes([0] * 128 + [1] * 128))
    codes = bytearray()
    for i in range(0, len(pixels), 4):
        a, b, c, d = pixels[i:i + 4]
        packed = 4 | a << 3 | 4 << 6 | b << 9 | 4 << 12 | c << 15 | 4 << 18 | d << 21
        codes.extend(packed.to_bytes(3, "little"))
    codes.append(5)
    blocks = b"".join(bytes([len(chunk)]) + chunk for i in range(0, len(codes), 255)
                      for chunk in (codes[i:i + 255],))
    size = struct.pack("<HH", frame.width(), frame.height())
    return b"GIF89a" + size + b"\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0" + size + b"\0\x02" + blocks + b"\0;"


def _encode(image, kind):
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buf, kind, 95 if kind == "JPEG" else -1)
    return bytes(buf.data())


def _rotated(image):
    from PySide6.QtGui import QTransform

    data = _encode(image.transformed(QTransform().rotate(-90)), "JPEG")
    exif = b"Exif\0\0II" + struct.pack("<HIHHHII", 42, 8, 1, 0x112, 3, 1, 6) + bytes(4)
    return data[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + data[2:]


_BASE = "http://schemas.openxmlformats.org/"
_REL = _BASE + "officeDocument/2006/relationships"


def _office(main, kind, body, *, child=None):
    def rel(role, target):
        return (f'<Relationships xmlns="{_BASE}package/2006/relationships">'
                f'<Relationship Id="r1" Type="{_REL}/{role}" Target="{target}"/></Relationships>')

    parts = {main: body, "_rels/.rels": rel("officeDocument", main)}
    types = {main: kind + ".main"}
    if child:
        folder, name = main.split("/")
        role, xml = child
        target = role + "s/" + role + "1.xml"
        parts[folder + "/_rels/" + name + ".rels"] = rel(role, target)
        parts[folder + "/" + target] = xml
        types[folder + "/" + target] = kind.split(".")[0] + "." + role
    overrides = "".join(f'<Override PartName="/{path}" ContentType="application/vnd.openxmlformats-officedocument.'
                        f'{mime}+xml"/>' for path, mime in types.items())
    parts["[Content_Types].xml"] = (f'<Types xmlns="{_BASE}package/2006/content-types">'
                                    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                                    f'relationships+xml"/>{overrides}</Types>')
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, xml in parts.items():
            archive.writestr(ZipInfo(name), xml.encode(), ZIP_DEFLATED)
    return buf.getvalue()


def workbook(*sheets):
    """Build small workbooks with inline strings, preserving empty rows and sparse cell addresses."""
    from lxml import etree

    from tests.scenario_fixtures_office import _Package, _X

    main = "xl/workbook.xml"
    package = _Package(main)
    book = etree.Element("workbook", nsmap={None: _X, "r": _REL})
    names = etree.SubElement(book, "sheets")
    links = []
    for index, (name, rows) in enumerate(sheets, 1):
        key = f"s{index}"
        path = f"worksheets/sheet{index}.xml"
        links.append((key, "worksheet", path))
        node = etree.SubElement(names, "sheet", name=name, sheetId=str(index))
        node.set(f"{{{_REL}}}id", key)
        root = etree.Element("worksheet", nsmap={None: _X})
        sheet = etree.SubElement(root, "sheetData")
        for number, line in enumerate(rows, 1):
            row = etree.SubElement(sheet, "row", r=str(number))
            for col, text in enumerate(line):
                if text:
                    cell = etree.SubElement(row, "c", r=f"{chr(65 + col)}{number}", t="inlineStr")
                    etree.SubElement(etree.SubElement(cell, "is"), "t").text = text
        package.part("xl/" + path, "spreadsheetml.worksheet", etree.tostring(root, encoding="unicode"))
    package.part(main, "spreadsheetml.sheet.main", etree.tostring(book, encoding="unicode"))
    package.links(main, *links)
    return package.finish()


def mock_upload(name, data):
    """Unit tests of outgoing model requests use a real PNG without launching a converter."""
    from hashlib import sha256

    from PySide6.QtCore import qVersion
    from vastarmorai_mcp_materials import manual_frames
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_frames

    item = dict(name=name, data=data, related={})
    if not manual_frames.required(item):
        return item
    item["digest"] = sha256(data).hexdigest()
    manifest = item["frameSet"] = dict(source=item["digest"], frames=[])
    blobs = {}

    def add(png, location, **position):
        digest = sha256(png).hexdigest()
        blobs[digest] = png
        manifest["frames"].append(dict(location=location, digest=digest, **position))

    if name.endswith(".pptx"):
        manifest.update(policy="pptx-visible-v1", tools=dict(qtPdf=qVersion(), libreoffice="26.2.7.3"))
        _, eco, boost = _CASES[name]
        add(_encode(_picture("SLIDE", eco, boost), "PNG"), "幻灯片 1 整页", page=1)
    elif name.endswith(".gif"):
        manifest.update(policy="display-time-v1", tools=dict(ffmpeg="8.1.4"), durationUs=100_000)
        still, = knowledge_files.iter_fragments(name, data)
        add(still["image"], still["location"], frame=1, atUs=0)
    else:
        assert name.endswith(".pdf")
        manifest.update(policy="pdf-page-v1", tools=dict(qtPdf=qVersion()))
        for i, page in enumerate(knowledge_files.iter_fragments(name, data), 1):
            add(page["image"], page["location"], page=i)
    manual_frames.references(item)
    item["_frames"] = knowledge_frames.Reader(manifest, lambda _, digest: blobs[digest])
    return item


def samples() -> dict[str, bytes]:
    """One pair of contrasting values per sample. An uploaded slide also has a whole-page view."""
    from tests.scenario_fixtures_office import _shape, _tree

    files = {}
    for name, (rig, eco, boost) in _CASES.items():
        suffix = name.split(".")[-1]
        description = f"{rig}工位的流量在 ECO 档为 {eco} L/min，在 BOOST 档为 {boost} L/min。"
        if suffix == "txt":
            data = description.encode()
        elif suffix == "md":
            data = ("# 流量验证\n\n" + description).encode()
        elif suffix == "csv":
            data = f"工位,档位,流量(L/min)\n{rig},ECO,{eco}\n{rig},BOOST,{boost}\n".encode("utf-8-sig")
        elif suffix == "html":
            data = f'<html><body><p>{description}</p><script>999</script><p hidden>999</p></body></html>'.encode()
        elif suffix == "docx":
            data = _office("word/document.xml", "wordprocessingml.document",
                           f'<w:document xmlns:w="{_BASE}wordprocessingml/2006/main"><w:body>'
                           f'<w:p><w:r><w:t>{description}</w:t></w:r></w:p></w:body></w:document>')
        elif suffix == "pptx":
            ns = _BASE + "presentationml/2006/main"
            slide = (f'<p:sld xmlns:p="{ns}" xmlns:a="{_BASE}drawingml/2006/main">'
                     f'{_tree(_shape(2, description))}</p:sld>')
            data = _office("ppt/presentation.xml", "presentationml.presentation",
                           f'<p:presentation xmlns:p="{ns}" xmlns:r="{_REL}"><p:sldIdLst>'
                           '<p:sldId id="256" r:id="r1"/></p:sldIdLst>'
                           '<p:sldSz cx="9144000" cy="6858000"/></p:presentation>', child=("slide", slide))
        elif suffix == "xlsx":
            ns = _BASE + "spreadsheetml/2006/main"
            sheet = (f'<worksheet xmlns="{ns}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is>'
                     f'<t>{rig}工位流量（L/min）</t></is></c></row>'
                     f'<row r="2"><c r="A2" t="inlineStr"><is><t>ECO</t></is></c><c r="B2"><v>{eco}</v></c></row>'
                     f'<row r="3"><c r="A3" t="inlineStr"><is><t>BOOST</t></is></c><c r="B3"><v>{boost}</v></c>'
                     '<c r="C3"><f>999</f><v>999</v></c></row></sheetData></worksheet>')
            data = _office("xl/workbook.xml", "spreadsheetml.sheet",
                           f'<workbook xmlns="{ns}" xmlns:r="{_REL}"><sheets><sheet name="仪表" '
                           'sheetId="1" r:id="r1"/></sheets></workbook>', child=("worksheet", sheet))
        elif name == "manual.pdf":
            data = _pdf(f"BT /F 16 Tf 28 107 Td ({rig} ECO flow = {eco} L/min) Tj "
                        f"0 -42 Td ({rig} BOOST flow = {boost} L/min) Tj ET")
        else:
            image = _picture(rig, eco, boost, chart=suffix == "png")
            if suffix == "jpg":
                data = _rotated(image)
            elif suffix == "pdf":
                data = _pdf("q 360 0 0 180 0 0 cm /I Do Q", _encode(image, "JPEG"))
            elif suffix == "gif":
                data = _gif(image)
            else:
                data = _encode(image, suffix.upper())
        files[name] = data
    return files
