"""Small in-memory encoders for testing document readers and model requests."""

from __future__ import annotations

from html import escape
import struct

from tests.office_inputs import docx, pptx, worksheet, xlsx


def _pdf(content: str, scan: bytes | None = None) -> bytes:
    """One page, using a standard PDF font or a pre-rendered JPEG with no text layer."""
    commands = content.encode("ascii")
    if scan:
        from PySide6.QtGui import QImage

        image = QImage.fromData(scan, "JPEG")
        assert not image.isNull()
        resource = b"/XObject << /I 5 0 R >>"
        payload = (b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                   b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream"
                   % (image.width(), image.height(), len(scan), scan))
    else:
        resource = b"/Font << /F 5 0 R >>"
        payload = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 360 180] /Resources << " + resource +
        b" >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(commands), commands),
        payload,
    ]
    data = b"%PDF-1.5\n"
    xref = b"xref\n0 6\n0000000000 65535 f \n"
    for number, obj in enumerate(objects, 1):
        xref += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    return data + xref + b"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n%d\n%%%%EOF" % len(data)


def _page(text: str) -> bytes:
    """A single line of ASCII text in a PDF text layer."""
    literal = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    size = 11 if len(text) > 30 else 18
    return _pdf(f"BT /F {size} Tf 18 84 Td ({literal}) Tj ET")


def _gif(image):
    """Qt ships a GIF reader only. Write a two-colour frame with fixed-width LZW codes."""
    from PySide6.QtGui import QImage

    frame = image.convertToFormat(QImage.Format.Format_Grayscale8)
    # Pack a clear code (4) and a pixel per six bits. Exclude Qt's scanline padding.
    codes = bytearray()
    bits = count = 0
    for y in range(frame.height()):
        for pixel in frame.constScanLine(y)[:frame.width()]:
            bits |= (4 | (pixel >> 7) << 3) << count
            count += 6
            if count >= 8:
                codes.append(bits & 0xff)
                bits >>= 8
                count -= 8
    bits |= 5 << count  # End of information.
    codes.extend(bits.to_bytes((count + 3 + 7) // 8, "little"))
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


def raster(suffix: str, *, width: int = 8, height: int = 4) -> bytes:
    """Keep a single dark pixel at the top left to distinguish orientations."""
    from PySide6.QtGui import QImage

    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(0xffffffff)
    image.setPixel(0, 0, 0xff000000)
    if suffix == ".gif":
        return _gif(image)
    if suffix == ".jpg":
        return _rotated(image)
    return _encode(image, suffix.removeprefix(".").upper())


def illustrated_word(text: str, *images: bytes) -> bytes:
    return docx(f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>", *images)


def _cell(column: int, row: int, text: str) -> str:
    letters = ""
    while column:
        column, index = divmod(column - 1, 26)
        letters = chr(65 + index) + letters
    value = escape(text).replace("\r", "&#13;")
    return f'<c r="{letters}{row}" t="inlineStr"><is><t>{value}</t></is></c>'


def workbook(*sheets):
    """Preserve blank rows and sparse cell addresses in a workbook of inline strings."""
    worksheets = []
    for _, rows in sheets:
        lines = []
        for number, line in enumerate(rows, 1):
            cells = "".join(_cell(col, number, text) for col, text in enumerate(line, 1) if text)
            lines.append(f'<row r="{number}">{cells}</row>')
        worksheets.append(worksheet("".join(lines)))
    return xlsx(*worksheets, names=[name for name, _ in sheets])


def scan_pdf() -> bytes:
    return _pdf("q 360 0 0 180 0 0 cm /I Do Q", raster(".jpeg"))


def document(suffix: str, text: str) -> bytes:
    """Encode a single text or image input in the requested format."""
    if suffix == ".txt":
        return text.encode()
    if suffix in (".md", ".markdown"):
        return ("# " + text).encode()
    if suffix == ".csv":
        return ('x,y\n0,"' + text.replace('"', '""') + '"').encode("utf-8-sig")
    if suffix in (".html", ".htm"):
        return f"<p>{escape(text)}</p><script>x</script><p hidden>y</p>".encode()
    if suffix == ".docx":
        return illustrated_word(text)
    if suffix == ".pptx":
        return pptx(text)
    if suffix == ".xlsx":
        cells = _cell(1, 1, text) + '<c r="B1"><v>1</v></c><c r="C1"><f>B1+1</f><v>2</v></c>'
        return xlsx(worksheet(f'<row r="1">{cells}</row>'), names=["Sheet1"])
    if suffix == ".pdf":
        return _page(text)
    return raster(suffix)


def mock_upload(name, data):
    """Unit tests of outgoing model requests use a real PNG without launching a converter."""
    from hashlib import sha256

    from vastarmorai_mcp_materials import manual_frames

    item = dict(name=name, data=data, related={})
    if not manual_frames.required(item):
        return item
    from PySide6.QtCore import qVersion
    from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_frames

    item["digest"] = sha256(data).hexdigest()
    manifest = item["frameSet"] = dict(source=item["digest"], frames=[])
    blobs = {}

    def add(png, location, **position):
        digest = sha256(png).hexdigest()
        blobs[digest] = png
        manifest["frames"].append(dict(location=location, digest=digest, **position))

    if name.endswith(".pptx"):
        manifest.update(policy="pptx-visible-v1", tools=dict(qtPdf=qVersion(), libreoffice="26.2.7.3"))
        add(raster(".png"), "幻灯片 1 整页", page=1)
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
