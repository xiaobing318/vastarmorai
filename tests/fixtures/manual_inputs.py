"""In-memory visual documents, chart records and model stream fragments."""
import base64
import json
import struct
import zlib
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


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


def _record(png, changes=None, *, corrupt=False):
    row = dict(source="A", model="Q1", gpu="PRO R1", cards=2, quantization="Q4", channel="batched",
               metric="total_tps", category="", mode="native", split="", pp=1024, tg=128, ctx=8192,
               concurrency=2, rounds=1, sample_count=1, median=42, minimum=42, maximum=42)
    chunk = b"tEXtRecords\0" + json.dumps([row | (changes or {})]).encode()
    check = zlib.crc32(chunk) ^ int(corrupt)
    return png[:-12] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", check) + png[-12:]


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


_R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def _office(parts):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        for name, data in ({"[Content_Types].xml": "<Types/>"} | parts).items():
            archive.writestr(name, data)
    return buf.getvalue()


def _chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _fragment(text="", image=None, records=None):
    return {"location": "第 2 页", "text": text, "image": image, "records": records or []}


def _stream(reply):
    mid = len(reply) // 2
    values = [{"delta": {"content": reply[:mid]}}, {"delta": {"content": reply[mid:]}},
              {"delta": {}, "finish_reason": "stop"}]
    return "".join("data: " + json.dumps({"choices": [value]}) + "\n\n" for value in values) + "data: [DONE]\n"
