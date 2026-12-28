"""Minimal, portable PDFs with real text and image-only pages. No native reader is used here."""
from __future__ import annotations

import base64
import zlib

from tests.scenario_fixtures_visual import Canvas


def _stream(data, attributes=b""):
    return b"<< " + attributes + b" /Length %d >>\nstream\n%s\nendstream" % (len(data), data)


def _document(objects: list[bytes]) -> bytes:
    count = len(objects) + 1
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    table = bytearray(b"xref\n0 %d\n0000000000 65535 f \n" % count)
    for index, content in enumerate(objects, 1):
        table.extend(b"%010d 00000 n \n" % len(out))
        out.extend(b"%d 0 obj\n%s\nendobj\n" % (index, content))
    trailer = b"trailer\n<< /Root 1 0 R /Info 3 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (count, len(out))
    return bytes(out) + bytes(table) + trailer


def manual(sku: str, days: int, graphic: Canvas, private: str, *, scan=False, missing=False, oversized=False,
           public=False) -> bytes:
    """The second page has only raster evidence. A separate scan control has no text layer anywhere."""
    pages = [b"q 480 0 0 240 0 0 cm /Screen Do Q"]
    if public and not scan:
        first = "售后服务手册".encode("utf-16-be").hex()
        last = "退货期限从签收日起计算。".encode("utf-16-be").hex()
        pages.insert(0, (f"BT /CN 26 Tf 32 154 Td <{first}> Tj ET\n"
                         f"BT /EN 18 Tf 32 98 Td (Service manual for model {sku}.) Tj ET").encode())
        pages.append((f"BT /CN 21 Tf 32 154 Td <{last}> Tj ET\n"
                      f"BT /EN 16 Tf 32 98 Td (Return {sku} within {days} days of delivery.) Tj ET").encode())
    elif not scan:
        heading = "售后服务手册".encode("utf-16-be").hex().encode()
        pages.insert(0, b"BT /CN 26 Tf 40 162 Td <" + heading + b"> Tj ET\n" +
                     f"BT /EN 20 Tf 40 98 Td ({sku} / SERVICE MANUAL) Tj ET".encode())
        pages.append(f"BT /EN 19 Tf 32 150 Td ({sku} / RETURN POLICY) Tj "
                     f"0 -54 Td (Return within {days} days of delivery.) Tj ET".encode())
    kids = b" ".join(b"%d 0 R" % (99 if missing and i == 1 else 8 + i * 2) for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(pages), kids),
        b"<< /Subject (" + private.encode() + b") >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UCS2-H /DescendantFonts [6 0 R] >>",
        b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 4 >> >>",
        _stream(zlib.compress(graphic.rgb(), 9),
                b"/Type /XObject /Subtype /Image /Width 480 /Height 240 /ColorSpace /DeviceRGB "
                b"/BitsPerComponent 8 /Filter /FlateDecode"),
    ]
    for commands in pages:
        objects += [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d 240] /Resources "
            b"<< /Font << /EN 4 0 R /CN 5 0 R >> /XObject << /Screen 7 0 R >> >> /Contents %d 0 R >>"
            % (100001 if oversized else 480, len(objects) + 2),
            _stream(commands),
        ]
    return _document(objects)


def _regenerate():
    """Create an encrypted negative control from this fixed PostScript string only."""
    import subprocess
    import tempfile
    import textwrap

    with tempfile.TemporaryDirectory() as tmp:
        data = subprocess.run(
            ["gs", "-q", "-dSAFER", "-dNOPAUSE", "-dBATCH", "-dOmitInfoDate=true", "-dOmitXMP=true",
             "-dCompatibilityLevel=1.7", "-dEncryptionR=3", "-dKeyLength=128", "-sUserPassword=fixture",
             "-sOwnerPassword=author", "-sDEVICE=pdfwrite", "-sOutputFile=-", "-"],
            input=b"%!PS\n/Helvetica findfont 24 scalefont setfont 50 300 moveto (CONFIDENTIAL DISCOUNT) show showpage\n",
            stdout=subprocess.PIPE, cwd=tmp, timeout=10, check=True,
        ).stdout
    print("_LOCKED = (")
    for line in textwrap.wrap(base64.b64encode(zlib.compress(data, 9)).decode(), width=104):
        print(f'    "{line}"')
    print(")\nENCRYPTED = zlib.decompress(base64.b64decode(_LOCKED, validate=True))")


if __name__ == "__main__":
    _regenerate()


# python -B -m tests.scenario_fixtures_pdf regenerates this equivalent locked page.
# Its randomized document ID is retained here so ordinary tests get identical bytes.
_LOCKED = (
    "eNqFVXtMU1cYZ04ULxG3+Jqa4YmCipHd3j6gKK2jr9FY2tryUAvqtfe0XGh76723FnARGpzCiBPFwBSRjM3JULY5Bpsow00ME2NMjDMO"
    "VAzh5TZgyTTqdGOnPJ2a7a97zvf8fb/vO98NN6o0kcRb0Vh462/7q7DwcK1rB2MleZpxrQZ2DkRuB5GUOU6jNqGv3mCMSzKr0UkRl6iM"
    "R1+Dk+a1LhujInko41kPHJNtSDCOX5WM043ibaMdNJ+tgzugQ4byIYXaZWWz3f5MJpkI3ddBpHbZ+XQZIZSCSC6Jg6yR5Dgvw1KytUhg"
    "8Lqek6jUyVqlWuambF6W5qHfxsO7PbyGdkC/ASYBAsBsy8BiY/HR2CAKSUw4MuAhC3CNAwFXQStDQbkc43gWkk6MDnlcXlUxOPWHGpkU"
    "fnX1zLzLH1b05Den2C9U707r3NJzpanh4zu5noTyd/rYWMfaGrr28Ias4QFznnfoSl3BX9fmD3yeH+q9tCawNveW2Hatf1fL77MLTZt+"
    "1T/p6tnzBnRRY3nQyY9NPIkxMdsNcSNph3gCpGhSwWQBiwCpJTESIBUL0zDcxPAIMRAgKxa6eCDyl4PEkGM8rBVyKIiRZaxmyFtw1FqA"
    "J8IsHvlpGGQcM2KMCsWV6IrcOSAZF42BEU2AASNowAgcDuDraIoDlhGwJiwNoAgeFJF4xpX4dx3IhORJB2MfDyF6LhUhmHQY7cez7Rjv"
    "l1AULZePEdZY032M3N95f/8vG7nqho7OOaGrmj/9qfHMsVmWnY/FR/WvusJeV5Tr60J+TFobNtthvPPmg+q+DD4zsKbDUV9Xebh0JXWI"
    "lD3elVbIzbztUMjDBjc+GJob3zSDP//gXvDm6MDOoKCTfYuWKNwdCxJmFV3UHfw2JPvsR8G2/uMznYmLNCkrJQsX9i6OWebh3/0mp7HY"
    "Xf/1KUdo+9vZwV3Hb7YWzTvBLsKn7TmnPtnjYTZ9h1el459YxVhbTVDUzoFT5srPYgvvauzdIU1mVfGc2sg8bcEULrEyfVq9bn3Zk76z"
    "f0fdz1S2mnTs4oAebcYN7IVBkf4XX9jo8Bi2ZZh5J4brgRg1nWY51CPpOJeESDDBpSUnf0vU3aLe7lPrm53FR7ylhY1LpocPdTqXD3Yr"
    "rhgjTi+w5z7V21ubyk58cOP8Fw8PXf1eU511Tl38R+ccjXp6wfWb1VO7H+n2DO2ru+CtyMQlZWZL2Pm2/IblhtRHw9u39rfH2CQtZVXY"
    "U1mOuaLLYMsbKClq2V3iTs11HPuZWuXoeLFAgni+QoCbedJFkSwF8GQgBBOVoA2Bm9BI4UYQKQa4AaxYU3NRfuR2X0foe+mrPbr2y3yJ"
    "smUwNaKsvGDKOXn79Sm6CAxPAivaUg7SnoeW1tx9t2bMvbypOnVFs36z3vN+HBWgTx7+85WgiGcmVDiBBxub6Q0maMNwM50DEZv+58gg"
    "gv2DDXD/HgTC0feoVQFLrFREiKQSlUaqUCnEhFJIxCikRFx0nEAlJJRioUL+/xbo5Y6tSUBMpKHgyFogRACpU4CFQFn9u+ElS22cL4kU"
    "m9xvWUetW7c+Gq48cKnc5yv05fsOH9Dm+XwHTi+IF9zaW+CbsUzTK3lt3tKlZomx9Pj8+C/bhIKAgHsBgS+ZSY4nWT6LRaSg4YpB/w+1"
    "QYP9A1wBWCc="
)
ENCRYPTED = zlib.decompress(base64.b64decode(_LOCKED, validate=True))
