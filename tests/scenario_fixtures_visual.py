"""Draw the fixture artwork in memory. No font, file, display or codec is required."""
from __future__ import annotations

from functools import lru_cache
import math
import struct
import zlib

# Five columns per glyph, low bit at the top. Use the same legible labels on every OS.
_LETTERS = {
    " ": "0000000000", "-": "0808080808", "/": "2010080402",
    "0": "3e5149453e", "1": "00427f4000", "2": "4261514946", "3": "2141454b31",
    "4": "1814127f10", "5": "2745454539", "6": "3c4a494930", "7": "0109710503",
    "8": "3649494936", "9": "064949291e",
    "A": "7e1111117e", "B": "7f49494936", "C": "3e41414122", "D": "7f4141221c",
    "E": "7f49494941", "F": "7f09090901", "G": "3e4149497a", "H": "7f0808087f",
    "I": "00417f4100", "J": "2040413f01", "K": "7f08142241", "L": "7f40404040",
    "M": "7f020c027f", "N": "7f0408107f", "O": "3e4141413e", "P": "7f09090906",
    "Q": "3e4151215e", "R": "7f09192946", "S": "2649494932", "T": "01017f0101",
    "U": "3f4040403f", "V": "1f2040201f", "W": "3f4038403f", "X": "6314081463",
    "Y": "0304780403", "Z": "6151494543",
}
PALETTE = bytes.fromhex(
    "ffffff 162537 32587e b32e3b 007357 2362ad d1dbe3 f3e9bc "
    "0d131d 253041 374457 536075 627387 95a3b2 d2a843 f6f8fb"
)
WIDTH, HEIGHT = 320, 176
STAGES = ("SET", "TEST", "SAVE")
# Delays in hundredths of a second, including repeated frames.
DELAYS = (20, 50, 40, 70, 20, 60, 30, 50, 20, 70, 100)
GIF_STAGES = (0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2)


class Canvas:
    def __init__(self, w=WIDTH, h=HEIGHT, color=0):
        self.w, self.h = w, h
        self.pixels = bytearray([color]) * (w * h)

    def box(self, x, y, w, h, color):
        assert 0 <= x < x + w <= self.w and 0 <= y < y + h <= self.h
        row = bytes([color]) * w
        for start in range(y * self.w + x, (y + h) * self.w + x, self.w):
            self.pixels[start:start + w] = row

    def text(self, x, y, text, scale, color=1):
        for char in text:
            for dx, column in enumerate(bytes.fromhex(_LETTERS[char])):
                for dy in range(7):
                    if column & (1 << dy):
                        self.box(x + dx * scale, y + dy * scale, scale, scale, color)
            x += 6 * scale

    def png(self, *, transparent=False, rotated=False, low=False):
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        w, h = self.w, self.h
        rows = [self.pixels[i:i + w] for i in range(0, w * h, w)]
        if rotated:  # Store actual sideways pixels. There is no EXIF hint to mask errors.
            rows = list(zip(*reversed(rows)))
            w, h = h, w
        if low:
            step = 4
            rows = [row[::step] for row in rows[::step]]
            w, h = len(rows[0]), len(rows)
        raw = b"".join(b"\0" + bytes(row) for row in rows)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 3, 0, 0, 0))
                + chunk(b"PLTE", PALETTE) + (chunk(b"tRNS", b"\0") if transparent else b"")
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

    def rgb(self):
        colors = [PALETTE[i:i + 3] for i in range(0, len(PALETTE), 3)]
        return b"".join(colors[i] for i in self.pixels)


@lru_cache(maxsize=4)
def product(sku: str, fans: int) -> bytes:
    """A synthetic front view of a display card with its own model label and physical fan count."""
    canvas = Canvas(480, 240, 15)
    canvas.box(28, 58, 430, 156, 6)
    canvas.box(20, 50, 430, 156, 8)
    canvas.box(21, 51, 428, 6, 12)
    canvas.box(21, 57, 428, 2, 13)
    canvas.box(26, 61, 418, 138, 9)
    canvas.box(20, 198, 430, 5, 3)
    canvas.box(13, 42, 10, 174, 13)
    canvas.box(13, 42, 38, 6, 11)
    for x in range(60, 240, 5):
        canvas.box(x, 206, 4, 10, 14)
    for x in range(29, 440, 5):
        canvas.box(x, 62, 3, 135, 8)
    for fan in range(fans):
        cx = 25 + 420 * (2 * fan + 1) // (2 * fans)
        for y in range(-66, 67):
            for x in range(-66, 67):
                radius = math.hypot(x, y)
                if radius > 66:
                    continue
                angle = math.atan2(y, x)
                blade = (angle * 9 / math.tau - radius / 130) % 1
                if radius < 16 or radius > 61:
                    shade = 11 + int(2 * math.cos(angle + 1))
                elif radius < 19 or radius > 57 or blade > 0.68:
                    shade = 8
                else:
                    shade = 9 + int(blade * 5)
                canvas.pixels[(130 + y) * 480 + cx + x] = shade
    canvas.text(148, 13, sku, 4)
    return canvas.png()


def readings(sku: str, eco: int, boost: int, *, chart=False) -> Canvas:
    canvas = Canvas(480, 240)
    canvas.text(24, 14, sku + (" / FPS" if chart else " / W"), 4)
    canvas.box(20, 56, 440, 3, 1)
    for i, (mode, value) in enumerate((("ECO", eco), ("BOOST", boost))):
        y = 84 + i * 80
        canvas.text(25, y, mode, 4)
        if chart:
            canvas.box(165, y, value * 2, 28, 4 + i)
        else:
            canvas.box(225, y - 24, 3, 80, 1)
            canvas.box(20, y + 53, 440, 3, 1)
        canvas.text(365, y, str(value), 4)
    return canvas


def panel(sku: str, stage: int, watts: int) -> Canvas:
    canvas = Canvas()
    ink = 3 + stage
    canvas.box(0, 0, WIDTH, 47, ink)
    canvas.text(12, 14, sku + " / " + STAGES[stage], 3, 0)
    canvas.text(48, 68, f"{watts} W", 7)
    for index in range(3):
        canvas.box(12 + index * 101, 139, 93, 18, ink if index == stage else 6)
    return canvas


def animation(sku: str, levels: tuple[int, ...]) -> bytes:
    """GIF89a with independent full frames. Clear before the LZW code width exceeds five bits."""
    size = struct.pack("<HH", WIDTH, HEIGHT)
    stream = bytearray(b"GIF89a" + size + b"\xf3\0\0" + PALETTE)
    payloads = []
    for stage, watts in enumerate(levels):
        pixels = bytes(panel(sku, stage, watts).pixels)
        codes = b"".join(b"\x10" + pixels[i:i + 14] for i in range(0, len(pixels), 14)) + b"\x11"
        packed = bytearray()
        acc = bits = 0
        for code in codes:
            acc |= code << bits
            bits += 5
            if bits >= 8:
                packed.append(acc & 255)
                bits -= 8
                acc >>= 8
        if bits:
            packed.append(acc)
        payloads.append(b"".join(bytes([len(block)]) + block for i in range(0, len(packed), 255)
                                 for block in (packed[i:i + 255],)))
    for stage, delay in zip(GIF_STAGES, DELAYS, strict=True):
        stream.extend(b"!\xf9\x04\x04" + struct.pack("<H", delay) + b"\0\0,\0\0\0\0")
        stream.extend(size + b"\0\x04" + payloads[stage] + b"\0")
    return bytes(stream) + b";"
