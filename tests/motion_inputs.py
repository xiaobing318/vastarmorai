"""In-memory GIF, H.264 and VP9 inputs for converter tests."""

import struct


_RGB = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
GIF_MS = (100, 200, 300, 400, 400, 300, 200, 100, 100)
VIDEO_MS = (1000,) * 9


def assert_pixels(image, suffix, index):
    width, height = (8, 1) if suffix == "gif" else (16, 16)
    assert not image.isNull() and (image.width(), image.height()) == (width, height)
    expected = (*_RGB[index % 3], 255)
    for y in range(height):
        for x in range(width):
            # Allow limited-range YUV rounding when decoding the video.
            actual = image.pixelColor(x, y).getRgb()
            assert all(abs(a - b) < 6 for a, b in zip(actual, expected, strict=True)), (index, x, y, actual)


def gif(*, animated: bool = True) -> bytes:
    size = struct.pack("<HH", 8 if animated else 1, 1)
    data = bytearray(b"GIF89a" + size + b"\x81\0\0")
    data.extend(b"".join(map(bytes, _RGB)) + bytes(3))
    image = b"," + bytes(4) + size + b"\0\x02"
    if not animated:
        # A single pixel without a graphic control extension.
        return bytes(data) + image + b"\x02\x44\x01\0\x3b"
    for i, delay in enumerate(GIF_MS):
        data.extend(b"\x21\xf9\x04\x04" + struct.pack("<H", delay // 10) + b"\0\0")
        # One 8-pixel row. LZW codes are clear, palette index, 6, 7, 6 and stop.
        data.extend(image + b"\x03")
        data.extend((0x84 | (i % 3) << 3, 0x6F, 5, 0))
    return bytes(data) + b"\x3b"


def mp4() -> bytes:
    """One 16x16 Baseline I_PCM macroblock per sample in a single chunk."""
    def box(tag, payload):
        return struct.pack(">I4s", 8 + len(payload), tag) + payload

    def words(*values):
        return struct.pack(f">{len(values)}I", *values)

    # BT.601 primary colours. Alternate idr_pic_id between 0 and 1.
    yuv = ((81, 90, 240), (145, 54, 34), (41, 240, 110))
    slices = (bytes.fromhex("65 b8 48 68"), bytes.fromhex("65 b8 22 1a"))
    samples = bytearray()
    count = len(VIDEO_MS)
    for i in range(count):
        y, u, v = yuv[i % 3]
        nal = slices[i % 2] + bytes([y]) * 256 + bytes([u]) * 64 + bytes([v]) * 64 + b"\x80"
        samples.extend(words(len(nal)) + nal)

    ftyp = box(b"ftyp", b"isom" + words(0) + b"avc1")
    avcc = box(b"avcC", bytes.fromhex("01 42 c0 0a ff e1 0006 6742c00ada79 01 0004 68ce3880"))
    avc1 = box(b"avc1", words(0, 1) + bytes(16) + struct.pack(">HH", 16, 16)
               + words(72 << 16, 72 << 16, 0) + b"\0\1" + bytes(32) + b"\0\x18\xff\xff" + avcc)
    table = box(b"stbl", box(b"stsd", words(0, 1) + avc1)
                + box(b"stts", words(0, 1, count, 1))
                + box(b"stsc", words(0, 1, 1, count, 1))
                + box(b"stsz", words(0, len(samples) // count, count))
                + box(b"stco", words(0, 1, len(ftyp) + 8)))
    data = box(b"dinf", box(b"dref", words(0, 1) + box(b"url ", words(1))))
    media = box(b"mdia", box(b"mdhd", words(0, 0, 0, 1, count, 0x55C40000))
                + box(b"hdlr", words(0, 0) + b"vide" + bytes(13))
                + box(b"minf", box(b"vmhd", words(1, 0, 0)) + data + table))
    matrix = words(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    track = box(b"tkhd", words(7, 0, 0, 1, 0, count) + bytes(16) + matrix + words(16 << 16, 16 << 16))
    movie = box(b"mvhd", words(0, 0, 0, 1, count, 65536, 1 << 24) + bytes(8) + matrix + bytes(24) + words(2))
    return ftyp + box(b"mdat", samples) + box(b"moov", movie + box(b"trak", track + media))


def webm(seconds: int = 9, *, vp8: bool = False) -> bytes:
    """One timestamped cluster per second, including an empty track for zero seconds."""
    def element(tag, payload):
        n = len(payload)
        size = bytes([128 + n]) if n < 127 else (0x200000 + n).to_bytes(3, "big")
        return bytes.fromhex(tag) + size + payload

    # libvpx keyframes for single 16x16 I420 blocks, no encoder needed by the tests.
    if vp8:
        codec = b"V_VP8"
        blocks = (bytes.fromhex("1002009d012a100010000047088585889984880202000c0d6000feffab5080"),)
    else:
        codec = b"V_VP9"
        blocks = tuple(bytes.fromhex("824983422000f000f60038241c1842000030" + part) for part in (
            "7000004aa7fffb9081bfffff08083ffffffb89870000",
            "60000010bfff5a0ffffffff4275ffffffff0768000",
            "60000010bffffc3ac4ffffffff9fac7fffff6d9000",
        ))

    header = element("1a45dfa3", element("4282", b"webm") + element("4287", b"\4") + element("4285", b"\2"))
    info = element("1549a966", element("4d80", b"t") + element("5741", b"t")
                   + element("4489", struct.pack(">d", 1000 * seconds)))
    video = element("e0", element("b0", b"\x10") + element("ba", b"\x10"))
    track = (element("d7", b"\1") + element("73c5", b"\1") + element("83", b"\1") + element("86", codec)
             + element("23e383", struct.pack(">I", 1_000_000_000)) + video)
    tracks = element("1654ae6b", element("ae", track))
    clusters = bytearray()
    for i in range(max(1, seconds)):
        time = element("e7", struct.pack(">I", 1000 * i))
        frame = element("a3", b"\x81\0\0\x80" + blocks[i % len(blocks)]) if seconds else b""
        clusters.extend(element("1f43b675", time + frame))
    return header + element("18538067", info + tracks + clusters)
