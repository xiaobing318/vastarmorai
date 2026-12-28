"""Offline video sources for §7.3. Every pixel is drawn by scenario_fixtures_visual.panel.

The Baseline H.264 samples consist of uncompressed I_PCM macroblocks. This avoids a
platform encoder and lets each seed change the actual display. VP9 and the negative
VP8 control use small pre-encoded key frames from the same artwork. To regenerate
those constants with the optional GStreamer tools and libvpx, run

    python -B -m tests.scenario_fixtures_video

Only the code-generated RGB buffers go to the encoder via stdin. Ordinary fixture
generation does not invoke any external process or touch the filesystem.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import struct
import zlib

from tests.scenario_fixtures_visual import HEIGHT, PALETTE, WIDTH, panel

WEBM_VARIANTS = (("W-310", (110, 162, 134)), ("W-620", (135, 182, 156)))
VIDEO_STAGES = (0, 0, 0, 1, 1, 1, 2, 2, 2)


def _uint(value, size=4):
    return value.to_bytes(size, "big")


def _bits(bits, *, stop=True):
    bits += "1" if stop else ""
    bits += "0" * (-len(bits) % 8)
    return _uint(int(bits, 2), len(bits) // 8)


def _ue(number):
    digits = bin(number + 1)[2:]
    return "0" * (len(digits) - 1) + digits


def _intra(pixels, picture):
    # BT.601 limited range, planar 4:2:0. Each macroblock is independently byte aligned.
    def channel(r, g, b):
        table = []
        for i in range(0, len(PALETTE), 3):
            red, green, blue = PALETTE[i:i + 3]
            offset = 16 if r > 0 and g > 0 else 128
            table.append(offset + ((red * r + green * g + blue * b + 128) >> 8))
        return pixels.translate(bytes(table).ljust(256, b"\0"))

    y, u, v = channel(66, 129, 25), channel(-38, -74, 112), channel(112, -94, -18)
    header = _ue(0) + _ue(7) + _ue(0) + "0000" + _ue(picture) + "001"
    out = bytearray(b"\x65" + _bits(header + _ue(25), stop=False))
    pcm = _bits(_ue(25), stop=False)
    for row in range(0, HEIGHT, 16):
        for col in range(0, WIDTH, 16):
            if row or col:
                out.extend(pcm)
            for component, step in ((y, 1), (u, 2), (v, 2)):
                for dy in range(0, 16, step):
                    start = (row + dy) * WIDTH + col
                    out.extend(component[start:start + 16:step])
    out.append(128)
    # All palette samples are in the limited range. No embedded start codes need escaping.
    assert b"\0\0" not in out
    return _uint(len(out)) + out


def _box(kind, data):
    return _uint(len(data) + 8) + kind + data


@lru_cache(maxsize=2)
def mp4(sku: str, levels: tuple[int, ...]) -> bytes:
    """ISO BMFF with one avc1 track, one key frame each second and no audio or private metadata."""
    assert WIDTH % 16 == HEIGHT % 16 == 0
    sps = (b"\x67\x42\xc0\x15" + _bits(_ue(0) * 2 + _ue(2) + _ue(1) + "0"
            + _ue(WIDTH // 16 - 1) + _ue(HEIGHT // 16 - 1) + "1100"))
    pps = b"\x68" + _bits("1100111000111000")
    config = b"\x01" + sps[1:4] + b"\xff\xe1" + _uint(len(sps), 2) + sps + b"\x01" + _uint(len(pps), 2) + pps
    frames = [bytes(panel(sku, i, watts).pixels) for i, watts in enumerate(levels)]
    track = [_intra(frames[stage], i % 2) for i, stage in enumerate(VIDEO_STAGES)]
    count, duration = _uint(len(track)), _uint(len(track) * 1000)
    ftyp = _box(b"ftyp", b"isom\0\0\x02\0isomiso2avc1mp41")
    zero, one = _uint(0), _uint(1)
    unit, volume = _uint(1 << 16), _uint(1 << 24)
    matrix = unit + zero * 3 + unit + zero * 3 + _uint(1 << 30)
    clock = zero * 3 + _uint(1000) + duration
    mvhd = _box(b"mvhd", clock + unit + volume + zero * 2 + matrix + zero * 6 + _uint(2))
    tkhd = _box(b"tkhd", _uint(7) + zero * 2 + one + zero + duration + zero * 4 + matrix
                + _uint(WIDTH << 16) + _uint(HEIGHT << 16))
    mdhd = _box(b"mdhd", clock + b"\x55\xc4\0\0")
    hdlr = _box(b"hdlr", zero * 2 + b"vide" + zero * 3 + b"Product demo\0")
    vmhd = _box(b"vmhd", one + zero * 2)
    dinf = _box(b"dinf", _box(b"dref", zero + one + _box(b"url ", one)))
    entry = (zero + one + zero * 4 + _uint(WIDTH, 2) + _uint(HEIGHT, 2)
             + _uint(72 << 16) * 2 + zero + b"\0\x01" + zero * 8 + b"\0\x18\xff\xff")
    tables = (_box(b"stsd", zero + one + _box(b"avc1", entry + _box(b"avcC", config)))
              + _box(b"stts", zero + one + count + _uint(1000))
              + _box(b"stsc", zero + one + one + count + one)
              + _box(b"stsz", zero * 2 + count + b"".join(_uint(len(frame)) for frame in track)))

    def header(offset):
        index = _box(b"stbl", tables + _box(b"stco", zero + one + _uint(offset)))
        media = _box(b"mdia", mdhd + hdlr + _box(b"minf", vmhd + dinf + index))
        return ftyp + _box(b"moov", mvhd + _box(b"trak", tkhd + media))

    return header(len(header(0)) + 8) + _box(b"mdat", b"".join(track))


def _element(tag, data):
    # EBML sizes reserve the all-ones value for unknown length.
    length = len(data)
    width = ((length + 1).bit_length() + 6) // 7
    return bytes.fromhex(tag) + _uint((1 << (width * 7)) | length, width) + data


def webm(variant: int, *, seconds: int = 9, vp8: bool = False) -> bytes:
    """One independently decodable frame per second. A zero-length negative has no blocks."""
    part = _element
    header = part("1a45dfa3", part("4286", b"\1") + part("42f7", b"\1") + part("42f2", b"\4")
                  + part("42f3", b"\10") + part("4282", b"webm") + part("4287", b"\2") + part("4285", b"\2"))
    info = part("1549a966", part("2ad7b1", _uint(1_000_000)) + part("4489", struct.pack(">d", seconds * 1000))
                + part("4d80", b"fixture") + part("5741", b"fixture"))
    video = part("e0", part("b0", _uint(WIDTH, 2)) + part("ba", _uint(HEIGHT, 2)))
    tracks = part("1654ae6b", part("ae", part("d7", b"\1") + part("73c5", b"\1") + part("83", b"\1")
                  + part("86", b"V_VP8" if vp8 else b"V_VP9") + part("23e383", _uint(1_000_000_000)) + video))
    frames = tuple(zlib.decompress(base64.b64decode(blob, validate=True)) for blob in _FRAMES[variant])
    clusters = []
    for i in range(max(1, seconds)):
        data = part("e7", _uint(i * 1000))
        if seconds:
            frame = frames[3 if vp8 else min(i * 3 // seconds, 2)]
            data += part("a3", b"\x81\0\0\x80" + frame)
        clusters.append(part("1f43b675", data))
    return header + part("18538067", info + tracks + b"".join(clusters))


def _regenerate():
    import os
    import subprocess
    import tempfile
    import textwrap

    print("_FRAMES = (")
    with tempfile.TemporaryDirectory() as tmp:
        for sku, levels in WEBM_VARIANTS:
            print("    (")
            for index, encoder in enumerate(("vp9enc", "vp9enc", "vp9enc", "vp8enc")):
                stage = index % 3
                rgb = panel(sku, stage, levels[stage]).rgb()
                command = [
                    "gst-launch-1.0", "-q", "fdsrc", "!", "rawvideoparse", "format=rgb",
                    f"width={WIDTH}", f"height={HEIGHT}", "framerate=1/1", "!", "videoconvert",
                    "!", "video/x-raw,format=I420", "!", encoder, "threads=1", "deadline=0",
                    "min-quantizer=25", "max-quantizer=25", "!", "fdsink",
                ]
                result = subprocess.run(command, input=rgb, stdout=subprocess.PIPE, cwd=tmp, timeout=20,
                                        env={**os.environ, "GST_REGISTRY": os.path.join(tmp, "gst.bin")}, check=True)
                encoded = base64.b64encode(zlib.compress(result.stdout, 9)).decode("ascii")
                print("        (")
                for line in textwrap.wrap(encoded, width=104):
                    print('            "' + line + '"')
                print("        ),")
            print("    ),")
    print(")")


if __name__ == "__main__":
    _regenerate()


# Source-generated key frames. Running the module prints this section again.
_FRAMES = (
    (
        (
            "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"
            "fA=="
        ),
        (
            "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"
            "Oeuc2TRYZ8ZGqpMmYFBUqgtf"
        ),
        (
            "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"
        ),
        (
            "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"
            "E/SAkRBSLw=="
        ),
    ),
    (
        (
            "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"
        ),
        (
            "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"
        ),
        (
            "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"
            "IgC15waADq6OJg=="
        ),
        (
            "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"
            "fwWJvFd4HONt7XnBWaIzE4TmjeJxADnttSM="
        ),
    ),
)
