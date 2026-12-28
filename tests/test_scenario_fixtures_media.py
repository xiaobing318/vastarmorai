"""Offline checks of the generated images, animation and video containers."""
from __future__ import annotations

from hashlib import sha256
import struct
import zlib

import pytest

from tests import scenario_fixtures as fx
from tests import scenario_fixtures_visual as art


@pytest.fixture(scope="module")
def pack():
    return {case.key: case for case in fx.cases(37)}


def _png(data):
    """Read the unfiltered indexed PNGs emitted by the fixture painter without any system codec."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks = {}
    start = 8
    while start < len(data):
        size, tag = struct.unpack_from(">I4s", data, start)
        end = start + size + 8
        payload = data[start + 8:end]
        assert int.from_bytes(data[end:end + 4]) == zlib.crc32(tag + payload)
        chunks[tag] = payload
        start = end + 4
    assert start == len(data) and chunks[b"IEND"] == b""
    width, height, depth, kind = struct.unpack_from(">2I2B", chunks[b"IHDR"])
    assert depth == 8 and kind == 3 and chunks[b"PLTE"] == art.PALETTE
    raw = zlib.decompress(chunks[b"IDAT"])
    assert len(raw) == height * (width + 1)
    rows = []
    for pos in range(0, len(raw), width + 1):
        assert raw[pos] == 0
        rows.append(raw[pos + 1:pos + width + 1])
    return rows, chunks.get(b"tRNS")


def test_picture_axes_transparency_and_real_low_resolution(pack):
    rotated, _ = _png(pack["rotated"].data)
    assert (len(rotated), len(rotated[0])) == (480, 240)
    normal, alpha = _png(pack["spec"].data)
    assert (len(normal), len(normal[0]), alpha) == (240, 480, None)
    assert normal[60][226] == 1 and normal[60][224] == 0
    low, _ = _png(pack["low"].data)
    assert (len(low), len(low[0])) == (60, 120)
    assert pack["low"].expected == "review" and not pack["low"].public
    for name in ("chart", "alpha"):
        rows, alpha = _png(pack[name].data)
        assert alpha == (b"\0" if name == "alpha" else None)
        # The labeled high mode is always the longer, second bar.
        eco, boost = rows[85].count(4), rows[165].count(5)
        assert 0 < eco < boost and boost == int(pack[name].public[0].split()[0]) * 2
    card, _ = _png(pack["product"].data)
    assert len(set(b"".join(card))) >= 7
    assert all(card[130][x] != 8 and card[130][x + 17] == 8 for x in (95, 235, 375))
    assert pack["product"].public == ("3 个",)


@pytest.mark.parametrize("key,n,expected", [
    ("gif", 11, [(0, 1100), (1100, 3400), (3400, 5300)]),
    ("mp4", 9, [(0, 3000), (3000, 6000), (6000, 9000)]),
    ("webm", 9, [(0, 3000), (3000, 6000), (6000, 9000)]),
])
def test_frame_limits_include_the_actual_source_tail(pack, key, n, expected):
    case = pack[key]
    timeline = fx.manifest(37)["cases"][key]["timeline"]
    assert len(timeline["durations_ms"]) == n > timeline["max_samples"] == 8
    assert timeline["required"] == (1, n)
    assert [f.frame for f in case.facts] == [1, n // 2 + 1, n]
    assert [(f.start_ms, f.end_ms) for f in case.facts] == expected
    assert len(set(case.public)) == 3
    for i, fact in enumerate(case.facts):
        pixels, _ = _png(fx.reference_frame(key, fact.frame, 37))
        assert pixels[4][3] == 3 + i and pixels[148][26 + i * 101] == 3 + i
        assert fact.answer in fact.original and ("SET", "TEST", "SAVE")[i] in fact.original
        assert fact.start_ms <= sum(case.frame_ms[:fact.frame - 1]) < fact.end_ms
    with pytest.raises(ValueError, match="帧序号"):
        fx.reference_frame(key, n + 1, 37)


def test_gif_decodes_every_repeated_frame_with_the_original_delay(pack):
    qt = pytest.importorskip("PySide6.QtGui")
    from PySide6.QtCore import QBuffer, QIODevice

    source = QBuffer()
    case = pack["gif"]
    source.setData(case.data)
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = qt.QImageReader(source)
    try:
        assert reader.imageCount() == 11 and len(set(case.frame_ms)) > 3
        for i, delay in enumerate(case.frame_ms, 1):
            frame = reader.read()
            assert reader.nextImageDelay() == delay and not frame.isNull()
            expected = qt.QImage.fromData(fx.reference_frame("gif", i, 37))
            rgb = qt.QImage.Format.Format_RGB888
            assert frame.convertToFormat(rgb) == expected.convertToFormat(rgb)
        assert not reader.canRead()
    finally:
        source.close()


def test_h264_samples_really_contain_the_expected_luma_planes(pack):
    data = pack["mp4"].data
    assert data[4:12] == b"ftypisom" and b"avc1" in data and b"avcC\x01\x42" in data
    assert struct.unpack_from(">II", data, data.index(b"stts") + 12) == (9, 1000)
    sizes = struct.unpack_from(">9I", data, data.index(b"stsz") + 16)
    offset = data.index(b"mdat") + 4
    for i, size in enumerate(sizes, 1):
        sample = data[offset:offset + size]
        offset += size
        assert int.from_bytes(sample[:4]) == size - 4 and sample[4] == 0x65 and sample[-1] == 128
        if i not in (1, 5, 9):
            continue
        # I_PCM macroblocks contain 256 Y + 64 Cb + 64 Cr bytes after a byte-aligned header.
        rows, _ = _png(fx.reference_frame("mp4", i, 37))
        palette = [round(16 + 0.257 * r + 0.504 * g + 0.098 * b) for r, g, b in
                   struct.iter_unpack("BBB", art.PALETTE)]
        start = size - 1 - (20 * 11 * (384 + 2) - 2)
        for y in range(0, 176, 16):
            for x in range(0, 320, 16):
                source = b"".join(row[x:x + 16] for row in rows[y:y + 16])
                luma = sample[start:start + 256]
                assert all(abs(palette[entry] - actual) <= 1 for entry, actual in zip(source, luma, strict=True))
                start += 386
    assert offset == len(data)


@pytest.mark.parametrize("seed,digest", [
    (0, "7e6ffab52d90b626aeb11484b787860ba6d8855cfcd5e90bc30ba2580274b39b"),
    (1, "8d62a7b86c5845aab8079f1efac6731c8b9dfd070cc0e9d0ba7fafcda110e0cc"),
])
def test_vp9_assets_keep_the_decoded_reference_versions(seed, digest):
    data = fx.samples(seed)["节能演示.webm"]
    assert sha256(data).hexdigest() == digest
    assert data.startswith(b"\x1aE\xdf\xa3") and b"V_VP9" in data
    assert data.count(b"\x81\0\0\x80\x82I\x83B") == 9
    assert struct.unpack_from(">d", data, data.index(b"\x44\x89\x88") + 3)[0] == 9000


def test_duration_is_backed_by_real_frames_and_broken_sources_never_enter_normal_batch(pack):
    long = pack["long_video"].data
    assert long.count(b"\x1f\x43\xb6\x75") == 301
    assert b"\xe7\x84" + (300000).to_bytes(4) in long
    assert struct.unpack_from(">d", long, long.index(b"\x44\x89\x88") + 3)[0] == 301000
    assert b"V_VP8" in pack["vp8"].data and b"\x9d\x01\x2a" in pack["vp8"].data
    assert b"V_VP9" in pack["no_frame"].data and b"\x81\0\0\x80" not in pack["no_frame"].data
    for key in ("mp4", "gif"):
        assert pack[key].data[:len(pack[key].data) * 3 // 4] == pack["broken_" + key].data
    for key in ("long_video", "vp8", "no_frame", "broken_mp4", "broken_gif"):
        assert pack[key].expected == "reject" and not pack[key].public
