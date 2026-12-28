"""Check original frame identity, complete conversion and native timeline sampling."""

from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import struct
import zlib

import pytest

from tests import scenario_fixtures as fixtures
from tests import scenario_fixtures_video as video
from vastarmorai_service_manager.materials_sync import knowledge_motion as motion


_BUNDLE = os.environ.get("VASTARMORAI_TEST_CONVERTERS")
_native = pytest.mark.skipif(not _BUNDLE, reason="requires packaged converters")
_STATIC = bytes.fromhex("47494638396101000100800000000000ffffff2c00000000010001000002024401003b")


def _chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))


def _png(width=1):
    header = struct.pack(">IIBBBBB", width, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"tEXt", b"Title\0private")
            + _chunk(b"IDAT", zlib.compress(b"\0" * (3 * width + 1))) + _chunk(b"IEND", b""))


def _probe():
    # Large, nonzero origin and unequal frame durations in a 90 kHz clock.
    origin = 2 ** 55
    return {
        "format": {"nb_streams": 1, "duration": "0.200200"},
        "streams": [{"codec_name": "vp9", "width": 1, "height": 1, "time_base": "1/90000"}],
        "frames": [
            {"pts": origin + start, "duration": duration, "height": 1, "width": 1}
            for start, duration in ((0, 3003), (3003, 9009), (12012, 6006))
        ],
    }


def _stub(monkeypatch, probe, output):
    calls = []

    def run(tool, args, **kwargs):
        calls.append((tool, args, kwargs))
        return json.dumps(probe).encode() if tool == "ffprobe" else output

    monkeypatch.setattr(motion, "run_converter", run)
    return calls


def test_probe_preserves_source_ticks_and_strips_ancillary_data(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, _probe(), _png() * 3)
    source = video.webm(0, seconds=3)
    frames = list(motion.iter_frames("带 空格.WEBM", source, tools=tmp_path))
    assert [f["frame"] for f in frames] == [1, 2, 3]
    assert [f["atUs"] for f in frames] == [0, 33367, 133467]
    assert [f["location"] for f in frames] == ["视频 第 1 帧", "视频 第 2 帧", "视频 第 3 帧"]
    assert all(f["durationUs"] == 200200 and b"private" not in f["png"] for f in frames)
    assert [tool for tool, _, _ in calls] == ["ffprobe", "ffmpeg"]
    for _, args, options in calls:
        assert 0 < options["timeout"] <= 60 and 0 < options["max_output"] <= 128 << 20
        assert options["source"] is source and options["suffix"] == ".webm" and options["tools"] == tmp_path
        assert args.count("{input}") == 1 and "带 空格.WEBM" not in args
    assert "-xerror" in calls[-1][1] and "passthrough" in calls[-1][1]


def test_sample_evenly_across_time_instead_of_dense_early_frames():
    times = list(range(100)) + list(range(1000, 7000, 1000))
    indices = motion._select(times)
    assert indices == sorted(set(indices)) and len(indices) == 8
    assert indices[0] == 0 and indices[-1] == len(times) - 1
    assert set(times[i] for i in indices) >= {0, 1000, 2000, 3000, 4000, 5000, 6000}
    for count in range(1, 9):
        assert motion._select(list(range(count))) == list(range(count))
    clustered = [*range(1000), 300_000_000]
    assert len(set(motion._select(clustered))) == 8


@pytest.mark.parametrize("problem", [
    "timebase", "missing", "collision", "reverse", "oversized", "count", "streams", "codec",
    "metadata", "decode", "last", "too_long", "resolution",
])
def test_refuse_ambiguous_or_unreadable_probe_before_export(tmp_path, monkeypatch, problem):
    info = _probe()
    first, second, last = info["frames"]
    stream, = info["streams"]
    if problem == "timebase":
        stream["time_base"] = "1/0"
    elif problem == "missing":
        del second["pts"]
    elif problem == "collision":
        second["pts"] = first["pts"]
    elif problem == "reverse":
        second["pts"] = first["pts"] - 1
    elif problem == "oversized":
        stream.update(width=10000, height=4001)
    elif problem == "count":
        stream["nb_frames"] = "4"
    elif problem == "streams":
        info["streams"].append(stream)
    elif problem == "codec":
        stream["codec_name"] = "vp8"
    elif problem == "metadata":
        info["format"]["duration"] = "0.900000"
    elif problem == "decode":
        second["logs"] = [{"level": 16}]
    elif problem == "last":
        del last["duration"]
        del info["format"]["duration"]
    elif problem == "too_long":
        last["duration"] = 300 * 90000 + 1
        del info["format"]["duration"]
    else:
        second["width"] = 2
    calls = _stub(monkeypatch, info, b"")
    with pytest.raises(ValueError):
        next(motion.iter_frames("v.webm", video.webm(0), tools=tmp_path))
    assert [tool for tool, _, _ in calls] == ["ffprobe"]


@pytest.mark.parametrize("last", [b"", _png()[:-1], _png() + b"extra", _png() * 2,
                                  _png(2), _png()[:-1] + b"\0"])
def test_incomplete_or_inconsistent_export_never_releases_a_prefix(tmp_path, monkeypatch, last):
    _stub(monkeypatch, _probe(), _png() * 2 + last)
    with pytest.raises(ValueError):
        next(motion.iter_frames("v.webm", video.webm(0), tools=tmp_path))


def test_reject_damaged_containers_before_starting(tmp_path, monkeypatch):
    monkeypatch.setattr(motion, "run_converter", lambda *a, **k: pytest.fail("converter started"))
    media = {c.key: c.data for c in fixtures._motion(502)}
    for suffix in ("gif", "mp4", "webm"):
        data = media[suffix]
        for invalid in (b"", data[:7], data[:-1], data[:len(data) * 3 // 4]):
            with pytest.raises(ValueError):
                next(motion.iter_frames("v." + suffix, invalid, tools=tmp_path))
    for name, data in (("a.avi", media["mp4"]), ("a.mp4", media["webm"]),
                       ("a.mp4", media["mp4"][:8] + b"qt  " * 6 + media["mp4"][32:]),
                       ("a.gif", _STATIC[:6] + b"\xff\xff" + _STATIC[8:]),
                       ("a.webm", media["webm"].replace(b"webm", b"xxxx", 1))):
        with pytest.raises(ValueError):
            next(motion.iter_frames(name, data, tools=tmp_path))
    with pytest.raises(ValueError, match="32 MiB"):
        next(motion.iter_frames("x.gif", bytes((32 << 20) + 1), tools=tmp_path))


def test_cancellation_between_calls_and_sandbox_failure(tmp_path, monkeypatch):
    cancelled = False

    def probe(tool, args, **kwargs):
        nonlocal cancelled
        assert tool == "ffprobe" and not kwargs["cancelled"]()
        cancelled = True
        return json.dumps(_probe()).encode()

    monkeypatch.setattr(motion, "run_converter", probe)
    with pytest.raises(CancelledError):
        next(motion.iter_frames("v.webm", video.webm(0), lambda: cancelled, tools=tmp_path))

    def failure(*args, **kwargs):
        raise motion.ConversionError("timeout")

    monkeypatch.setattr(motion, "run_converter", failure)
    with pytest.raises(motion.ConversionError) as error:
        next(motion.iter_frames("v.webm", video.webm(0), tools=tmp_path))
    assert error.value.reason == "timeout"


def test_motion_version_matches_packaged_tool():
    lock = Path(__file__).resolve().parents[1] / "scripts/converter-dependencies.lock.json"
    assert json.loads(lock.read_text("utf8"))["ffmpeg"]["version"] == motion.FFMPEG_VERSION


@_native
def test_real_motion_keeps_original_frame_identity_and_pixels():
    from PySide6.QtGui import QImage

    for case in fixtures._motion(502):
        result = motion.iter_frames(case.name, case.data, tools=Path(_BUNDLE))
        if case.expected == "reject":
            with pytest.raises(ValueError):
                next(result)
            continue
        frames = list(result)
        originals = [f["frame"] for f in frames]
        assert originals == sorted(set(originals)) and len(originals) == 8
        assert originals[0] == 1 and originals[-1] == len(case.frame_ms)
        assert all(fact.frame in originals for fact in case.facts)
        for frame in frames:
            number = frame["frame"]
            label = "图片" if case.key == "gif" else "视频"
            assert frame["location"] == f"{label} 第 {number} 帧"
            assert frame["atUs"] == 1000 * sum(case.frame_ms[:number - 1])
            assert frame["durationUs"] == 1000 * sum(case.frame_ms)
            actual = QImage.fromData(frame["png"], "PNG")
            expected = QImage.fromData(fixtures.reference_frame(case.key, number, 502), "PNG")
            assert not actual.isNull() and actual.size() == expected.size()
            errors = [abs(a - b) for y in range(0, actual.height(), 9) for x in range(0, actual.width(), 9)
                      for a, b in zip(actual.pixelColor(x, y).getRgb(), expected.pixelColor(x, y).getRgb())]
            assert sum(errors) / len(errors) < 6


@_native
def test_real_five_minute_endpoint_and_corrupt_gif():
    frames = list(motion.iter_frames("v.webm", video.webm(1, seconds=300), tools=Path(_BUNDLE)))
    assert len(frames) == 8 and frames[-1]["frame"] == 300
    assert frames[-1]["atUs"] == 299_000_000 and frames[-1]["durationUs"] == 300_000_000
    gif = next(c.data for c in fixtures._motion(502) if c.key == "gif")
    # Corrupt LZW payload, preserving all sub-blocks and the file trailer.
    with pytest.raises(ValueError):
        next(motion.iter_frames("v.gif", gif[:90] + bytes([255]) * 50 + gif[140:], tools=Path(_BUNDLE)))


@_native
@pytest.mark.parametrize("absolute_end", [False, True])
def test_real_nonzero_webm_timestamps_normalize_before_checking_duration(absolute_end):
    raw = video.webm(0, seconds=300)
    offset_ms = 7890
    # Move every Cluster timestamp. Preserve the compressed video bytes.
    for i in range(300):
        timestamp = b"\xe7\x84" + struct.pack(">I", 1000 * i)
        assert raw.count(timestamp) == 1
        raw = raw.replace(timestamp, b"\xe7\x84" + struct.pack(">I", 1000 * i + offset_ms))
    if absolute_end:
        duration = b"\x44\x89\x88" + struct.pack(">d", 300000)
        assert raw.count(duration) == 1
        raw = raw.replace(duration, b"\x44\x89\x88" + struct.pack(">d", 300000 + offset_ms))
    frames = list(motion.iter_frames("offset.webm", raw, tools=Path(_BUNDLE)))
    assert len(frames) == 8 and frames[0]["atUs"] == 0 and frames[-1]["frame"] == 300
    assert all(f["atUs"] == (f["frame"] - 1) * 1_000_000 and f["durationUs"] == 300_000_000 for f in frames)


@_native
def test_real_static_gif_and_partial_frame_composition():
    from PySide6.QtGui import QImage

    frame, = motion.iter_frames("v.gif", _STATIC, tools=Path(_BUNDLE))
    assert frame["frame"] == 1 and frame["atUs"] == 0 and frame["location"] == "图片"
    # A red 2x1 image followed by a 1x1 patch over its rightmost pixel.
    gif = bytes.fromhex(
        "47494638396102000100800000ff000000ff00"
        "21f90404010000002c0000000002000100000202040a00"
        "21f90404070000002c01000000010001000002024c01003b"
    )
    first, second = motion.iter_frames("v.gif", gif, tools=Path(_BUNDLE))
    assert first["atUs"] == 0 and second["atUs"] == 10000 and second["durationUs"] == 80000
    image = QImage.fromData(second["png"], "PNG")
    assert [image.pixelColor(x, 0).name() for x in (0, 1)] == ["#ff0000", "#00ff00"]
