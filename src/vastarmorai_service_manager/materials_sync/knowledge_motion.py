"""Extract bounded, timestamped stills from one complete local animation or video."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
import json
from pathlib import Path
import re
import struct
import time
import zlib

from .conversion_sandbox import ConversionError, run_converter


MOTION_POLICY = "display-time-v1"
FFMPEG_VERSION = "8.1.4"
_INPUTS = {
    ".gif": ("gif", "gif", ("-ignore_loop", "1", "-min_delay", "1")),
    ".mp4": ("mov", "h264", ("-enable_drefs", "0", "-use_absolute_path", "0")),
    ".webm": ("matroska", "vp9", ()),
}
_MAX_US = 300_000_000
_MAX_PNG = 16 << 20
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _require(ok):
    if not ok:
        raise ValueError("动态画面格式不符、数据损坏或时间轴不完整")


def _size(w, h):
    _require(type(w) is int and type(h) is int and w > 0 and h > 0)
    if max(w, h) > 32768 or w * h > 40_000_000:
        raise ValueError("画面边长超过 32768 或面积超过 4000 万像素")
    return w, h


def _gif(data, check):
    """The GIF demuxer may return success even for a partial last image."""
    _require(len(data) >= 14 and data[:6] in (b"GIF87a", b"GIF89a"))
    width, height = _size(*struct.unpack_from("<HH", data, 6))

    def palette(flags):
        return 3 * (2 << (flags & 7)) if flags & 128 else 0

    offset = 13 + palette(data[10])
    frames = blocks = 0
    while offset < len(data) - 1:
        check()
        if data[offset] == 0x21:  # Extension and its label.
            offset += 2
        else:
            _require(data[offset] == 0x2C and offset + 10 < len(data))
            x, y, w, h, flags = struct.unpack_from("<HHHHB", data, offset + 1)
            _require(w and h and x + w <= width and y + h <= height)
            offset += 10 + palette(flags)
            _require(offset + 1 < len(data) and 1 <= data[offset] <= 8 and data[offset + 1])
            offset += 1
            frames += 1
        while offset < len(data) and data[offset]:
            if blocks % 4096 == 0:
                check()
            offset += data[offset] + 1
            blocks += 1
        offset += 1
    _require(frames and offset == len(data) - 1 and data[offset] == 0x3B)
    return frames


def _mp4(data, check):
    # MOV and MP4 use the same demuxer. Require MP4 branding and whole boxes.
    offset = 0
    found = set()
    while offset < len(data):
        check()
        _require(offset + 8 <= len(data))
        size, tag = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            _require(offset + 16 <= len(data))
            size, = struct.unpack_from(">Q", data, offset + 8)
            header = 16
        elif size == 0:
            size = len(data) - offset
        _require(header <= size <= len(data) - offset)
        if tag == b"ftyp":
            _require(tag not in found and header + 8 <= size <= 4096 and size % 4 == 0)
            brands = data[offset + header:offset + size]
            _require(any(re.fullmatch(rb"isom|iso[2-9]|mp4[12]|avc1|M4V |dash", brands[i:i + 4])
                         for i in range(0, len(brands), 4) if i != 4))
        if tag in (b"ftyp", b"moov", b"mdat"):
            found.add(tag)
        offset += size
    _require(len(found) == 3)


def _webm(data, check):
    """Verify EBML DocType and element bounds. Unknown sizes are legal in live WebM."""
    def element(i, end):
        _require(i < end)
        width = 9 - data[i].bit_length()
        _require(width <= 4 and i + width < end)
        tag = int.from_bytes(data[i:i + width], "big")
        i += width
        width = 9 - data[i].bit_length()
        _require(width <= 8 and i + width <= end)
        mask = (1 << (7 * width)) - 1
        size = int.from_bytes(data[i:i + width], "big") & mask
        i += width
        if size == mask:
            _require(tag in (0x18538067, 0x1F43B675))  # Segment or Cluster
            return tag, i, None
        _require(size <= end - i)
        return tag, i, i + size

    tag, offset, end = element(0, len(data))
    _require(tag == 0x1A45DFA3 and end <= 4096)
    webm = False
    while offset < end:
        tag, start, offset = element(offset, end)
        _require(offset is not None)
        if tag == 0x4282:
            _require(not webm and data[start:offset] == b"webm")
            webm = True
    tag, offset, end = element(end, len(data))
    _require(webm and tag == 0x18538067 and end in (None, len(data)))
    while offset < len(data):
        check()
        tag, start, end = element(offset, len(data))
        _require(tag != 0x18538067)
        offset = start if end is None else end


def _select(times: list[int]) -> list[int]:
    """Keep endpoints and midpoint, then fill the largest gaps in display time."""
    if len(times) <= 8:
        return list(range(len(times)))

    def nearest(target, start, end):
        i = bisect_left(times, target, start, end)
        if i == end or (i > start and target - times[i - 1] < times[i] - target):
            return i - 1
        return i

    # Six equal intervals include the midpoint. On variable-rate timelines
    # several targets can have the same nearest frame. Never emit it twice.
    chosen = {nearest((times[-1] * i + 3) // 6, 0, len(times)) for i in range(7)}
    while len(chosen) < 8:
        ordered = sorted(chosen)
        gaps = ((a, b) for a, b in zip(ordered, ordered[1:]) if b > a + 1)
        left, right = max(gaps, key=lambda pair: times[pair[1]] - times[pair[0]])
        chosen.add(nearest((times[left] + times[right]) // 2, left + 1, right))
    return sorted(chosen)


def _timeline(raw, codec, expected, check):
    try:
        info = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("无法读取画面时间轴") from None
    _require(isinstance(info, dict))
    streams, frames, container = info.get("streams"), info.get("frames"), info.get("format")
    _require(isinstance(streams, list) and len(streams) == 1 and isinstance(streams[0], dict))
    stream = streams[0]
    if stream.get("codec_name") != codec:
        raise ValueError("仅支持 GIF、H.264 编码的 MP4 或 VP9 编码的 WebM")
    _require(isinstance(frames, list) and frames and isinstance(container, dict))
    _require(expected is None or expected == len(frames))
    _require(stream.get("nb_frames", str(len(frames))) == str(len(frames)))
    size = _size(stream.get("width"), stream.get("height"))
    base = stream.get("time_base")
    _require(isinstance(base, str) and re.fullmatch(r"[1-9]\d{0,9}/[1-9]\d{0,9}", base))
    num, den = map(int, base.split("/"))
    scale = num * 1_000_000

    def us(ticks):
        # Round once, after subtracting the original PTS. Never infer time
        # from an average frame rate, a decode timestamp or a sample ordinal.
        return (ticks * scale + den // 2) // den

    times = []
    for i, frame in enumerate(frames):
        if i % 1024 == 0:
            check()
        _require(isinstance(frame, dict) and frame.get("logs", []) == [])
        _require(_size(frame.get("width"), frame.get("height")) == size)
        pts = frame.get("pts")
        _require(type(pts) is int and -(1 << 63) < pts < 1 << 63)
        if not i:
            origin = pts
        at = us(pts - origin)
        _require(not times or at > times[-1])
        times.append(at)

    last = frames[-1].get("duration", 0)
    _require(type(last) is int and 0 <= last < 1 << 63)
    ticks = stream.get("duration_ts", pts - origin + last if last else 0)
    _require(type(ticks) is int and 0 <= ticks < 1 << 63)
    # With no graphic control extension the GIF demuxer omits that frame
    # from its duration sum. The decoded frame carries the display delay.
    if codec == "gif" and last:
        ticks = pts - origin + last
    elif last:
        _require(abs(ticks - (pts - origin + last)) <= 1)
    duration = us(ticks)
    declared = container.get("duration")
    if declared is not None:
        _require(isinstance(declared, str) and re.fullmatch(r"\d{1,14}\.\d{6}", declared))
        span = int(declared.replace(".", ""))
        # Some containers report an absolute end, others the stream length.
        if origin > 0 and abs(span - us(origin) - duration) <= max(1, us(1)):
            span -= us(origin)
        if not ticks:
            duration = span
        elif codec != "gif" and container.get("nb_streams") == 1:
            _require(abs(span - duration) <= max(1, us(1)))
        if span > _MAX_US:
            raise ValueError("动态画面时长超过 5 分钟")
    if ticks * scale > _MAX_US * den or duration > _MAX_US:
        raise ValueError("动态画面时长超过 5 分钟")
    _require(duration > times[-1])
    return times, duration, size


def _pngs(raw, count, size, check):
    """Validate every pipe record before releasing any. Keep only pixel chunks."""
    view = memoryview(raw)
    images = []
    offset = 0
    for _ in range(count):
        check()
        start = offset
        _require(raw.startswith(_SIGNATURE, start))
        offset += len(_SIGNATURE)
        parts = [_SIGNATURE]
        for i in range(8192):
            _require(offset + 12 <= len(raw))
            length, tag = struct.unpack_from(">I4s", raw, offset)
            end = offset + length + 12
            _require(end <= len(raw) and end - start <= _MAX_PNG)
            _require(zlib.crc32(view[offset + 4:end - 4]) == int.from_bytes(view[end - 4:end], "big"))
            if not i:
                _require(tag == b"IHDR" and length == 13)
                w, h, depth, color, compression, filters, interlace = struct.unpack_from(">IIBBBBB", raw, offset + 8)
                # FFmpeg automatically applies display rotation.
                _require((w, h) in (size, size[::-1]) and depth == 8 and color in (2, 6))
                _require(not (compression or filters or interlace))
            elif tag == b"IEND":
                _require(not length and len(parts) >= 3)
            elif tag != b"IDAT":
                _require(tag[0] & 32)  # Only ancillary chunks may be discarded.
                offset = end
                continue
            else:
                _require(length)
            parts.append(view[offset:end])
            offset = end
            if tag == b"IEND":
                images.append(parts)
                break
        else:
            raise ValueError("画面数据块过多")
    _require(offset == len(raw))
    return images


def iter_frames(name: str, data: bytes, cancelled: Callable[[], bool] | None = None, *,
                tools: Path) -> Iterator[dict]:
    """Yield original one-based positions and PNGs. The caller adds the view suffix."""
    deadline = time.monotonic() + 120

    def check():
        if cancelled and cancelled():
            raise CancelledError
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ConversionError("timeout")
        return min(60, remaining)

    check()
    suffix = Path(name).suffix.lower()
    _require(suffix in _INPUTS and isinstance(data, bytes) and data)
    if len(data) > 32 << 20:
        raise ValueError("动态画面超过 32 MiB")
    expected = {".gif": _gif, ".mp4": _mp4, ".webm": _webm}[suffix](data, check)
    fmt, codec, controls = _INPUTS[suffix]
    common = ["-v", "error", "-f", fmt, *controls, "-err_detect", "explode"]
    options = dict(source=data, suffix=suffix, tools=tools, cancelled=cancelled)
    # Some codecs conceal corrupt pixels and still return success. Ask for
    # AV_LOG_ERROR levels on decoded frames without retrieving log messages.
    fields = ("stream=codec_name,width,height,time_base,duration_ts,nb_frames:"
              "frame=pts,duration,width,height:log=level:format=duration,nb_streams")
    probe = run_converter("ffprobe", [*common, "-select_streams", "V", "-show_log", "16", "-show_entries", fields,
                                      "-of", "json=compact=1", "{input}"],
                          timeout=check(), max_output=16 << 20, **options)
    times, duration, size = _timeline(probe, codec, expected, check)
    selected = _select(times)
    # Decode through EOF with strict errors. A longer second pass emits extra
    # records and is rejected just like a missing or damaged final frame.
    select = [rf"eq(n\,{i})" for i in selected[:-1]] + [rf"gte(n\,{selected[-1]})"]
    args = ["-nostdin", "-xerror", "-filter_threads", "1", *common, "-i", "{input}", "-map", "0:V:0",
            "-an", "-sn", "-dn", "-map_metadata", "-1", "-vf", "select=" + "+".join(select),
            "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", "rgba" if codec == "gif" else "rgb24",
            "-c:v", "png", "-f", "image2pipe", "pipe:1"]
    output = run_converter("ffmpeg", args, timeout=check(), max_output=len(selected) * _MAX_PNG, **options)
    images = _pngs(output, len(selected), size, check)
    for i, parts in zip(selected, images, strict=True):
        check()
        label = "图片" if codec == "gif" else "视频"
        if codec != "gif" or len(times) > 1:
            label += f" 第 {i + 1} 帧"
        yield {"frame": i + 1, "atUs": times[i], "durationUs": duration,
               "location": label, "png": b"".join(parts)}
