"""Decode one constrained raster and stream metadata-free views to the model."""

from __future__ import annotations

from contextlib import closing
from functools import partial
import json
import math
import re
import struct
import threading
import zlib

from .assets import _mime


IMAGE_TYPES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif", ".bmp": "bmp"}
_MAX_PIXELS = 40_000_000
_VIEW = 1536
_RASTER = threading.Lock()
_LABELS = {"source", "model", "gpu", "quantization", "channel", "metric", "category", "mode", "split"}
_COUNTS = {"cards", "pp", "tg", "ctx", "concurrency", "rounds", "sample_count"}
_VALUES = {"minimum", "median", "maximum"}


def _valid_record(row) -> bool:
    if not isinstance(row, dict) or row.keys() != _LABELS | _COUNTS | _VALUES:
        return False
    for field in _LABELS:
        value = row[field]
        if (not isinstance(value, str) or not re.fullmatch(r"[\w.+() -]{0,128}", value)
                or (not value.strip() and field not in {"category", "split"})):
            return False
    for field in _COUNTS:
        if type(row[field]) is not int or not (0 if field in {"pp", "tg"} else 1) <= row[field] <= 2**31 - 1:
            return False
    if any(type(row[k]) not in (int, float) or not 0 <= row[k] <= 1e15 for k in _VALUES):
        return False
    return row["minimum"] <= row["median"] <= row["maximum"]


def _records(payload: bytes) -> list[dict]:
    def unique(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("重复字段")
        return fields

    try:
        rows = json.loads(payload.decode("utf-8"), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return []
    return rows if isinstance(rows, list) and len(rows) <= 1024 and all(map(_valid_record, rows)) else []


def _png(data: bytes) -> tuple[bytes, list[dict]]:
    """Read the optional chart supplement before Qt decodes the image, without inflating text."""
    offset, kept, payload = 8, [data[:8]], None
    for _ in range(16384):
        if offset + 12 > len(data):
            break
        n, key = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + n
        if end > len(data):
            break
        if key == b"tEXt" and data.startswith(b"Records\0", offset + 8, end - 4):
            crc = int.from_bytes(data[end - 4:end], "big")
            if payload is None and n <= 1 << 20 and zlib.crc32(data[offset + 4:end - 4]) == crc:
                payload = data[offset + 16:end - 4]
            else:
                payload = b""
        elif key in {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"}:
            kept.append(data[offset:end])
        elif key == b"acTL":
            raise ValueError("暂不支持动画 PNG")
        if key == b"IEND":
            return b"".join(kept), _records(payload) if payload else []
        offset = end
    raise ValueError("PNG 图块结构无效")


def opaque(image):
    """Flatten visible pixels on a fresh white canvas without copying source metadata."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter

    canvas = QImage(image.size(), QImage.Format.Format_RGB32)
    if canvas.isNull():
        raise ValueError("无法分配图像缓冲区")
    canvas.fill(Qt.GlobalColor.white)
    with QPainter(canvas) as painter:
        painter.drawImage(0, 0, image)
    return canvas


def png_bytes(image) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice

    canvas = opaque(image)
    output = QBuffer()
    output.open(QIODevice.OpenModeFlag.WriteOnly)
    if not canvas.save(output, "PNG") or not 0 < output.size() <= 16 << 20:
        raise ValueError("图像编码失败或超过大小限制")
    return bytes(output.data())


def _views(image, location: str, context: str, records: list[dict], target: str | None):
    from PySide6.QtCore import Qt

    width, height = image.width(), image.height()

    def render_overview():
        overview = image
        if max(width, height) > _VIEW:
            overview = image.scaled(_VIEW, _VIEW, Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
        return png_bytes(overview)

    if not target or target == f"{location} 总览":
        yield f"{location} 总览", context, render_overview, records
    if max(width, height) <= 2048:
        return
    w, h = min(width, _VIEW), min(height, _VIEW)
    if records:
        # The chart data already supplies dense labels. Include a native-resolution axis detail.
        positions = [(0, (height - h) // 2)]
    else:
        nx, ny = math.ceil(width / w), math.ceil(height / h)
        positions = [(i * (width - w) // max(1, nx - 1), j * (height - h) // max(1, ny - 1))
                     for j in range(ny) for i in range(nx)]
    for x, y in positions:
        label = f"{location} 局部 {x},{y},{w},{h}"
        if not target or target == label:
            yield label, context, lambda x=x, y=y: png_bytes(image.copy(x, y, w, h)), []


def chart_pair(overview: dict, detail: dict | None) -> bool:
    """An adjacent illustration or a different GIF frame is not this chart's detail."""
    label = overview["location"]
    return bool(overview.get("records") and label.endswith(" 总览") and detail and not detail.get("records")
                and detail["location"].startswith(label.removesuffix(" 总览") + " 局部 "))


def _render(data, location, expected, label, *, native=False):
    # A view retains only the compressed bytes and its exact position. Close
    # the decoder (including its current full-resolution frame) before returning.
    with _RASTER, closing(_decode(data, location, "", expected, label, native=native)) as views:
        view = next(views, None)
        if view is None:
            raise ValueError("图像片段位置已变化")
        return view[2]()


def image_fragments(data: bytes, location: str, context: str = "", *, expected: str | None = None,
                    target: str | None = None, defer: bool = False, native: bool = False):
    if native:
        # Skip unrelated embedded pictures. The decoder checks the exact frame and crop once.
        if target and target.startswith(location + " "):
            yield target, context, partial(_render, data, location, expected, target), []
        return
    # Do not suspend a Qt decoder across a model request. Discover all positions
    # together and rasterize only requested views, including after a checkpoint.
    with _RASTER:
        positions = [(label, rows) for label, _, _, rows in _decode(data, location, context, expected, target)]
    for label, rows in positions:
        render = partial(_render, data, location, expected, label)
        yield label, context, render if defer else render(), rows


def _decode(data: bytes, location: str, context: str, expected: str | None, target: str | None, *, native=False):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImageReader

    if not 0 < len(data) <= 32 << 20:
        raise ValueError("图片为空或超过 32 MiB")
    fmt = _mime("", data).removeprefix("image/")
    if fmt not in IMAGE_TYPES.values() or (expected and expected != fmt):
        raise ValueError("图片格式不受支持或与文件名不符")
    data, records = _png(data) if fmt == "png" else (data, [])
    source = QBuffer()
    source.setData(data)
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(source, fmt.encode())
    reader.setAutoDetectImageFormat(False)
    reader.setAutoTransform(True)
    size = reader.size()
    area = size.width() * size.height()
    if size.isEmpty() or max(size.width(), size.height()) > 32768 or area > _MAX_PIXELS:
        raise ValueError("图片无法解码或超过 4000 万像素")
    frames = reader.imageCount() if reader.supportsAnimation() else 1
    if frames != 1 and fmt != "gif":
        raise ValueError("暂不支持此动画格式")
    # Qt decodes GIF frames in sequence. Bound cumulative canvas work as well as frame count.
    limit = min(max(1, frames), 4, _MAX_PIXELS // area)
    for i in range(limit):
        image = reader.read()
        if image.isNull() or image.width() * image.height() != area:
            raise ValueError("图片数据无效")
        frame = f"{location} 第 {i + 1} 帧" if frames > 1 else location
        if native:
            # A model crop identifies its parent frame, never a scaled or partial preview.
            if any(_views(image, frame, context, records, target)):
                yield target, context, partial(opaque, image), records
                return
        else:
            yield from _views(image, frame, context, records, target)
        del image
