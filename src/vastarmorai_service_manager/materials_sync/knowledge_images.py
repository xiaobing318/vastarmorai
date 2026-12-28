"""Decode one constrained raster and stream metadata-free views to the model."""

from __future__ import annotations

from contextlib import closing
from functools import partial
import json
import math
import struct
import threading
import zlib

from vastarmorai_mcp_materials.knowledge_metrics import valid_record as _valid_record

from .assets import _mime


IMAGE_TYPES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif", ".bmp": "bmp"}
RASTER_POLICY = "white-with-contrast-v2"
_MAX_PIXELS = 40_000_000
_OCR_PIXELS = 24_000_000
_VIEW = 1536
# Guard every Qt raster reader, including header probes and the embedding
# re-read. A QBuffer callback may need the GIL while holding Qt's image
# handler mutex, which QImage.fromData can wait for without releasing the GIL.
_RASTER = threading.Lock()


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


def _composite(image, color, top=0, rows=None):
    from PySide6.QtGui import QImage, QPainter

    canvas = QImage(image.width(), rows or image.height(), QImage.Format.Format_RGB32)
    if canvas.isNull():
        raise ValueError("无法分配图像缓冲区")
    canvas.fill(color)
    with QPainter(canvas) as painter:
        painter.drawImage(0, -top, image)
    return canvas


def _white_art(frame) -> bool:
    """Use contrast only when white erases the entire frame and black reveals visible detail."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    if not frame.hasAlphaChannel():
        return False
    # Compare opaque bands, never RGB hidden behind zero alpha. Bound each
    # scratch canvas to 1 MiB even when rendering a crop of a very large frame.
    step = max(1, 262144 // frame.width())
    first, contrast = None, False
    for top in range(0, frame.height(), step):
        rows = min(step, frame.height() - top)
        solid = QImage(frame.width(), rows, QImage.Format.Format_RGB32)
        if solid.isNull():
            raise ValueError("无法分配图像缓冲区")
        solid.fill(Qt.GlobalColor.white)
        if _composite(frame, Qt.GlobalColor.white, top, rows) != solid:
            return False
        if not contrast:
            dark = _composite(frame, Qt.GlobalColor.black, top, rows)
            if first is None:
                first = dark.pixelColor(0, 0)
            solid.fill(first)
            contrast = dark != solid
    return contrast


def opaque(image, *, frame=None):
    """Choose the background before scaling or cropping. Drop all source metadata."""
    from PySide6.QtCore import Qt

    dark = frame is not None and _white_art(frame)
    return _composite(image, Qt.GlobalColor.black if dark else Qt.GlobalColor.white)


def png_bytes(image, *, frame=None) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice

    canvas = opaque(image, frame=frame)
    output = QBuffer()
    output.open(QIODevice.OpenModeFlag.WriteOnly)
    if not canvas.save(output, "PNG") or not 0 < output.size() <= 16 << 20:
        raise ValueError("图像编码失败或超过大小限制")
    return bytes(output.data())


def _views(image, location: str, records: list[dict], target: str | None):
    from PySide6.QtCore import Qt

    width, height = image.width(), image.height()

    def render_overview():
        overview = image
        if max(width, height) > _VIEW:
            overview = image.scaled(_VIEW, _VIEW, Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
        return png_bytes(overview, frame=image)

    if not target or target == f"{location} 总览":
        yield f"{location} 总览", "", render_overview, records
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
            yield label, "", lambda x=x, y=y: png_bytes(image.copy(x, y, w, h), frame=image), []


def chart_pair(overview: dict, detail: dict | None) -> bool:
    """An adjacent illustration or a different GIF frame is not this chart's detail."""
    label = overview["location"]
    return bool(overview.get("records") and label.endswith(" 总览") and detail and not detail.get("records")
                and detail["location"].startswith(label.removesuffix(" 总览") + " 局部 "))


def raster(data: bytes) -> bytes:
    """The transcription queue only accepts a single, metadata-free overview."""
    with _RASTER, closing(_decode(data, "图片", None, "图片 总览", single=True)) as views:
        overview = next(views, None)
        if overview is None:
            raise ValueError("原件缺少可转录的静态画面")
        return overview[2]()


def _render(data, location, expected, label, *, native=False):
    # A view retains only the compressed bytes and its exact position. Close
    # the decoder (including its current full-resolution frame) before returning.
    with _RASTER, closing(_decode(data, location, expected, label, native=native)) as views:
        view = next(views, None)
        if view is None:
            raise ValueError("图像片段位置已变化")
        return view[2]()


def image_fragments(data: bytes, location: str, *, expected: str | None = None,
                    target: str | None = None, defer: bool = False, native: bool = False):
    if native:
        # Skip unrelated embedded pictures. The decoder checks the exact frame and crop once.
        if target and target.startswith(location + " "):
            yield target, "", partial(_render, data, location, expected, target), []
        return
    # Do not suspend a Qt decoder across a model request. Discover all positions
    # together and rasterize only requested views, including after a checkpoint.
    with _RASTER:
        positions = [(label, rows) for label, _, _, rows in _decode(data, location, expected, target)]
    for label, rows in positions:
        render = partial(_render, data, location, expected, label)
        yield label, "", render if defer else render(), rows


def _decode(data: bytes, location: str, expected: str | None, target: str | None, *, native=False, single=False):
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
    if single and (frames != 1 or area > _OCR_PIXELS):
        raise ValueError("转录仅支持不超过 2400 万像素的单帧图片")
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
            if any(_views(image, frame, records, target)):
                yield target, "", partial(opaque, image, frame=image), records
                return
        else:
            yield from _views(image, frame, records, target)
        del image
