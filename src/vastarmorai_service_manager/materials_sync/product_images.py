"""Validate an entire official product image archive before exposing any member."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import PurePosixPath
import stat
from struct import pack, unpack_from
import unicodedata
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo, is_zipfile
from zlib import crc32, error as ZlibError

from .assets import InvalidOriginal, _mime
from .knowledge_images import IMAGE_TYPES, _png, _RASTER


_MAX_ARCHIVE = 32 << 20
_MAX_EXPANDED = 64 << 20
_MAX_IMAGES = 128


def _check_image(name: str, data: bytes) -> None:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImageReader

    expected = IMAGE_TYPES.get(PurePosixPath(name).suffix.lower())
    if not expected or _mime("", data) != "image/" + expected or is_zipfile(BytesIO(data)):
        raise InvalidOriginal("产品图片包中包含非图片、嵌套文件或与扩展名不符的内容")
    if expected == "png":
        # Standard Qt PNG readers can otherwise silently treat an APNG as its first frame.
        data, _ = _png(data)
    source = QBuffer()
    source.setData(data)
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    # Even size() can enter the image handler. A full decode can need 160 MB.
    with _RASTER:
        reader = QImageReader(source, expected.encode())
        reader.setAutoDetectImageFormat(False)
        size = reader.size()
        if (size.isEmpty() or max(size.width(), size.height()) > 32768 or size.width() * size.height() > 40_000_000
                or reader.supportsAnimation() and reader.imageCount() != 1):
            raise InvalidOriginal("产品图片包的成员必须是可解码、尺寸受限的单帧图片")
        if reader.read().isNull():
            raise InvalidOriginal("产品图片包包含无法解码的图片")


def _path_keys(info: ZipInfo) -> set[str]:
    """Check both path representations before accepting a legacy Chinese ZIP member."""
    original, name = info.orig_filename, info.filename
    utf8 = bool(info.flag_bits & 0x800)
    raw = original.encode("utf-8" if utf8 else "cp437")
    # zipfile decodes the central directory before applying the Unicode Path
    # field. Compare the full field too, as filename can be truncated at NUL.
    declared = False
    offset = 0
    while offset + 4 <= len(info.extra):
        kind, size = unpack_from("<HH", info.extra, offset)
        offset += 4
        if kind == 0x7075:
            field = info.extra[offset:offset + size]
            if declared or field != pack("<BI", 1, crc32(raw)) + name.encode("utf-8"):
                raise InvalidOriginal("产品图片包的 Unicode 成员路径不一致")
            declared = True
        offset += size
    if original != name and (utf8 or not declared or raw.decode("gbk") != name or name.encode("gbk") != raw):
        raise InvalidOriginal("产品图片包的原始成员路径与中文路径不一致")
    keys = set()
    for path in {original, name}:
        path = path.removesuffix("/")
        if (len(path) > 1024
                or any(p in ("", ".", "..") or p.rstrip(" .") != p or len(p) > 255 for p in path.split("/"))
                or any(c in ":\\" or unicodedata.category(c).startswith("C") for c in path)):
            raise InvalidOriginal("产品图片包包含非法的成员路径")
        keys.add(unicodedata.normalize("NFC", path).casefold())
    return keys


def _members(archive: ZipFile) -> list[ZipInfo]:
    entries = archive.infolist()
    if len(entries) > 2 * _MAX_IMAGES or sum(e.file_size for e in entries) > _MAX_EXPANDED:
        raise InvalidOriginal("产品图片包的条目过多或累计展开超过 64 MiB")
    seen, files = set(), []
    for info in entries:
        name = info.filename.removesuffix("/")
        keys = _path_keys(info)
        if seen.intersection(keys):
            raise InvalidOriginal("产品图片包包含重复的成员路径")
        seen.update(keys)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if (info.flag_bits & 1 or info.compress_type not in {ZIP_DEFLATED, ZIP_STORED}
                or kind not in {0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG}):
            raise InvalidOriginal("产品图片包含加密文件、非普通文件或不支持的压缩方式")
        if info.is_dir():
            if info.file_size:
                raise InvalidOriginal("产品图片包的目录含文件内容")
        else:
            if PurePosixPath(name).suffix.lower() not in IMAGE_TYPES:
                raise InvalidOriginal("产品图片包包含非图片文件")
            if not 0 < info.file_size <= _MAX_ARCHIVE:
                raise InvalidOriginal("产品图片包单图为空或超过 32 MiB")
            files.append(info)
    if not 0 < len(files) <= _MAX_IMAGES:
        raise InvalidOriginal("产品图片包必须包含 1 至 128 张图片")
    return files


@contextmanager
def _open(data: bytes):
    if not 0 < len(data) <= _MAX_ARCHIVE or not data.startswith(b"PK\x03\x04"):
        raise InvalidOriginal("产品图片包超过 32 MiB 或 ZIP 签名无效")
    try:
        with ZipFile(BytesIO(data)) as archive:
            yield archive, _members(archive)
    except InvalidOriginal:
        raise
    except ImportError as exc:
        raise ValueError("缺少本机产品图片解码组件") from exc
    except (BadZipFile, ZlibError, ValueError, RuntimeError, EOFError) as exc:
        raise InvalidOriginal("产品图片包损坏或包含无效图片") from exc


def iter_product_images(data: bytes) -> Iterator[tuple[str, bytes]]:
    """No filesystem extraction. Check all CRCs and raster contents before the first yield."""
    with _open(data) as (archive, files):
        for info in files:
            _check_image(info.filename, archive.read(info))
        for info in files:
            yield info.filename, archive.read(info)


def product_image_at(data: bytes, name: str) -> bytes:
    """Reopen a member of a previously checked package after the owner verified its digest."""
    with _open(data) as (archive, files):
        for info in files:
            if info.filename == name:
                image = archive.read(info)
                _check_image(name, image)
                return image
    raise InvalidOriginal("产品图片包中没有匹配的成员")
