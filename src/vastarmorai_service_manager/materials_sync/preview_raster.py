"""Resolve one current source frame for both public review and on-demand display."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.fragment_scope import checked_part, location as frame_location, veto_scope

from . import catalog, knowledge_images, reviews_cache
from .knowledge_files import image_at, iter_fragments
from .product_images import product_image_at

if TYPE_CHECKING:
    from PySide6.QtGui import QImage

    from .knowledge_frames import Reader
    from .repository import Repository


location = frame_location
EDGE = 1024
_OVERLAP = 64


@dataclass(frozen=True, slots=True)
class _Source:
    name: str
    data: bytes
    label: str
    related: dict[str, bytes] | None = None
    archive: bool = False
    pixel_digest: str | None = None
    frames: Reader | None = None


def from_bytes(name: str, data: bytes, location: str, related: dict[str, bytes] | None = None, *,
               frames: Reader | None = None) -> QImage:
    """Reproduce exactly the selected frame from bounded, local inputs."""
    if (not isinstance(name, str) or not isinstance(location, str)
            or not (physical := frame_location(location))):
        raise ValueError("缺少有效的图片位置")
    suffix = ".html" if name.lower().startswith("https://") else PurePosixPath(name).suffix.lower()
    if frames is not None:
        if suffix == ".pptx" and " 插图 " in physical:
            # Keep the native embedded picture separate from its visible slide.
            if not any(row["location"] == veto_scope(physical) for row in frames.manifest["frames"]):
                raise ValueError("插图不属于可见幻灯片")
        else:
            # Pages and motion frames have one stored canvas. A legitimate
            # crop grants a view of that canvas, never a separately decoded file.
            image = frames.image(physical)
            if physical.endswith(" 总览") and location != physical:
                if not any(knowledge_images._views(image, physical.removesuffix(" 总览"), [], location)):
                    raise ValueError("封存画面不存在对应的局部")
            return image
    if suffix in knowledge_images.IMAGE_TYPES or suffix in {".pdf", ".docx", ".xlsx", ".pptx", ".html", ".htm"}:
        with closing(iter_fragments(name, data, related, target=location, native=True,
                                    manual=frames is not None, frames=frames)) as views:
            if view := next(views, None):
                if suffix == ".xlsx" and next(views, None) is not None:
                    raise ValueError("工作表中的图片位置不唯一")
                return view["image"]
    raise ValueError("原件缺少对应的页面或图片")


def _manual(db, version, owner, index):
    from . import knowledge_frames

    path = f"Knowledge/{owner}.md"
    row = db.execute(
        "SELECT raw,json_extract(source,'$.knowledge') FROM documents WHERE version=? AND path=? "
        "AND restriction='' AND section='Knowledge' AND json_extract(source,'$.sourceKind')='manual'",
        (version, path),
    ).fetchone()
    if not row:
        raise ValueError("录入资料已受限或撤下")
    private = database._private_pair(db, version, path, row[1])
    item = database._checked_pair(private, row[0])
    part = checked_part(item, index)
    frames = knowledge_frames.read(db, version, path, private)
    data = reviews_cache.original(db, item["digest"])
    size = len(data)
    related = {}
    for record in item["relatedDigests"]:
        image = reviews_cache.original(db, record["digest"])
        size += len(image)
        if size > reviews_cache.MAX_ORIGINAL_BYTES or record["name"] in related:
            raise ValueError("关联图片超限或重复")
        related[record["name"]] = image
    return _Source(item["name"], data, part["location"], related, pixel_digest=part.get("pixelDigest"), frames=frames)


def _official(db, version, path, index):
    row = db.execute(
        "SELECT raw,source FROM documents WHERE version=? AND path=? AND restriction='' AND section<>'Knowledge'",
        (version, path),
    ).fetchone()
    if not row:
        raise ValueError("官网资料已受限或撤下")
    links = database.link_digests(db, version, path)
    _, copy = official_copies.publication(path, row[0], json.loads(row[1]), links)
    if copy.get("state") not in ("ready", "partial"):
        raise ValueError("官网理解副本尚未就绪")
    part = checked_part(copy, index)
    url, name, digest = part["url"], part["name"], part["sha256"]
    mime = db.execute(
        "SELECT json_extract(metadata,'$.mime') FROM assets WHERE version=? AND url=? AND digest=?",
        (version, url, digest),
    ).fetchone()
    asset = PurePosixPath(urlsplit(url).path)
    archive = asset.suffix.lower() == ".zip"
    if (not mime or links.get(url) != digest or archive != (mime[0] == "application/zip")
            or not archive and asset.name != name):
        raise ValueError("官网原件与当前资料不匹配")
    return _Source(name, reviews_cache.original(db, digest), part["location"], archive=archive)


def load(repository: Repository, revision: str, owner: str, index: int) -> QImage:
    """Pin owner, fragment and original in a short read, then recheck revision after decoding."""
    if not revision or not isinstance(owner, str) or type(index) is not int or index < 0:
        raise ValueError("资料引用无效")
    try:
        with catalog._view(repository.path, revision=revision) as (db, head, version, eligibility):
            if head.pending is not None:
                raise catalog.StaleRevision("资料版本正在切换")
            if re.fullmatch("[0-9a-f]{32}", owner):
                original = _manual(db, version, owner, index)
            elif eligibility.get(owner) == "verified":
                original = _official(db, version, owner, index)
            else:
                raise ValueError("官网资料已失效")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("原件与理解片段不匹配") from exc
    data = product_image_at(original.data, original.name) if original.archive else original.data
    options = {"frames": original.frames} if original.frames is not None else {}
    if original.pixel_digest:
        physical = frame_location(original.label)
        if original.frames and (physical.startswith("PDF 第 ") or physical.endswith(" 整页")):
            # A whole page is sent unmodified. Reader.image verifies its PNG
            # against the same digest below, without opening the document.
            pages = original.frames.manifest["frames"]
            digest = next((f["digest"] for f in pages if f["location"] == physical), None)
            if original.label not in (physical, physical + " 第 1 段"):
                raise ValueError("待补画面不属于该段")
        else:
            sent = image_at(original.name, data, original.label, original.related, **options)
            digest = sha256(sent).hexdigest() if sent else None
        if digest != original.pixel_digest:
            raise ValueError("待补画面与已审画面不符")
    image = from_bytes(original.name, data, original.label, original.related, **options)
    if repository.head() != head:
        raise catalog.StaleRevision("资料版本已变化")
    return image


def _check_size(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or max(width, height) > 32768 or width * height > knowledge_images._MAX_PIXELS):
        raise ValueError("图片尺寸无效或超限")


def review_tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Cover native pixels including seams. A native-size overview already covers a small frame."""
    _check_size(width, height)
    if max(width, height) <= EDGE:
        return []

    def starts(size):
        span = max(size - EDGE, 0)
        stride = EDGE - _OVERLAP
        steps = (span + stride - 1) // stride
        return [i * span // max(1, steps) for i in range(steps + 1)]

    cols, rows = starts(width), starts(height)
    return [(x, y, min(width, EDGE), min(height, EDGE)) for y in rows for x in cols]


def overview(image: QImage) -> bytes:
    from PySide6.QtCore import Qt

    width, height = image.width(), image.height()
    _check_size(width, height)
    edge = max(width, height)
    if edge > EDGE:
        image = image.scaled(max(1, round(width * EDGE / edge)), max(1, round(height * EDGE / edge)),
                             Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return knowledge_images.png_bytes(image)


def tile(image: QImage, x: int, y: int) -> bytes:
    """Encode one zero-based display column and row. Edge tiles have no padding."""
    width, height = image.width(), image.height()
    _check_size(width, height)
    if (type(x) is not int or type(y) is not int or not 0 <= x * EDGE < width or not 0 <= y * EDGE < height):
        raise ValueError("图片分块超出范围")
    left, top = x * EDGE, y * EDGE
    return knowledge_images.png_bytes(image.copy(left, top, min(EDGE, width - left), min(EDGE, height - top)))
