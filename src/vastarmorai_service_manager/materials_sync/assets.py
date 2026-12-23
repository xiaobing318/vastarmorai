"""First-party originals, cache validators and content identity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import anyio

from .originals import Blob

if TYPE_CHECKING:
    from .fetcher import Fetcher
    from .repository import Repository


class InvalidOriginal(ValueError):
    """The server explicitly withdrew a file or served a different format."""


def _check_pdf(data: bytes) -> None:
    if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:] or len(data) > 32 << 20:
        raise InvalidOriginal("PDF 原件不完整或超过 32 MiB")
    try:
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtPdf import QPdfDocument
    except ImportError as exc:
        raise ValueError("缺少本机 PDF 读取组件") from exc
    source = QBuffer()
    source.setData(data)
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    document = QPdfDocument()
    try:
        document.load(source)
        if document.status() != QPdfDocument.Status.Ready or not 0 < document.pageCount() <= 256:
            raise InvalidOriginal("PDF 原件无法读取、已加密或超过 256 页")
    finally:
        document.close()
        source.close()


def _mime(url: str, data: bytes) -> str:
    path = urlsplit(url).path.lower()
    if path.endswith(".pdf"):
        _check_pdf(data)
        return "application/pdf"
    if path.endswith(".zip"):
        from .product_images import iter_product_images

        # The iterator checks the entire package before returning its first image.
        next(iter_product_images(data))
        return "application/zip"
    if path.endswith(".svg"):
        from lxml import etree

        # Preserve the original bytes as a binary attachment. Never render
        # markup in the administrator's origin or fetch referenced resources.
        try:
            parser = etree.XMLParser(no_network=True, load_dtd=False, resolve_entities=False)
            root = etree.fromstring(data, parser)
        except etree.XMLSyntaxError as exc:
            raise InvalidOriginal("SVG 图片结构无效") from exc
        if root.tag != "{http://www.w3.org/2000/svg}svg" or root.getroottree().docinfo.doctype:
            raise InvalidOriginal("SVG 图片命名空间无效或包含文档类型声明")
        return "image/svg+xml"
    if path.endswith(".xlsx"):
        if data.startswith(b"PK\x03\x04") and b"xl/workbook.xml" in data and b"[Content_Types].xml" in data:
            return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        raise InvalidOriginal("参数附件不是有效的 XLSX 原件")
    signatures = ((b"\xff\xd8\xff", "jpeg"), (b"\x89PNG\r\n\x1a\n", "png"),
                  (b"GIF87a", "gif"), (b"GIF89a", "gif"), (b"BM", "bmp"), (b"\0\0\1\0", "x-icon"))
    for magic, kind in signatures:
        if data.startswith(magic):
            return "image/" + kind
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:12] in {b"ftypavif", b"ftypavis"}:
        return "image/avif"
    raise InvalidOriginal("图片签名无效")


def validators(repository: Repository, previous: dict, now: datetime) -> dict[str, str]:
    try:
        age = now - datetime.fromisoformat(previous["hashedAt"])
    except (ValueError, TypeError, KeyError):
        return {}
    if not timedelta() <= age < timedelta(days=7) or not repository.has_blob(previous.get("sha256", "")):
        return {}
    return {header: previous[key] for header, key in (
        ("if-none-match", "etag"), ("if-modified-since", "lastModified"),
    ) if isinstance(previous.get(key), str) and previous[key]}


@dataclass(slots=True)
class Original:
    metadata: dict
    body: Blob | None

    def save(self, repository: Repository) -> dict:
        if self.body is not None:
            repository.put_blob(self.body)
        return self.metadata


async def prepare(repository: Repository, fetcher: Fetcher, url: str, previous: dict,
                  now: datetime, *, check: bool, limiter: anyio.CapacityLimiter | None = None) -> Original:
    """并行核验原件，由调用方按发现顺序写入。"""
    if urlsplit(url).path.lower().endswith(".zip") and url not in getattr(fetcher, "product_archives", ()):
        raise ValueError("仅支持产品详情明确标记的站内产品图片包")
    # A validator from a previous redirect target belongs to that resource.
    conditional = {}
    if previous.get("finalUrl") == url:
        conditional = await anyio.to_thread.run_sync(validators, repository, previous, now, limiter=limiter)
    response = await fetcher.get(url, asset=True, conditional=conditional)
    checked = now.isoformat()
    if response.status == 304 and conditional and response.url == url:
        return Original({**previous, "checkedAt": checked}, None)
    if response.status in (404, 410):
        raise InvalidOriginal(f"原件返回 HTTP {response.status}")
    if response.status != 200:
        raise ValueError(f"原件返回 HTTP {response.status}")

    def verify() -> Original:
        mime = _mime(url, response.body)
        blob = Blob(response.body)
        metadata = {
            "size": len(response.body), "mime": mime, "finalUrl": response.url,
            "etag": response.headers.get("etag"), "lastModified": response.headers.get("last-modified"),
            "hashedAt": checked, "checkedAt": checked, "sha256": blob.digest,
        }
        return Original(metadata, None if check else blob)

    return await anyio.to_thread.run_sync(verify, limiter=limiter)


async def acquire(repository: Repository, fetcher: Fetcher, url: str, previous: dict,
                  now: datetime, *, check: bool) -> dict:
    original = await prepare(repository, fetcher, url, previous, now, check=check)
    return original.save(repository)
