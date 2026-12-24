"""Stream local, inert document fragments to the managed multimodal worker."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
import csv
from dataclasses import dataclass
from functools import partial
from io import StringIO
from pathlib import PurePosixPath
import re

from lxml import etree, html

from .knowledge_images import IMAGE_TYPES, image_fragments, opaque, png_bytes

SUPPORTED_SUFFIXES = frozenset(IMAGE_TYPES) | {
    ".txt", ".md", ".markdown", ".csv", ".pdf", ".docx", ".pptx", ".xlsx", ".htm", ".html",
}
_MAX_FRAGMENTS = 512
_MAX_TEXT = 4096


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe\0\0", b"\0\0\xfe\xff")):
        value = data.decode("utf-32")
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        value = data.decode("utf-16")
    else:
        try:
            value = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            value = data.decode("gb18030")
    if re.search(r"[\x00-\x08\x0e-\x1f\x7f]", value):
        raise ValueError("文件含二进制内容或不支持的控制字符")
    return value


def _html(data: bytes):
    # Never use a browser, execute markup or resolve a base URL in the file.
    if not 0 < len(data) <= 5 << 20:
        raise ValueError("网页正文大小超限或为空")
    try:
        parser = html.HTMLParser(no_network=True, encoding="utf-8", remove_comments=True, remove_pis=True)
        root = html.document_fromstring(_decode(data).encode("utf-8"), parser=parser)
    except (etree.ParserError, etree.XMLSyntaxError, UnicodeError) as exc:
        raise ValueError("静态网页无法读取") from exc
    for node in root.xpath("//script|//style|//noscript|//iframe|//object|//template|//form|//svg|"
                           "//*[@hidden]|//*[@aria-hidden='true']"):
        if node is root:
            raise ValueError("网页无可见正文")
        node.drop_tree()
    for node in root.xpath("//*[@style]"):
        if re.search(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", node.get("style"), re.I):
            if node is root:
                raise ValueError("网页无可见正文")
            node.drop_tree()
    return root


def html_image_sources(data: bytes, *, required_only: bool = False) -> list[str]:
    """Return original src attributes. The importer owns selection and resolution."""
    sources = {}
    for image in _html(data).xpath("//img[@src]"):
        src = image.get("src").strip()
        decorative = (image.get("alt") == "" or image.get("role", "").lower() in {"presentation", "none"})
        if src and not src.lower().startswith("data:") and not (required_only and decorative):
            sources[src] = None
    return list(sources)


def _web(data: bytes, related: dict[str, bytes], pictures):
    root = _html(data)
    lines = []
    images = {}
    for event, node in etree.iterwalk(root, events=("start", "end")):
        if not isinstance(node.tag, str):
            continue
        if event == "start" and node.tag == "img":
            key = node.get("src", "").strip()
            alt = node.get("alt", "").strip()
            if alt:
                lines.append(alt)
            if key in related:
                images.setdefault(key, len(lines))
        text = (node.text if event == "start" else node.tail) or ""
        if text.strip():
            lines.append(" ".join(text.split()))
    yield "网页正文", "\n".join(lines), None, []
    for i, (key, pos) in enumerate(images.items(), 1):
        # Only send complete neighbouring lines. Cutting a line can change a number or remove its unit.
        context = "\n".join(line for line in lines[max(0, pos - 3):pos + 3] if len(line) <= 512)
        yield from pictures(related[key], f"网页插图 {i}", context)


@dataclass(frozen=True)
class _Table:
    text: str
    # None preserves a complete short layout without headings. Empty marks raw-only fragments.
    header: str | None


TABLE_READER = "table-v3"


def table_parts(rows, label: str = "", *, addresses=False, reliable=True):
    """Pack whole rows. Repeat only unambiguous headings, never an arbitrary first data row."""
    page, start, length, safe = [], 1, 0, reliable
    header = ""

    def emit(end, final=False):
        location = label if label and final and start == 1 else f"{label or 'CSV'} 行 {start}–{end}"
        heading = header if safe else ""
        if safe and not header and start == 1 and final and length <= _MAX_TEXT:
            heading = None
        return location, _Table("\n".join(page), heading), None, []

    for i, row in enumerate(rows, 1):
        if len(row) > 16384 or i > 100000:
            raise ValueError("表格行列数超限")
        line = "\t".join(row)
        intact = all(not re.search(r"[\t\r\n]", cell) for cell in row)
        if i == 1:
            width = len(row)
            labels = [cell.partition("=")[2].strip() if addresses else cell.strip() for cell in row]
            if (reliable and intact and len(line) < 384 and len(labels) > 1 and len(set(labels)) == len(labels)
                    and all(name and not re.search(r"\d", re.sub(r"(?i)P\d{1,2}(?:\.\d+)?(?!\d)", "", name))
                            for name in labels)):
                header = line
        if page and length + 1 + len(line) > _MAX_TEXT:
            yield emit(i - 1)
            page, start, length, safe = [], i, 0, reliable
            if header and len(header) + 1 + len(line) <= _MAX_TEXT:
                page, length = [header], len(header)
            else:
                safe = False
        safe = safe and intact and (addresses or len(row) == width)
        length += len(line) + bool(page)
        page.append(line)
    if page:
        yield emit(i, final=True)


def _csv(data: bytes):
    text = _decode(data)
    try:
        dialect = csv.Sniffer().sniff(text[:2048], delimiters=",;\t|")
    except csv.Error:
        dialect = "excel"
    def bounded_lines():
        stream = StringIO(text, newline="")
        while line := stream.readline(131073):
            if len(line) > 131072:
                raise ValueError("CSV 单行超限")
            yield line

    yield from table_parts(csv.reader(bounded_lines(), dialect, strict=True))


def _render(document, page: int, *, native=False):
    points = document.pagePointSize(page)
    if points.isEmpty() or max(points.width(), points.height()) > 100000:
        raise ValueError("PDF 页面尺寸无效")
    # Match the UI's 108 DPI, limiting oversized presentation pages.
    scale = min(1.5, 2048 / max(points.width(), points.height()))
    image = document.render(page, (points * scale).toSize())
    if image.isNull():
        raise ValueError(f"PDF 第 {page + 1} 页无法渲染")
    return opaque(image) if native else png_bytes(image)


def _pdf(data: bytes, target: str | None, first_page: int):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtPdf import QPdfDocument

    if not data.startswith(b"%PDF-"):
        raise ValueError("PDF 文件签名无效")
    source = QBuffer()
    source.setData(data)
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    document = QPdfDocument()
    try:
        document.load(source)
        if document.status() != QPdfDocument.Status.Ready or not 0 < document.pageCount() <= 256:
            raise ValueError("PDF 无法读取、已加密或超过 256 页")
        for page in range(first_page, document.pageCount()):
            label = f"PDF 第 {page + 1} 页"
            if target and target != label and not target.startswith(label + " 第 "):
                continue
            yield label, document.getAllText(page).text(), partial(_render, document, page), []
    finally:
        document.close()
        source.close()


def _parts(suffix: str, data: bytes, related: dict[str, bytes], target: str | None, first_page: int, native: bool):
    pictures = partial(image_fragments, defer=True, native=native,
                       target=target if native or suffix in IMAGE_TYPES else None)
    if suffix in IMAGE_TYPES:
        yield from pictures(data, "图片", expected=IMAGE_TYPES[suffix])
    elif suffix == ".pdf":
        yield from _pdf(data, target, first_page)
    elif suffix in (".htm", ".html"):
        yield from _web(data, related, pictures)
    elif suffix in (".docx", ".pptx", ".xlsx"):
        from .knowledge_office import office_fragments

        yield from office_fragments(suffix, data, pictures)
    elif suffix == ".csv":
        yield from _csv(data)
    else:
        yield "正文", _decode(data), None, []


def iter_fragments(name: str, data: bytes, related: dict[str, bytes] | None = None, *,
                   target: str | None = None, outline: bool = False, completed: int = 0,
                   resume_at: str = "", cancelled: Callable[[], bool] | None = None,
                   native: bool = False) -> Iterator[dict]:
    """Read one original sequentially. Native mode returns only the requested unscaled frame."""
    suffix = ".html" if name.lower().startswith("https://") else PurePosixPath(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("暂不支持该文件格式")
    if not 0 < len(data) <= 32 << 20:
        raise ValueError("文件为空或超过 32 MiB")
    count = first_page = 0
    if completed and suffix == ".pdf" and (match := re.fullmatch(r"PDF 第 (\d+) 页(?: 第 (\d+) 段)?", resume_at)):
        # One dense page can span multiple fragments. Only the first carries a raster.
        first_page = int(match[1]) - 1
        count = completed - (int(match[2] or 1) - 1)
    if cancelled and cancelled():
        raise CancelledError
    try:
        for location, text, image, records in _parts(suffix, data, related or {}, target, first_page, native):
            table = text if isinstance(text, _Table) else None
            if table:
                text = table.text
            text = text.strip("\r\n") if "\t" in text else text.strip()
            if not text.strip() and not image:
                continue
            pos = part = 0
            while pos < len(text) or not part:
                end = pos + _MAX_TEXT
                if end < len(text):
                    newline = text.rfind("\n", pos, end)
                    if newline >= pos:
                        end = newline + 1
                    else:
                        # Keep punctuation and whitespace where possible when splitting long paragraphs.
                        boundary = max(text.rfind(mark, pos, end) for mark in ("。", " ", "！", "？", "\t"))
                        if boundary >= pos + _MAX_TEXT // 2:
                            end = boundary + 1
                count += 1
                if count > _MAX_FRAGMENTS:
                    raise ValueError("单份资料超过 512 个片段")
                if cancelled and cancelled():
                    raise CancelledError
                if count > completed:
                    label = location if len(text) <= _MAX_TEXT else f"{location} 第 {part + 1} 段"
                    view = image if not part else None
                    if native:
                        # Later text segments of a dense PDF still refer to the same page.
                        if image and (target == label or not part and target == location):
                            yield {"location": label, "image": image(native=True)}
                    elif outline:
                        yield {"location": label, "visual": bool(view), "records": bool(records and not part)}
                    else:
                        fragment = {"location": label, "text": text[pos:end], "records": records if not part else [],
                                    "image": view() if callable(view) else view}
                        if table:
                            fragment["tableHeader"] = table.header
                        yield fragment
                    del view
                    if cancelled and cancelled():
                        raise CancelledError
                pos, part = end, part + 1
            del image
    except ImportError as exc:
        raise ValueError("缺少本机文件解码组件") from exc
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("文本编码或 CSV 格式无效") from exc
    if not count and not target:
        raise ValueError("资料没有可读取的静态正文或图片")


def image_at(name: str, data: bytes, location: str, related: dict[str, bytes] | None = None) -> bytes | None:
    """Reproduce a known fragment without rasterizing preceding PDF pages or image tiles."""
    for part in iter_fragments(name, data, related, target=location):
        if part["location"] == location:
            return part["image"]
    return None
