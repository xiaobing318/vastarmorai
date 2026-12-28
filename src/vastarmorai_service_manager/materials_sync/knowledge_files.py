"""Stream local, inert document fragments to the managed multimodal worker."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from functools import partial
from io import StringIO
from itertools import chain, islice
from pathlib import PurePosixPath
import re

from lxml import etree, html
from vastarmorai_mcp_materials import table_columns
from vastarmorai_mcp_materials.official_copies import MAX_TEXT as _MAX_TEXT, TABLE_READER as TABLE_READER

from .knowledge_images import IMAGE_TYPES, image_fragments, opaque, png_bytes
from .pipeline import markdown

SUPPORTED_SUFFIXES = frozenset(IMAGE_TYPES) | {
    ".txt", ".md", ".markdown", ".csv", ".pdf", ".docx", ".pptx", ".xlsx", ".htm", ".html",
}
MANUAL_SUFFIXES = SUPPORTED_SUFFIXES | {".mp4", ".webm"}
_MAX_FRAGMENTS = 512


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
    has_text = False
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
                images[key] = None
        text = (node.text if event == "start" else node.tail) or ""
        if text:
            has_text = True
            if words := text.split():
                lines.append(" ".join(words))
    # Alt text and captions belong to the body. A skipped passage must not
    # become independent visual evidence through an adjacent illustration.
    if has_text or lines:
        yield "网页正文", "\n".join(lines), None, []
    for i, key in enumerate(images, 1):
        yield from pictures(related[key], f"网页插图 {i}")


@dataclass(frozen=True)
class _Table:
    text: str
    # None means complete rows with no reliable heading. Empty marks raw-only fragments.
    header: str | None
    omissions: tuple[tuple[int, int], ...] = ()
    sheet: str = ""


def table_parts(rows, label: str = "", *, addresses=False, reliable=True):
    """Pack whole rows. Repeat only unambiguous headings, never an arbitrary first data row."""
    page, start, end, length = [], 1, 0, 0
    header = heading = None
    omissions = []

    def emit(final=False):
        location = label if label and final and start == 1 else f"{label or 'CSV'} 行 {start}–{end}"
        title = None if heading and final and end == 1 else heading
        sheet = label.removeprefix("工作表 ") if addresses else ""
        return location, _Table("\n".join(page), title, tuple(omissions), sheet), None, []

    def values(row):
        return [cell.partition("=")[2] for cell in row] if addresses else row

    # Capture the last physical line of each CSV record before looking at the next.
    stream = ((i, row, getattr(rows, "line_num", i)) for i, row in enumerate(rows, 1))
    initial = list(islice(stream, 2))
    for i, row, last in chain(initial, stream):
        if len(row) > 16384 or last > 100000:
            raise ValueError("表格行列数超限")
        line = "\t".join(row)
        nested = any(re.search(r"[\t\r\n\u0085\u2028\u2029]", cell) for cell in row)
        intact = reliable and len(line) <= _MAX_TEXT and (addresses or not nested)
        if i == 1:
            width = len(row)
            sample = values(initial[1][1]) if len(initial) == 2 else []
            if intact and not nested and table_columns.heading(values(row), sample):
                header = line
        mode = header if intact else ""
        if mode and i > 1 and (not addresses and row and len(row) != width or len(mode) + 1 + len(line) > _MAX_TEXT):
            mode = None
        if page and (mode != heading or length + 1 + len(line) > _MAX_TEXT):
            yield emit()
            page, start, length = [], end + 1, 0
            omissions = []
        heading = mode
        if not page and heading and i > 1:
            page, length = [heading], len(heading)
        length += bool(page)
        # An addressed cell can contain line breaks. Keep its original sheet together for
        # cell-specific verification without treating its internal lines as separate rows.
        if nested and intact:
            omissions.append((length, length + len(line)))
        length += len(line)
        page.append(line)
        end = last
    if page:
        yield emit(final=True)


def table_rows(fragment: dict) -> Iterator[tuple[str, int]]:
    header = fragment["tableHeader"]
    if header == "" or fragment.get("continuedBefore") or fragment.get("continuedAfter"):
        return
    text = fragment["text"]
    if excluded := fragment.get("tableOmissions"):
        # Each exclusion covers one complete physical row including its internal line breaks.
        visible = list(text)
        for start, end in excluded:
            visible[start:end] = " " * (end - start)
        text = "".join(visible)
    first = re.search(r" 行 (\d+)–\d+$", fragment["location"])
    start = int(first[1]) if first else 1
    lines = text.split("\n")
    if header:
        if lines[0] != header:
            return
        lines = lines[1:]
        # Subsequent chunks repeat the first heading, retaining the original row numbers.
        start = max(start, 2)
    for number, row in enumerate(lines, start):
        content = f"{header}\n{row}" if header else row
        if row.strip() and len(content) <= _MAX_TEXT:
            if fragment["location"].startswith("工作表 ") and (cell := re.match(r"[A-Z]{1,3}(\d+)=", row)):
                number = int(cell[1])
            yield content, number


def _product_cells(fragment: dict, columns: dict) -> list[dict]:
    """Anchor a complete product claim to its value in this physical fragment."""
    fields = []
    for line, row in table_rows(fragment):
        for cell in line.splitlines()[-1].split("\t"):
            address, _, value = cell.partition("=")
            for field in columns.get(address, ()):
                if row != field["row"] or field["value"] != value.strip():
                    raise ValueError("工作簿原始行列与候选定位不符")
                fields.append(field)
    return fields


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


@contextmanager
def _open_pdf(data: bytes, *, limit: int = 256):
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
        if document.status() != QPdfDocument.Status.Ready or not 0 < document.pageCount() <= limit:
            raise ValueError(f"PDF 无法读取、已加密或超过 {limit} 页")
        yield document
    finally:
        document.close()
        source.close()


def _pdf(data: bytes, target: str | None, first_page: int, *, manual=False, frames=None):
    with _open_pdf(data, limit=_MAX_FRAGMENTS if manual else 256) as document:
        if frames is not None and len(frames.manifest["frames"]) != document.pageCount():
            raise ValueError("PDF 封存画面与原件页数不符")
        for page in range(first_page, document.pageCount()):
            label = f"PDF 第 {page + 1} 页"
            if target and target != label and not target.startswith(label + " 第 "):
                continue
            renderer = partial(frames.read, page=page + 1) if frames is not None else partial(_render, document, page)
            yield label, document.getAllText(page).text(), renderer, []


def _parts(suffix: str, data: bytes, related: dict[str, bytes], target: str | None, first_page: int, native: bool,
           *, manual=False, frames=None, cancelled=None):
    pictures = partial(image_fragments, defer=True, native=native,
                       target=target if native or suffix in IMAGE_TYPES else None)
    if manual and suffix in {".gif", ".mp4", ".webm"}:
        if frames is None:
            raise ValueError("动态资料尚未完成画面封存")
        for frame in frames.manifest["frames"]:
            if cancelled and cancelled():
                raise CancelledError
            location = frame["location"]
            base = location.removesuffix(" 总览")
            if not target or target.startswith(base + " "):
                yield from pictures(frames.png(location), base, expected="png")
    elif suffix in IMAGE_TYPES:
        yield from pictures(data, "图片", expected=IMAGE_TYPES[suffix])
    elif suffix == ".pdf":
        yield from _pdf(data, target, first_page, manual=manual, frames=frames)
    elif suffix in (".htm", ".html"):
        yield from _web(data, related, pictures)
    elif suffix in (".docx", ".pptx", ".xlsx"):
        from .knowledge_office import office_fragments

        if manual:
            yield from office_fragments(suffix, data, pictures, manual=True, frames=frames, cancelled=cancelled)
        else:
            yield from office_fragments(suffix, data, pictures)
    elif suffix == ".csv":
        yield from _csv(data)
    else:
        yield "正文", _decode(data), None, []


def _cut(text: str, index: int) -> bool:
    if not 0 < index < len(text) or text[index - 1] in "\n。！？" or text[index] in "\r\n":
        return False
    return not ((text[index - 1] in ".!?" and text[index].isspace())
                or (index >= 2 and text[index - 1].isspace() and text[index - 2] in ".!?"))


def iter_fragments(name: str, data: bytes, related: dict[str, bytes] | None = None, *,
                   target: str | None = None, outline: bool = False, completed: int = 0,
                   resume_at: str = "", cancelled: Callable[[], bool] | None = None,
                   native: bool = False, skip: set[str] | None = None,
                   outline_text: bool = False, product_columns: bool = False,
                   manual: bool = False, frames=None) -> Iterator[dict]:
    """Read in source order. Sparse checkpoints skip rendering, never source numbering.

    Outline mode includes all remaining positions. Native mode resolves the exact original frame.
    """
    suffix = ".html" if name.lower().startswith("https://") else PurePosixPath(name).suffix.lower()
    manual = manual or frames is not None
    if suffix not in (MANUAL_SUFFIXES if manual else SUPPORTED_SUFFIXES):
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
    columns = {}
    if product_columns and suffix == ".xlsx" and not outline:
        from .xlsx import local_fields

        columns = local_fields(data)
    try:
        for location, text, image, records in _parts(suffix, data, related or {}, target, first_page, native,
                                                   manual=manual, frames=frames, cancelled=cancelled):
            table = text if isinstance(text, _Table) else None
            reader = None
            if table:
                text = table.text
            else:
                original = text
                text = text.strip("\r\n") if "\t" in text else text.strip()
                if suffix in (".md", ".markdown") and "|" in text:
                    reader = markdown.Reader(original[:original.index(text)])
            pos = part = 0
            split = False
            while pos < len(text) or not part:
                end = pos + _MAX_TEXT
                if end < len(text):
                    newline = text.rfind("\n", pos, end)
                    if reader:
                        # A CR at the very end of the window may be the first half of CRLF.
                        newline = max(newline, text.rfind("\r", pos, end - int(text[end] == "\n")))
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
                before, after = _cut(text, pos), _cut(text, end)
                if reader and not outline:
                    # Periods and spaces inside a cell cannot certify a complete Markdown row.
                    first, split = split, reader.split_row(text, end)
                    left = pos > 0 and text[pos - 1] not in "\r\n"
                    right = end < len(text) and text[end - 1] not in "\r\n"
                    rows = reader.rows(text[pos:end], left, right)
                    before = first or (before and left)
                    after = split or (after and right)
                if count > completed:
                    label = location if len(text) <= _MAX_TEXT else f"{location} 第 {part + 1} 段"
                    view = image if not part else None
                    if native:
                        # Later text segments of a dense PDF still refer to the same page.
                        if image and (target == label or not part and target == location):
                            yield {"location": label, "image": image(native=True)}
                    elif outline:
                        entry = {"location": label, "visual": bool(view), "records": bool(records and not part)}
                        if outline_text:
                            entry["text"] = text[pos:end]
                        yield entry
                    elif not skip or label not in skip:
                        fragment = {"location": label, "text": text[pos:end], "records": records if not part else [],
                                    "image": view() if callable(view) else view}
                        if table:
                            fragment["tableHeader"] = table.header
                            if table.sheet:
                                fragment["sheetName"] = table.sheet
                            if table.omissions:
                                fragment["tableOmissions"] = [list(span) for span in table.omissions]
                        if reader and rows:
                            fragment["markdownRows"] = rows
                        if reader and (first or split):
                            fragment["markdownSplit"] = [first, split]
                        # A physical split can fall inside a number or separate it from its unit.
                        if before:
                            fragment["continuedBefore"] = True
                        if after:
                            fragment["continuedAfter"] = True
                        if columns and table and not before and not after:
                            if table.sheet in columns and (fields := _product_cells(fragment, columns[table.sheet])):
                                fragment["productCells"] = fields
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


def image_at(name: str, data: bytes, location: str, related: dict[str, bytes] | None = None, *,
             manual: bool = False, frames=None) -> bytes | None:
    """Reproduce a known fragment without rasterizing preceding PDF pages or image tiles."""
    for part in iter_fragments(name, data, related, target=location, manual=manual, frames=frames):
        if part["location"] == location:
            return part["image"]
    return None
