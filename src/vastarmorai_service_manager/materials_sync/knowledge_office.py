"""Passive OOXML reader. Follow only in-package links owned by the visible document."""

from __future__ import annotations

from io import BytesIO
import posixpath
import re
from urllib.parse import unquote
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as ZlibError

from lxml import etree

from .knowledge_images import image_fragments


_MAIN = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_MAX_TEXT = 2 << 20


def _require(condition, message="Office 文件结构或部件引用无效"):
    if not condition:
        raise ValueError(message)


class _Package:
    def __init__(self, archive: ZipFile, pictures):
        self.archive = archive
        self.pictures = pictures
        entries = archive.infolist()
        _require(len(entries) <= 1024 and sum(e.file_size for e in entries) <= 64 << 20, "Office 文件展开超限")
        _require(len({e.filename.casefold() for e in entries}) == len(entries), "Office 文件包含重复部件")
        for entry in entries:
            _require(entry.compress_type in {ZIP_STORED, ZIP_DEFLATED} and not entry.flag_bits & 1,
                     "Office 文件已加密或压缩方式不受支持")
            path = entry.filename
            _require(not re.search(r"[:\\]|^/|(?:^|/)\.{1,2}(?:/|$)|vbaProject|macrosheets|activeX", path, re.I),
                     "Office 部件路径无效或含宏与控件")
        self.nodes = self.cells = self.characters = self.read_bytes = 0
        types = self.xml("[Content_Types].xml")
        for node in types:
            _require(not re.search("macro|vba|activeX", node.get("ContentType", ""), re.I),
                     "暂不支持含宏或控件的 Office 文档")

    def read(self, name: str) -> bytes:
        self.read_bytes += self.archive.getinfo(name).file_size
        _require(self.read_bytes <= 64 << 20, "Office 累计部件读取量超限")
        return self.archive.read(name)

    def xml(self, name: str):
        stream = BytesIO(self.read(name))
        events = etree.iterparse(stream, events=("start",), no_network=True, load_dtd=False,
                                 resolve_entities=False, remove_comments=True, remove_pis=True)
        for _, node in events:
            self.nodes += 1
            _require(self.nodes <= 1_000_000, "Office XML 节点过多")
            if node.getparent() is None:
                _require(not node.getroottree().docinfo.doctype, "Office XML 不支持 DTD")
        return events.root

    def links(self, owner: str) -> dict[str, str]:
        parent, name = posixpath.split(owner)
        rels = posixpath.join(parent, "_rels", name + ".rels")
        if rels not in self.archive.NameToInfo:
            return {}
        result = {}
        for node in self.xml(rels):
            if node.get("TargetMode", "Internal") != "Internal":
                continue
            target = unquote(node.get("Target", ""))
            key = node.get("Id")
            _require(key and key not in result and target and not re.search(r"[:\\]|^//", target))
            path = posixpath.normpath(posixpath.join(parent, target)).removeprefix("/")
            _require(not path.startswith("../"))
            result[key] = path
        return result

    def charge(self, text: str) -> str:
        self.characters += len(text)
        _require(self.characters <= _MAX_TEXT, "Office 文字展开超限")
        return text


def _text(root) -> str:
    parts = []
    for node in root.iter("{*}t", "{*}tab", "{*}br", "{*}cr"):
        kind = etree.QName(node).localname
        if kind == "t":
            if etree.QName(node.getparent()).localname != "rPh":
                parts.append(node.text or "")
        else:
            parts.append("\t" if kind == "tab" else "\n")
    return "".join(parts)


def _chart(root) -> str:
    # Static category/value caches preserve point indexes. Never evaluate chart formulas.
    title = root.find(".//{*}title")
    rows = [_text(title)] if title is not None else []
    for i, series in enumerate(root.iter("{*}ser"), 1):
        for item in series:
            kind = etree.QName(item).localname
            if kind not in {"tx", "cat", "val", "xVal", "yVal", "bubbleSize"}:
                continue
            points = [f"{pt.get('idx', '')}={pt.findtext('{*}v', '')}" for pt in item.iter("{*}pt")]
            values = " ".join(points) or item.findtext("{*}v", "")
            if values:
                rows.append(f"系列 {i} {kind} {values}")
    return "\n".join(rows)


def _media(package, owner: str, root, label: str, line_count: int, anchors=None, table_lines=()):
    from .knowledge_files import _Table

    links = package.links(owner)
    n = 0
    for node in root.iter("{*}blip", "{*}chart", "{*}drawing"):
        kind = etree.QName(node).localname
        key = node.get(_REL + ("embed" if kind == "blip" else "id"))
        if not key:
            continue
        path = links[key]
        n += 1
        if kind == "blip":
            pos = (anchors or {}).get(node, 0)
            nearby = range(max(0, pos - 3), min(line_count, pos + 4))
            # Keep the table review restriction without copying nearby rows
            # into the illustration. Only the table itself owns that text.
            tabular = any(i in table_lines for i in nearby)
            for location, text, image, records in package.pictures(package.read(path), f"{label} 插图 {n}"):
                yield location, _Table(text, "") if tabular else text, image, records
        elif kind == "chart":
            chart = _chart(package.xml(path))
            if chart:
                yield f"{label} 图表 {n}", package.charge(chart), None, []
        elif owner.startswith("xl/worksheets/"):
            _require(path.startswith("xl/drawings/"))
            yield from _media(package, path, package.xml(path), f"{label} 绘图 {n}", line_count,
                              table_lines=range(line_count))


def _document(package, owner, root, label):
    from .knowledge_files import table_parts

    # Tracked deletions and content explicitly hidden by the application are not visible evidence.
    for mark in list(root.iter("{*}del", "{*}moveFrom", "{*}vanish", "{*}cNvPr")):
        kind = etree.QName(mark).localname
        if kind == "cNvPr":
            if mark.get("hidden") not in {"true", "1"}:
                continue
            mark = next(mark.iterancestors("{*}sp", "{*}pic", "{*}graphicFrame", "{*}grpSp"), None)
        elif kind == "vanish":
            mark = next(mark.iterancestors("{*}r"), None)
        if mark is not None and mark.getparent() is not None:
            mark.getparent().remove(mark)
    lines, anchors, table_lines = [], {}, set()

    def append(node, line):
        for image in node.iter("{*}blip"):
            anchors[image] = len(lines)
        lines.append(package.charge(line))

    # Keep the original paragraph spacing and anchor offsets. A picture
    # with no text runs has no separate passage.
    has_text = False
    start = count = 0
    for node in root.iter("{*}p", "{*}tbl", "{*}tr"):
        if next(node.iterancestors("{*}tbl", "{*}tr", "{*}p"), None) is not None:
            continue
        kind = etree.QName(node).localname
        if kind == "p":
            append(node, _text(node))
            has_text = has_text or node.find(".//{*}t") is not None
            continue
        if has_text:
            yield label if not count else f"{label} 表 {count} 后", "\n".join(lines[start:]), None, []
        has_text = False
        count += 1
        rows = []
        # Word uses child elements and DrawingML uses attributes for merged cells.
        merged = ("gridSpan", "rowSpan", "hMerge", "vMerge", "gridBefore", "gridAfter")
        reliable = not any(etree.QName(el).localname in (*merged, "tbl") or
                           any(etree.QName(k).localname in merged for k in el.attrib)
                           for el in node.iterdescendants())
        for row in node.iter("{*}tr"):
            cells = []
            for cell in row.iterchildren("{*}tc"):
                paragraphs = [_text(p) for p in cell.iter("{*}p")]
                cells.append("\n".join(paragraphs) if paragraphs else _text(cell))
            rows.append(cells)
            table_lines.add(len(lines))
            append(row, "\t".join(cells))
        yield from table_parts(rows, f"{label} 表 {count}", reliable=reliable)
        start = len(lines)
    if has_text:
        yield label if not count else f"{label} 表 {count} 后", "\n".join(lines[start:]), None, []
    yield from _media(package, owner, root, label, len(lines), anchors, table_lines)


def _worksheet(package, owner, root, label, shared):
    from .knowledge_files import table_parts

    for col in root.iter("{*}col"):
        _require(col.get("hidden", "0") not in {"true", "1"}, "含隐藏列的工作表需要先确认可见范围")
    rows = []
    seen = set()
    for row in root.iter("{*}row"):
        if row.get("hidden", "0") in {"true", "1"}:
            continue
        cells = []
        for cell in row.iterchildren("{*}c"):
            package.cells += 1
            _require(package.cells <= 100_000, "工作表单元格过多")
            ref = cell.get("r", "")
            _require(re.fullmatch("[A-Z]{1,3}[1-9][0-9]{0,6}", ref) and ref not in seen)
            seen.add(ref)
            if cell.find("{*}f") is not None:
                continue
            kind = cell.get("t", "n")
            value = cell.findtext("{*}v", "")
            if kind == "s":
                _require(re.fullmatch("[0-9]{1,7}", value) and int(value) < len(shared))
                value = shared[int(value)]
            elif kind == "inlineStr":
                value = _text(cell)
            elif kind == "b":
                value = {"0": "FALSE", "1": "TRUE"}[value]
            elif kind not in {"d", "str", "n"}:
                continue
            if value:
                cells.append(package.charge(f"{ref}={value}"))
        if cells:
            rows.append(cells)
    yield from table_parts(rows, label, addresses=True)
    yield from _media(package, owner, root, label, len(rows), table_lines=range(len(rows)))


def office_fragments(suffix: str, data: bytes, pictures=image_fragments):
    try:
        with ZipFile(BytesIO(data)) as archive:
            package = _Package(archive, pictures)
            main = _MAIN[suffix]
            root = package.xml(main)
            if suffix == ".docx":
                yield from _document(package, main, root, "文档正文")
                return
            links = package.links(main)
            if suffix == ".pptx":
                for n, slide in enumerate(root.iter("{*}sldId"), 1):
                    path = links[slide.get(_REL + "id")]
                    _require(path.startswith("ppt/slides/"))
                    page = package.xml(path)
                    if page.get("show", "1") not in {"0", "false"}:
                        yield from _document(package, path, page, f"幻灯片 {n}")
                return
            shared = []
            if "xl/sharedStrings.xml" in archive.NameToInfo:
                shared = [_text(node) for node in package.xml("xl/sharedStrings.xml").iter("{*}si")]
            for sheet in root.iter("{*}sheet"):
                if sheet.get("state", "visible") == "visible":
                    path = links[sheet.get(_REL + "id")]
                    _require(path.startswith("xl/worksheets/") and sheet.get("name"))
                    yield from _worksheet(package, path, package.xml(path), f"工作表 {sheet.get('name')}", shared)
    except (BadZipFile, ZlibError, etree.XMLSyntaxError, KeyError, RuntimeError, EOFError) as exc:
        raise ValueError("Office 文件损坏或缺少必要的静态部件") from exc
