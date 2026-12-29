"""Passive OOXML reader. Follow only in-package links owned by the visible document."""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager
from functools import partial
from io import BytesIO
import posixpath
import re
from urllib.parse import unquote
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as ZlibError

from lxml import etree

from . import knowledge_ooxml as ooxml
from . import knowledge_sheet_formats as sheet_formats
from .knowledge_images import image_fragments
from .knowledge_ooxml import SHEET, enabled, require as _require


_MAIN = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_MAX_TEXT = 2 << 20


class _Package:
    def __init__(self, archive: ZipFile, pictures, *, manual_main=None, cancelled=None):
        self.archive = archive
        self.pictures = pictures
        self.cancelled = cancelled
        self.checked = None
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
        if manual_main:
            self.checked = ooxml.inspect(self, types, manual_main)

    def check(self):
        if self.cancelled and self.cancelled():
            raise CancelledError

    def read(self, name: str) -> bytes:
        self.check()
        self.read_bytes += self.archive.getinfo(name).file_size
        _require(self.read_bytes <= 64 << 20, "Office 累计部件读取量超限")
        return self.archive.read(name)

    def xml(self, name: str):
        stream = BytesIO(self.read(name))
        events = etree.iterparse(stream, events=("start",), no_network=True, load_dtd=False,
                                 resolve_entities=False, remove_comments=True, remove_pis=True)
        for _, node in events:
            self.nodes += 1
            if not self.nodes % 4096:
                self.check()
            _require(self.nodes <= 1_000_000, "Office XML 节点过多")
            if node.getparent() is None:
                _require(not node.getroottree().docinfo.doctype, "Office XML 不支持 DTD")
        return events.root

    def links(self, owner: str) -> dict[str, str]:
        if self.checked:
            return {k: v for k, (_, v) in self.checked.relations.get(owner, {}).items()}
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


@contextmanager
def open_package(suffix, data, pictures=image_fragments, *, manual=False, cancelled=None):
    if cancelled and cancelled():
        raise CancelledError
    _require(0 < len(data) <= 32 << 20, "Office 文件为空或超过 32 MiB")
    try:
        with ZipFile(BytesIO(data)) as archive:
            yield _Package(archive, pictures, manual_main=_MAIN[suffix] if manual else None, cancelled=cancelled)
    except (BadZipFile, ZlibError, etree.XMLSyntaxError, KeyError, RuntimeError, EOFError, UnicodeError) as exc:
        raise ValueError("Office 文件损坏或缺少必要的静态部件") from exc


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


def _media(package, owner: str, root, label: str, line_count: int, anchors=None, table_lines=(), hidden=None):
    from .knowledge_files import _Table

    links = package.links(owner)
    n = 0
    nodes = (root.iterchildren(SHEET + "drawing") if package.checked and owner.startswith("xl/worksheets/")
             else root.iter("{*}blip", "{*}chart", "{*}drawing"))
    for node in nodes:
        kind = etree.QName(node).localname
        key = node.get(_REL + ("embed" if kind == "blip" else "id"))
        if package.checked:
            if kind == "drawing" and not owner.startswith("xl/worksheets/"):
                continue
            path = package.checked.target(owner, key, "image" if kind == "blip" else kind)
        elif key:
            path = links[key]
        else:
            continue
        n += 1
        if kind == "blip":
            pos = (anchors or {}).get(node, 0)
            nearby = range(max(0, pos - 3), min(line_count, pos + 4))
            # Keep the table review restriction without copying nearby rows
            # into the illustration. Only the table itself owns that text.
            tabular = any(i in table_lines for i in nearby)
            data = package.read(path)
            if package.checked and (cuts := ooxml.crop_box(node)):
                data = ooxml.cropped(data, cuts)
            for location, text, image, records in package.pictures(data, f"{label} 插图 {n}"):
                yield location, _Table(text, "") if tabular else text, image, records
        elif kind == "chart":
            chart_xml = package.xml(path)
            if package.checked:
                _require(chart_xml.tag == "{http://schemas.openxmlformats.org/drawingml/2006/chart}chartSpace")
                # Cached formula results may describe cells on a hidden sheet.
                if chart_xml.find(".//{*}f") is not None:
                    continue
            chart = _chart(chart_xml)
            if chart:
                yield f"{label} 图表 {n}", package.charge(chart), None, []
        elif owner.startswith("xl/worksheets/"):
            _require(path.startswith("xl/drawings/"))
            drawing = package.xml(path)
            if package.checked:
                _drawing(drawing, hidden)
            yield from _media(package, path, drawing, f"{label} 绘图 {n}", line_count,
                              table_lines=range(line_count))


def _official_visible(root):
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


def _document(package, owner, root, label):
    from .knowledge_files import table_parts

    if package.checked:
        ooxml.visible(root, package.checked.hidden_styles)
    else:
        _official_visible(root)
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
            if package.checked and next(row.iterancestors("{*}tbl"), None) is not node:
                # A nested table is already part of its enclosing physical cell.
                continue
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


def _coordinate(ref):
    match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", ref)
    _require(match, "工作表地址无效")
    column = 0
    for letter in match[1]:
        column = column * 26 + ord(letter) - 64
    row = int(match[2])
    _require(column <= 16384 and row <= 1048576, "工作表地址越界")
    return row, column


def _masked(sheet):
    # Excel can put a cached value in every member of an array formula, but
    # store the formula itself only in its first cell. A merge has one owner.
    omitted = set()
    budget = 100_000
    for node in sheet.iter(SHEET + "mergeCell", SHEET + "f"):
        formula = node.tag == SHEET + "f"
        if formula and "ref" not in node.attrib:
            continue
        first, _, last = node.get("ref", "").partition(":")
        top, left = _coordinate(first)
        bottom, right = _coordinate(last or first)
        _require(top <= bottom and left <= right)
        budget -= (bottom - top + 1) * (right - left + 1)
        _require(budget >= 0, "工作表公式或合并范围过大")
        for row in range(top, bottom + 1):
            for col in range(left, right + 1):
                if formula or (row, col) != (top, left):
                    omitted.add((row, col))
    return omitted


def _number(value, limit):
    _require(re.fullmatch("0|[1-9][0-9]{0,6}", value) and int(value) <= limit, "工作表位置无效")
    return int(value)


def _zero(value):
    _require(re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,16})?", value), "工作表行高或列宽无效")
    return float(value) == 0


def _visible_rows(package, sheet, formats):
    _require(sheet.tag == SHEET + "worksheet" and len(sheet.findall(SHEET + "sheetData")) == 1)
    hidden_columns, hidden_rows, shown_rows = set(), set(), set()
    column_formats = {}
    hide_zeros = any(not enabled(view.get("showZeros"), True) for view in sheet.iter(SHEET + "sheetView"))
    default = sheet.find(SHEET + "sheetFormatPr")
    zero_height = default is not None and (enabled(default.get("zeroHeight"))
                                           or _zero(default.get("defaultRowHeight", "1")))
    if default is not None:
        _require(not _zero(default.get("defaultColWidth", "1")),
                 "工作表默认列宽为零，无法确认可见范围")
    previous = 0
    for column in sheet.iter(SHEET + "col"):
        first = _number(column.get("min", ""), 16384)
        last = _number(column.get("max", ""), 16384)
        _require(previous < first <= last)
        if enabled(column.get("hidden")) or _zero(column.get("width", "1")):
            hidden_columns.update(range(first, last + 1))
        if "style" in column.attrib:
            style = sheet_formats.resolve(formats, column.get("style"))
            column_formats.update(dict.fromkeys(range(first, last + 1), style))
        previous = last

    def hidden(row, col):
        return col in hidden_columns or row in hidden_rows or zero_height and row not in shown_rows

    masked = _masked(sheet)
    previous = 0
    data = sheet.find(SHEET + "sheetData")
    for index, row in enumerate(data):
        if index % 1024 == 0:
            package.check()
        number = _number(row.get("r", ""), 1048576)
        _require(row.tag == SHEET + "row" and number > previous, "工作表行号重复或无序")
        if enabled(row.get("hidden"), zero_height) or _zero(row.get("ht", "1")):
            hidden_rows.add(number)
        else:
            shown_rows.add(number)
        previous = number
        use_row = enabled(row.get("customFormat"), "s" in row.attrib)
        row_format = sheet_formats.resolve(formats, row.get("s", "0")) if use_row else None
        last = 0
        for cell in row.iterchildren(SHEET + "c"):
            package.cells += 1
            _require(package.cells <= 100_000, "工作表单元格过多")
            physical, column = _coordinate(cell.get("r", ""))
            _require(physical == number and last < column, "工作表单元格与原始行列不符")
            last = column
            if hidden(number, column) or (number, column) in masked or cell.find(SHEET + "f") is not None:
                row.remove(cell)
                continue
            render = row_format if use_row else column_formats.get(column, formats[0])
            if "s" in cell.attrib:
                render = sheet_formats.resolve(formats, cell.get("s"))
            if render is None:
                row.remove(cell)
                continue
            values = cell.findall(SHEET + "v")
            _require(len(values) <= 1)
            kind = cell.get("t", "n")
            if kind in {"n", "d"} and values and values[0].text:
                displayed = sheet_formats.display(render, kind, values[0].text, hide_zeros)
                if not displayed:
                    row.remove(cell)
                else:
                    values[0].text = displayed
    return data, hidden


def _drawing(drawing, hidden):
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}"
    _require(drawing.tag == ns + "wsDr")
    ooxml.visible(drawing)
    for anchor in drawing:
        if anchor.tag == ns + "absoluteAnchor":
            continue
        _require(anchor.tag in {ns + "oneCellAnchor", ns + "twoCellAnchor"})
        start = anchor.find(ns + "from")
        _require(start is not None)
        row = _number(start.findtext(ns + "row", ""), 1048575)
        col = _number(start.findtext(ns + "col", ""), 16383)
        if hidden(row + 1, col + 1):
            drawing.remove(anchor)


def _worksheet_rows(package, root, shared, formats):
    hidden = None
    if package.checked:
        source, hidden = _visible_rows(package, root, formats)
    else:
        source = root
        for col in root.iter("{*}col"):
            _require(col.get("hidden", "0") not in {"true", "1"},
                     "含隐藏列的工作表需要先确认可见范围")
    rows = []
    seen = set()
    records = source if package.checked else source.iter("{*}row")
    for row in records:
        if row.get("hidden", "0") in {"true", "1"}:
            continue
        cells = []
        for cell in row.iterchildren((SHEET if package.checked else "{*}") + "c"):
            ref = cell.get("r", "")
            if not package.checked:
                package.cells += 1
                _require(package.cells <= 100_000, "工作表单元格过多")
                _require(re.fullmatch("[A-Z]{1,3}[1-9][0-9]{0,6}", ref) and ref not in seen)
                seen.add(ref)
            if cell.find("{*}f") is not None:
                continue
            kind = cell.get("t", "n")
            value = cell.findtext((SHEET if package.checked else "{*}") + "v", "")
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
    return rows, hidden


def _sheets(package, main, root):
    if not package.checked:
        links = package.links(main)
        for sheet in root.iter("{*}sheet"):
            if sheet.get("state", "visible") == "visible":
                path = links[sheet.get(_REL + "id")]
                _require(path.startswith("xl/worksheets/") and sheet.get("name"))
                yield sheet.get("name"), path
        return
    _require(len(root.findall(SHEET + "sheets")) == 1)
    names, paths, ids = set(), set(), set()
    for sheet in root.find(SHEET + "sheets"):
        name = sheet.get("name", "")
        identity = sheet.get("sheetId", "")
        state = sheet.get("state", "visible")
        path = package.checked.target(main, sheet.get(_REL + "id"), "worksheet")
        _require(sheet.tag == SHEET + "sheet" and name.strip() and len(name) <= 31
                 and not re.search(r"[\\/?*:\[\]\x00-\x1f]", name)
                 and name.casefold() not in names and path not in paths and path.startswith("xl/worksheets/")
                 and package.checked.types[path] == ooxml.MIME + "spreadsheetml.worksheet+xml"
                 and re.fullmatch("[1-9][0-9]{0,9}", identity) and identity not in ids
                 and state in {"visible", "hidden", "veryHidden"}, "工作表名称、身份或状态无效")
        names.add(name.casefold())
        paths.add(path)
        ids.add(identity)
        if state == "visible":
            yield name, path


def _presentation(package, main, root, frames):
    if not package.checked:
        links = package.links(main)
        for n, slide in enumerate(root.iter("{*}sldId"), 1):
            path = links[slide.get(_REL + "id")]
            _require(path.startswith("ppt/slides/"))
            page = package.xml(path)
            if page.get("show", "1") not in {"0", "false"}:
                yield from _document(package, path, page, f"幻灯片 {n}")
        return
    from .knowledge_slides import visible_slides

    pages = visible_slides(package, root)
    _require(frames is not None, "演示文稿尚未完成整页封存")
    stored = frames.manifest["frames"]
    _require(len(pages) == len(stored) and all(
        type(frame["page"]) is int and frame["page"] == n and frame["location"] == f"幻灯片 {n} 整页"
        for (n, _), frame in zip(pages, stored)), "演示文稿与封存画面页码不符")
    for n, path in pages:
        yield from _document(package, path, package.xml(path).find(ooxml.PPT + "cSld"), f"幻灯片 {n}")
        package.check()
        yield f"幻灯片 {n} 整页", "", partial(frames.read, page=n), []


def _workbook(package, main, root):
    shared = []
    formats = None
    if package.checked:
        formats = sheet_formats.styles(package, main, root)
        sources = [path for role, path in package.checked.relations[main].values()
                   if role == ooxml.REL + "sharedStrings"]
        _require(len(sources) <= 1)
    else:
        sources = ["xl/sharedStrings.xml"] if "xl/sharedStrings.xml" in package.archive.NameToInfo else []
    if sources:
        strings = package.xml(sources[0])
        if package.checked:
            _require(strings.tag == SHEET + "sst" and package.checked.types[sources[0]]
                     == ooxml.MIME + "spreadsheetml.sharedStrings+xml")
        shared = [_text(node) for node in strings.iter("{*}si")]
    for name, path in list(_sheets(package, main, root)):
        sheet = package.xml(path)
        rows, hidden = _worksheet_rows(package, sheet, shared, formats)
        yield name, path, sheet, rows, hidden


def local_cells(data):
    """Product headings and field names must come from the same visible cells as their values."""
    main = _MAIN[".xlsx"]
    with open_package(".xlsx", data, manual=True) as package:
        retained = 0
        for name, _, sheet, rows, _ in _workbook(package, main, package.xml(main)):
            # Removing cells could pair an orphaned value with the next label.
            # Leave this workbook to the ordinary addressed table reader instead.
            retained += sum(1 for _ in sheet.iter(SHEET + "c"))
            _require(retained == package.cells, "参数表含未显示的单元格")
            for row in rows:
                for cell in row:
                    address, _, value = cell.partition("=")
                    yield name, address, value.strip()


def office_fragments(suffix: str, data: bytes, pictures=image_fragments, *, manual=False, frames=None,
                     cancelled=None):
    with open_package(suffix, data, pictures, manual=manual, cancelled=cancelled) as package:
        main = _MAIN[suffix]
        root = package.xml(main)
        if suffix == ".docx":
            if manual:
                _require(len(root.findall(ooxml.WORD + "body")) == 1)
                root = root.find(ooxml.WORD + "body")
            yield from _document(package, main, root, "文档正文")
        elif suffix == ".pptx":
            yield from _presentation(package, main, root, frames)
        else:
            from .knowledge_files import table_parts

            for name, path, sheet, rows, hidden in _workbook(package, main, root):
                label = f"工作表 {name}"
                yield from table_parts(rows, label, addresses=True)
                yield from _media(package, path, sheet, label, len(rows), table_lines=range(len(rows)), hidden=hidden)
