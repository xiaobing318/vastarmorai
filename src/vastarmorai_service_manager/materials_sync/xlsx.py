"""Read static product sheets and compare a single SKU column with its official page."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as ZlibError

from lxml import etree

from .adapters.contracts import sku_list


_MAX_INPUT = 32 << 20
_MAX_EXPANDED = 64 << 20
_MAX_ENTRIES = 1024
_MAX_NODES = 1_000_000
_MAX_CELLS = 100_000
_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_LINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_STRING_CONTAINERS = {_MAIN + t for t in ("si", "r", "is")}
_CELL = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")
_MODEL = re.compile(r"型\s*号\s*[：:]")


def _require(ok: object, message: str = "参数表结构不明确") -> None:
    if not ok:
        raise ValueError(message)


@dataclass
class _Budget:
    nodes: int = 0
    cells: int = 0
    characters: int = 0


def _elements(stream, budget: _Budget):
    """Count all XML parts, including unused sheets, without materialising whole trees."""
    events = etree.iterparse(stream, events=("start", "end"), no_network=True, load_dtd=False,
                             resolve_entities=False, remove_pis=True, remove_comments=True)
    container = None
    for event, node in events:
        parent = node.getparent()
        kind = etree.QName(node).localname
        if event == "start":
            budget.nodes += 1
            _require(budget.nodes <= _MAX_NODES, "参数表 XML 节点过多")
            if parent is None:
                _require(not node.getroottree().docinfo.doctype, "参数表包含 DTD")
            if kind in {"f", "formula", "formula1", "formula2", "definedName", "externalReference"}:
                raise ValueError("参数表包含公式或外部引用")
            if kind == "Relationship":
                _require(node.get("TargetMode", "Internal") == "Internal"
                         and not re.search(r"[:\\]|^//", node.get("Target", ""))
                         and not re.search("externalLink|vbaProject|macrosheet", node.get("Type", ""), re.I),
                         "参数表包含外部引用或宏")
            if kind in {"Default", "Override"}:
                _require(not re.search("macro|vbaProject|externalLink", node.get("ContentType", ""), re.I),
                         "参数表包含外部引用或宏")
            if kind in {"row", "col"}:
                _require(node.get("hidden", "0") in {"0", "false"}, "参数表含隐藏行列")
            if node.tag in {_MAIN + "c", _MAIN + "si"}:
                _require(container is None)
                container = node
                if kind == "c":
                    budget.cells += 1
                    _require(budget.cells <= _MAX_CELLS, "参数表单元格过多")
        elif container is None or node is container:
            yield node
            container = None
            node.clear()
            if parent is not None:
                while node.getprevious() is not None:
                    del parent[0]


def _text(node) -> str:
    # A rich string consists of runs. Phonetic hints are not part of its displayed text.
    _require(node is not None)
    value = "".join(part.text or "" for part in node.iter(_MAIN + "t")
                    if part.getparent().tag in _STRING_CONTAINERS)
    _require(len(value) <= 32767, "参数表文字过长")
    return value.strip()


def _value(cell, strings: list[str]) -> str:
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return _text(cell.find(_MAIN + "is"))
    values = cell.findall(_MAIN + "v")
    if not values:
        return ""
    _require(len(values) == 1)
    value = (values[0].text or "").strip()
    if kind == "s":
        _require(re.fullmatch("[0-9]{1,7}", value) and int(value) < len(strings), "参数表文字索引无效")
        return strings[int(value)]
    _require(kind == "n" and re.fullmatch(r"-?[0-9]{1,32}(?:\.[0-9]{1,32})?", value),
             "参数表存在未支持的单元格类型")
    return value


def _columns(data: bytes) -> dict[tuple[str, str], dict[int, str]]:
    _require(len(data) <= _MAX_INPUT, "参数表输入过大")
    budget = _Budget()
    shared = []
    sheets, targets, columns = {}, {}, defaultdict(dict)
    with ZipFile(BytesIO(data)) as book:
        entries = book.infolist()
        _require(len(entries) <= _MAX_ENTRIES, "参数表压缩条目过多")
        _require(sum(i.file_size for i in entries) <= _MAX_EXPANDED, "参数表展开大小超限")
        _require(len({i.filename.casefold() for i in entries}) == len(entries), "参数表含重复部件")
        _require({"[Content_Types].xml", "xl/workbook.xml", "xl/_rels/workbook.xml.rels"} <= set(book.namelist()))
        # ZipExtFile bounds each read by the declared file size. Never extract to disk.
        for info in sorted(entries, key=lambda i: i.filename.startswith("xl/worksheets/")):
            path = info.filename
            _require(info.compress_type in {ZIP_STORED, ZIP_DEFLATED} and not info.flag_bits & 1,
                     "参数表已加密或压缩方式不受支持")
            _require(not re.search(r"\\|^/|(?:^|/)\.\.?/|vbaProject|externalLinks|macrosheets|embeddings", path, re.I),
                     "参数表存在不支持的部件、宏或外部引用")
            if info.is_dir() or re.fullmatch(r"xl/printerSettings/printerSettings\d+\.bin", path):
                continue
            _require(path.endswith((".xml", ".rels")), "参数表包含非静态部件")
            with book.open(info) as source:
                for node in _elements(source, budget):
                    if path == "xl/workbook.xml" and node.tag == _MAIN + "sheet":
                        name, key = node.get("name", ""), node.get(f"{{{_LINK}}}id")
                        _require(key and name and len(name) <= 31 and len(sheets) < len(entries)
                                 and name not in sheets.values()
                                 and key not in sheets and node.get("state", "visible") == "visible",
                                 "参数表工作表身份不明确或包含隐藏工作表")
                        sheets[key] = name
                    elif path == "xl/_rels/workbook.xml.rels" and node.get("Type") == _LINK + "/worksheet":
                        key = node.get("Id")
                        target = node.get("Target", "").removeprefix("/xl/")
                        _require(key and key not in targets and re.fullmatch(r"worksheets/[^/]+\.xml", target))
                        targets[key] = "xl/" + target
                    elif path == "xl/sharedStrings.xml" and node.tag == _MAIN + "si":
                        shared.append(_text(node))
                    elif path.startswith("xl/worksheets/") and node.tag == _MAIN + "c":
                        ref = _CELL.fullmatch(node.get("r", ""))
                        parent = node.getparent()
                        _require(ref and parent is not None and parent.tag == _MAIN + "row"
                                 and parent.get("r", ref[2]) == ref[2])
                        column = columns[path, ref[1]]
                        row = int(ref[2])
                        _require(row not in column, "参数表含重复单元格")
                        value = _value(node, shared)
                        budget.characters += len(value)
                        _require(budget.characters <= _MAX_EXPANDED, "参数表共享文字展开大小超限")
                        column[row] = value
    _require(sheets and sheets.keys() == targets.keys() and len(set(targets.values())) == len(sheets))
    names = {target: sheets[key] for key, target in targets.items()}
    _require({path for path, _ in columns} == names.keys())
    return {(names[path], col): rows for (path, col), rows in columns.items()}


def _key(label: str) -> str:
    return "".join(label.split()).casefold().rstrip(":：")


def _normal(label: str, value: str) -> str:
    # Keep units, qualifiers, signs and dimension order intact.
    text = re.sub(r"(?<!\d) | (?!\d)", "", " ".join(value.split()))
    if label == "输出接口":
        text = re.sub(r"(?<=\d)[，、,](?=[A-Z])", "", text)
    return re.sub("MHZ$", "MHz", text)


def _header(value: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    lines = [part.strip() for part in value.splitlines() if part.strip()]
    _require(lines and _MODEL.fullmatch(lines[0]))
    models = {}
    pos = 1
    while pos < len(lines) and not lines[pos].endswith(("：", ":")):
        code, *variant = lines[pos].split(maxsplit=1)
        _require("/" not in code, "参数表合并多个型号，适用范围不明确")
        sku, = sku_list(code)
        _require(sku not in models, "参数表型号重复")
        _require(not variant or len(variant[0]) <= 128, "参数表型号说明过长")
        models[sku] = variant[0] if variant else ""
        pos += 1
    _require(models and (len(lines) - pos) % 2 == 0)
    overview = []
    for i in range(pos, len(lines), 2):
        _require(lines[i].endswith(("：", ":")) and not _MODEL.fullmatch(lines[i]))
        overview.append((lines[i][:-1], lines[i + 1]))
    return models, overview


def _reference(official) -> dict[str, str]:
    result = {_key(k): v for k, v in official}
    _require(len(result) == len(official), "官网参数名不唯一")
    return result


def _compare(fields, panels: dict[str, dict], sku: str, variant: str, conflicts: set[str]) -> list[dict]:
    result, seen = [], set()
    for number, (locator, label, value) in enumerate(fields):
        key = _key(label)
        _require(key and key != "型号" and key not in seen and len(label) <= 128 and len(value) <= 1024,
                 "参数字段重复或过长")
        seen.add(key)
        # A field moved between the overview and full table is still governed by the page.
        panel = next((name for name in panels if key in panels[name]), "")
        current = panels[panel][key] if panel else None
        if key in conflicts:
            status = "conflict"
            basis = "附件概览和规格中同一型号及适用条件的数值不一致，两处均不可确认。"
        elif current is None:
            status = "pending" if value not in {"-", "—", "/"} else "conflict"
            basis = "官网未列出此字段，请核对原件及适用条件。" if status == "pending" else "附件仅有占位符。"
        elif _normal(key, current) == _normal(key, value):
            status, basis = "matched", f"与官网{panel}一致（{current}）"
        else:
            status, basis = "conflict", f"与官网{panel}有差异，以官网记录为准（{current}）"
        result.append({"text": f"{label}：{value}", "scope": sku, "condition": variant,
                       "locator": locator, "fieldIndex": number, "method": "xlsx",
                       "basis": f"{variant} {basis}".strip(), "status": status})
    return result


def located(field: dict, part: dict) -> dict | None:
    """Bind a vertical product field to the visible worksheet and its actual value cell."""
    sheet, _, address = field["locator"].rpartition("!")
    match = _CELL.fullmatch(address)
    if not sheet or not match or part.get("visual") or part.get("sheetName", sheet) != sheet:
        return None
    if not re.fullmatch(r"工作表 " + re.escape(sheet) + r"(?: 行 \d+–\d+)?(?: 第 \d+ 段)?", part["location"]):
        return None
    if not re.search(r"(?:^|[\n\t])" + address + "=", part["text"]):
        return None
    values = (field["locator"], field["scope"], field["condition"], field["text"])
    return {"text": " · ".join(filter(None, values)), "field": field["text"], "row": int(match[2]),
            "locator": field["locator"], "scope": field["scope"], "condition": field["condition"],
            "fieldIndex": field["fieldIndex"]}


def _product_columns(data: bytes, skus: list[str] | None):
    """The page can select columns. A local upload must identify every column on its own."""
    if skus is None:
        from .knowledge_office import local_cells

        columns = defaultdict(dict)
        for sheet, address, value in local_cells(data):
            col, row = _CELL.fullmatch(address).groups()
            columns[sheet, col][int(row)] = value
    else:
        try:
            columns = _columns(data)
        except (BadZipFile, ZlibError, EOFError, etree.XMLSyntaxError, NotImplementedError) as exc:
            raise ValueError("参数表压缩包或 XML 损坏") from exc
    found = set()
    for (sheet, col), values in columns.items():
        rows = sorted((row, value) for row, value in values.items() if value)
        if not rows:
            continue
        _require(len(rows) >= 2 and _MODEL.match(rows[1][1]), "尚未适配该参数表布局")
        header, summary = rows[1]
        models, overview = _header(summary)
        selected = [code for code in skus if code in models] if skus is not None else list(models)
        if not selected:
            continue
        _require(len(rows) >= 4 and len(rows) % 2 == 0, "参数表字段或取值不完整")
        fields = []
        for (row, label), (next_row, value) in zip(rows[2::2], rows[3::2], strict=True):
            _require(next_row == row + 1, "参数表字段和值不相邻")
            fields.append((f"{sheet}!{col}{next_row}", label, value))
        overview_fields = [(f"{sheet}!{col}{header}", k, v) for k, v in overview]
        # Neither panel can resolve a disagreement in its own favour.
        summary_values = {_key(label): _normal(_key(label), value) for label, value in overview}
        conflicts = {key for _, label, value in fields if (key := _key(label)) in summary_values
                     and summary_values[key] != _normal(key, value)}
        for sku in selected:
            _require(sku not in found, f"参数表中 {sku} 对应多列，无法确认")
            found.add(sku)
            yield rows[0][1], sku, models[sku], overview_fields, fields, conflicts


def local_fields(data: bytes) -> dict:
    """Index bounded static product columns from an upload, without inheriting any page decisions."""
    from vastarmorai_mcp_materials.knowledge_products import Field

    by_sheet = defaultdict(dict)
    size = count = inspected = 0
    try:
        for title, sku, condition, overview, fields, conflicts in _product_columns(data, None):
            inspected += len(overview) + len(fields)
            _require(inspected <= 16384)
            # A tab or an embedded line must not create a new column in the reviewed statement.
            title = " ".join(title.splitlines()).strip()
            _require(title and len(title) <= 256 and "\t" not in title + condition)
            _require(not re.search(r"(?i)\b(?:ah-[a-z0-9-]+|vst\d[a-z0-9]+)\b", condition))
            _compare(overview, {}, sku, condition, conflicts)
            rows = _compare(fields, {}, sku, condition, conflicts)
            for entry, (locator, label, value) in zip(rows, fields, strict=True):
                sheet, _, address = locator.rpartition("!")
                _require(not re.search(r" 行 \d+–\d+$| 第 \d+ 段$", sheet))
                _require(not re.search(r"[\x00-\x1f\u0085\u2028\u2029]", label + value))
                _require(not any(re.match(r"[A-Z]{1,3}\d+=", word) for word in (title, label, value)))
                text = Field(sku, title, condition, label, value).statement()
                size += len(text)
                count += 1
                _require(count <= 8192 and size <= 2 << 20)
                target = by_sheet[sheet].setdefault(address, [])
                target.append(dict(text=text, scope=sku, condition=condition, locator=locator,
                                   field=entry["text"], fieldIndex=entry["fieldIndex"],
                                   row=int(_CELL.fullmatch(address)[2]), value=value,
                                   held=entry["status"] != "pending", placeholder=value in {"-", "—", "/"}))
    except ValueError:
        # Unsupported layouts stay on the ordinary reader, including all its validation.
        return {}
    return dict(by_sheet)


def candidates(data: bytes, facts: dict) -> list[dict]:
    """Match whole product codes, keeping neighbouring columns and unverified claims out of answers."""
    skus = sku_list("/".join(facts.get("skus", ())))
    intro = _reference(facts.get("overview", ()))
    specs = _reference(facts.get("specifications", ()))
    result, found = [], set()
    for _, sku, variant, overview, fields, conflicts in _product_columns(data, skus):
        found.add(sku)
        result.extend(_compare(overview, {"概览": intro, "完整规格": specs}, sku, variant, conflicts))
        result.extend(_compare(fields, {"完整规格": specs, "概览": intro}, sku, variant, conflicts))
    _require(found, "参数表未匹配官网完整产品编号")
    for sku in skus:
        if sku not in found:
            result.append({"text": f"参数表未覆盖 {sku}", "scope": sku, "condition": "",
                           "locator": "工作簿", "method": "xlsx",
                           "basis": "仅核验原件中按完整产品编号匹配的列。", "status": "conflict"})
    return result
