"""Show physical sheet rows without changing the identifiers sealed into existing evidence."""

from __future__ import annotations

import re


_WINDOW = re.compile(r"(工作表 .+) 行 ([1-9][0-9]{0,5})–([1-9][0-9]{0,5})( 第 [0-9]+ 段)?", re.S)
_CELL = re.compile(r"[A-Z]{1,3}([1-9][0-9]{0,6})=")


def _sheet_name(part: dict) -> str:
    """A sheet name can itself end in a range. Old product copies have exact cell locators."""
    if name := part.get("sheetName"):
        return name
    return next((field["locator"].rpartition("!")[0] for field in part.get("worksheet", ())
                 if field and field.get("locator")), "")


def _lines(part: dict) -> list[str]:
    """A newline in a cell, even one followed by an address, never starts a physical row."""
    text = part.get("text", "")
    cursor = 0
    pieces = []
    for start, end in part.get("tableOmissions", part.get("unreviewedText", ())):
        if (not cursor <= start < end <= len(text) or start and text[start - 1] != "\n"
                or end < len(text) and text[end] != "\n"):
            return []
        # The reader marks a whole row for cells with internal tabs or line breaks.
        # Only the first address is outside those values.
        if not (address := _CELL.match(text, start, end)):
            return []
        pieces.extend((text[cursor:start], address[0]))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces).split("\n")


def source_location(part: dict) -> str:
    """Translate a window of retained rows into its original cell range for readers and models."""
    location = part.get("location") or ""
    match = _WINDOW.fullmatch(location)
    if not match:
        return location
    sheet, first, last, segment = match.groups()
    if sheet != "工作表 " + _sheet_name(part):
        return location
    fallback = f"{sheet} 非空行序号 {first}–{last}{segment or ''}"
    if segment or not part.get("text") or ("tableHeader" not in part and "unreviewedText" not in part):
        return fallback
    count = int(last) - int(first) + 1
    lines = _lines(part)
    if first != "1" and len(lines) == count + 1:
        # A heading copied from the first page does not belong to the current range.
        # Published copies retain the heading in each literal candidate instead.
        candidates = part.get("candidates")
        if lines[0] == part.get("tableHeader") or candidates and (candidates[0] or "").startswith(lines[0] + "\n"):
            lines = lines[1:]
    if not lines or len(lines) != count:
        return fallback
    rows = []
    for line in lines:
        cells = [_CELL.match(cell) for cell in line.split("\t")]
        if not all(cells) or len({cell[1] for cell in cells}) != 1:
            return fallback
        number = int(cells[0][1])
        if number > 1_048_576 or rows and number <= rows[-1]:
            return fallback
        rows.append(number)
    return f"{sheet} 行 {rows[0]}–{rows[-1]}"


def excerpt_location(part: dict) -> str:
    """Keep the row range even when a long sheet name exceeds the synthesis label budget."""
    label = source_location(part)
    if len(label) > 32 and _WINDOW.fullmatch(part["location"]):
        return "工作表 …" + label[-27:]
    return label[:32]


def annotate(parts: list[dict]) -> None:
    """Only annotate an administrative response. Proofs continue to match the sealed location."""
    for part in parts:
        if _WINDOW.fullmatch(part.get("location") or "") and _sheet_name(part):
            part["sourceLocation"] = source_location(part)
