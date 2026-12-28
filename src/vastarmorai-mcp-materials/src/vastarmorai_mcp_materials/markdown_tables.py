"""Recognize explicit pipe tables without reconstructing ambiguous cells."""

import re
from unicodedata import normalize


def cells(line: str) -> list[str]:
    if ("|" not in line or line.startswith("    ") or line.lstrip().startswith(">")
            or any(mark in line for mark in ("\\", "`", "\t", "\r", "\n"))):
        return []
    body = line.strip().removeprefix("|").removesuffix("|")
    return [value.strip() for value in body.split("|")]


def divider(line: str) -> bool:
    fields = cells(line)
    return len(fields) > 1 and all(re.fullmatch(r":?-{3,}:?", value) for value in fields)


def heading(line: str, rule: str) -> list[str]:
    titles = cells(line)
    names = {normalize("NFKC", value).casefold() for value in titles}
    if ("" in names or len(names) != len(titles) or not divider(rule)
            or len(titles) != len(cells(rule)) or divider(line)):
        return []
    return titles


def row(text: str) -> tuple[list[str], list[str]] | None:
    lines = text.splitlines()
    if len(lines) == 3 and (titles := heading(*lines[:2])):
        values = cells(lines[2])
        if len(values) == len(titles) and not divider(lines[2]):
            return titles, values
    return None
