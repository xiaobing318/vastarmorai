"""Read an operator's grouped JSON references for the search tool description."""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import idna

from .network import WebError, _public, checked_url

LOG = logging.getLogger(__name__)
MAX_FILE_BYTES = 16 * 1024
MAX_URL_CHARACTERS = 2048
MAX_BLOCK_CHARACTERS = 4096
_HEADING = "\n\n可选参考网址（按问题选用）\n"


def normalize_reference_url(value: str) -> str:
    url = checked_url(value)
    host = url.raw_host.decode("ascii").rstrip(".")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        idna.encode(host, std3_rules=True)
        suffix = host.rsplit(".", 1)[-1]
        if ("." not in host or suffix in {"localhost", "local", "localdomain", "internal"}
                or host == "home.arpa" or host.endswith(".home.arpa")
                or re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", suffix)):
            raise ValueError("Expected a public hostname")
    else:
        if not _public(host):
            raise ValueError("Expected a public IP address")
    # Keep the full link, including an optional section anchor, in its URL-encoded form.
    fragment = urlsplit(value).fragment if "#" in value else None
    return str(url.copy_with(host=host, raw_path=url.raw_path, fragment=fragment))


_DUPLICATE_KEY = object()


def _json_object(pairs: list[tuple[str, object]]) -> object:
    result = dict(pairs)
    # Defer the error until the document walk knows the object's indexed path.
    return result if len(result) == len(pairs) else _DUPLICATE_KEY


class _FormatError(ValueError):
    """A validation message containing only an indexed path and an error category."""


def _fields(value: object, keys: set[str], location: str) -> dict:
    if value is _DUPLICATE_KEY:
        raise _FormatError(f"duplicate JSON key at {location}")
    if not isinstance(value, dict) or value.keys() != keys:
        raise _FormatError(f"invalid object fields at {location}")
    return value


def _label(value: object, location: str) -> str:
    if (not isinstance(value, str) or not value.strip()
            or any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in value)):
        raise _FormatError(f"expected nonempty single-line text at {location}")
    return value.strip()


def _entries(document: object) -> Iterator[tuple[str, str, str, str]]:
    groups = _fields(document, {"groups"}, "$")["groups"]
    if not isinstance(groups, list):
        raise _FormatError("expected array at $.groups")

    names: set[str] = set()
    for i, item in enumerate(groups):
        location = f"$.groups[{i}]"
        group = _fields(item, {"name", "references"}, location)
        name = _label(group["name"], location + ".name")
        if name in names:
            raise _FormatError(f"duplicate group at {location}.name")
        names.add(name)
        if not isinstance(group["references"], list):
            raise _FormatError(f"expected array at {location}.references")

        labels: set[str] = set()
        for j, row in enumerate(group["references"]):
            entry_path = f"{location}.references[{j}]"
            entry = _fields(row, {"description", "url"}, entry_path)
            label = _label(entry["description"], entry_path + ".description")
            if label in labels:
                raise _FormatError(f"duplicate description at {entry_path}.description")
            labels.add(label)
            if not isinstance(entry["url"], str):
                raise _FormatError(f"expected string at {entry_path}.url")
            yield name, label, entry["url"], entry_path


def load_reference_template(path: Path) -> tuple[bytes, list[tuple[str, str, str, str]]]:
    """Return the validated bytes and their group, label, URL and JSON path rows."""
    if not path.is_file():
        raise _FormatError("file is unavailable")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise _FormatError(f"file exceeds {MAX_FILE_BYTES} bytes")
    try:
        document = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_json_object)
    except UnicodeDecodeError as exc:
        line = len(re.split(br"\r\n?|\n", exc.object[:exc.start]))
        raise _FormatError(f"invalid UTF-8 at line {line}") from None
    except json.JSONDecodeError as exc:
        raise _FormatError(f"invalid JSON at line {exc.lineno} column {exc.colno}") from None
    except (RecursionError, ValueError) as exc:
        # The decoder also rejects excessively nested input and oversized numeric literals.
        raise _FormatError(f"{type(exc).__name__} at $") from None
    return data, list(_entries(document))


def read_reference_block(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        _, entries = load_reference_template(path)
    except _FormatError as exc:
        LOG.warning("Reference JSON %s: %s", path, exc)
        return ""
    except (OSError, ValueError) as exc:
        LOG.warning("Cannot read reference URL file %s (%s)", path, type(exc).__name__)
        return ""
    block = ""
    last_group = None
    seen: set[str] = set()
    url_characters = 0
    invalid: list[str] = []
    exceeded: dict[str, str] = {}
    for group, label, value, location in entries:
        try:
            url = normalize_reference_url(value)
        except (ValueError, WebError):
            invalid.append(location + ".url")
            continue
        if url in seen:
            continue
        seen.add(url)
        prefix = "\n"
        if group != last_group:
            prefix = ("\n\n" if block else _HEADING) + f"[{group}]\n"
        entry = f"{prefix}{label} = {url}"
        if url_characters + len(url) > MAX_URL_CHARACTERS:
            exceeded.setdefault(f"{MAX_URL_CHARACTERS} URL characters", location + ".url")
            continue
        if len(block) + len(entry) > MAX_BLOCK_CHARACTERS:
            exceeded.setdefault(f"{MAX_BLOCK_CHARACTERS} display characters", location)
            continue
        block += entry
        last_group = group
        url_characters += len(url)
    if invalid:
        LOG.warning("Reference JSON %s: %d invalid URL(s), first at %s", path, len(invalid), invalid[0])
    for limit, location in exceeded.items():
        LOG.warning("Reference JSON %s: %s limit exceeded at %s", path, limit, location)
    return block
