"""Index a large WebUI export without materializing its inline media strings."""

from __future__ import annotations

import hashlib
import json
import mmap
import re
import secrets
import tempfile
import threading
from dataclasses import dataclass


# JSON.stringify emits standard, unescaped base64. Only an original string in
# extra[].base64Data, base64Url or images[] is elided from the parsing copy.
# The unmodified wire bytes are always kept in archive_payloads.
_CANDIDATE = re.compile(
    rb'"(?P<prefix>data:[\w.+-]{1,127}/[\w.+-]{1,127};base64,)?[A-Za-z0-9+/]{4096}', re.ASCII
)
_INVALID_BASE64 = re.compile(rb'[^A-Za-z0-9+/]')
_PROJECTION_SLOT = threading.BoundedSemaphore(1)


@dataclass(frozen=True)
class MediaSpan:
    quote: int
    data: int
    end: int
    prefix: str
    padding: int

    @property
    def encoded_size(self) -> int:
        return self.end - self.data

    @property
    def decoded_size(self) -> int:
        return self.encoded_size // 4 * 3 - self.padding


def _candidates(source):
    """Locate long literal base64 runs, checking their grammar directly on the mapped bytes."""
    cursor = 0
    while match := _CANDIDATE.search(source, cursor):
        cursor = match.end()
        quote = match.start()
        before = quote - 1
        while before >= 0 and source[before] in b" \r\t\n":
            before -= 1
        if before < 0 or source[before] not in b"[,:":
            continue
        prefix = match.group("prefix") or b""
        data = quote + 1 + len(prefix)
        end = source.find(b'"', cursor)
        if end < 0:
            break
        if (end - data) % 4:
            continue
        padding = source[end - 2:end].count(b"=")
        if source[end - padding:end] != b"=" * padding or _INVALID_BASE64.search(source, cursor, end - padding):
            continue
        yield MediaSpan(quote, data, end, prefix.decode("ascii"), padding)
        cursor = end + 1


def _compact(source, spans, tag, limit, parse):
    from .session_archive import ArchiveError

    projected_size = len(source) - sum(s.end - s.quote + 1 for s in spans.values())
    projected_size += sum(len(tag) + len(str(i)) + 2 for i in spans)
    if projected_size > limit:
        raise ArchiveError(413, "archive_item_too_large")
    compact = bytearray()
    start = 0
    for i, span in spans.items():
        compact.extend(source[start:span.quote])
        compact.extend(json.dumps(tag + str(i)).encode("ascii"))
        start = span.end + 1
    compact.extend(source[start:])
    return parse(compact)


def _projection(source, limit, parse):
    spans = dict(enumerate(_candidates(source)))
    tag = "vastarmor-media-" + secrets.token_hex(16) + "-"
    parsed = _compact(source, spans, tag, limit, parse)
    by_marker = {tag + str(i): i for i in spans}
    refs = {}
    used = set()
    extras = parsed.get("extra")
    if isinstance(extras, list):
        for index, extra in enumerate(extras):
            if not isinstance(extra, dict):
                continue
            for name in ("base64Data", "base64Url"):
                marker = extra.get(name)
                key = by_marker.get(marker) if isinstance(marker, str) else None
                if key is None:
                    continue
                span = spans[key]
                if bool(span.prefix) == (name == "base64Url"):
                    used.add(key)
                    refs[index, name] = span
            images = extra.get("images")
            if isinstance(images, list):
                used.update(by_marker[v] for v in images if isinstance(v, str) and v in by_marker)
    # A large base64-looking string elsewhere (e.g. a tool result) is ordinary
    # message content. Restore it before indexing. Only the small parsing copy
    # contains markers; neither the browser nor the administrator sees them.
    if len(used) != len(spans):
        parsed = _compact(source, {i: s for i, s in spans.items() if i in used}, tag, limit, parse)
    for (index, name), span in refs.items():
        parsed["extra"][index][name] = span.prefix + "AA=="
    return parsed, refs


def read_large_message(parts, digest, limit, parse):
    """Verify newly staged bytes and parse them. Published immutable BLOBs already have a verified hash."""
    from .session_archive import ArchiveError

    if not _PROJECTION_SLOT.acquire(blocking=False):
        raise ArchiveError(429, "archive_busy")
    try:
        with tempfile.TemporaryFile() as spool:
            sha = hashlib.sha256() if digest is not None else None
            for part in parts:
                if sha is not None:
                    sha.update(part)
                spool.write(part)
            if sha is not None and sha.hexdigest() != digest:
                return False, None, {}
            spool.flush()
            with mmap.mmap(spool.fileno(), 0, access=mmap.ACCESS_READ) as source:
                obj, refs = _projection(source, limit, parse)
            return True, obj, refs
    finally:
        _PROJECTION_SLOT.release()
