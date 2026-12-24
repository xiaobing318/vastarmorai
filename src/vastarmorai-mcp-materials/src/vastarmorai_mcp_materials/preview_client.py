"""Exchange opaque preview references with this reader's supervisor."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import json
import re
import time

import anyio
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData

from . import knowledge_verify as channel
from .database import Head
from .database_index import DatabaseIndex

_PATH = "/vastarmorai/internal/knowledge/previews/"
_MAX_ITEMS = 12
_REGISTER_LIMIT = 32 * 1024
_REGISTER_BUDGET = 0.250
_INFO_LIMIT = 256 * 1024
_HEADING = {"kind", "source", "caption", "page"}
# Leave room for the resource envelope, URI and SSE framing after base64.
_IMAGE_LIMIT = 6 * 1024 * 1024 - 4096
_REF = r"[0-9a-f]{32}"
_GRID = r"([0-9]|[12][0-9]|3[01])"
_URI = re.compile(rf"vastarmorai://preview/({_REF})/(info|preview|tile/{_GRID}/{_GRID})")


def _batches(revision: str, candidates: list[dict]) -> Iterator[bytes]:
    """Bound actual UTF-8 bytes. A single oversized candidate is never truncated."""
    def encode(batch: list[dict]) -> bytes:
        return channel.encode({"revision": revision, "candidates": batch})

    batch: list[dict] = []
    for item in candidates:
        if len(batch) == _MAX_ITEMS or len(encode(batch + [item])) > _REGISTER_LIMIT:
            if batch:
                yield encode(batch)
                batch = []
            if len(encode([item])) > _REGISTER_LIMIT:
                continue
        batch.append(item)
    if batch:
        yield encode(batch)


def _valid_heading(item: dict) -> bool:
    from .knowledge import _public

    return (item.get("kind") in ("image", "pdf", "text", "table")
            and item.get("source") in ("knowledge", "official")
            and isinstance(item.get("caption"), str) and len(item["caption"]) <= 256 and _public(item["caption"])
            and (item["kind"] != "pdf" or "page" in item)
            and ("page" not in item or type(item["page"]) is int and 0 < item["page"] < 2**31))


def _observed(candidate: dict) -> bool:
    return candidate.get("kind") == "image" and "visual" in candidate.get("proof", {})


def _attach(result, items, observations, settings, limit, mixed=()):
    """Commit picture-only statements and their references together after the final head check."""
    from .preview_observations import OBSERVATION_PREFIX

    rows = [dict(row) for row in result["results"]]
    manual = result["category"] == "Knowledge"
    remaining = settings.total_character_limit - sum(len(row["content"]) for row in rows)
    maximum = settings.default_limit if limit is None else limit
    for ref, (owner, statement) in observations.items():
        if not statement:
            continue  # The model matched a retained text fact alone.
        heading = items[ref]
        line = OBSERVATION_PREFIX + statement
        row = None
        fresh = False
        if manual and heading["source"] == "knowledge":
            if ref in mixed and 0 <= mixed[ref] < len(result["results"]):
                row = rows[mixed[ref]]
            if row is None and len(rows) < maximum:
                fresh = True
                row = {"content": ""}
        elif not manual and heading["source"] == "official":
            row = next((r for r in rows if r.get("relativePath") == owner and r.get("content")), None)
        if row is not None:
            suffix = ("\n" if row["content"] else "") + line
            if len(suffix) <= remaining and len(row["content"]) + len(suffix) <= settings.per_result_character_limit:
                row["content"] += suffix
                if fresh:
                    rows.append(row)
                remaining -= len(suffix)
                continue
        del items[ref]
    if rows and items:
        result["results"] = rows
        if manual:
            result["status"] = "ok"


async def _select(revision: str, query: str, refs: list[str]) -> list[str]:
    """The model can select numbered, authorized observations or abstain. It cannot add facts."""
    if not query.strip():
        return []
    deadline = time.monotonic() + channel.BUDGET
    body = channel.encode({"revision": revision, "query": query, "refs": refs, "deadline": deadline})
    try:
        async with asyncio.timeout(channel.BUDGET):
            status, mime, raw = await channel.post(_PATH + "select", body, deadline, 1024)
            if status == 200 and mime == "application/json":
                return [refs[i] for i in channel.selection(json.loads(raw), len(refs))]
    except Exception:
        # Keep directly supported results if the optional visual match fails.
        pass
    return []


async def register(index: DatabaseIndex, head: Head, result: dict | None,
                   candidates: list[dict], limiter: anyio.CapacityLimiter, *, query: str = "", limit: int | None = None) -> dict | None:
    """Never mix candidates from a retried query with a different publication."""
    if (not candidates or not result or result.get("responseMode") or result.get("safeAnswer") or result.get("clarification")
            or (result.get("materialsVersion"), result.get("materialsEpoch")) != (head.active, head.epoch)):
        return None
    row_map = getattr(candidates, "rows", {})
    if not result.get("results"):
        if result.get("category") != "Knowledge" or result.get("status") != "no_results":
            return None
        candidates = [c for c in candidates if _observed(c)]
        if not candidates:
            return None
    deadline = time.monotonic() + _REGISTER_BUDGET
    items, observations = {}, {}
    covered, mixed, frames = set(), {}, set()
    try:
        async with asyncio.timeout(_REGISTER_BUDGET):
            slowest = 0.0
            cutoff = deadline - min(0.025, _REGISTER_BUDGET / 10)
            for body in _batches(head.revision, candidates):
                start = time.monotonic()
                # Leave time for the last publication check. A speculative refill
                # must not consume the entire budget of a successful first batch.
                refill = bool(items)
                if len(items) == _MAX_ITEMS or refill and cutoff - start < max(0.025, slowest):
                    break
                try:
                    status, mime, raw = await channel.post(_PATH + "register", body, cutoff, 2 * _REGISTER_LIMIT)
                except TimeoutError:
                    if refill:
                        break
                    raise
                slowest = max(slowest, time.monotonic() - start)
                if status != 200 or mime != "application/json":
                    return None
                reply = json.loads(raw)
                if (not isinstance(reply, dict) or set(reply) != {"items"}
                        or not isinstance(reply["items"], list) or len(reply["items"]) > _MAX_ITEMS):
                    return None
                batch = json.loads(body)["candidates"]
                for item in reply["items"]:
                    if len(items) == _MAX_ITEMS:
                        break
                    if (not isinstance(item, dict) or not isinstance(item.get("ref"), str)
                            or not re.fullmatch(_REF, item["ref"]) or not _valid_heading(item)):
                        return None
                    ref = item["ref"]
                    if "frame" in item:
                        frame = item.pop("frame")
                        if not isinstance(frame, str) or not re.fullmatch("[a-f0-9]{64}", frame):
                            return None
                        if frame in frames:
                            continue
                        frames.add(frame)
                    if "projection" in item:
                        pos = item.pop("projection")
                        if type(pos) is not int or not 0 <= pos < len(batch):
                            return None
                        coverage = set(batch[pos]["proof"]["coverage"])
                        if coverage <= covered:
                            continue
                        covered.update(coverage)
                    if "observation" in item:
                        from . import preview_observations
                        from .knowledge import _public

                        pos = item.pop("observation")
                        statement = item.pop("statement")
                        if (type(pos) is not int or not 0 <= pos < len(batch) or batch[pos].get("kind") != "image"
                                or item["kind"] != "image" or ref in items or not isinstance(statement, str)
                                or len(statement) > 800 or statement and not _public(statement)
                                or _observed(batch[pos]) and (not statement or item["caption"] != statement.partition("。")[0])
                                or statement and not all(map(preview_observations.valid, statement.split("。")))):
                            return None
                        if not _observed(batch[pos]):
                            key = batch[pos]["owner"], batch[pos]["index"]
                            if key in row_map:
                                mixed[ref] = row_map[key]
                        observations[ref] = (batch[pos]["owner"], statement)
                    elif ref in observations or all(map(_observed, batch)):
                        return None
                    if set(item) - _HEADING - {"ref"}:
                        return None
                    items.setdefault(ref, item)
            if not items:
                return None
            current = await anyio.to_thread.run_sync(index._head, limiter=limiter, abandon_on_cancel=True)
            if current.revision != head.revision or time.monotonic() >= deadline:
                return None
        if observations:
            pictures = {ref: items.pop(ref) for ref in observations}
            selected = await _select(head.revision, query, list(pictures))
            async with asyncio.timeout(_REGISTER_BUDGET):
                current = await anyio.to_thread.run_sync(index._head, limiter=limiter, abandon_on_cancel=True)
                if current.revision != head.revision:
                    return None
            if selected:
                items.update((ref, pictures[ref]) for ref in selected)
                _attach(result, items, {ref: observations[ref] for ref in selected}, index.settings, limit, mixed)
        if items and result.get("results"):
            return {"vastarmorai/previews": {"version": 1, "items": list(items.values())}}
    except Exception:
        # Optional metadata cannot delay or replace the tool's verified text.
        # Never include references, private candidates or response bytes in logs.
        pass
    return None


def _valid_info(info: dict) -> bool:
    if not isinstance(info, dict) or not _valid_heading(info):
        return False
    fields = set(info) - _HEADING
    if info["kind"] in ("image", "pdf"):
        return (fields == {"width", "height", "tileSize"} and info["tileSize"] == 1024
                and all(type(info[k]) is int and 0 < info[k] <= 32768 for k in ("width", "height"))
                and info["width"] * info["height"] <= 40_000_000)
    if info["kind"] == "text":
        return fields == {"text"} and isinstance(info["text"], str) and bool(info["text"].strip())
    return (fields == {"columns", "rows"} and isinstance(info["columns"], list)
            and all(isinstance(c, str) for c in info["columns"]) and isinstance(info["rows"], list)
            and all(isinstance(row, list) and len(row) == len(info["columns"])
                    and all(isinstance(c, str) for c in row) for row in info["rows"]))


async def read(uri: str, *, managed: bool) -> ReadResourceContents:
    """Resolve only opaque supervisor references. Suppress SDK errors that echo URIs."""
    match = _URI.fullmatch(uri)
    if managed and channel.configured() and match:
        ref, action, x, y = match.groups()
        view = action.partition("/")[0]
        body = channel.encode({"ref": ref, "view": view, "x": int(x or 0), "y": int(y or 0)})
        try:
            limit = _INFO_LIMIT if view == "info" else _IMAGE_LIMIT
            status, mime, raw = await channel.post(_PATH + "read", body, time.monotonic() + 5, limit)
            if status == 200:
                if view == "info" and mime == "application/json":
                    info = json.loads(raw)
                    if _valid_info(info):
                        return ReadResourceContents(channel.encode(info).decode(), mime)
                elif view != "info" and mime == "image/png" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    return ReadResourceContents(raw, mime)
        except Exception:
            raise McpError(ErrorData(code=-32000, message="Preview unavailable")) from None
        if status not in (404, 410):
            raise McpError(ErrorData(code=-32000, message="Preview unavailable"))
    raise McpError(ErrorData(code=-32002, message="Preview expired"))
