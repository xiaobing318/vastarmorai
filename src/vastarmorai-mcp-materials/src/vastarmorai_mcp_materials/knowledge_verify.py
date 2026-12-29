"""Ask this MCP process's supervisor to select facts from one active original."""
from __future__ import annotations

import asyncio
import json
import os
import time

import anyio
import httpx
import psutil

from . import knowledge_metrics as metrics
from .config import MaterialSettings
from .database import pair_stamp
from .evidence_projection import digest
from .fragment_scope import searchable
from .query import _query_tokens
from .terms import _normalise

VERIFY_PATH = "/vastarmorai/internal/knowledge/verify"
FACT_LIMIT = 32
FACT_CHARACTER_LIMIT = FACT_LIMIT * 600
BUDGET = 15.0
_peer: dict = {}


def owns_connection(identity: dict, local: tuple, remote: tuple) -> bool:
    """Both peers verify the established connection, including process birth time."""
    try:
        process = psutil.Process(identity["pid"])
        return (abs(process.create_time() - identity["createTime"]) < 0.001
                and any(connection.status == psutil.CONN_ESTABLISHED
                        and connection.laddr == local and connection.raddr == remote
                        for connection in process.net_connections("tcp4"))
                and process.is_running())
    except (OSError, psutil.Error):
        return False


def selection(value: object, count: int) -> list[int]:
    """Reject an entire malformed response. Never pass through generated prose."""
    if (not isinstance(value, dict) or set(value) != {"selected"}
            or not isinstance(value["selected"], list) or len(value["selected"]) > FACT_LIMIT
            or any(type(index) is not int or not 0 <= index < min(count, FACT_LIMIT)
                   for index in value["selected"])):
        raise ValueError("原件核读返回了无效的事实编号")
    return list(dict.fromkeys(value["selected"]))


def initialize() -> None:
    """Consume the private descriptor once before the MCP server accepts calls."""
    _peer.clear()
    try:
        value = json.loads(os.environ.pop("VASTARMORAI_KNOWLEDGE_PEER", "{}"))
        if (isinstance(value, dict) and type(value["port"]) is int and 0 < value["port"] < 65536
                and type(value["pid"]) is int and value["pid"] > 0 and type(value["createTime"]) is float
                and isinstance(value["key"], str) and len(value["key"]) == 64 and isinstance(value["name"], str)):
            _peer.update(value)
    except (KeyError, ValueError, RecursionError):
        pass  # Older launchers need only the database to provide direct retrieval.


def configured() -> bool:
    """Only a supervisor-launched reader receives a private descriptor."""
    return bool(_peer)


async def post(path: str, body: bytes, deadline: float, limit: int) -> tuple[int, str, bytes]:
    """Use a fresh, authenticated loopback connection for each bounded request."""
    peer = _peer
    if not peer or time.monotonic() >= deadline:
        raise ConnectionError("资料通道不可用")
    address = ("127.0.0.1", peer["port"])
    origin = f"http://127.0.0.1:{peer['port']}"

    async def check(event: str, info: dict) -> None:
        if event != "connection.connect_tcp.complete":
            return
        # Verify the supervisor before sending either the run key or the question.
        stream = info["return_value"]
        try:
            local = stream.get_extra_info("client_addr")
            remote = stream.get_extra_info("server_addr")
            if local and remote and remote[:2] == address:
                # The handshake may complete just before the supervisor accepts
                # the socket. Wait for ownership without sending any HTTP bytes.
                for attempt in range(3):
                    if attempt:
                        await asyncio.sleep(.01)
                    if await asyncio.to_thread(owns_connection, peer, address, local[:2]):
                        return
            raise ConnectionError("核读通道已失效")
        except BaseException:
            await stream.aclose()
            raise

    headers = {"origin": origin, "authorization": "Bearer " + peer["key"], "content-type": "application/json",
               "x-materials-reader": peer["name"], "accept-encoding": "identity"}
    async with asyncio.timeout(deadline - time.monotonic()):
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=BUDGET) as client:
            async with client.stream("POST", origin + path, headers=headers,
                                     content=body, extensions={"trace": check}) as reply:
                if reply.status_code != 200:
                    return reply.status_code, "", b""
                raw = bytearray()
                async for part in reply.aiter_raw():
                    if len(raw) + len(part) > limit:
                        raise ValueError("资料响应过大")
                    raw.extend(part)
                mime = reply.headers.get("content-type", "").partition(";")[0].strip().lower()
                return 200, mime, bytes(raw)


def encode(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


async def _request(payload: dict) -> dict | None:
    status, _, raw = await post(VERIFY_PATH, encode(payload), payload["deadline"], 1024)
    return json.loads(raw) if status == 200 else None


def record_facts(part: dict, query: str, indices: list[int]) -> list[str]:
    """Restrict both ends to the same numbered subset of this fragment's measurements."""
    rows = part["records"]
    if (not isinstance(indices, list) or not 0 < len(indices) <= FACT_LIMIT
            or any(type(i) is not int or not 0 <= i < len(rows) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("图表核读候选编号无效")
    scope = metrics.conditions(_normalise(query))
    selected = metrics.record_filter(query)
    if not all(scope.matches(rows[i]) and selected(rows[i]) for i in indices):
        raise ValueError("图表核读条件与记录不一致")
    return [metrics.describe(rows[i]) for i in indices]


def mapped(part: dict, refs: list[dict], *, chart: bool) -> list[int]:
    """Translate immutable source numbers to current positions only after checking all digests."""
    rows = part["records" if chart else "facts"]
    expected = part["recordRefs" if chart else "factRefs"]
    offsets = {ref["index"]: i for i, ref in enumerate(expected)}
    if (not isinstance(refs, list) or not 0 < len(refs) <= FACT_LIMIT
            or not len(offsets) == len(expected) == len(rows)):
        raise ValueError("原件核读编号无效")
    result = []
    for ref in refs:
        if (not isinstance(ref, dict) or type(ref.get("index")) is not int
                or type(ref.get("row", 0)) is not int or ref["index"] not in offsets):
            raise ValueError("核读证据未获准")
        i = offsets[ref["index"]]
        if i in result or ref != expected[i] or digest(rows[i]) != ref["digest"]:
            raise ValueError("核读证据编号或摘要不匹配")
        result.append(i)
    return result


def _bounded_facts(rows: list[str], query: str, indices: list[int] | None) -> list[int]:
    """Keep explicit matches near the end of long tables within the single-request budget."""
    if indices is None:
        indices = list(range(len(rows)))
    if (not isinstance(indices, list) or not 0 < len(indices) <= len(rows)
            or any(type(i) is not int or not 0 <= i < len(rows) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("原件核读候选编号无效")
    if len(indices) <= FACT_LIMIT and sum(len(rows[i]) for i in indices) <= FACT_CHARACTER_LIMIT:
        return indices
    tokens = _query_tokens(_normalise(query))

    def relevance(i: int) -> int:
        return len(tokens & _query_tokens(_normalise(rows[i])))

    remaining = FACT_CHARACTER_LIMIT
    chosen = []
    for i in sorted(indices, key=relevance, reverse=True):
        if len(rows[i]) <= remaining:
            chosen.append(i)
            remaining -= len(rows[i])
            if len(chosen) == FACT_LIMIT:
                break
    return chosen


def verify(settings: MaterialSettings, revision: str, entry: dict, index: int, query: str,
           *, facts: list[int] | None = None, records: list[int] | None = None) -> list[str] | None:
    """Return only local approved facts. None preserves direct search on any outage."""
    if settings.database is None or not _peer:
        return None
    try:
        if (not searchable(entry) or type(index) is not int or index < 0
                or entry["stamp"] != pair_stamp(entry)):
            return None
        part = entry["fragments"][index]
        payload = {"revision": revision, "id": entry["id"], "index": index, "query": query,
                   "deadline": time.monotonic() + BUDGET, "stamp": entry["stamp"]}
        if records is None:
            indices = _bounded_facts(part["facts"], query, facts)
            refs = [part["factRefs"][i] for i in indices]
            if mapped(part, refs, chart=False) != indices:
                return None
            candidates = [part["facts"][i] for i in indices]
            payload["facts"] = refs
        else:
            if facts is not None:
                return None
            candidates = record_facts(part, query, records)
            refs = [part["recordRefs"][i] for i in records]
            if mapped(part, refs, chart=True) != records:
                return None
            payload["records"] = refs
        # Run on the originating MCP request's event loop and cancellation scope.
        reply = anyio.from_thread.run(_request, payload)
        return None if reply is None else [candidates[i] for i in selection(reply, len(candidates))]
    except (KeyError, IndexError, OSError, RuntimeError, ValueError, TypeError, httpx.HTTPError, RecursionError):
        return None
