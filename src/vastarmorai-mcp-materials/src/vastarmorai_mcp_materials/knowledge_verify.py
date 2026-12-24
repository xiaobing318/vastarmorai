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
from .terms import _normalise

VERIFY_PATH = "/vastarmorai/internal/knowledge/verify"
FACT_LIMIT = 32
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
    if not all(scope.matches(rows[i]) for i in indices):
        raise ValueError("图表核读条件与记录不一致")
    return [metrics.describe(rows[i]) for i in indices]


def verify(settings: MaterialSettings, revision: str, entry: dict, index: int, query: str,
           *, records: list[int] | None = None) -> list[str] | None:
    """Return only local approved facts. None preserves direct search on any outage."""
    if settings.database is None or not _peer:
        return None
    try:
        part = entry["fragments"][index]
        payload = {"revision": revision, "id": entry["id"], "index": index, "query": query,
                   "deadline": time.monotonic() + BUDGET}
        if records is None:
            facts = part["facts"]
        else:
            facts = record_facts(part, query, records)
            payload.update(records=records, stamp=entry["stamp"])
        if not facts:
            return None
        # Run on the originating MCP request's event loop and cancellation scope.
        reply = anyio.from_thread.run(_request, payload)
        return None if reply is None else [facts[i] for i in selection(reply, len(facts))]
    except (KeyError, IndexError, OSError, RuntimeError, ValueError, TypeError, httpx.HTTPError, RecursionError):
        return None
