"""Private embeddings requests to the supervised llama.cpp process."""
from __future__ import annotations

import http.client
import json
import socket
import time
from contextlib import closing, suppress
from threading import Timer

import psutil

from .config import EmbeddingSettings
from .retrieval import Vector, checked_vector


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Embedding request timed out")
    return remaining


def _check_owner(sock: socket.socket, settings: EmbeddingSettings, deadline: float) -> None:
    # The listener can be reassigned after startup. Match the accepted socket
    # before writing any private text, including on retries after a process exit.
    server, client = sock.getpeername(), sock.getsockname()
    try:
        owner = psutil.Process(settings.pid)
        if abs(owner.create_time() - settings.started) < 0.001:
            for _ in range(5):
                if any(
                    conn.status == psutil.CONN_ESTABLISHED and conn.laddr == server and conn.raddr == client
                    for conn in owner.net_connections("tcp4")
                ) and owner.is_running():
                    return
                time.sleep(min(0.01, _remaining(deadline)))
    except psutil.Error as exc:
        raise ConnectionError("Embedding process is unavailable") from exc
    raise ConnectionError("Embedding connection owner mismatch")


def request_embeddings(
    settings: EmbeddingSettings, prompts: list[str], *, timeout: float = 0.25,
) -> list[Vector]:
    """Bypass proxies, redirects and all ambient credentials for this local connection."""
    deadline = time.monotonic() + timeout
    payload = json.dumps({
        "model": "embeddinggemma-2", "input": prompts[0] if len(prompts) == 1 else prompts,
    }, ensure_ascii=False).encode()
    with closing(http.client.HTTPConnection("127.0.0.1", settings.port, timeout=timeout)) as conn:
        conn.connect()
        sock = conn.sock

        # Socket timeouts cover one operation. A peer trickling response headers
        # can otherwise keep the HTTP parser blocked beyond the total budget.
        def expire() -> None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        timer = Timer(_remaining(deadline), expire)
        timer.daemon = True
        timer.start()
        try:
            _check_owner(sock, settings, deadline)
            sock.settimeout(_remaining(deadline))
            conn.request("POST", "/v1/embeddings", body=payload, headers={"Content-Type": "application/json"})
            sock.settimeout(_remaining(deadline))
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ConnectionError("Embedding service did not return HTTP 200")
                data = bytearray()
                while not response.isclosed():
                    sock.settimeout(_remaining(deadline))
                    chunk = response.read1(16384)
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > 65536 * len(prompts):
                        raise ValueError("Oversized embedding response")
        except (OSError, http.client.HTTPException):
            _remaining(deadline)
            raise
        finally:
            timer.cancel()
    _remaining(deadline)
    rows = json.loads(data)["data"]
    if not isinstance(rows, list) or len(rows) != len(prompts):
        raise ValueError("Incomplete embedding response")
    vectors = [checked_vector(row["embedding"]) for row in rows]
    _remaining(deadline)
    return vectors
