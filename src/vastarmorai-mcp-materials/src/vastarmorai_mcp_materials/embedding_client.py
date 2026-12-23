"""Private embeddings requests to the supervised llama.cpp process."""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import stat
import struct
import time
from collections.abc import Callable
from contextlib import closing, suppress
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import Timer
from urllib.parse import urlencode

import psutil
from vastarmorai_mcp_runtime.paths import checked_path

from .config import MAX_DIMENSIONS, SPECIAL_TOKEN_RESERVE, EmbeddingSettings
from .retrieval import Vector, checked_vector, document_prompts, query_prompt

_MAX_RESPONSE = 4 * 1024 * 1024
_IMAGE_OBSERVER: ContextVar[Callable[[str], None] | None] = ContextVar("embedding_image_observer", default=None)


def observe_image(callback: Callable[[str], None]):
    """Scope transport timestamps to one worker without exposing request content."""
    return _IMAGE_OBSERVER.set(callback)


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


def _api_key(settings: EmbeddingSettings) -> str:
    path = checked_path(Path(settings.api_key_file))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not os.path.samestat(info, checked_path(path).lstat())
                or os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077)):
            raise ValueError("嵌入服务密钥文件权限或归属无效")
        raw = stream.read(67)
    if not re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", raw):
        raise ValueError("嵌入服务密钥文件无效")
    return raw[:64].decode("ascii")


def _request(settings: EmbeddingSettings, method: str, path: str, payload: dict | None,
             deadline: float, limit: int, *, slots: bool = False) -> dict | list:
    """Bypass proxies, redirects and all ambient credentials for this local connection."""
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    with closing(http.client.HTTPConnection("127.0.0.1", settings.port, timeout=_remaining(deadline))) as conn:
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
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + _api_key(settings)}
            sock.settimeout(_remaining(deadline))
            conn.request(method, path, body=body, headers=headers)
            observer = _IMAGE_OBSERVER.get()
            if observer:
                observer("sent")
            sock.settimeout(_remaining(deadline))
            with conn.getresponse() as response:
                if observer:
                    observer("headers")
                if not 200 <= response.status < 300:
                    raise ValueError(f"嵌入服务返回 HTTP {response.status}")
                if response.length is not None and response.length > limit:
                    raise ValueError("嵌入服务响应过大")
                data = bytearray()
                while not response.isclosed():
                    sock.settimeout(_remaining(deadline))
                    chunk = response.read1(min(16384, limit + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > limit:
                        raise ValueError("嵌入服务响应过大")
                _remaining(deadline)
                if response.length:
                    raise ValueError("嵌入服务响应不完整")
        except (OSError, http.client.HTTPException):
            _remaining(deadline)
            raise
        finally:
            timer.cancel()
    _remaining(deadline)
    result = json.loads(data) if data else {}
    if not isinstance(result, list if slots else dict):
        raise ValueError("嵌入服务响应格式无效")
    _remaining(deadline)
    return result


def request_slots(settings: EmbeddingSettings, *, timeout: float = 0.25) -> list:
    """Read the resident model's slots without triggering a model load."""
    path = "/slots?" + urlencode({"model": settings.model, "autoload": "false"})
    return _request(settings, "GET", path, None, time.monotonic() + timeout, _MAX_RESPONSE, slots=True)


def router_request(settings: EmbeddingSettings, method: str, path: str, payload: dict | None = None,
                   *, timeout: float = 0.5) -> dict:
    return _request(settings, method, path, payload, time.monotonic() + timeout, _MAX_RESPONSE)


def request_embeddings(
    settings: EmbeddingSettings, prompts: list[str], *, timeout: float = 0.25,
) -> list[Vector]:
    deadline = time.monotonic() + timeout
    if not prompts or any(not isinstance(prompt, str) or not prompt
                          or len(prompt.encode()) > settings.input_bytes for prompt in prompts):
        raise ValueError("嵌入输入为空或超过字节预算")
    payload = {"model": settings.model, "input": prompts[0] if len(prompts) == 1 else prompts}
    return _embeddings(settings, payload, len(prompts), deadline)


# This is a derived view, never an original or a remote URL. The JSON text
# prompt limit is unrelated to the size of a Base64-encoded image.
IMAGE_EDGE = 768
IMAGE_BYTES = 3 * 1024 * 1024


def request_image(settings: EmbeddingSettings, png: bytes, *, timeout: float = 2) -> Vector:
    """Submit one bounded PNG through llama.cpp's multimodal input.content API."""
    deadline = time.monotonic() + timeout
    if (not isinstance(png, bytes) or not 33 <= len(png) <= IMAGE_BYTES
            or not png.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            or not all(0 < edge <= IMAGE_EDGE for edge in struct.unpack_from(">II", png, 16))):
        raise ValueError("图像嵌入需要受控尺寸的 PNG 视图")
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": url}}]
    payload = {"model": settings.model, "input": {"content": content}}
    return _embeddings(settings, payload, 1, deadline)[0]


def _row_bytes(settings: EmbeddingSettings) -> int:
    # Allow decimal exponents and JSON framing even for chunked replies.
    return 4096 + 32 * (settings.dimensions or MAX_DIMENSIONS)


def text_batch_limit(settings: EmbeddingSettings) -> int:
    """Keep a background batch small and within the response budget."""
    return min(8, _MAX_RESPONSE // _row_bytes(settings))


def _embeddings(settings: EmbeddingSettings, payload: dict, count: int, deadline: float) -> list[Vector]:
    limit = min(_MAX_RESPONSE, _row_bytes(settings) * count)
    result = _request(settings, "POST", "/v1/embeddings", payload, deadline, limit)
    if result.get("model", settings.model) != settings.model:
        raise ValueError("嵌入服务返回的模型不匹配")
    rows = result.get("data")
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("嵌入服务响应数量无效")
    vectors = []
    dimensions = settings.dimensions
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or not isinstance(row.get("embedding"), list)
                or count > 1 and "index" not in row
                or type(row.get("index", index)) is not int or row.get("index", index) != index):
            raise ValueError("嵌入服务响应行无效")
        vector = checked_vector(row["embedding"], dimensions)
        dimensions = len(vector)
        vectors.append(vector)
        _remaining(deadline)
    return vectors


def probe_embeddings(settings: EmbeddingSettings, *, timeout: float = 2.0) -> EmbeddingSettings:
    """Probe the effective per-slot context and both prompt types under one deadline."""
    deadline = time.monotonic() + timeout
    # The router's unqualified /props has a dummy n_ctx. The selected worker's
    # value already accounts for parallel slots and the model's training limit.
    path = "/props?" + urlencode({"model": settings.model})
    props = router_request(settings, "GET", path, timeout=_remaining(deadline))
    defaults = props.get("default_generation_settings", {})
    if not isinstance(defaults, dict):
        raise ValueError("嵌入服务上下文设置无效")
    if "n_ctx" in defaults:
        context = defaults["n_ctx"]
        if type(context) is not int or context <= SPECIAL_TOKEN_RESERVE:
            raise ValueError("嵌入服务上下文大小无效")
        settings = replace(settings, input_bytes=min(settings.input_bytes, context - SPECIAL_TOKEN_RESERVE))

    query = query_prompt("问", settings)
    document = next(document_prompts("", "答", settings))
    vector, = request_embeddings(settings, [query], timeout=_remaining(deadline))
    modalities = props.get("modalities")
    visual = isinstance(modalities, dict) and modalities.get("vision") is True
    detected = replace(settings, dimensions=len(vector), vision=visual)
    request_embeddings(detected, [document], timeout=_remaining(deadline))
    _remaining(deadline)
    return detected
