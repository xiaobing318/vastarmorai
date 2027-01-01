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
import zlib
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import closing, suppress
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlencode

import psutil
from vastarmorai_mcp_runtime.paths import checked_path

from .config import MAX_DIMENSIONS, SPECIAL_TOKEN_RESERVE, EmbeddingSettings
from .retrieval import Vector, checked_vector, document_frame, document_prompts, query_prompt

_MAX_RESPONSE = 4 * 1024 * 1024
_MAX_OBSERVATION = 256 * 1024
_REQUEST_OBSERVER: ContextVar[Callable[[str], None] | None] = ContextVar("embedding_request_observer", default=None)
_MONITOR: ContextVar[Callable[[str], None] | None] = ContextVar("embedding_monitor", default=None)
_ADMISSION: ContextVar[Callable[[], None] | None] = ContextVar("embedding_admission", default=None)
_CANCELLED: ContextVar[Callable[[], bool] | None] = ContextVar("embedding_cancelled", default=None)


class InvalidImage(ValueError):
    """The local view failed validation before any request was sent."""


class GenerationChanged(ConnectionError):
    """A failed identity check invalidates the embedding attempt, including any busy grant."""


class EmbeddingHTTPError(ValueError):
    """Keep the numeric status without retaining any private response body."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"嵌入服务返回 HTTP {status}")


def observe_request(callback: Callable[[str], None]):
    """Scope transport timestamps to one worker without exposing request content."""
    return _REQUEST_OBSERVER.set(callback)


def observe_monitor(callback: Callable[[str], None]):
    """Keep slot and metric timestamps out of inference demand accounting."""
    return _MONITOR.set(callback)


def observe_admission(check: Callable[[], None]):
    """Check the background grant after connection setup, before writing the request."""
    return _ADMISSION.set(check)


def observe_cancelled(check: Callable[[], bool]):
    """Bind the supervisor's shutdown signal to this background worker's requests."""
    return _CANCELLED.set(check)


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


def check_generation(settings: EmbeddingSettings) -> None:
    """Reject a stale descriptor even when the router survived worker replacement."""
    if settings.worker_pid is None:
        return
    try:
        router = psutil.Process(settings.pid)
        worker = psutil.Process(settings.worker_pid)
        if (abs(router.create_time() - settings.started) < 0.001
                and abs(worker.create_time() - settings.worker_started) < 0.001
                and worker.ppid() == settings.pid and worker.status() != psutil.STATUS_ZOMBIE):
            return
    except (psutil.Error, OverflowError) as exc:
        raise GenerationChanged("嵌入进程不可用") from exc
    raise GenerationChanged("嵌入进程已更换")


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
             deadline: float, limit: int, *, response_type: type = dict) -> dict | list | str:
    """Bypass proxies, redirects and all ambient credentials for this local connection."""
    cancelled = _CANCELLED.get()
    if cancelled and cancelled():
        raise CancelledError
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    with closing(http.client.HTTPConnection("127.0.0.1", settings.port, timeout=min(1, _remaining(deadline)))) as conn:
        conn.connect()
        sock = conn.sock

        # Socket timeouts cover one operation. A peer trickling response headers
        # can otherwise keep the HTTP parser blocked beyond the total budget.
        finished = Event()
        interrupted = Event()

        def expire() -> None:
            while (remaining := deadline - time.monotonic()) > 0:
                if cancelled and cancelled():
                    interrupted.set()
                    break
                if finished.wait(min(remaining, 0.1) if cancelled else remaining):
                    return
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        Thread(target=expire, daemon=True).start()
        try:
            _check_owner(sock, settings, deadline)
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + _api_key(settings)}
            if cancelled and cancelled():
                raise CancelledError
            inference = path == "/v1/embeddings"
            if inference:
                check_generation(settings)
                if check := _ADMISSION.get():
                    check()
            sock.settimeout(_remaining(deadline))
            conn.request(method, path, body=body, headers=headers)
            observer = (_REQUEST_OBSERVER if inference else _MONITOR).get()
            if observer:
                observer("sent")
            sock.settimeout(_remaining(deadline))
            with conn.getresponse() as response:
                if observer:
                    observer("headers")
                if not 200 <= response.status < 300:
                    raise EmbeddingHTTPError(response.status)
                if response_type is not dict and (
                        response.status != 200
                        or response.getheader("Content-Encoding", "identity").lower() != "identity"):
                    raise ValueError("嵌入监控响应无效")
                if response.length is not None and response.length > limit:
                    raise ValueError("嵌入服务响应过大")
                data = bytearray()
                while not response.isclosed():
                    sock.settimeout(_remaining(deadline))
                    chunk = response.read1(min(16384, limit + 1 - len(data)))
                    if not chunk:
                        break
                    if observer and response_type is list and not data:
                        observer("body")
                    data.extend(chunk)
                    if len(data) > limit:
                        raise ValueError("嵌入服务响应过大")
                _remaining(deadline)
                if response.length:
                    raise http.client.IncompleteRead(b"", response.length)
        except (OSError, http.client.HTTPException, ValueError):
            if interrupted.is_set():
                raise CancelledError from None
            _remaining(deadline)
            raise
        finally:
            finished.set()
        if interrupted.is_set():
            raise CancelledError
    _remaining(deadline)
    if response_type is str:
        result = data.decode("utf-8")
    else:
        result = json.loads(data) if data else {}
    if not isinstance(result, response_type):
        raise ValueError("嵌入服务响应格式无效")
    _remaining(deadline)
    return result


def request_slots(settings: EmbeddingSettings, *, timeout: float = 0.25) -> list:
    """Read the resident model's slots without triggering a model load."""
    path = "/slots?" + urlencode({"model": settings.model, "autoload": "false"})
    return _request(settings, "GET", path, None, time.monotonic() + min(1, timeout), _MAX_OBSERVATION,
                    response_type=list)


def request_metrics(settings: EmbeddingSettings, *, timeout: float = 1.0) -> str:
    """Return the resident worker's Prometheus counters through the same verified socket."""
    path = "/metrics?" + urlencode({"model": settings.model, "autoload": "false"})
    return _request(settings, "GET", path, None, time.monotonic() + min(1, timeout), _MAX_OBSERVATION,
                    response_type=str)


def resident_pressure(settings: EmbeddingSettings, deadline: float) -> tuple[int, int]:
    """Read native processing and deferred counts between generation checks."""
    if settings.worker_pid is None or settings.parallel is None:
        raise ValueError("未知嵌入模型进程或容量")
    _remaining(deadline)
    check_generation(settings)
    try:
        listeners = psutil.Process(settings.worker_pid).net_connections("tcp4")
    except psutil.Error as exc:
        raise ConnectionError("无法确认嵌入模型端口") from exc
    if not any(conn.status == psutil.CONN_LISTEN and conn.laddr == ("127.0.0.1", settings.worker_port)
               for conn in listeners):
        raise ValueError("无法确认嵌入模型端口")
    metrics = request_metrics(settings, timeout=_remaining(deadline))
    counts = {}
    names = ("llamacpp:requests_processing", "llamacpp:requests_deferred")
    for line in metrics.splitlines():
        fields = line.split()
        if not fields or fields[0] not in names:
            continue
        if (len(fields) != 2 or fields[0] in counts or not re.fullmatch(r"[0-9]{1,10}(?:\.0+)?", fields[1])):
            raise ValueError("嵌入模型负载指标无效")
        counts[fields[0]] = int(fields[1].partition(".")[0])
    if len(counts) != 2 or counts[names[0]] > settings.parallel:
        raise ValueError("嵌入模型负载指标不完整或超出容量")
    check_generation(settings)
    _remaining(deadline)
    return counts[names[0]], counts[names[1]]


def resident_busy(settings: EmbeddingSettings, deadline: float) -> bool:
    return any(resident_pressure(settings, deadline))


def router_request(settings: EmbeddingSettings, method: str, path: str, payload: dict | None = None,
                   *, timeout: float = 0.5) -> dict:
    return _request(settings, method, path, payload, time.monotonic() + timeout, _MAX_RESPONSE)


def request_embeddings(
    settings: EmbeddingSettings, prompts: list[str], *, timeout: float = 0.25,
) -> list[Vector]:
    deadline = time.monotonic() + timeout
    return _embeddings(settings, text_payload(settings, prompts), len(prompts), deadline)


def text_payload(settings: EmbeddingSettings, prompts: list[str]) -> dict:
    if len(prompts) > text_batch_limit(settings):
        raise ValueError("嵌入输入数量超过槽位或响应预算")
    if not prompts or any(not isinstance(prompt, str) or not prompt
                          or len(prompt.encode()) > settings.input_bytes for prompt in prompts):
        raise ValueError("嵌入输入为空或超过字节预算")
    return {"model": settings.model, "input": prompts[0] if len(prompts) == 1 else prompts}


# This is a derived view, never an original or a remote URL. The JSON text
# prompt limit is unrelated to the size of a Base64-encoded image.
IMAGE_EDGE = 768
IMAGE_BYTES = 3 * 1024 * 1024


def request_image(settings: EmbeddingSettings, png: bytes, *, timeout: float | None = None) -> Vector:
    """Submit one bounded PNG through llama.cpp's multimodal input.content API."""
    deadline = time.monotonic() + (settings.background_timeout_seconds if timeout is None else timeout)
    return _embeddings(settings, image_payload(settings, png), 1, deadline)[0]


def can_batch_images(settings: EmbeddingSettings, images: list[bytes]) -> bool:
    # Bound the aggregate encoded body by the same PNG allowance as one large view.
    return bool(settings.vision and settings.parallel and settings.dimensions
                and 1 < len(images) <= text_batch_limit(settings)
                and sum(map(len, images)) <= IMAGE_BYTES)


def request_images(settings: EmbeddingSettings, images: list[bytes], *, timeout: float) -> list[Vector]:
    """One native task per image. Keep each image's own prompt and output index."""
    deadline = time.monotonic() + timeout
    if not can_batch_images(settings, images):
        raise InvalidImage("图像批次超过槽位、请求或响应预算")
    inputs = [image_payload(settings, png)["input"] for png in images]
    return _embeddings(settings, {"model": settings.model, "input": inputs}, len(images), deadline)


def image_payload(settings: EmbeddingSettings, png: bytes) -> dict:
    if (not isinstance(png, bytes) or not 33 <= len(png) <= IMAGE_BYTES
            or not png.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            or not all(0 < edge <= IMAGE_EDGE for edge in struct.unpack_from(">II", png, 16))):
        raise InvalidImage("图像嵌入需要受控尺寸的 PNG 视图")
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    before, _, after = settings.image_template.partition("{image}")
    content = []
    if before:
        content.append({"type": "text", "text": before})
    content.append({"type": "image_url", "image_url": {"url": url}})
    if after:
        content.append({"type": "text", "text": after})
    return {"model": settings.model, "input": {"content": content}}


def _row_bytes(settings: EmbeddingSettings) -> int:
    # Allow decimal exponents and JSON framing even for chunked replies.
    return 4096 + 32 * (settings.dimensions or MAX_DIMENSIONS)


def text_batch_limit(settings: EmbeddingSettings) -> int:
    """Keep a background batch small and within the response budget."""
    return min(settings.parallel or 8, _MAX_RESPONSE // _row_bytes(settings))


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


def _warmup_png() -> bytes:
    """A full-size solid RGB test view without a GUI or access to user material."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", IMAGE_EDGE, IMAGE_EDGE, 8, 2, 0, 0, 0)
    row = b"\0" + b"\x33\x44\x55" * IMAGE_EDGE
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(row * IMAGE_EDGE)) + chunk(b"IEND", b""))


def probe_embeddings(settings: EmbeddingSettings, *, timeout: float | None = None,
                     warmup: bool = False, before_warmup: Callable[[], None] | None = None) -> EmbeddingSettings:
    """Probe context and width, optionally warming up each indexing workload with its own budget."""
    budget = settings.background_timeout_seconds if timeout is None else timeout
    deadline = time.monotonic() + budget
    # The router's unqualified /props has a dummy n_ctx. The selected worker's
    # value already accounts for parallel slots and the model's training limit.
    path = "/props?" + urlencode({"model": settings.model})
    props = router_request(settings, "GET", path, timeout=_remaining(deadline))
    if settings.parallel is not None:
        count = props.get("total_slots")
        if type(count) is not int or count != settings.parallel:
            raise ValueError("嵌入服务实际槽数与配置不符")
    defaults = props.get("default_generation_settings", {})
    if not isinstance(defaults, dict):
        raise ValueError("嵌入服务上下文设置无效")
    if "n_ctx" in defaults:
        context = defaults["n_ctx"]
        if type(context) is not int or context <= SPECIAL_TOKEN_RESERVE:
            raise ValueError("嵌入服务上下文大小无效")
        settings = replace(settings, input_bytes=min(settings.input_bytes, context - SPECIAL_TOKEN_RESERVE),
                           query_batch_tokens=min(settings.query_batch_tokens, context)
                           if settings.query_batch_tokens else None)

    query = query_prompt("问", settings)
    if warmup and before_warmup:
        before_warmup()
        deadline = time.monotonic() + budget
    vector, = request_embeddings(settings, [query], timeout=_remaining(deadline))
    modalities = props.get("modalities")
    visual = isinstance(modalities, dict) and modalities.get("vision") is True
    detected = replace(settings, dimensions=len(vector), vision=visual)
    if warmup:
        prefix, suffix, size = document_frame("", detected)
        sample = "资料库检索示例".encode()
        body = (sample * (size // len(sample) + 1))[:size].decode(errors="ignore")
        if before_warmup:
            before_warmup()
        request_embeddings(detected, [prefix + body + suffix], timeout=budget)
        if visual:
            image = _warmup_png()
            if before_warmup:
                before_warmup()
            request_image(detected, image, timeout=budget)
    else:
        document = next(document_prompts("", "答", detected))
        request_embeddings(detected, [document], timeout=_remaining(deadline))
        _remaining(deadline)
    return detected
