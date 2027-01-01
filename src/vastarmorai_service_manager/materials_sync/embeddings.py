"""Incremental background indexing for local embeddings."""
from __future__ import annotations

import http.client
import logging
import sqlite3
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from inspect import signature
from itertools import islice
from pathlib import Path

from vastarmorai_mcp_materials import vector_store as store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.embedding_client import (
    observe_cancelled, observe_request, request_embeddings, text_batch_limit,
)

from ..request_gate import Writes
from . import vector_cache
from .embedding_capacity import EmbeddingCapacity, _Pause
from .repository import Repository

_LOG = logging.getLogger(__name__)
_BUSY_DELAYS = (1, 2, 4)  # Quarter-second cancellation checks before the normal five-second retry.

type Reporter = Callable[[str, int, int, str], None]
type Cancelled = Callable[[], bool]
type BatchRevision = Callable[[str | None], None] | None
type Parallelism = EmbeddingCapacity | Callable[[int], int] | Callable[[], int] | None


@contextmanager
def _pin(batch_revision: BatchRevision, revision: str) -> Iterator[None]:
    """Expose only the publication currently eligible for a supervised wave."""
    try:
        if batch_revision is not None:
            batch_revision(revision)
        yield
    finally:
        if batch_revision is not None:
            batch_revision(None)


def _width(parallelism: Parallelism, limit: int, *, image: bool = False) -> int:
    """Select a measured width for the actual number of usable inputs."""
    if not limit or parallelism is None:
        return min(1, limit)
    if isinstance(parallelism, EmbeddingCapacity):
        value = parallelism(limit, image=image)
    else:
        try:
            signature(parallelism).bind(limit)
        except TypeError:
            value = parallelism()
            if type(value) is int:
                value = min(limit, value)
        else:
            value = parallelism(limit)
    if type(value) is int and value == 0:
        raise _Pause
    return value if type(value) is int and 1 <= value <= limit else 1


def _wave(parallelism: Parallelism, count: int):
    return parallelism.wave(count) if isinstance(parallelism, EmbeddingCapacity) else nullcontext()


def _sending(parallelism: Parallelism, count: int):
    return parallelism.request(count) if isinstance(parallelism, EmbeddingCapacity) else nullcontext()


class InferenceFailed(RuntimeError):
    """The child must be retired before issuing another background request."""


def _background_timeout(settings: EmbeddingSettings, dispatched: int) -> float:
    """Share one deadline across a wave and reserve 50 ms for socket cleanup."""
    remaining = settings.background_timeout_seconds - 0.05 - (time.monotonic_ns() - dispatched) / 1_000_000_000
    if remaining <= 0:
        raise TimeoutError("后台嵌入请求已超过本批时限")
    return remaining


def _text_batch(settings, prompts, send, parallelism, cancelled, log, *, source="official"):
    """Use one bounded native array and one deadline for either document source."""
    dispatched = time.monotonic_ns()

    def trace(event: str) -> None:
        log.debug(f"materials-index {event} monotonic_ns=%d pid={settings.pid} batch={dispatched} "
                  f"kind=text count={len(prompts)} source={source}",
                  dispatched if event == "dispatch" else time.monotonic_ns())

    with _wave(parallelism, len(prompts)):
        trace("dispatch")
        try:
            with observe_cancelled(cancelled), observe_request(trace), _sending(parallelism, len(prompts)):
                rows = send(settings, prompts, timeout=_background_timeout(settings, dispatched))
            if len(rows) != len(prompts):
                raise ValueError("嵌入服务响应数量无效")
        except _Pause:
            trace("deferred")
            raise
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
            trace("interrupted")
            # A timeout does not prove the accelerator stopped. Its lifecycle
            # owner must revoke this identity and wait for process exit.
            raise InferenceFailed(f"嵌入请求失败 ({type(exc).__name__})") from exc
        trace("complete")
        return dispatched, rows


def _receipt(log: logging.Logger, pid: int, batch: int, revision: str, keys: list[str], *,
             source: str, request: int | None = None) -> None:
    """Correlate durable vector writes with inference without logging source data."""
    def fingerprint(value: str) -> str:
        return sha256(value.encode()).hexdigest()[:24]

    # Larger custom pools retain the full batch digest without unbounded log lines.
    digest = sha256("\n".join(keys).encode("ascii")).hexdigest()
    members = ",".join(map(fingerprint, keys)) if len(keys) <= 16 else "omitted"
    log.debug("materials-index-commit monotonic_ns=%d pid=%d batch=%d kind=%s count=%d source=%s "
              "revision=%s digest=%s keys=%s%s", time.monotonic_ns(), pid, batch,
              "text" if request is None else "image", len(keys), source, fingerprint(revision), digest, members,
              "" if request is None else f" request={request}")


@contextmanager
def _commit(repository: Repository, revision: str, writes: Writes, cancelled: Cancelled) -> Iterator[None]:
    # The maintenance gate covers disk writes only. No model call can delay a drain.
    with writes.condition:
        if writes.draining or writes.closed or writes.materials_busy or cancelled():
            raise _Pause
        writes.active += 1
    try:
        if repository.head().revision != revision:
            raise _Pause
        yield
    finally:
        with writes.condition:
            writes.active -= 1
            writes.condition.notify_all()


@dataclass
class _Cursor:
    """Keep one published manifest and its committed position across turns."""

    target: store.Manifest | None = None
    generation: str = ""
    pending: deque[str] = field(default_factory=deque)


def _refresh(repository: Repository, settings: EmbeddingSettings, cancelled: Cancelled, writes: Writes,
             report: Reporter, idle: Callable[[], bool], log: logging.Logger = _LOG, *,
             parallelism: Parallelism = None, cursor: _Cursor | None = None,
             batch_revision: BatchRevision = None) -> tuple[str, store.Stamp] | None:
    """With a shared cursor, yield to the other index after each committed batch."""
    one_batch = cursor is not None
    if cursor is None:
        cursor = _Cursor()
    path = store.cache_path(repository.path)
    if cursor.target is None or cursor.target.revision != repository.head().revision:
        source = repository.snapshot()
        target = store.manifest(source.head.revision, build_snapshot(source).documents, settings)
        with _commit(repository, target.revision, writes, cancelled):
            generation, completed = vector_cache.prepare(path, target)
        cursor.target, cursor.generation = target, generation
        cursor.pending = deque(key for key in target.prompts if key not in completed)
        report("building", len(completed), len(target.prompts), "")
    target, pending = cursor.target, cursor.pending
    revision = target.revision
    total = len(target.prompts)

    while pending:
        with _pin(batch_revision, revision):
            proposed = _width(parallelism, min(len(pending), text_batch_limit(settings)))
            if (not idle() or writes.draining or writes.closed or writes.materials_busy or cancelled()
                    or repository.head().revision != revision):
                raise _Pause
            # Probe latency can outlive a capacity sample. Peek at only the
            # final granted width and advance the cursor after SQLite commits.
            keys = list(islice(pending, _width(parallelism, proposed)))
            prompts = [target.prompts[key] for key in keys]
            batch, rows = _text_batch(settings, prompts, request_embeddings, parallelism, cancelled, log)
            with _commit(repository, revision, writes, cancelled):
                vector_cache.put_many(path, target, cursor.generation, zip(keys, rows, strict=True))
            _receipt(log, settings.pid, batch, revision, keys, source="official")
            for _ in keys:
                pending.popleft()
        report("building", total - len(pending), total, "")
        if pending and one_batch:
            return None
    if not idle():
        raise _Pause
    with _commit(repository, revision, writes, cancelled):
        stamp = vector_cache.finish(path, target, cursor.generation)
    if repository.head().revision != revision:
        raise _Pause
    return revision, stamp


def run_index(path: Path, settings: EmbeddingSettings, cancelled: Cancelled, writes: Writes,
              report: Reporter, idle: Callable[[], bool], *, log: logging.Logger = _LOG,
              monitor: Callable[[str], bool | None] | None = None, parallelism: Parallelism = None,
              readers_ready: Callable[[str], bool] | None = None,
              indexed_revision: Callable[[str], None] | None = None, batch_revision: BatchRevision = None) -> None:
    """One worker per supervisor. Model errors escape to its lifecycle owner."""
    repository = Repository(path)
    cache = store.cache_path(path)
    indexed = None
    token = ""
    handoff_end = 0
    cursor = _Cursor()
    contention = 0
    status, done, total = "waiting", 0, 0

    def progress(phase: str, count: int, size: int, reason: str) -> None:
        nonlocal status, done, total
        status, done, total = phase, count, size
        report(phase, count, size, reason)

    while not cancelled():
        ticks = 2
        try:
            if indexed is not None:
                try:
                    if (repository.head().revision, store.stamp(cache)) != indexed:
                        indexed = None
                except (OSError, ValueError):
                    indexed = None
                if indexed is None:
                    token = ""
                    progress("waiting", 0, 0, "资料或向量缓存已更改")
            if indexed is None:
                # A continuing turn already has a manifest. Its pinned dispatch
                # check below takes a fresh sample, so avoid probing twice.
                if writes.draining or writes.closed or writes.materials_busy or (status != "building" and not idle()):
                    raise _Pause
                indexed = _refresh(repository, settings, cancelled, writes, progress, idle, log,
                                   parallelism=parallelism, cursor=cursor, batch_revision=batch_revision)
                contention = 0
                if indexed is not None:
                    if readers_ready and monitor and cursor.target.prompts:
                        token = store.ready_token(indexed[0], cursor.target.model, indexed[1])
                        handoff_end = time.monotonic_ns() + 2_000_000_000
                    cursor = _Cursor()
                    # Bind readiness to the snapshot actually indexed, never to a new head.
                    if indexed_revision is not None:
                        indexed_revision(indexed[0])
                    progress("ready", total, total, "")
                if indexed is None or monitor is not None:
                    ticks = 0
            contention = 0
        except _Pause:
            contention = 0
            if status != "paused" and not cancelled():
                log.debug("materials-index suspended monotonic_ns=%d", time.monotonic_ns())
                progress("paused", done, total, "等待业务空闲或资料更新完成")
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
            indexed = None
            token = ""
            cursor = _Cursor()
            code = getattr(exc, "sqlite_errorcode", None)
            detail = getattr(exc, "sqlite_errorname", type(exc).__name__)
            # Either the publication or the separate vector file can be busy.
            # SQLite keeps the primary result in the low byte of extended codes.
            if (isinstance(exc, sqlite3.Error) and type(code) is int
                    and (code & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)):
                contention += 1
                if contention <= len(_BUSY_DELAYS):
                    ticks = _BUSY_DELAYS[contention - 1]
                    progress("waiting", 0, 0, "资料库或向量缓存暂时被占用，正在重试")
                else:
                    if contention == len(_BUSY_DELAYS) + 1:
                        log.warning("资料库或向量缓存持续被占用 (%s)", detail)
                    progress("unavailable", 0, 0, f"资料库或向量缓存持续被占用，稍后重试 ({detail})")
            else:
                if contention or status != "unavailable":
                    log.warning("资料向量缓存不可用 (%s)", detail)
                contention = 0
                progress("unavailable", done, total, f"请检查缓存文件归属、权限及磁盘空间 ({detail})")
        # Check the official revision before offering a turn to manual inputs.
        # When the whole official index is ready, allow its readers to catch
        # up once. A missing acknowledgement must not starve manual work.
        # A pause between the final input and finish() leaves no pending
        # prompts, but the official cache still has to be committed first.
        revision = indexed[0] if indexed else None
        if cursor.target and cursor.pending:
            revision = cursor.target.revision
        if monitor and revision and not cancelled():
            if token:
                loaded = readers_ready(token)
                if not loaded and time.monotonic_ns() < handoff_end:
                    time.sleep(.05)
                    continue
                log.debug("materials-index readers monotonic_ns=%d ready=%s index=%s",
                          time.monotonic_ns(), loaded, token)
                token = ""
            # Keep lifecycle failures outside the cache error handler.
            if monitor(revision):
                ticks = 0
        for _ in range(20 if status == "unavailable" else ticks):
            if cancelled():
                return
            time.sleep(0.25)
