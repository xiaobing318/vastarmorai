"""Incremental background indexing for local embeddings."""
from __future__ import annotations

import http.client
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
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
type Parallelism = EmbeddingCapacity | Callable[[int], int] | Callable[[], int] | None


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
        return rows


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


def _refresh(repository: Repository, settings: EmbeddingSettings, cancelled: Cancelled, writes: Writes,
             report: Reporter, idle: Callable[[], bool], log: logging.Logger = _LOG, *,
             parallelism: Parallelism = None) -> tuple[str, store.Stamp]:
    source = repository.snapshot()
    revision = source.head.revision
    target = store.manifest(revision, build_snapshot(source).documents, settings)
    path = store.cache_path(repository.path)
    with _commit(repository, revision, writes, cancelled):
        generation, completed = vector_cache.prepare(path, target)
    total = len(target.prompts)
    report("building", len(completed), total, "")
    pending = (key for key in target.prompts if key not in completed)

    while len(completed) < total:
        if cancelled() or repository.head().revision != revision:
            raise _Pause
        remaining = min(total - len(completed), text_batch_limit(settings))
        proposed = _width(parallelism, remaining)
        if not idle() or writes.draining or writes.closed or writes.materials_busy or cancelled():
            raise _Pause
        # Activity probes can outlive a capacity sample. Advance the iterator
        # only after the final width check so a downgrade cannot skip keys.
        keys = list(islice(pending, _width(parallelism, proposed)))
        prompts = [target.prompts[key] for key in keys]
        rows = _text_batch(settings, prompts, request_embeddings, parallelism, cancelled, log)
        for key, vector in zip(keys, rows, strict=True):
            with _commit(repository, revision, writes, cancelled):
                vector_cache.put(path, target, generation, key, vector)
            completed.add(key)
        report("building", len(completed), total, "")
    if not idle():
        raise _Pause
    with _commit(repository, revision, writes, cancelled):
        stamp = vector_cache.finish(path, target, generation)
    if repository.head().revision != revision:
        raise _Pause
    return revision, stamp


def run_index(path: Path, settings: EmbeddingSettings, cancelled: Cancelled, writes: Writes,
              report: Reporter, idle: Callable[[], bool], *, log: logging.Logger = _LOG,
              monitor: Callable[[], None] | None = None, parallelism: Parallelism = None,
              indexed_revision: Callable[[str], None] | None = None) -> None:
    """One worker per supervisor. Model errors escape to its lifecycle owner."""
    repository = Repository(path)
    cache = store.cache_path(path)
    indexed = None
    contention = 0
    status, done, total = "waiting", 0, 0

    def progress(phase: str, count: int, size: int, reason: str) -> None:
        nonlocal status, done, total
        status, done, total = phase, count, size
        report(phase, count, size, reason)

    while not cancelled():
        ticks = 2
        if monitor is not None and status != "waiting":
            monitor()
        try:
            if indexed is not None:
                try:
                    if (repository.head().revision, store.stamp(cache)) != indexed:
                        indexed = None
                except (OSError, ValueError):
                    indexed = None
                if indexed is None:
                    progress("waiting", 0, 0, "资料或向量缓存已更改")
            if indexed is None:
                if writes.draining or writes.closed or writes.materials_busy or not idle():
                    raise _Pause
                indexed = _refresh(repository, settings, cancelled, writes, progress, idle, log,
                                   parallelism=parallelism)
                # The repository can switch again before the next polling cycle.
                # Bind readiness to the snapshot actually indexed, never to a new head.
                if indexed_revision is not None:
                    indexed_revision(indexed[0])
                progress("ready", total, total, "")
            contention = 0
        except _Pause:
            contention = 0
            if status != "paused" and not cancelled():
                log.debug("materials-index suspended monotonic_ns=%d", time.monotonic_ns())
                progress("paused", done, total, "等待业务空闲或资料更新完成")
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
            indexed = None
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
        for _ in range(20 if status == "unavailable" else ticks):
            if cancelled():
                return
            time.sleep(0.25)
