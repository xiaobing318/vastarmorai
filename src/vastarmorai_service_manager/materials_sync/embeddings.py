"""Incremental background indexing for local embeddings."""
from __future__ import annotations

import http.client
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from vastarmorai_mcp_materials import vector_store as store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.embedding_client import request_embeddings

from ..request_gate import Writes
from . import vector_cache
from .repository import Repository

_LOG = logging.getLogger(__name__)

type Reporter = Callable[[str, int, int, str], None]
type Cancelled = Callable[[], bool]


class _Pause(Exception):
    """The foreground, a new publication, or shutdown takes priority."""


class InferenceFailed(RuntimeError):
    """The child must be retired before issuing another background request."""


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
             report: Reporter, idle: Callable[[], bool], log: logging.Logger = _LOG) -> tuple[str, store.Stamp]:
    source = repository.snapshot()
    revision = source.head.revision
    target = store.manifest(revision, build_snapshot(source).documents, settings)
    path = store.cache_path(repository.path)
    with _commit(repository, revision, writes, cancelled):
        generation, completed = vector_cache.prepare(path, target)
    total = len(target.prompts)
    report("building", len(completed), total, "")
    for key, text in target.prompts.items():
        if key in completed:
            continue
        if (cancelled() or repository.head().revision != revision or not idle()
                or writes.draining or writes.closed or writes.materials_busy or cancelled()):
            raise _Pause
        dispatched = time.monotonic_ns()
        log.debug("materials-index dispatch monotonic_ns=%d", dispatched)
        try:
            # The two-second limit includes waking the timer and closing the
            # socket. Leave 25 ms for those steps, including diagnostic output.
            remaining = 1.975 - (time.monotonic_ns() - dispatched) / 1_000_000_000
            if remaining <= 0:
                raise _Pause
            vector, = request_embeddings(settings, [text], timeout=remaining)
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
            log.debug("materials-index interrupted monotonic_ns=%d", time.monotonic_ns())
            # A client timeout does not imply that the accelerator has stopped.
            # The lifecycle owner revokes the identity and waits for process exit.
            raise InferenceFailed(f"嵌入请求失败 ({type(exc).__name__})") from exc
        log.debug("materials-index complete monotonic_ns=%d", time.monotonic_ns())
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
    report("ready", total, total, "")
    return revision, stamp


def run_index(path: Path, settings: EmbeddingSettings, cancelled: Cancelled, writes: Writes,
              report: Reporter, idle: Callable[[], bool], *, log: logging.Logger = _LOG,
              monitor: Callable[[], None] | None = None) -> None:
    """One worker per supervisor. Model errors escape to its lifecycle owner."""
    repository = Repository(path)
    cache = store.cache_path(path)
    indexed = None
    status, done, total = "waiting", 0, 0

    def progress(phase: str, count: int, size: int, reason: str) -> None:
        nonlocal status, done, total
        status, done, total = phase, count, size
        report(phase, count, size, reason)

    while not cancelled():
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
                indexed = _refresh(repository, settings, cancelled, writes, progress, idle, log)
        except _Pause:
            if status != "paused" and not cancelled():
                log.debug("materials-index suspended monotonic_ns=%d", time.monotonic_ns())
                progress("paused", done, total, "等待业务空闲或资料更新完成")
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
            if status != "unavailable":
                log.warning("资料向量缓存不可用 (%s)", type(exc).__name__)
            indexed = None
            progress("unavailable", done, total, f"请检查缓存文件归属、权限及磁盘空间 ({type(exc).__name__})")
        for _ in range(20 if status == "unavailable" else 2):
            if cancelled():
                return
            time.sleep(0.25)
