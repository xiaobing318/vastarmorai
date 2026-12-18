"""Optional local embeddings process arguments and incremental background indexing."""
from __future__ import annotations

import hashlib
import http.client
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path

from vastarmorai_mcp_materials import vector_store as store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.embedding_client import request_embeddings

from ..config import LauncherConfig
from ..request_gate import Writes
from . import vector_cache
from .repository import Repository

_LOG = logging.getLogger(__name__)

# This pair passed the same-corpus retrieval comparison. A replacement must be
# re-evaluated before its scores can be used with the same acceptance threshold.
_WEIGHTS = {
    "embeddinggemma-2-F16.gguf": "0d4350867eddbb94af485501a3d07e9374c47779d88f8a39cd1abd6a8e2d0901",
    "mmproj-F16.gguf": "74bf65c860d292a1eebafd7ca85b44532a2528f03017f9204fe1695916d2c66f",
}


def clean_environment(env: dict[str, str]) -> dict[str, str]:
    """Drop inherited options and secrets only for the embedding process."""
    result = {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_")
              and k.upper() not in {"LLAMA_API_KEY", "LLAMA_API_KEY_FILE", "MTMD_BACKEND_DEVICE"}}
    if os.name == "posix" and Path("/dev/kfd").exists():
        # Keep a narrower administrator-provided GPU mask if present.
        result.setdefault("HIP_VISIBLE_DEVICES", "0")
    return result


def model_args(config: LauncherConfig, port: int,
               cancelled: Callable[[], bool] | None = None) -> tuple[list[str], str]:
    root = config.models_root / "embeddinggemma-2"
    for name, expected in _WEIGHTS.items():
        with (root / name).open("rb") as stream:
            hasher = hashlib.sha256()
            while block := stream.read(2 * 1024 * 1024):
                if cancelled and cancelled():
                    raise CancelledError
                hasher.update(block)
            if hasher.hexdigest() != expected:
                raise ValueError(f"Unexpected embedding model digest for {name}")
    model, projection = (str((root / name).resolve()) for name in _WEIGHTS)
    digest = hashlib.sha256("".join(_WEIGHTS.values()).encode()).hexdigest()
    args = [
        str(config.executable), "--host", "127.0.0.1", "--port", str(port),
        "--alias", "embeddinggemma-2", "--model", model, "--mmproj", projection,
        "--embedding", "--pooling", "mean", "--embd-normalize", "2", "--n-gpu-layers", "all",
        "--parallel", "8", "--kv-unified", "--ctx-size", "16384",
        "--batch-size", "2048", "--ubatch-size", "2048", "--fit", "off",
        "--no-ui", "--no-ui-mcp-proxy",
    ]
    if os.name == "posix" and Path("/dev/kfd").exists():
        args.extend(["-dev", "ROCm0", "-ts", "1"])
    return args, digest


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
        if writes.draining or writes.closed or cancelled():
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
    target = store.manifest(revision, build_snapshot(source).documents, settings.digest)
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
        if indexed is not None and monitor is not None:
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
