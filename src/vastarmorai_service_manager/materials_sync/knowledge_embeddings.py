"""Build disposable knowledge vectors a short step at a time on the managed router."""
from __future__ import annotations

import http.client
import logging
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from hashlib import sha256
from itertools import islice, takewhile

from vastarmorai_mcp_materials import database, embedding_client as client, knowledge_vectors as vectors
from vastarmorai_mcp_materials import pixel_access, vector_store
from vastarmorai_mcp_materials.fragment_scope import checked_part
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_mcp_materials.retrieval import Vector

from ..request_gate import Writes
from . import vector_cache
from .embedding_capacity import Deferred
from .embeddings import (
    BatchRevision, InferenceFailed, Parallelism, _Pause, _background_timeout, _commit, _pin, _receipt, _sending,
    _text_batch, _wave, _width,
)
from .repository import Repository


class ImageInferenceFailed(InferenceFailed):
    """An overloaded image path needs process retirement and a separate cooldown."""


class ImageServiceFailed(InferenceFailed):
    """The worker or transport failed independently of any single image."""


def _overloaded(error: BaseException) -> bool:
    return (isinstance(error, TimeoutError)
            or isinstance(error, client.EmbeddingHTTPError) and error.status in (408, 429))


def _failure_priority(error: BaseException) -> int:
    # Shutdown wins. A worker fault requires retirement even if a sibling
    # timed out or lost its permission before sending the request.
    if isinstance(error, CancelledError) or not isinstance(error, Exception):
        return 3
    if isinstance(error, _Pause):
        return 0
    return 1 if _overloaded(error) else 2


def _official_view(repository: Repository, revision: str, path: str, fragment: dict) -> bytes | None:
    from . import catalog, reviews_cache
    from .knowledge_files import image_at

    name, digest = fragment["name"], fragment["sha256"]
    with database.reader(repository.path) as db:
        _, active = catalog.selection(db, None, revision)
        row = db.execute(
            "SELECT json_extract(a.metadata,'$.mime') FROM links l JOIN assets a USING(version,url) "
            "JOIN documents d USING(version,path) WHERE d.version=? AND d.path=? AND d.restriction='' "
            "AND d.section<>'Knowledge' AND l.url=? AND a.digest=?",
            (active, path, fragment["url"], digest),
        ).fetchone()
        if not row:
            raise ValueError("官网图像与当前资料不匹配")
        data = reviews_cache.original(db, digest)
    if row[0] == "application/zip":
        from .product_images import product_image_at
        data = product_image_at(data, name)
    return image_at(name, data, fragment["location"])


def _view(repository: Repository, revision: str, item: dict, index: int, official_path: str | None = None,
          permits=pixel_access.NONE) -> bytes:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    from .knowledge_files import image_at
    from .knowledge_images import _RASTER, png_bytes
    from .knowledge_store import original

    fragment = checked_part(item, index)
    if not permits.key(revision, official_path or item["id"], item, index):
        raise ValueError("原图未获当前审图许可")
    if official_path is not None:
        png = _official_view(repository, revision, official_path, fragment)
    else:
        from . import knowledge_frames, knowledge_store

        data, related = original(repository, item["id"], revision=revision)
        private = knowledge_store.entry(repository, item["id"], revision=revision) if item.get("frameSeal") else item
        frames = knowledge_frames.open_reader(repository, private) if "frameSet" in private else None
        png = image_at(item["name"], data, fragment["location"], related, manual=True, frames=frames)
    if not png:
        raise ValueError("原件缺少对应图像")
    if "pixelDigest" in fragment and sha256(png).hexdigest() != fragment["pixelDigest"]:
        raise ValueError("原图与已核读画面不符")
    with _RASTER:
        image = QImage.fromData(png, "PNG")
    if image.isNull():
        raise ValueError("无法读取图像片段")
    edge = client.IMAGE_EDGE
    if max(image.width(), image.height()) <= edge:
        return png
    return png_bytes(image.scaled(edge, edge, Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation))


class KnowledgeIndex:
    """Track a separate cache and progress with the same supervised embedding child."""

    def __init__(self, repository: Repository, settings: EmbeddingSettings, writes: Writes,
                 cancelled: Callable[[], bool], report: Callable[[dict], None], *, image_retry: float = 0,
                 permits: Callable[[str], pixel_access.Permits] | None = None,
                 parallelism: Parallelism = None, log: logging.Logger = logging.getLogger(__name__)):
        self.repository, self.settings, self.writes = repository, settings, writes
        self.cancelled, self.report, self.image_retry = cancelled, report, image_retry
        self.parallelism = parallelism
        self._batch_images = True
        self.log = log
        self.revision = ""
        self.retry = 0.0
        self.pending = deque()
        self.stamp = None
        self._permits = permits or (lambda revision: pixel_access.NONE)
        self._access = pixel_access.NONE
        self._has_images = False
        self._check_after = 0.0
        self._refresh = False

    def _prepare(self) -> None:
        # A pause while replacing the cursor must leave the rebuild due.
        self._refresh = True
        source = self.repository.snapshot()
        self.items = source.knowledge
        self.official = build_snapshot(source).official if source.official else {}
        revision = source.head.revision
        self.path = vectors.cache_path(self.repository.path)
        self._has_images = any(part.get("visual") for source in (self.items, self.official)
                               for item in source.values() for part in item["fragments"])
        self._access = self._permits(revision) if self._has_images else pixel_access.NONE
        self._check_after = time.monotonic() + 1
        plan = vectors.plan(revision, self.items, self.settings, official=self.official, permits=self._access)
        self.target, self.images = plan.target, plan.images
        self.official_keys = {key for key, (owner, _) in self.images.items() if owner in self.official}
        self.pending.clear()
        self.retry = 0.0
        self.stamp = None
        reusable = set()
        if self.target.prompts or self.path.exists():
            with _commit(self.repository, revision, self.writes, self.cancelled):
                self.generation, reusable = vector_cache.prepare(self.path, self.target)
                if len(reusable) == len(self.target.prompts):
                    self.stamp = vector_cache.finish(self.path, self.target, self.generation)
        self.revision = revision
        manual = self.images.keys() - self.official_keys
        self.progress = {
            "revision": revision, "textDone": len(reusable - self.images.keys()),
            "textTotal": len(self.target.prompts) - len(self.images),
            "imageDone": len(reusable & manual), "imageTotal": len(manual), "reason": "",
        }
        if self.official_keys:
            self.progress.update(officialImageDone=len(reusable & self.official_keys),
                                 officialImageTotal=len(self.official_keys))
        self.pending.extend(key for key, prompt in self.target.prompts.items() if prompt and key not in reusable)
        if self.settings.vision:
            self.pending.extend(key for key in self.images if key not in reusable)
        elif self.images:
            self.progress["reason"] = "嵌入服务未提供视觉能力，保留文字索引"
        self._refresh = False
        self.report(dict(self.progress))

    def due(self) -> bool:
        """A new revision wakes the text pass even during an image cooldown."""
        try:
            if self.revision and self.repository.head().revision != self.revision:
                return True
            # An independent review can complete or be retired without a publication.
            if self.revision and self._has_images and time.monotonic() >= self._check_after:
                self._check_after = time.monotonic() + 1
                self._refresh |= self._permits(self.revision) != self._access
            if self._refresh:
                return True
            if time.monotonic() < self.retry:
                return False
            return (not self.revision or bool(self.pending)
                    or self.stamp is not None and self.stamp != vector_store.stamp(self.path))
        except (ValueError, OSError, sqlite3.Error):
            return True

    def _admitted(self, idle: Callable[[], bool]) -> bool:
        writes = self.writes
        return (not self.cancelled() and idle() and self.repository.head().revision == self.revision
                and not (writes.draining or writes.closed or writes.materials_busy) and not self.cancelled())

    def _done(self) -> int:
        return self.progress["imageDone"] + self.progress["textDone"] + self.progress.get("officialImageDone", 0)

    def _store(self, keys: list[str], rows: list[Vector], batch: int, *, request: int | None = None) -> None:
        # The index thread alone advances the ordered cursor, after the whole
        # text batch or one independently authorised picture has committed.
        if keys != list(islice(self.pending, len(keys))):
            raise ValueError("向量提交顺序与待处理资料不一致")
        with _commit(self.repository, self.revision, self.writes, self.cancelled):
            if keys[0] in self.images:
                key, = keys
                vector, = rows
                self._authorize()
                vector_cache.put(self.path, self.target, self.generation, key, vector)
                field = "officialImageDone" if key in self.official_keys else "imageDone"
            else:
                vector_cache.put_many(self.path, self.target, self.generation, zip(keys, rows, strict=True))
                field = "textDone"
            _receipt(self.log, self.settings.pid, batch, self.revision, keys,
                     source="official" if field == "officialImageDone" else "knowledge", request=request)
            for _ in keys:
                self.pending.popleft()
            self.progress[field] += len(keys)
            if self._done() == len(self.target.prompts):
                self.stamp = vector_cache.finish(self.path, self.target, self.generation)
                self.progress["reason"] = ""

    def _texts(self, idle: Callable[[], bool]) -> None:
        candidates = islice(self.pending, client.text_batch_limit(self.settings))
        keys = list(takewhile(lambda k: k not in self.images, candidates))
        del keys[_width(self.parallelism, len(keys)):]
        if not self._admitted(idle):
            raise _Pause
        del keys[_width(self.parallelism, len(keys)):]
        batch, rows = _text_batch(self.settings, [self.target.prompts[k] for k in keys], client.request_embeddings,
                                  self.parallelism, self.cancelled, self.log, source="knowledge")
        self._store(keys, rows, batch)

    def _pictures(self, idle: Callable[[], bool]) -> None:
        if time.monotonic() < self.image_retry:
            self.retry = self.image_retry
            self.progress["reason"] = "图像请求中断，保留文字检索，稍后重试"
            return

        # Render on the owning thread. Only bounded, immutable PNGs cross
        # the worker boundary. Check activity and capacity again after I/O.
        self._authorize()
        views = []
        for key in islice(self.pending, _width(self.parallelism, len(self.pending), image=True)):
            identity, index = self.images[key]
            official = identity if key in self.official_keys else None
            item = self.official[identity] if official is not None else self.items[identity]
            try:
                png = _view(self.repository, self.revision, item, index, official, self._access)
            except (OSError, ImportError, ValueError, RuntimeError):
                png = None
            views.append((key, png))
            if not self._admitted(idle):
                return
            width = _width(self.parallelism, len(self.pending), image=True)
            if len(views) >= width:
                del views[width:]
                break

        images = [png for _, png in views if png is not None]
        # Unreadable views and pressure changes can leave a width for which
        # no calibration exists. Retain all unissued keys for the next turn.
        if not self._admitted(idle):
            return
        del images[_width(self.parallelism, len(images), image=True):]
        rows = deque()
        if images:
            with _wave(self.parallelism, len(images)):
                wave = time.monotonic_ns()
                rows.extend(enumerate(self._infer_images(images, wave)))
        self._authorize()
        for key, png in views:
            if png is None:
                self.pending.popleft()
                self.progress["reason"] = "部分图像无法读取，稍后重试"
                continue
            if not rows:
                break
            request, vector = rows.popleft()
            if isinstance(vector, Deferred):
                # This sender lost its grant before the socket write. Keep its
                # key and still publish successful siblings in cursor order.
                self.pending.rotate(-1)
            elif vector is not None:
                self._store([key], [vector], wave, request=request)
            else:
                self.pending.rotate(-1)
                self.retry = time.monotonic() + 30
                self.progress["reason"] = "嵌入服务未接受图像，已保留文字向量，稍后重试"

    def _authorize(self):
        if not self._access.frames or not self._permits(self.revision).covers(self._access):
            self._refresh = True
            raise _Pause

    def _infer_images(self, images: list[bytes], wave: int) -> list[Vector | Deferred | None]:
        count = len(images)
        self.log.debug("materials-index dispatch monotonic_ns=%d kind=image count=%d", wave, count)

        def trace(event: str, i: int | None = None) -> None:
            # Rows sharing one HTTP request also share its transport timestamps.
            at = time.monotonic_ns()
            for row in range(count) if i is None else (i,):
                self.log.debug("materials-embedding %s monotonic_ns=%d pid=%d wave=%d request=%d count=%d "
                               "transport=%s", event, at, self.settings.pid, wave, row, count,
                               "array" if i is None else "single")

        def request(i: int) -> Vector | Deferred | None:
            try:
                self._authorize()
                with (client.observe_cancelled(self.cancelled), client.observe_request(lambda e: trace(e, i)),
                      _sending(self.parallelism, 1)):
                    vector = client.request_image(self.settings, images[i],
                                                  timeout=_background_timeout(self.settings, wave))
            except Deferred as exc:
                trace("deferred", i)
                return exc
            except Exception as exc:
                if (isinstance(exc, client.InvalidImage)
                        or isinstance(exc, client.EmbeddingHTTPError) and exc.status in (400, 413, 415, 422)):
                    trace("rejected", i)
                    return None
                trace("interrupted", i)
                raise
            trace("complete", i)
            return vector

        try:
            if self._batch_images and client.can_batch_images(self.settings, images):
                self._authorize()
                try:
                    with (client.observe_cancelled(self.cancelled), client.observe_request(trace),
                          _sending(self.parallelism, count)):
                        rows = client.request_images(self.settings, images,
                                                     timeout=_background_timeout(self.settings, wave))
                except (client.InvalidImage, client.EmbeddingHTTPError) as exc:
                    if isinstance(exc, client.EmbeddingHTTPError) and exc.status not in (400, 413, 415, 422):
                        raise
                    # Retry the same cursor individually under a fresh grant. A
                    # bad input or unsupported array must not skip valid siblings.
                    trace("rejected")
                    self._batch_images = False
                    raise _Pause from None
                trace("complete")
            elif count == 1:
                rows = [request(0)]
            else:
                with ThreadPoolExecutor(count, thread_name_prefix="materials-image") as pool:
                    futures = [pool.submit(request, i) for i in range(count)]
                failures = [exc for future in futures if (exc := future.exception()) is not None]
                if failures:
                    raise max(failures, key=_failure_priority)
                rows = [future.result() for future in futures]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
                OverflowError, RuntimeError) as exc:
            # Drain siblings before retiring this generation. No result
            # from an interrupted wave is published.
            self.log.debug("materials-index interrupted monotonic_ns=%d kind=image count=%d", time.monotonic_ns(), count)
            if _overloaded(exc):
                raise ImageInferenceFailed("图像嵌入请求超时或服务繁忙") from exc
            raise ImageServiceFailed("图像嵌入服务故障") from exc
        self.log.debug("materials-index complete monotonic_ns=%d kind=image count=%d", time.monotonic_ns(), count)
        return rows

    def advance(self, idle: Callable[[], bool], *, batch_revision: BatchRevision = None,
                expected_revision: str | None = None) -> bool:
        """Run one batch. Request a prompt recheck only after progress with work left."""
        try:
            if self._refresh or self.repository.head().revision != self.revision or not self.pending:
                self._prepare()
            if expected_revision is not None and expected_revision != self.revision:
                return False
            before = self._done()
            if self.pending:
                with _pin(batch_revision, self.revision):
                    if self.pending[0] in self.images:
                        if not self._admitted(idle):
                            return False
                        self._pictures(idle)
                    else:
                        self._texts(idle)
                self.report(dict(self.progress))
            if not self.pending:
                self.items = self.images = self.official = {}
                self.official_keys.clear()
                self.target = None
                if self.progress["reason"] and self.settings.vision:
                    self.retry = time.monotonic() + 60
                    self.revision = ""
            return bool(self.pending) and self._done() > before and time.monotonic() >= self.retry
        except _Pause:
            return False
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
            self.report({"revision": "", "textDone": 0, "textTotal": 0, "imageDone": 0, "imageTotal": 0,
                         "reason": f"资料向量缓存暂不可用，稍后重试 ({type(exc).__name__})"})
            self.retry = time.monotonic() + 30
            self.revision = ""
            self._refresh = False
            return False
