"""Build disposable knowledge vectors a short step at a time on the managed router."""
from __future__ import annotations

import http.client
import sqlite3
import time
from collections import deque
from collections.abc import Callable

from vastarmorai_mcp_materials import database, embedding_client as client, knowledge_vectors as vectors, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.database_index import build_snapshot

from ..request_gate import Writes
from . import vector_cache
from .embeddings import InferenceFailed, _Pause, _commit
from .repository import Repository


class ImageInferenceFailed(InferenceFailed):
    """A failed image request needs process retirement and a separate cooldown."""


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


def _view(repository: Repository, revision: str, item: dict, index: int, official_path: str | None = None) -> bytes:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    from .knowledge_files import image_at
    from .knowledge_images import png_bytes
    from .knowledge_store import original

    fragment = item["fragments"][index]
    if official_path is not None:
        png = _official_view(repository, revision, official_path, fragment)
    else:
        data, related = original(repository, item["id"], revision=revision)
        png = image_at(item["name"], data, fragment["location"], related)
    if not png:
        raise ValueError("原件缺少对应图像")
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
                 cancelled: Callable[[], bool], report: Callable[[dict], None], *, image_retry: float = 0):
        self.repository, self.settings, self.writes = repository, settings, writes
        self.cancelled, self.report, self.image_retry = cancelled, report, image_retry
        self.revision = ""
        self.retry = 0.0
        self.pending = deque()
        self.stamp = None

    def _prepare(self) -> None:
        source = self.repository.snapshot()
        self.items = source.knowledge
        self.official = build_snapshot(source).official if source.official else {}
        revision = source.head.revision
        self.path = vectors.cache_path(self.repository.path)
        plan = vectors.plan(revision, self.items, self.settings, official=self.official)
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
        self.report(dict(self.progress))

    def due(self) -> bool:
        """A new revision wakes the text pass even during an image cooldown."""
        try:
            if self.revision and self.repository.head().revision != self.revision:
                return True
            if time.monotonic() < self.retry:
                return False
            return (not self.revision or bool(self.pending)
                    or self.stamp is not None and self.stamp != vector_store.stamp(self.path))
        except (ValueError, OSError, sqlite3.Error):
            return True

    def advance(self, idle: Callable[[], bool]) -> None:
        """Return the foreground reservation after one image or a short burst of text."""
        try:
            if self.repository.head().revision != self.revision or not self.pending:
                self._prepare()
            started = time.monotonic()
            while self.pending and time.monotonic() < started + 0.35:
                if self.cancelled() or self.repository.head().revision != self.revision:
                    return
                key = self.pending[0]
                picture = key in self.images
                if picture:
                    if time.monotonic() < self.image_retry:
                        self.retry = self.image_retry
                        self.progress["reason"] = "图像请求中断，保留文字检索，稍后重试"
                        self.report(dict(self.progress))
                        return
                    identity, index = self.images[key]
                    official = identity if key in self.official_keys else None
                    item = self.official[identity] if official is not None else self.items[identity]
                    try:
                        png = _view(self.repository, self.revision, item, index, official)
                    except (OSError, ImportError, ValueError, RuntimeError):
                        self.pending.popleft()
                        self.progress["reason"] = "部分图像无法读取，稍后重试"
                        self.report(dict(self.progress))
                        break
                if not idle() or self.repository.head().revision != self.revision:
                    return
                try:
                    if picture:
                        vector = client.request_image(self.settings, png, timeout=1.95)
                    else:
                        vector, = client.request_embeddings(self.settings, [self.target.prompts[key]], timeout=1.95)
                except ValueError as exc:
                    if not picture:
                        raise InferenceFailed("资料文字向量响应无效") from exc
                    # A completed but rejected image request does not invalidate text.
                    self.progress["reason"] = "嵌入服务未接受图像，已保留文字向量，稍后重试"
                    self.report(dict(self.progress))
                    self.pending.rotate(-1)
                    self.retry = time.monotonic() + 30
                    return
                except (OSError, http.client.HTTPException, KeyError, TypeError, OverflowError, RecursionError) as exc:
                    # The lifecycle owner must confirm process exit before resuming.
                    if picture:
                        raise ImageInferenceFailed("图像嵌入请求中断") from exc
                    raise InferenceFailed(f"资料嵌入请求失败 ({type(exc).__name__})") from exc
                with _commit(self.repository, self.revision, self.writes, self.cancelled):
                    vector_cache.put(self.path, self.target, self.generation, key, vector)
                    self.pending.popleft()
                    field = "imageDone" if picture else "textDone"
                    if key in self.official_keys:
                        field = "officialImageDone"
                    self.progress[field] += 1
                    done = (self.progress["imageDone"] + self.progress["textDone"]
                            + self.progress.get("officialImageDone", 0))
                    if done == len(self.target.prompts):
                        self.stamp = vector_cache.finish(self.path, self.target, self.generation)
                        self.progress["reason"] = ""
                self.report(dict(self.progress))
                if picture:
                    break
            if not self.pending:
                self.items = self.images = self.official = {}
                self.official_keys.clear()
                self.target = None
                if self.progress["reason"] and self.settings.vision:
                    self.retry = time.monotonic() + 60
                    self.revision = ""
        except _Pause:
            return
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError) as exc:
            self.report({"revision": "", "textDone": 0, "textTotal": 0, "imageDone": 0, "imageTotal": 0,
                         "reason": f"资料向量缓存暂不可用，稍后重试 ({type(exc).__name__})"})
            self.retry = time.monotonic() + 30
            self.revision = ""
