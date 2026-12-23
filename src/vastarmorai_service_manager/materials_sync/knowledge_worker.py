"""Run one durable import step at a time on the supervisor's existing vision thread."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import CancelledError
from contextlib import closing
from functools import partial
from hashlib import sha256
import sqlite3
import time

import httpx
from vastarmorai_mcp_materials import database

from . import knowledge_store as store, knowledge_understand as understand
from ..admin_auth import AdminError
from .catalog import StaleRevision
from .knowledge_files import TABLE_READER, iter_fragments
from .vision import _Pause, _Unreleased
from .vision_model import InvalidImage


def review(item: dict, command: dict) -> None:
    """The UI supplies indices from an exact revision, never its own fact text."""
    position, number = command["fragment"], command["fact"]
    if any(type(i) is not int or i < 0 for i in (position, number)):
        raise ValueError("审核位置无效")
    action = command["action"]
    if action not in ("approve", "reject", "revoke"):
        raise ValueError("未知的审核操作")
    try:
        part = item["fragments"][position]
        fact = part["approved" if action == "revoke" else "pending"].pop(number)
    except (KeyError, IndexError):
        raise ValueError("审核候选已变化，请刷新后重试") from None
    if action == "approve":
        if fact in part["facts"] or fact in part.get("rejected", ()):
            raise ValueError("该事实已处理")
        part.setdefault("approved", []).append(fact)
        part["facts"].append(fact)
    else:
        part.setdefault("rejected", []).append(fact)
        item["revoke"] = [{"location": part["location"], "fact": fact}]
        if action == "revoke":
            part["facts"].remove(fact)


def preserve_review(part: dict, previous: dict) -> None:
    """Re-reading identical evidence must not undo a rejection or discard an approval."""
    if part["location"] != previous["location"] or part["text"] != previous["text"]:
        return
    for key in ("approved", "rejected"):
        part[key] = list(previous.get(key, ()))
    blocked = set(part["rejected"])
    part["facts"] = [x for x in dict.fromkeys(part["facts"] + part["approved"]) if x not in blocked]
    part["pending"] = [x for x in part["pending"] if x not in blocked and x not in part["facts"]]


def initial(item: dict, cancelled) -> dict:
    parts = []
    for fragment in iter_fragments(item["name"], item["data"], item["related"], cancelled=cancelled):
        parts.append(understand.extract(fragment))
    return {"fragments": parts, "overview": "", "state": "pending", "model": "",
            "hasVisual": any(p["visual"] for p in parts)}


def _table(name: str) -> bool:
    return name.lower().endswith((".csv", ".xlsx", ".docx", ".pptx")) and not name.startswith("https://")


def _processor(name: str, model: str) -> str:
    if _table(name):
        return sha256((TABLE_READER + ":" + model).encode()).hexdigest()
    return model


async def interpret(item, previous, checkpoint, identities, generate, save, cancelled):
    """Save every accepted page. Only a complete document can replace the active copy."""
    source = item["name"], item["data"], item["related"]
    checkpoint = checkpoint or {}
    if previous is None:
        # A replacement has no published copy of its own. Cache only fragment positions
        # and types, never the old original's approvals or a batch of rendered pages.
        expected = checkpoint.get("layout")
        if expected:
            mode = "visual" if any(p["visual"] for p in expected) else "text"
            if checkpoint.get("processor") != _processor(item["name"], identities[mode]):
                checkpoint = {}
                expected = None
        if not expected:
            expected = list(iter_fragments(*source, outline=True, cancelled=cancelled))
        visual = any(p["visual"] for p in expected)
    else:
        visual, expected = previous["hasVisual"], previous["fragments"]
    model = identities["visual" if visual else "text"]
    if previous is None and not model:
        raise ValueError("对应的模型能力暂不可用，已保留旧资料")
    signature = _processor(item["name"], model or identities["text"])
    if previous and _table(item["name"]) and previous.get("processor") != signature:
        # A table reader upgrade can change row boundaries even with the same model.
        expected = list(iter_fragments(*source, outline=True, cancelled=cancelled))
    if checkpoint.get("processor") != signature:
        checkpoint = {"fragments": [], "processor": signature}
    if previous is None and "layout" not in checkpoint:
        checkpoint["layout"] = expected
        save(checkpoint)
    parts = checkpoint["fragments"]
    completed = len(parts)
    if completed > len(expected) or any(p["location"] != expected[i]["location"] for i, p in enumerate(parts)):
        raise ValueError("片段位置已变化，无法沿用旧的处理进度")
    combined = len(expected) == 2 and expected[0]["records"] and expected[1]["visual"]
    resume_at = expected[completed]["location"] if completed < len(expected) else ""
    pages = iter_fragments(*source, completed=completed, resume_at=resume_at, cancelled=cancelled)
    if completed and not resume_at:
        pages.close()
    with closing(pages):
        for i, fragment in enumerate(pages, completed):
            if i == 0 and combined and model:
                detail = next(pages, None)
                if not detail:
                    raise ValueError("缺少图表局部片段")
                pages.close()
                results = await generate(partial(understand.understand_chart, overview=fragment, detail=detail))
            elif fragment["image"] and not model and not fragment["text"]:
                results = [understand.extract(fragment)]
            else:
                context = "\n".join(p["summary"] for p in (parts[:1] + parts[-1:] if len(parts) > 1 else parts))
                request = partial(understand.understand, fragment=fragment if model else {**fragment, "image": None},
                                  context=context)
                results = [await generate(request)]
                results[0]["visual"] = bool(fragment["image"])
            for part in results:
                if len(parts) >= len(expected) or part["location"] != expected[len(parts)]["location"]:
                    raise ValueError("片段位置与原件不符")
                if previous is not None and len(parts) < len(previous["fragments"]):
                    preserve_review(part, previous["fragments"][len(parts)])
                parts.append(part)
            save(checkpoint)
    if not parts or len(parts) != len(expected):
        raise ValueError("资料片段不完整")
    if cancelled():
        raise CancelledError
    checkpoint.pop("layout", None)
    if combined or len(parts) == 1:
        overview = "\n".join(p["summary"] for p in parts)
    else:
        overview = await generate(partial(understand.synthesize, fragments=parts))
    return {**checkpoint, "model": model, "state": "ready" if model else "partial",
            "hasVisual": visual, "overview": overview}


class KnowledgeWorker:
    def __init__(self, vision):
        self.vision = vision
        self.scheduler = vision.scheduler
        self.repository = vision.repository
        self.queue = self.scheduler.intake
        self.checked = None
        self.retry_at = 0.0
        self.retry_job = ""
        self.failures = 0

    def _check(self, job):
        writes = self.vision.writes
        return (self.queue.cancelled(job) or not self.scheduler.available or self.vision._stop.is_set()
                or writes.draining or writes.closed)

    def _schedule_missing(self, revision):
        identities = self.vision.identities
        if not identities or self.checked == revision:
            return
        entries = store.list_entries(self.repository)
        queued = self.queue.active_ids(entries)
        groups = defaultdict(list)
        for item in entries:
            if item["restriction"] or item["id"] in queued:
                continue
            target = identities["visual" if item.get("hasVisual") else "text"]
            if (item.get("processor") != _processor(item["name"], target or identities["text"])
                    or item.get("model") != target):
                groups[item["dataset"]].append(item["id"])
        for group in groups.values():
            for batch in store.batches(self.repository, group, revision):
                self.queue.enqueue(batch, revision)
        self.checked = revision

    def _current(self, item):
        existing = store.entry(self.repository, item["id"])
        if existing["restriction"] or existing["stamp"] != item["expectedStamp"]:
            raise StaleRevision("已跳过变化、撤下或重新审核的条目")
        return existing

    async def _process(self, probe, job, index):
        action = job["action"]
        item = job["items"][index]
        cancelled = partial(self._check, job)
        if action == "import" and not item["expected"]:
            result = initial(self.queue.load(job, index), cancelled)
        elif action in ("approve", "reject", "revoke"):
            result = self._current(item)
            if action == "approve" and result["revision"] != job["baseRevision"]:
                raise StaleRevision("当前资料版本已变化，请刷新后重新确认")
            review(result, job)
        else:
            if action == "import":
                previous = None
                if self.repository.head().revision != item["baseRevision"]:
                    store.rebase(self.repository, {**item, "digest": item["expected"]})
            else:
                previous = self._current(item)
            if not self.vision._allowed() or not await probe.ready(self.scheduler.settings()["idleSeconds"]):
                raise _Pause
            item = self.queue.load(job, index)
            identities = self.vision.identify()

            async def generate(request):
                return await self.vision.generate(probe, request, cancelled)

            result = await interpret(item, previous, self.queue.read(job, index), identities,
                                     generate, partial(self.queue.save, job, index), cancelled)
        if cancelled():
            raise CancelledError
        self.queue.save(job, index, result)
        self.queue.progress(job, index + 1, "已提取原文" if result["state"] == "pending" else "已处理，等待合并发布")

    def _commit(self, job):
        action = job["action"]
        cancelled = partial(self._check, job)
        if action == "withdraw":
            with self.scheduler.knowledge_work(publish=True):
                item = job["items"][0]
                store.withdraw(self.repository, self.scheduler.publisher, item["id"],
                               store.rebase(self.repository, item), cancelled)
            return
        receipt = sha256((job["id"] + job["baseRevision"]).encode()).hexdigest()
        # The queue and published data have independent commits. A matching file digest
        # cannot prove a specific approval or replacement was activated before a restart.
        if self.repository.head().revision != job["baseRevision"]:
            with database.reader(self.repository.path) as db:
                if db.execute(
                    "SELECT 1 FROM documents JOIN publication ON version=active WHERE section='Knowledge' "
                    "AND json_extract(source,'$.knowledge.publicationReceipt')=? LIMIT 1", (receipt,),
                ).fetchone():
                    self.checked = None
                    return
        items = []
        for i, entry in enumerate(job["items"]):
            if cancelled():
                raise CancelledError
            result = self.queue.read(job, i)
            if not result or not result.get("state"):
                raise ValueError("处理进度不完整，请重试")
            if action == "import" and entry["expected"] and result["state"] != "ready":
                raise ValueError("替换资料尚未完成理解，已保留旧资料")
            if action == "enrich":
                if result["state"] == "skipped":
                    continue
                try:
                    self._current(entry)
                except StaleRevision:
                    continue
            source = self.queue.load(job, i) if action == "import" else entry
            items.append({**result, **source, "publicationReceipt": receipt})
        with self.scheduler.knowledge_work(publish=True):
            if action == "approve" and self.repository.head().revision != job["baseRevision"]:
                raise StaleRevision("当前资料版本已变化，请刷新后重新确认")
            outcome = store.publish(self.repository, self.scheduler.publisher, items, cancelled)
        if action == "import" and (pending := [item["id"] for item in items if item["state"] == "pending"]):
            # Publication is durable. A later idle scan can recover a missed enqueue.
            try:
                self.queue.enqueue(pending, outcome["revision"])
            except (AdminError, OSError, ValueError, sqlite3.Error):
                self.checked = None
                self.scheduler.log.warning("资料已发布，将重新检查待理解的条目")

    async def step(self, probe):
        with self.scheduler.knowledge_work():
            job = self.queue.next_job()
            if not job:
                self._schedule_missing(self.repository.head().revision)
                return False
            if job["id"] == self.retry_job and time.monotonic() < self.retry_at:
                return False
            try:
                if job["action"] == "withdraw" or job["done"] == len(job["items"]):
                    with self.queue.publishing(job):
                        self._commit(job)
                        self.queue.finish(job)
                else:
                    await self._process(probe, job, job["done"])
                self.failures = 0
            except (_Pause, _Unreleased, CancelledError):
                raise
            except (httpx.HTTPError, OSError, InvalidImage, RuntimeError, ValueError, sqlite3.Error, AdminError) as exc:
                if self._check(job):
                    return True
                if isinstance(exc, StaleRevision) and job["action"] == "enrich" and job["done"] < len(job["items"]):
                    self.queue.save(job, job["done"], {"state": "skipped"})
                    self.queue.progress(job, job["done"] + 1, "跳过已变更的条目")
                    self.failures = 0
                    return True
                if self.retry_job != job["id"]:
                    self.failures = 0
                self.failures += 1
                self.retry_job = job["id"]
                message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                if (self.failures < 3 and job["action"] in ("enrich", "reprocess")
                        and not isinstance(exc, StaleRevision)):
                    self.retry_at = time.monotonic() + 2 ** self.failures
                    self.queue.progress(job, job["done"], "模型处理暂未完成，将自动重试")
                else:
                    if (job["action"] in ("import", "enrich") and len(job["items"]) > 1
                            and job["done"] < len(job["items"])):
                        self.queue.isolate_failure(job, message or "模型处理失败，请重试")
                    else:
                        self.queue.finish(job, message or "模型处理失败，请重试")
                    self.failures = 0
                    self.retry_at = 0
            return True
