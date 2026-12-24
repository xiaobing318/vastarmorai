"""Process independent originals in bounded waves and publish through one durable cursor."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing, ExitStack
from functools import partial
from hashlib import sha256
import sqlite3
import time

import httpx
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.knowledge_metrics import veto_key, visual_key

from . import evidence_review, knowledge_store as store, knowledge_understand as understand
from ..admin_auth import AdminError
from .catalog import StaleRevision
from .knowledge_files import TABLE_READER, iter_fragments
from .knowledge_images import chart_pair
from .vision import _Pause, _Unreleased
from .vision_model import InvalidImage


_FAILURES = (httpx.HTTPError, OSError, InvalidImage, RuntimeError, ValueError, sqlite3.Error, AdminError)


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
    part.get("deferred", {}).pop(fact, None)
    if action == "approve":
        if fact in part["facts"] or veto_key(fact) in {veto_key(x) for x in part.get("rejected", ())}:
            raise ValueError("该事实已处理")
        part.setdefault("approved", []).append(fact)
        part["facts"].append(fact)
    else:
        part.setdefault("rejected", []).append(fact)
        item["revoke"] = [{"location": part["location"], "fact": fact}]
        if action == "revoke":
            part["facts"].remove(fact)
            if fact in part.get("automatic", ()):
                part["automatic"].remove(fact)


def preserve_review(part: dict, previous: dict) -> None:
    """Keep human decisions. Recheck earlier automatic and unresolved claims on the same evidence."""
    if part["location"] != previous["location"] or part["text"] != previous["text"]:
        return
    automatic = previous.get("automatic", ())
    part["rejected"] = list(previous.get("rejected", ()))
    blocked = {veto_key(x) for x in part["rejected"]}
    part["approved"] = [x for x in previous.get("approved", ())
                        if x not in automatic and veto_key(x) not in blocked]
    part["facts"] = [x for x in dict.fromkeys(part["facts"] + part["approved"])
                     if veto_key(x) not in blocked]
    # A new scene reading has already separated observations from literal
    # text. Replaying omitted machine proposals would bypass that separation.
    if not part.get("_scene") and not part.get("_observations"):
        part["pending"].extend(previous.get("pending", ()))
        part["pending"].extend(automatic)


def _candidates(part: dict) -> list[str]:
    if not part["pending"]:
        return []
    existing = {visual_key(text) for text in part["facts"]}
    vetoes = {veto_key(text) for text in part.get("rejected", ())}
    candidates = {}
    for text in part["pending"]:
        key = visual_key(text)
        if key not in existing and veto_key(text) not in vetoes:
            candidates.setdefault(key, text)
    return list(candidates.values())


async def _verify(part, fragment, model, generate):
    if (not fragment or fragment["location"] != part["location"]
            or fragment["text"] != part["text"] or fragment["records"] != part["records"]
            or bool(fragment["image"]) != part["visual"]):
        raise ValueError("复核片段与原件不符")
    if not model:
        fragment["image"] = None
    pending = part["pending"]
    decisions = await evidence_review.verify_part(part, fragment, model, pending, generate)
    if decisions.keys() != set(pending):
        raise ValueError("独立复核结果不完整")
    automatic = [fact for fact in pending if decisions[fact] == ""]
    part["automatic"] = automatic
    part.setdefault("approved", []).extend(automatic)
    part["facts"].extend(automatic)
    part["deferred"] = {fact: reason for fact, reason in decisions.items() if reason}
    part["pending"] = list(part["deferred"])


def _defer_conflicts(parts: list[dict]) -> None:
    """A reading confirmed on one page may contradict another page in this original."""
    automatic = {fact for part in parts for fact in part.get("automatic", ())}
    if not automatic:
        return
    sources = (text for part in parts for text in (part["text"], *part.get("approved", ())))
    conflicts = evidence_review.conflicts(sources, automatic)
    for part in parts:
        disputed = [fact for fact in part.get("automatic", ()) if fact in conflicts]
        if not disputed:
            continue
        for field in ("automatic", "approved", "facts"):
            part[field] = [fact for fact in part[field] if fact not in disputed]
        part["pending"].extend(disputed)
        part.setdefault("deferred", {}).update(dict.fromkeys(disputed, "与同一原件中其他片段的证据冲突"))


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


def _policy(entry, identities):
    model = identities["visual" if entry.get("hasVisual") else "text"]
    return _processor(entry["name"], model or identities["text"])


def _binding(item):
    return [item.get(key) for key in ("id", "digest", "expectedStamp", "relatedDigests")]


async def _cpu(pool, operation, *args, **kwargs):
    if pool is None:
        return operation(*args, **kwargs)
    future = asyncio.get_running_loop().run_in_executor(pool, partial(operation, *args, **kwargs))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # Closing a live Qt iterator must wait for its last next() on this thread.
        await asyncio.gather(future, return_exceptions=True)
        if not asyncio.current_task().cancelling():
            # wrap_future converts a synchronous queue cancellation to asyncio's type.
            raise CancelledError from None
        raise


async def interpret(item, previous, checkpoint, identities, generate, save, cancelled, *, reload=None, pool=None):
    """Save every accepted page. Only a complete document can replace the active copy."""
    source = item["name"], item["data"], item["related"]
    cpu = partial(_cpu, pool)
    checkpoint = checkpoint or {}
    if checkpoint.get("binding") != _binding(item):
        checkpoint = {}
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
            expected = await cpu(lambda: list(iter_fragments(*source, outline=True, cancelled=cancelled)))
        visual = any(p["visual"] for p in expected)
    else:
        visual, expected = previous["hasVisual"], previous["fragments"]
    model = identities["visual" if visual else "text"]
    if previous is None and not model:
        raise ValueError("对应的模型能力暂不可用，已保留旧资料")
    signature = _processor(item["name"], model or identities["text"])
    if previous and _table(item["name"]) and previous.get("processor") != signature:
        # A table reader upgrade can change row boundaries even with the same model.
        expected = await cpu(lambda: list(iter_fragments(*source, outline=True, cancelled=cancelled)))
    if checkpoint.get("processor") != signature:
        checkpoint = {"fragments": [], "processor": signature, "binding": _binding(item)}
    if previous is None and "layout" not in checkpoint:
        checkpoint["layout"] = expected
        await cpu(save, checkpoint)
    parts = checkpoint["fragments"]
    prior = {part["location"]: part for part in previous["fragments"]} if previous else {}
    completed = len(parts)
    if completed > len(expected) or any(p["location"] != expected[i]["location"] for i, p in enumerate(parts)):
        raise ValueError("片段位置已变化，无法沿用旧的处理进度")
    combined = len(expected) == 2 and chart_pair(*expected)
    if 0 < completed < len(expected) and chart_pair(expected[completed - 1], expected[completed]):
        # The two views must be generated and checkpointed together.
        parts.pop()
        completed -= 1
        checkpoint.pop("verifying", None)
    checks = None
    streams = ExitStack()
    try:
        pages = iter(())
        if completed < len(expected):
            pages = await cpu(iter_fragments, *source, completed=completed,
                              resume_at=expected[completed]["location"], cancelled=cancelled)
            streams.enter_context(closing(pages))
        while (fragment := await cpu(next, pages, None)) is not None:
            i = len(parts)
            measured = bool(fragment["records"])
            if i + 1 < len(expected) and chart_pair(fragment, expected[i + 1]):
                detail = await cpu(next, pages, None)
                if not chart_pair(fragment, detail):
                    raise ValueError("缺少同一图表的局部片段")
                if model:
                    results = await generate(partial(understand.understand_chart, overview=fragment, detail=detail))
                else:
                    results = [understand.extract(fragment), understand.extract(detail)]
                del detail
            elif "verifying" in checkpoint:
                results = [checkpoint.pop("verifying")]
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
                if part["location"] in prior:
                    preserve_review(part, prior[part["location"]])
                # Both views of a measured chart use the overview's records.
                # A crop cannot grant an independent visual reading of a number.
                part["pending"] = [] if measured else _candidates(part)
                if part["pending"] or part.get("_observations"):
                    # A foreground interruption during verification need not
                    # repeat the independent first reading of this page.
                    checkpoint["verifying"] = part
                    await cpu(save, checkpoint)
                    if checks is None:
                        # Open the bound source independently, once per pass.
                        # Advancing in source order avoids re-decoding earlier
                        # illustrations for every candidate in HTML or Office.
                        original = await cpu(reload) if reload else item
                        if original["data"] != item["data"] or original["related"] != item["related"]:
                            raise StaleRevision("复核原件已变化")
                        reread = await cpu(iter_fragments, original["name"], original["data"], original["related"],
                                           completed=i, resume_at=part["location"], cancelled=cancelled)
                        checks = enumerate(streams.enter_context(closing(reread)), i)
                        del original
                    evidence = await cpu(next, (page for index, page in checks if index == i), None)
                    await _verify(part, evidence, model, generate)
                    checkpoint.pop("verifying")
                part.pop("_scene", None)
                parts.append(part)
            await cpu(save, checkpoint)
    finally:
        await cpu(streams.close)
    if not parts or len(parts) != len(expected):
        raise ValueError("资料片段不完整")
    if cancelled():
        raise CancelledError
    await cpu(_defer_conflicts, parts)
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

    def _check(self, job):
        writes = self.vision.writes
        return (self.queue.cancelled(job) or not self.scheduler.available or self.vision._stop.is_set()
                or writes.draining or writes.closed)

    def _schedule_missing(self, revision):
        identities = self.vision.identities
        if not identities:
            return
        target_scan = revision, identities["text"], identities["visual"]
        if self.checked == target_scan:
            return
        entries = store.list_entries(self.repository)
        policies = {item["id"]: _policy(item, identities) for item in entries}
        queued = self.queue.active_ids(entries, policies)
        groups = defaultdict(list)
        for item in entries:
            if item["restriction"] or item["id"] in queued:
                continue
            target = identities["visual" if item.get("hasVisual") else "text"]
            if item.get("processor") != policies[item["id"]] or item.get("model") != target:
                groups[item["dataset"]].append(item["id"])
        for group in groups.values():
            for batch in store.batches(self.repository, group, revision):
                self.queue.enqueue(batch, revision)
        self.checked = target_scan

    def _current(self, item):
        existing = store.entry(self.repository, item["id"])
        if existing["restriction"] or existing["stamp"] != item["expectedStamp"]:
            raise StaleRevision("已跳过变化、撤下或重新审核的条目")
        return existing

    async def _process(self, probe, job, index, identities, pool):
        action = job["action"]
        item = job["items"][index]
        cancelled = partial(self._check, job)
        cpu = partial(_cpu, pool)
        if cancelled():
            raise CancelledError
        if action == "import" and not item["expected"]:
            result = await cpu(initial, await cpu(self.queue.load, job, index), cancelled)
        elif action in ("approve", "reject", "revoke"):
            result = await cpu(self._current, item)
            if action == "approve" and result["revision"] != job["baseRevision"]:
                raise StaleRevision("当前资料版本已变化，请刷新后重新确认")
            review(result, job)
        else:
            if action == "import":
                previous = None
                if (await cpu(self.repository.head)).revision != item["baseRevision"]:
                    await cpu(store.rebase, self.repository, {**item, "digest": item["expected"]})
            else:
                previous = await cpu(self._current, item)
            job["attemptPolicy"] = _policy(previous or item, identities)
            item = await cpu(self.queue.load, job, index)
            checkpoint = await cpu(self.queue.read, job, index)
            if previous is None and checkpoint and checkpoint.get("layout"):
                visual = any(fragment["visual"] for fragment in checkpoint["layout"])
                job["attemptPolicy"] = _policy({**item, "hasVisual": visual}, identities)

            def save(value):
                # The replacement's actual model is known only after its outline.
                job["attemptPolicy"] = value["processor"]
                self.queue.save(job, index, value)

            async def generate(request):
                if cancelled():
                    raise CancelledError
                return await self.vision.generate(probe, request, cancelled)

            result = await interpret(item, previous, checkpoint, identities, generate, save, cancelled,
                                     reload=partial(self.queue.load, job, index), pool=pool)
        if cancelled():
            raise CancelledError
        message = "已提取原文" if result["state"] == "pending" else "已处理，等待合并发布"
        await cpu(self.queue.save, job, index, result, complete=message)

    def _retry(self, job, errors):
        delay = self.queue.failures(job, errors)
        self.retry_job = job["id"] if delay else ""
        self.retry_at = time.monotonic() + delay

    @staticmethod
    def _error(job, index, exc):
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        policy = "" if isinstance(exc, StaleRevision) else job.get("attemptPolicy", "")
        return index, message or "模型处理失败，请重试", policy

    async def _wave(self, probe, job):
        identities = None
        if job["action"] in ("enrich", "reprocess") or job.get("replacement"):
            # A withdrawal can invalidate work while the model is offline. Retire
            # that hole immediately instead of waiting indefinitely for a slot.
            if self.repository.head().revision != job["baseRevision"]:
                first = job["items"][job["done"]]
                try:
                    if job.get("replacement"):
                        store.rebase(self.repository, {**first, "digest": first["expected"]})
                    else:
                        self._current(first)
                except StaleRevision:
                    if job["action"] != "enrich":
                        raise
                    self.queue.save(job, job["done"], {"state": "skipped"}, complete="跳过已变更的条目")
                    return
            if not self.vision._allowed() or not await probe.ready(self.scheduler.settings()["idleSeconds"]):
                raise _Pause
            identities = dict(await self.vision.prepare(probe))
        width = getattr(self.vision, "parallelism", 1)

        async def read(index):
            # An attempt belongs to this original, never the current position of another task.
            attempt = job.copy()
            try:
                await self._process(probe, attempt, index, identities, pool)
            except _FAILURES as exc:
                if self._check(job):
                    raise CancelledError from exc
                if isinstance(exc, StaleRevision) and job["action"] == "enrich":
                    await _cpu(pool, self.queue.save, job, index, {"state": "skipped"}, complete="跳过已变更的条目")
                else:
                    return self._error(attempt, index, exc)

        # One decoder thread per wave gives every Qt iterator a stable owner.
        # Only decoded business data crosses back to the inference event loop.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="knowledge-reader") as pool:
            indices = await _cpu(pool, self.queue.window, job, width)
            tasks = [asyncio.create_task(read(i)) for i in indices]
            try:
                outcomes = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                # A failed lane may have paused its siblings. Count the real
                # failure even in that case, after every lane has drained.
                if errors := [outcome for outcome in outcomes if isinstance(outcome, tuple)]:
                    self._retry(job, errors)
                for outcome in outcomes:
                    if isinstance(outcome, _Unreleased):
                        raise outcome
                raise
        # Splitting changes item indices and the claim. All sibling streams must be drained first.
        if errors := [outcome for outcome in outcomes if outcome]:
            self._retry(job, errors)

    async def _commit(self, probe, job):
        action = job["action"]
        cancelled = partial(self._check, job)
        if action == "withdraw":
            with self.scheduler.knowledge_work(publish=True):
                item = job["items"][0]
                store.withdraw(self.repository, self.scheduler.publisher, item["id"],
                               store.rebase(self.repository, item), cancelled)
            return True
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
                    return True
        items = []
        identities = None
        stale = set()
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
            if action in ("enrich", "reprocess") or job.get("replacement"):
                if identities is None:
                    identities = await self.vision.prepare(probe)
                policy = _policy({**entry, "hasVisual": result["hasVisual"]}, identities)
                job["attemptPolicy"] = policy
                if (result.get("processor") != policy or result.get("binding") != _binding(entry)
                        or result.get("model") != identities["visual" if result["hasVisual"] else "text"]):
                    stale.add(entry["id"])
                    continue
                if action != "import" and any(part.get("automatic") for part in result["fragments"]):
                    # Check the original bytes again after a restart or a long wait for siblings.
                    self.queue.load(job, i)
            source = self.queue.load(job, i) if action == "import" else entry
            items.append({**result, **source, "publicationReceipt": receipt})
        if stale:
            self.queue.reopen(job, stale)
            return False

        def stop_publish():
            # Recheck the worker through the reader preload and final cutover.
            # Initial extraction and human decisions do not require a live model.
            return cancelled() or (identities is not None and not self.vision.current())

        with self.scheduler.knowledge_work(publish=True):
            if identities and not self.vision.current():
                raise _Pause
            if action == "approve" and self.repository.head().revision != job["baseRevision"]:
                raise StaleRevision("当前资料版本已变化，请刷新后重新确认")
            outcome = store.publish(self.repository, self.scheduler.publisher, items, stop_publish)
        if action == "import" and (pending := [item["id"] for item in items if item["state"] == "pending"]):
            # Publication is durable. A later idle scan can recover a missed enqueue.
            try:
                self.queue.enqueue(pending, outcome["revision"])
            except (AdminError, OSError, ValueError, sqlite3.Error):
                self.checked = None
                self.scheduler.log.warning("资料已发布，将重新检查待理解的条目")
        return True

    async def step(self, probe, *, urgent_only=False):
        with self.scheduler.knowledge_work():
            job = self.queue.next_job(urgent_only=urgent_only)
            if not job:
                if not urgent_only:
                    self._schedule_missing(self.repository.head().revision)
                return False
            if job["id"] == self.retry_job and time.monotonic() < self.retry_at:
                return False
            try:
                if job["action"] == "withdraw" or job["done"] == len(job["items"]):
                    with self.queue.publishing(job):
                        if await self._commit(probe, job):
                            self.queue.finish(job)
                else:
                    await self._wave(probe, job)
            except (_Pause, _Unreleased, CancelledError):
                raise
            except _FAILURES as exc:
                if not self._check(job):
                    self._retry(job, [self._error(job, job["done"], exc)])
            return True
