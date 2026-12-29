"""Acquire an unprocessed official snapshot through the real, private management API.

The evaluator owns the surrounding deployment and temporary workspace. This module
never creates a user profile, changes production settings, or contacts a site directly.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

from tests import customer_stack, materials_installed as installed, materials_latency, materials_live, materials_versions
from tests.materials_versions import API
from tests.validation_report import Report, digest_file
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES


# All peers record their creation as activity. Before starting the isolated service
# we select the ordinary one-hour idle threshold. Real reader calls extend it while
# waiting for a slow crawl. A gap or any dispatch invalidates the whole capture.
IDLE_SECONDS = 3600


def prepare(sync: dict, args, snapshot: Path | None, *, restart: bool) -> None:
    """Permit a fresh capture or a scheduled recheck of an explicitly pinned, frozen copy."""
    if (restart or sync["enabled"] or sync["hybrid"] or not (args.materials_only and args.live)
            or args.full_update or getattr(args, "context", None) is not None):
        raise ValueError("官网原件捕获仅允许新的隔离配置，关闭自动更新与混合索引")
    expected = getattr(args, "frozen_sha256", None)
    if snapshot is None:
        if expected is not None:
            raise ValueError("缺少定时复查所需的原件快照")
    elif not expected or not snapshot.is_file() or snapshot.is_symlink() or digest_file(snapshot) != expected:
        raise ValueError("待复查的冻结原件摘要不匹配")
    sync["idleSeconds"] = IDLE_SECONDS


@dataclass(frozen=True)
class Inventory:
    fingerprint: str
    documents: int
    pages: int
    assets: int
    restricted: int


def inventory(path: Path) -> Inventory:
    """Bind the common inputs independently of version numbers, machine paths and task timestamps."""
    h = sha256()
    totals = Counter()
    with database.reader(path) as db:
        head = database.read_head(db)
        if head.pending is not None or db.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone():
            raise ValueError("采集尚未结束")
        if db.execute("""SELECT 1 FROM documents WHERE section='Knowledge'
                         OR json_type(source,'$.understanding') IS NOT NULL
                         OR json_type(source,'$.summaryDisposition') IS NOT NULL
                         OR json_array_length(source,'$.reviewedFacts')>0
                         OR json_type(source,'$.knowledge') IS NOT NULL LIMIT 1""").fetchone():
            raise ValueError("对比库已含理解或审核产物")
        statements = {
            "documents": "SELECT path,raw,restriction FROM documents WHERE version=? ORDER BY path",
            "pages": "SELECT path,digest FROM source_pages WHERE version=? ORDER BY path",
            "assets": "SELECT url,digest FROM assets WHERE version=? ORDER BY url",
            "links": "SELECT path,position,url FROM links WHERE version=? ORDER BY path,position",
        }
        for key, query in statements.items():
            for row in db.execute(query, (head.active,)):
                totals[key] += 1
                if key == "documents" and row[2]:
                    totals["restricted"] += 1
                h.update(json.dumps([key, *row], separators=(",", ":"), ensure_ascii=False).encode() + b"\n")
    return Inventory(h.hexdigest(), totals["documents"], totals["pages"], totals["assets"], totals["restricted"])


def check_idle(settings: dict, progress: dict, logs: Path, run_id: str) -> None:
    if (settings.get("enabled") is not False or settings.get("hybrid") is not False
            or settings.get("idleSeconds") != IDLE_SECONDS):
        raise ValueError("采集配置改变，丢弃本轮原件")
    check_undispatched(progress, logs, run_id)


def check_undispatched(progress: dict, logs: Path, run_id: str) -> None:
    if not (logs / run_id / "supervisor.log").is_file():
        raise ValueError("缺少独立监管进程的调度证据")
    if (progress.get("active") or progress.get("unreleased") or progress.get("done")
            or materials_latency._vision_events(logs, run_id)):
        raise ValueError("发现后台模型参与，禁止作为原件基线")


def _record(result: dict, step: str, run: Report) -> None:
    """Log aggregate counters only. No URLs, server error strings or document names."""
    totals = result.get("counts", {})
    run.event(step, errors=len(result.get("errors", ())), missing=len(result.get("missingAssets", ())),
              complete=result.get("complete") is True, pending=result.get("pendingReviewCount", 0),
              **{key: totals[key] for key in ("pages", "assets", "bytes", "requests", "records") if key in totals})
    coverage = result.get("coverage", {})
    for section in CATEGORY_DIRECTORIES:
        stats = coverage.get(section, {})
        run.event(step + "-" + section, **{k: stats[k] for k in (
            "pages", "parsed", "discovered", "fields", "expectedAssets", "assets", "galleryImages",
            "images", "spreadsheets", "conflicts", "restricted", "partial") if k in stats})
    for part, fields in (("external", ("articles", "videos", "images", "pending", "checked", "failed")),
                         ("discovery", ("pages", "unsupported", "unlisted"))):
        values = result.get(part, {})
        run.event(step + "-" + part, **{
            key: len(values[key]) if isinstance(values[key], list) else values[key]
            for key in fields if type(values.get(key)) in (int, bool, list)})


async def _read(gateway: str, model: str) -> None:
    # This is an ordinary Tools/Call against the Materials MCP, never an inference.
    async with asyncio.timeout(60), customer_stack.connect(gateway, model) as chat:
        result = await chat.session.call_tool("get_products_info", {"query": "显卡"})
        if result.isError or result.structuredContent["status"] not in ("ok", "partial", "no_results"):
            raise ValueError("官网采集期间资料检索不可用")


def acquire(client, gateway: str, db: Path, model: str, target: Path, run: Report) -> Inventory:
    """Require two distinct completed updates. An unchanged second edition is valid."""
    _, runtime = materials_live._runtime(db, gateway)
    logs = db.parents[2] / "state/logs"
    latest = time.monotonic()
    task_ids = set()

    def observe():
        nonlocal latest
        status = materials_versions.status(client)
        config = installed.sync_settings(client)
        check_idle(config["settings"], status["visionProgress"], logs, runtime["runId"])
        if time.monotonic() - latest >= IDLE_SECONDS // 2:
            raise TimeoutError("采集观察中断，无法确保隔离")
        asyncio.run(_read(gateway, model))
        latest = time.monotonic()
        return config

    if target.exists() or target.is_symlink():
        raise FileExistsError("禁用覆盖已存在的捕获文件")
    inventory(db)
    for phase in ("full", "incremental"):
        config = observe()
        before = database.head(db)
        task = installed.begin_update(client, gateway)
        assert task and task not in task_ids
        task_ids.add(task)
        deadline = time.monotonic() + installed.wait_minutes(config) * 60
        while time.monotonic() < deadline:
            state = materials_versions.status(client)
            if not state["running"]:
                break
            assert state["taskId"] == task
            if time.monotonic() - latest >= 60:
                observe()
                progress = state.get("progress") or {}
                run.event(phase + "-progress", **{k: progress[k] for k in ("done", "total", "bytes", "pages")
                                                 if type(progress.get(k)) is int})
            time.sleep(2)
        else:
            raise TimeoutError("官网更新未在配置的时间预算内结束")
        row = materials_live.observe(client, task, wait=False)
        report = row["report"]
        _record(report, phase, run)
        if row["status"] != "success" or not report.get("complete") or report.get("errors"):
            raise ValueError("官网更新不完整，见分项计数")
        published = installed._publication(report, state, before.active)
        assert set(CATEGORY_DIRECTORIES) <= report["coverage"].keys()
        assert all(report["coverage"][key]["parsed"] > 0 for key in CATEGORY_DIRECTORIES)
        active = inventory(db)
        assert active.pages and active.assets and state["revision"] == database.head(db).revision
        run.event(phase + "-sealed", version=state["version"], published=published,
                  digests={"corpus": active.fingerprint}, pages=active.pages, documents=active.documents,
                  assets=active.assets, restricted=active.restricted)
        print(phase, state["version"], published, active, flush=True)
    observe()
    materials_versions.save_snapshot(client, db, target)
    frozen = inventory(target)
    if frozen != active:
        raise ValueError("原件导出内容与采集结果不一致")
    observe()
    run.event("frozen", digests={"file": digest_file(target), "corpus": frozen.fingerprint}, updates=len(task_ids))
    return frozen
