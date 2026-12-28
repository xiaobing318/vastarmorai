"""S10 timed incremental check on a disposable, already running S8 corpus.

The orchestrator owns deployment, timeouts and the original file's SHA-256.
Pass an open Report bound to the selected model and the pre-import inventory
digest named "corpus". No manual update endpoint is used here.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import httpx

from tests import knowledge_live, materials_capture as capture, materials_installed as installed
from tests import materials_latency as latency, materials_live, materials_soak as soak, model_presets, resource_live
from tests.materials_versions import API, status
from tests.validation_report import Report
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES
from vastarmorai_service_manager import processes, state
from vastarmorai_service_manager.materials_sync import repository

_ZONE = ZoneInfo("Asia/Shanghai")
_NETWORK = ("networkErrors", "timeouts", "retries", "throttled", "redirects", "notModified")


def _now():
    return datetime.now(_ZONE)


def _owner(client, gateway, db):
    home = db.parents[2]
    config = home / "config/vastarmorai.json"
    _, runtime = materials_live._runtime(db, gateway)
    if (runtime["status"] != "running" or runtime["configPath"] != str(config)
            or runtime["endpoints"]["admin"] != str(client.base_url).rstrip("/")
            or db != state.data_dir(config, base=home / "data") / "materials.sqlite3"):
        raise ValueError("管理接口、私有实例与资料库不匹配")
    model_presets.owned_runtime(config, runtime, home.parent / "profile")
    return runtime


def _history(client, previous):
    rows = client.get(API + "/history").raise_for_status().json()["items"]
    added = [row for row in rows if row["id"] not in previous]
    if len(added) > 1 or added and added[0]["kind"] != "scheduled":
        raise ValueError("出现额外任务或非定时更新")
    return added[0] if added else None


def _seal(db, current, run, step):
    inventory = capture.inventory(db)
    with database.reader(db) as conn:
        head = database.read_head(conn)
        if (not inventory.pages or not inventory.assets or not inventory.documents or head.pending is not None
                or (head.active, head.revision) != (current["version"], current["revision"])):
            raise ValueError("原件数量或当前修订不符")
        if (conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or conn.execute("PRAGMA foreign_key_check").fetchone()):
            raise ValueError("SQLite 完整性检查失败")
        repository._check_version(conn, head.active)
        repository._check_revocations(conn, head.active)
        digest, = conn.execute("SELECT digest FROM versions WHERE id=? AND confirmed=1", (head.active,)).fetchone()
    run.event(step, digests={"activeCorpus": inventory.fingerprint, "edition": digest}, version=head.active,
              epoch=head.epoch, assets=inventory.assets, pages=inventory.pages, documents=inventory.documents,
              integrity=True, foreignKeys=True)
    return head, inventory


def _quiet(settings, current, logs, run_id, armed):
    progress = current["visionProgress"]
    if (settings["enabled"] is not armed or settings["hybrid"] is not False
            or settings["idleSeconds"] != capture.IDLE_SECONDS or current["hybridStatus"] != "disabled"):
        raise ValueError("原件隔离配置发生变化")
    if not armed:
        capture.check_idle(settings, progress, logs, run_id)
    elif (not (logs / run_id / "supervisor.log").is_file() or progress.get("active") or progress["unreleased"]
          or progress["done"] or latency._vision_events(logs, run_id)):
        raise ValueError("定时采集窗口内缺少日志或出现后台理解")
    if any(kind in ("loading", "dispatch") for _, kind, _ in latency._events(logs, run_id=run_id)):
        raise ValueError("原件采集实例启动了后台索引")


def _edit(client, config, enabled, daily_at):
    changes = {"enabled": enabled, "dailyAt": daily_at}
    body = {"revision": config["revision"], "settings": changes}
    updated = client.put(API + "/settings", json=body).raise_for_status().json()
    observed = installed.sync_settings(client)
    if (updated["revision"] == config["revision"] or observed["revision"] != updated["revision"]
            or observed["settings"] != config["settings"] | changes):
        raise ValueError("定时更新设置未按修订保存")
    return observed


def _next_at(client, due, *, draining=False):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = status(client)
        if current["running"] and not draining:
            raise ValueError("启停定时器期间出现意外任务")
        if not current["running"] and current["nextAt"] == (due.isoformat() if due else None):
            return current
        time.sleep(.5)
    raise TimeoutError("未确认调度器下一次运行时间")


def _progress(data):
    metrics = {k: data[k] for k in ("done", "total", "bytes", "pages", *_NETWORK) if type(data.get(k)) is int}
    metrics["networkCountsAvailable"] = "networkErrors" in metrics
    for phase in ("pages", "assets", "external", "compare"):
        if data.get("phase") == phase:
            metrics["phase_" + phase] = True
    return metrics


class _Session:
    def __init__(self, client, gateway, db, model, key, run):
        self.client, self.gateway, self.db = client, gateway, db
        self.model, self.key, self.run = model, key, run
        self.runtime = _owner(client, gateway, db)
        self.logs = db.parents[2] / "state/logs"
        self.run_id = self.runtime["runId"]
        self.config = installed.sync_settings(client)
        current = _next_at(client, None)
        _quiet(self.config["settings"], current, self.logs, self.run_id, False)
        self.before, original = _seal(db, current, run, "original")
        if original.fingerprint != run.digests.get("corpus"):
            raise ValueError("私有副本不匹配已绑定的 S8 原件摘要")
        # The model's preload and the five-second resource sampler are independent.
        resource_live._wait(client, model, lambda r, _: not r["requestsStale"] and not r["servicesStale"])
        history = client.get(API + "/history").raise_for_status().json()["items"]
        self.previous = {item["id"] for item in history}
        run.event("schedule-owner", digests={"runtime": sha256(self.run_id.encode()).hexdigest()},
                  priorTasks=len(self.previous), enabled=False)
        self.task = None
        self.minute = self.calls = self.last_sample = 0
        self.worker = None
        self.started = time.monotonic()

    def owner(self):
        current = _owner(self.client, self.gateway, self.db)
        if current["runId"] != self.run_id or current["supervisor"] != self.runtime["supervisor"]:
            raise ValueError("长测实例已经更换")
        return current

    @contextmanager
    def armed(self, due):
        """Restore our private schedule even when an accepted settings PUT loses its response."""
        original = self.config
        daily = due.strftime("%H:%M")
        self.owner()
        try:
            self.config = _edit(self.client, original, True, daily)
            _next_at(self.client, due)
            self.run.event("schedule-armed", dueEpoch=int(due.timestamp()), revisionChanged=True)
            yield
        finally:
            self.owner()
            actual = installed.sync_settings(self.client)
            if actual["settings"]["enabled"]:
                if actual["settings"]["dailyAt"] != daily:
                    raise ValueError("定时设置归属已变化")
                self.config = _edit(self.client, actual, False, original["settings"]["dailyAt"])
            if installed.sync_settings(self.client)["settings"] != original["settings"]:
                raise ValueError("定时窗口后未恢复原始配置")
            _next_at(self.client, None, draining=True)
            self.run.event("schedule-disabled", enabled=False, nextScheduled=False)

    def heartbeat(self, *, armed=False, chat=None):
        target = self.started + self.minute * 60
        if time.monotonic() < target:
            return
        metrics = dict(minute=self.minute, scheduledWindow=armed, ok=False, communicationFailure=False)
        try:
            if time.monotonic() >= target + 60:
                metrics["missed"] = True
                raise ValueError("长测心跳错过整分钟，禁止补采")
            runtime = self.owner()
            if installed.sync_settings(self.client) != self.config:
                raise ValueError("长测配置修订已改变")
            current = status(self.client)
            _quiet(self.config["settings"], current, self.logs, self.run_id, armed)
            if not armed and (current["running"] or current["nextAt"] or current["error"]):
                raise ValueError("定时窗口外出现更新任务或调度异常")
            progress = current["visionProgress"]
            info = knowledge_live._model(runtime, self.logs, progress, diagnostic=True, key=self.key, model=self.model)
            if self.worker is None:
                self.worker = processes.identity(info["workerPid"])
            if self.worker["pid"] != info["workerPid"] or not processes.is_alive(self.worker):
                raise ValueError("长测模型进程已更换")
            metrics.update(identityVerified=True, supervisorPeakBytes=info["supervisorPeakBytes"],
                           activeLanes=progress.get("active", 0), unreleased=progress["unreleased"],
                           releaseMs=progress["releaseMs"], cancelled=progress["cancelled"], resumed=progress["resumed"],
                           taskRunning=bool(current["running"]), **_progress(current.get("progress", {})))
            resources = {}
            self.last_sample = soak._resource_sample(self.client, self.model, self.last_sample, resources)
            metrics.update(ramObserved=resources["ramAvailableBytes"] is not None,
                           vramObserved=resources["vramFreeBytes"] is not None)
            for name, value in resources.pop("minimum").items():
                if value is not None:
                    metrics["min_" + name] = value
            metrics.update({k: v for k, v in resources.items() if type(v) in (int, float, bool)})
            asyncio.run(capture._read(self.gateway, self.model))
            metrics["mcp"] = True
            if chat is not None:
                request, metrics["firstTokenMs"] = latency._request(chat, self.model)
                if not request or metrics["firstTokenMs"] <= 0:
                    raise ValueError("普通问答缺少网关请求标识或有效首字时延")
                self.calls += 1
                metrics["foreground"] = True
            metrics["ok"] = True
            self.minute += 1
        except (httpx.HTTPError, OSError, TimeoutError):
            metrics["communicationFailure"] = True
            raise
        finally:
            self.run.event("schedule-minute", **metrics)

    def wait_task(self, due):
        latest = due + timedelta(minutes=installed.wait_minutes(self.config))
        timeout = time.monotonic() + (latest - _now()).total_seconds()
        tomorrow = (due + timedelta(days=1)).isoformat()
        while time.monotonic() < timeout:
            self.heartbeat(armed=True)
            current = status(self.client)
            if current["running"]:
                if (current["action"] != "update" or current["nextAt"] != tomorrow or _now() < due
                        or current["taskId"] in self.previous or (self.task and self.task != current["taskId"])):
                    raise ValueError("未观察到约定时段内的唯一增量任务")
                if not self.task:
                    item = _history(self.client, self.previous)
                    if not item or item["id"] != current["taskId"]:
                        raise ValueError("任务历史与运行进度不一致")
                    self.task = item["id"]
                    self.run.event("schedule-started", **_progress(current["progress"]))
            elif _now() >= due:
                item = _history(self.client, self.previous)
                if item and item["status"] != "running":
                    if (self.task and self.task != item["id"]) or current["nextAt"] != tomorrow:
                        raise ValueError("增量任务或下一次调度时刻已变化")
                    self.task = item["id"]
                    return
                if self.task or _now() > due + timedelta(seconds=30):
                    raise TimeoutError("未在预期时段自动提交更新任务")
            time.sleep(2)
        raise TimeoutError("定时增量超出配置的采集预算")

    def verify(self, due):
        time.sleep(5)  # Observe two more scheduler ticks with the restored configuration.
        current = _next_at(self.client, None)
        _quiet(self.config["settings"], current, self.logs, self.run_id, False)
        item = _history(self.client, self.previous)
        if not item or item["id"] != self.task or repository.Repository(self.db).last_slot() != due.isoformat():
            raise ValueError("未确认唯一新增的定时任务及已消费时段")
        task = materials_live.observe(self.client, self.task, wait=False)
        report = task["report"]
        capture._record(report, "timed", self.run)
        progress = _progress(task["progress"])
        self.run.event("timed-progress", **progress)
        network = _progress(report.get("collection", {}))
        self.run.event("timed-network", **network)
        started = datetime.fromisoformat(task["startedAt"])
        finished = datetime.fromisoformat(task["finishedAt"])
        if (task["kind"] != "scheduled" or task["status"] != "success" or item["status"] != "success" or current["error"]
                or not any(progress.get(k, 0) > 0 for k in ("done", "bytes", "pages", "total"))
                or not network["networkCountsAvailable"] or not report.get("complete") or report.get("errors")
                or not due <= started <= finished <= _now()
                or not all(report.get("coverage", {}).get(k, {}).get("parsed", 0) > 0 for k in CATEGORY_DIRECTORIES)
                or not all(report.get("counts", {}).get(k, 0) > 0 for k in ("pages", "requests"))):
            raise ValueError("定时增量未完成或主站覆盖不完整")
        published = installed._publication(report, current, self.before.active)
        head, result = _seal(self.db, current, self.run, "timed-sealed")
        if head.uuid != self.before.uuid:
            raise ValueError("定时任务更换了资料库身份")
        self.run.event("timed-publication", published=published, newScheduledTasks=1)
        return head, result


def sustain(client, gateway: str, db: Path, model: str, key: str, *, minutes=480, run: Report) -> capture.Inventory:
    """Perform one scheduled increment, then keep the same model and library live to the absolute deadline."""
    if not __debug__ or type(minutes) is not int or minutes < 480:
        raise ValueError("定时验收必须启用断言并持续至少 480 分钟")
    if run.info["model"] != model or not run.digests.get("corpus"):
        raise ValueError("需要绑定模型和 S8 原件摘要的运行记录")
    if not key:
        raise ValueError("需要与隔离服务一致的临时网关密钥")
    session = _Session(client, gateway, db, model, key, run)
    deadline = session.started + minutes * 60
    session.heartbeat()
    due = (_now() + timedelta(minutes=5)).replace(second=0, microsecond=0)
    with session.armed(due):
        session.wait_task(due)
    sealed = session.verify(due)
    with soak._ask(gateway, key) as chat:
        while session.minute < minutes:
            time.sleep(max(0, session.started + session.minute * 60 - time.monotonic()))
            session.heartbeat(chat=chat)
    time.sleep(max(0, deadline - time.monotonic()))
    session.owner()
    current = _next_at(client, None)
    config = installed.sync_settings(client)
    _quiet(config["settings"], current, session.logs, session.run_id, False)
    final = _seal(db, current, run, "final-sealed")
    task = _history(client, session.previous)
    if (time.monotonic() < deadline or session.minute != minutes or not session.calls or final != sealed
            or config != session.config or current["error"] or not processes.is_alive(session.worker)
            or not task or task["id"] != session.task or task["status"] != "success"):
        raise ValueError("定时增量后的持续运行证据不完整")
    run.event("schedule-complete", observedMinutes=session.minute, elapsedSeconds=time.monotonic() - session.started,
              foreground=session.calls, newScheduledTasks=1, enabled=False)
    return final[1]
