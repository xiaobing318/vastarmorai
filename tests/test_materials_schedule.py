"""No runtime, browser or network. Advance a simulated Shanghai clock and use a disposable local database."""
from __future__ import annotations

from contextlib import closing, nullcontext
from datetime import datetime, timedelta
import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest

from tests import deep_samples, materials_schedule as schedule, validation_report
from tests.validation_report import Report


class _Site:
    def __init__(self, path, fault):
        self.start = datetime(2026, 12, 31, 23, 55, 30, tzinfo=schedule._ZONE)
        self.due = self.start.replace(second=0) + timedelta(minutes=5)
        self.elapsed = 0
        self.fault = fault
        self.warmup = 5 if fault == "published" else 0
        self.db = path
        self.reader = []
        self.chat = []
        self.edits = []
        self.previous = [dict(id=str(i), kind="scheduled" if i % 2 else "update", status="success") for i in range(30)]
        self.settings = dict(enabled=False, dailyAt="03:00", hybrid=False, idleSeconds=3600, maxRoundMinutes=120)
        self.head = schedule.database.head(path)
        self.original = self.head.active
        self.consumed = False

    def now(self):
        return self.start + timedelta(seconds=self.elapsed)

    def sleep(self, interval):
        assert interval >= 0
        self.elapsed += interval

    def history(self):
        if self.now() < self.due or self.fault == "missing":
            return self.previous
        task = self.task()
        if self.fault == "duplicate":
            return [task, dict(task, id="extra"), *self.previous[:-2]]
        return [task, *self.previous[:-1]]

    def task(self):
        finished = self.due + timedelta(seconds=100)
        active = self.now() < finished
        if not self.consumed and self.fault != "slot":
            schedule.repository.Repository(self.db).advance_slot(self.due.isoformat())
            self.consumed = True
        report = dict(complete=True, errors=[], missingAssets=[], candidate=None,
                      counts=dict(requests=18, pages=14),
                      coverage={k: {"parsed": 1} for k in schedule.CATEGORY_DIRECTORIES},
                      collection=dict(networkErrors=2, retries=3, timeouts=1, private="secret-remote"))
        if not active and self.fault == "published":
            if self.head.active == self.original:
                repo = schedule.repository.Repository(self.db)
                repo.activate(repo.stage(self.original, {}), self.original)
                self.head = repo.head()
            report.update(candidate=self.head.active, published=self.head.active)
        if not active and self.fault == "seal":
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE versions SET digest=? WHERE id=?", ("0" * 64, self.head.active))
        if self.fault == "coverage":
            report["coverage"] = {}
        if self.fault == "network":
            report["collection"] = {}
        if self.fault == "incomplete":
            report.update(complete=False, errors=["secret-remote-error"])
        return dict(id="secret-job", kind="update" if self.fault == "manual" else "scheduled",
                    status="running" if active else "success",
                    progress={} if self.fault == "progress" else dict(phase="pages", done=12, bytes=5000),
                    startedAt=(self.due - timedelta(seconds=int(self.fault == "early"))).isoformat(),
                    finishedAt=None if active else finished.isoformat(), report=report)

    def serve(self, request):
        path = request.url.path
        if request.method == "PUT":
            assert path == schedule.API + "/settings"
            body = json.loads(request.content)
            assert body["revision"] == f"settings-{len(self.edits)}"
            desired = body["settings"]
            assert desired == (dict(enabled=False, dailyAt="03:00") if self.edits else dict(enabled=True, dailyAt="00:00"))
            self.edits.append(desired)
            self.settings.update(desired)
            if desired["enabled"] and self.fault == "lost":
                raise httpx.ReadTimeout("secret-response")
        else:
            assert request.method == "GET", "the timed increment must not submit a manual update"
        if path == schedule.API + "/settings":
            revision = len(self.edits)
            if self.fault == "revision" and revision == 1 and request.method == "PUT":
                revision = 0
            return httpx.Response(200, json=dict(settings=self.settings, revision=f"settings-{revision}"))
        if path == schedule.API + "/history":
            return httpx.Response(200, json=dict(items=self.history()))
        if path == schedule.API + "/report":
            assert request.url.params["id"] == self.task()["id"]
            return httpx.Response(200, json=self.task())
        if path == schedule.API + "/status":
            active = self.settings["enabled"]
            started = self.now() >= self.due and self.fault != "missing"
            running = active and started and self.task()["status"] == "running"
            next_at = self.due + timedelta(days=int(started), seconds=int(self.fault == "deadline"))
            progress = dict(active=0, done=0, cancelled=0, resumed=0, releaseMs=0, unreleased=0)
            if self.fault == "dispatch" and active:
                progress["active"] = 1
            return httpx.Response(200, json=dict(
                available=True, documentCount=2, assetCount=2, running=running, action="update" if running else None,
                taskId=self.task()["id"] if running else None, nextAt=next_at.isoformat() if active else None,
                error=None, visionProgress=progress, hybridStatus="disabled",
                progress=self.task()["progress"] if running else {},
                version=self.head.active, previousVersion=self.head.previous, revision=self.head.revision,
            ))
        assert path == schedule.soak.API_PATH + "/resources"
        record = dict(at=self.now().timestamp(), models=[
                          dict(role="embedding", name="Demo", status="sleeping", slots=1, active=0),
                          dict(role="main", name="Demo", status="loaded", slots=8, active=0)],
                      ramAvailable=2000, gpus=[dict(vramTotal=5000, vramUsed=4500)], volumes=[dict(free=3000)])
        return httpx.Response(200, headers={"Cache-Control": "no-store"}, json=dict(
            intervalSeconds=5, samples=[] if self.elapsed < self.warmup else [record], requests=[{"text": "secret-answer"}],
            stale=self.fault == "stale" and self.elapsed > 1280, servicesStale=False, requestsStale=False,
        ))


def _fixture(tmp_path, monkeypatch, fault=""):
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    logs = home / "state/logs/run"
    logs.mkdir(parents=True)
    (logs / "supervisor.log").touch()
    path = deep_samples.snapshot(home / "data/profile")
    # Give the synthetic manual one archived source page and reseal it.
    repo = schedule.repository.Repository(path)
    page = repo.put_blob(b"<html>offline test</html>")
    with closing(sqlite3.connect(path)) as db, db:
        version = repo.head().active
        db.execute("UPDATE documents SET source=json_set(source,'$.htmlSha256',?) WHERE version=?", (page, version))
        db.execute("INSERT INTO source_pages SELECT version,path,? FROM documents WHERE version=?", (page, version))
        schedule.repository._seal(db, version)
    site = _Site(path, fault)
    corpus = schedule.capture.inventory(path).fingerprint
    monkeypatch.setattr(validation_report, "_source", lambda: "test")
    report = Report(tmp_path / "reports", "S10", "scheduled", model="Demo",
                    digests={"corpus": "0" * 64 if fault == "digest" else corpus})
    monkeypatch.setattr(schedule, "_now", site.now)
    monkeypatch.setattr(schedule, "time", SimpleNamespace(monotonic=lambda: site.elapsed, sleep=site.sleep))
    monkeypatch.setattr(schedule.resource_live, "time", schedule.time)
    monkeypatch.setattr(schedule, "_owner", lambda *args: dict(runId="run", supervisor={"pid": 1}))
    monkeypatch.setattr(schedule.processes, "identity", lambda pid: dict(pid=pid))
    monkeypatch.setattr(schedule.processes, "is_alive", lambda record: True)
    monkeypatch.setattr(schedule.knowledge_live, "_model", lambda *args, **kw: dict(
        workerPid=1 + int(site.elapsed > 420 and fault == "replaced"), supervisorPeakBytes=600))

    async def read(gateway, model):
        site.reader.append(site.elapsed)

    def chat(client, model):
        assert not site.settings["enabled"] and site.now() > site.due
        site.chat.append(site.elapsed)
        if fault == "missed":
            site.sleep(121)
        if fault == "stream":
            raise httpx.ReadError("secret-connection")
        return "secret-foreground-id", 15

    monkeypatch.setattr(schedule.capture, "_read", read)
    monkeypatch.setattr(schedule.soak, "_ask", lambda *args: nullcontext("client"))
    monkeypatch.setattr(schedule.latency, "_request", chat)

    def run():
        transport = httpx.MockTransport(site.serve)
        with report.recording(), httpx.Client(base_url="http://localhost", transport=transport) as client:
            return schedule.sustain(client, "private-gateway", path, "Demo", "secret-key", run=report)

    return site, report, run


@pytest.mark.parametrize("published", (False, True))
def test_one_scheduled_increment_across_midnight_and_480_minute_window(tmp_path, monkeypatch, capsys, published):
    site, report, run = _fixture(tmp_path, monkeypatch, "published" if published else "")
    assert run() == schedule.capture.inventory(site.db)
    assert site.elapsed == site.warmup + 480 * 60
    assert site.reader == [site.warmup + i * 60 for i in range(480)]
    assert site.chat == site.reader[7:] and len(site.edits) == 2
    assert not site.settings["enabled"] and site.settings["dailyAt"] == "03:00"
    text = report.path.read_text()
    assert "secret-" not in text and "private-gateway" not in text and str(tmp_path) not in text
    assert capsys.readouterr().out == ""
    records = [json.loads(line) for line in text.splitlines()]
    steps = {record["step"]: record["metrics"] for record in records}
    assert steps["timed-network"]["timeouts"] == 1 and steps["timed-network"]["networkErrors"] == 2
    assert steps["timed-publication"] == {"newScheduledTasks": 1, "published": published}
    assert (steps["timed-sealed"]["version"] > steps["original"]["version"]) is published
    assert steps["schedule-complete"]["observedMinutes"] == 480 and records[-1]["step"] == "passed"
    heartbeats = [r["metrics"] for r in records if r["step"] == "schedule-minute"]
    assert len(heartbeats) == 480 and all(m["mcp"] and m["identityVerified"] for m in heartbeats)
    assert any(m["taskRunning"] and m["done"] > 0 for m in heartbeats)
    assert all(m["min_vramFreeBytes"] == 500 and m["min_ramAvailableBytes"] == 2000 for m in heartbeats)


@pytest.mark.parametrize("fault", [
    "digest", "lost", "manual", "duplicate", "missing", "slot", "deadline", "early", "revision",
    "coverage", "incomplete", "stale", "replaced", "dispatch", "progress", "seal", "stream", "missed", "network",
])
def test_bad_capture_or_missed_schedule_cannot_pass_or_trigger_a_second_job(tmp_path, monkeypatch, fault):
    site, report, run = _fixture(tmp_path, monkeypatch, fault)
    with pytest.raises((ValueError, AssertionError, TimeoutError, httpx.TransportError)):
        run()
    assert not site.settings["enabled"]
    assert len(site.edits) == (0 if fault == "digest" else 2)
    text = report.path.read_text()
    assert "secret-" not in text and "private-gateway" not in text
    assert json.loads(text.splitlines()[-1])["step"] == "failed"
    if fault in ("stream", "missed"):
        last = json.loads(text.splitlines()[-2])
        assert last["step"] == "schedule-minute" and not last["metrics"]["ok"]
        assert last["metrics"]["communicationFailure"] is (fault == "stream")
        assert last["metrics"].get("missed", False) is (fault == "missed")


def test_preflight_requires_the_bound_model_and_cannot_shorten_the_window():
    report = SimpleNamespace(info={"model": "Demo"}, digests={"corpus": "1" * 64})
    with pytest.raises(ValueError, match="480"):
        schedule.sustain(None, "", None, "Demo", "", minutes=479, run=report)
    with pytest.raises(ValueError, match="模型"):
        schedule.sustain(None, "", None, "Other", "", run=report)


def test_wrong_admin_origin_is_rejected_before_settings_access(tmp_path, monkeypatch):
    db = tmp_path / "data/profile/materials.sqlite3"
    runtime = dict(status="running", configPath=str(tmp_path / "config/vastarmorai.json"),
                   endpoints=dict(admin="http://127.0.0.1:5000"))
    monkeypatch.setattr(schedule.materials_live, "_runtime", lambda *args: (None, runtime))
    with pytest.raises(ValueError, match="管理接口"):
        schedule._owner(SimpleNamespace(base_url="http://127.0.0.1:5001/"), "gateway", db)
