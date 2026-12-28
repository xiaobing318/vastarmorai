"""Run §7.3 against an already enrolled, disposable deployment. No CLI or service startup.

Use exercise(client, gateway, db, model, key, run=open_report, seed=seed) inside
materials_installed.deployment with live=True for the DEBUG traces, an empty
intake and automatic updates disabled. Only source files go to intake. The runner reads
the sealed copies, actual fragments and private traces locally, and emits only
identities, counts and flags. The enclosing deployment owns final cleanup.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import re
import secrets
import time

import httpx

from tests import materials_controls as controls
from tests import knowledge_live, materials_evidence as evidence, materials_gold as gold
from tests import materials_installed as installed, materials_schedule, scenario_fixtures as fixtures
from tests.validation_report import Report
from vastarmorai_mcp_materials import database, evidence_projection, manual_frames
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_frames, knowledge_motion, knowledge_store,
)
from vastarmorai_service_manager.materials_sync.conversion_sandbox import ConversionError
from vastarmorai_service_manager.materials_sync.repository import Repository


_BASE = knowledge_live._BASE
_COUNT = 44
_DISCARDED = re.compile(r"wave=(\d+) request=(\d+) slot=(\d+)")
_UNSUPPORTED = ("暂不支持该文件格式", "暂不支持此动画格式", "缺少本机文件解码组件", "离线转换工具或进程隔离不可用")


_QUALITY = ("eligible", "covered", "visualEligible", "visualCovered", "withheld", "unconfirmed",
            "applicationSignals", "modelSignals", "unresolved", "insufficient", "diagnosticErrors")


class CoverageGap(ValueError):
    """All uploads and measurements finished, including one or more failed checks."""


def _quality(case, report, diagnostics):
    """Keep missing evidence distinct from pipeline failure and diagnostic signals."""
    eligible = case.facts if case.expected == "accept" else ()
    rows = report["facts"] if eligible else ()
    counts = Counter(eligible=len(eligible), visualEligible=sum(bool(f.visual) for f in eligible),
                     applicationSignals=diagnostics.get("application_signal", 0),
                     modelSignals=diagnostics.get("model_signal", 0),
                     unresolved=diagnostics.get("unresolved", 0),
                     insufficient=diagnostics.get("insufficient", 0),
                     diagnosticErrors=diagnostics.get("probeError", 0))
    for fact, row in zip(eligible, rows, strict=True):
        if row["status"] == "covered":
            counts["covered"] += 1
            counts["visualCovered"] += int(bool(fact.visual))
        elif row["status"] == "unconfirmed":
            counts["unconfirmed"] += 1
        elif row["status"] in ("restricted", "public_filtered"):
            counts["withheld"] += 1
    return {k: counts[k] for k in _QUALITY}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _identity(client, gateway, db):
    """Bind every write to the current runner, its own workspace and both live listeners."""
    stack = db.parents[3]
    _require(isinstance(client, installed.AdminClient) and not client.follow_redirects
             and stack in installed._INITIALIZED and db.parents[2] == stack / "home"
             and (installed._workspace(stack), installed._directory_id(stack),
                  *(installed._directory_id(stack / area) for area in installed._AREAS))
             == installed._INITIALIZED[stack],
             "仅可使用本进程创建的隔离验收会话")
    runtime = materials_schedule._owner(client, gateway, db)
    return runtime["runId"], database.head(db).uuid


def _worker(client, gateway, db, model, key):
    runtime = materials_schedule._owner(client, gateway, db)
    current = materials_schedule.status(client)
    _require(not current["running"] and current["nextAt"] is None
             and not current["visionProgress"]["unreleased"], "合成测试存在其他更新任务或槽释放异常")
    info = knowledge_live._model(runtime, db.parents[2] / "state/logs", current["visionProgress"],
                                 diagnostic=True, key=key, model=model, requested=current["reasoning"]["savedByStage"])
    return processes.identity(info["workerPid"])


def _completed(directory, model, library, start):
    """Cross-check completed, non-discarded requests without printing per-request data."""
    sent, done, discarded = {}, {}, set()
    for path in checked_path(directory).glob("supervisor.log*"):
        _require(checked_path(path).is_file() and path.stat().st_nlink == 1, "隔离日志来源不符")
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if match := evidence._OUT.search(line):
                    name, purpose, level, stamp, wave, request, slot, field = match.groups()
                    if int(request) < start:
                        continue
                    uid = wave, request, slot
                    _require(name == model and uid not in sent and int(wave) <= int(request) <= int(stamp)
                             and field == ("omitted" if level == "webui-max" else "present"),
                             "实发模型或档位不符")
                    meta = evidence._metadata(line[match.end():], purpose, library)
                    sent[uid] = int(stamp), (purpose, meta["position"], meta["input"], level, meta["execution"])
                elif match := evidence._DONE.search(line):
                    stamp, purpose, wave, request, slot = match.groups()
                    if int(stamp) >= start:
                        uid = wave, request, slot
                        _require(uid not in done, "后台完成记录重复")
                        done[uid] = int(stamp), purpose
                elif "materials-vision-policy" in line and "resultDiscarded=1" in line:
                    discarded.add(_DISCARDED.search(line).groups())
    return {event for uid, (stamp, event) in sent.items() if uid in done and uid not in discarded
            and stamp <= done[uid][0] <= time.monotonic_ns() and done[uid][1] == event[0]}


def _stages(entry, completed):
    """A stored input digest alone is insufficient proof of a finished model operation."""
    seen = {(kind, position, level) for kind, position, _, level, _ in completed}
    reviewed = 0
    for part in entry["fragments"]:
        stages = part.get("actualByStage", {})
        position = evidence.position_digest(part.get("inputDigest"))
        if not part.get("inputDigest") or "validity" not in stages or not stages.keys() & {"understand", "confirm"}:
            return False, reviewed
        proposals = any(part.get(k) for k in ("candidates", "records", "observationCandidates", "proofs"))
        if proposals and "verify" not in stages:
            return False, reviewed
        for purpose, effort in stages.items():
            kinds = ("align", "verify") if purpose == "verify" else (purpose,)
            if not any((kind, position, effort or "webui-max") in seen for kind in kinds):
                return False, reviewed
        if "verify" in stages:
            reviewed += 1
        for proof in part.get("proofs", ()):
            if (proof.get("manual") or proof.get("effort") != stages.get("verify") or proof["stage"] != "verify"
                    or not any((kind, position, proof["input"], proof["effort"] or "webui-max", proof["execution"])
                               in completed for kind in ("align", "verify"))):
                return False, reviewed
            if proof["decision"] == "supported":
                evidence._link(dict(proof, sourcePosition=part["inputDigest"], actualByStage=stages), completed)
    return bool(entry["fragments"]), reviewed


def _read(repo, row, revision, case, cancelled):
    item = knowledge_store.entry(repo, row["id"], revision=revision)
    data, related = knowledge_store.original(repo, row["id"], revision=revision, allow_restricted=True)
    _require(item["id"] == row["id"] and item["revision"] == revision and item["name"] == case.name
             and item["dataset"] == row["dataset"] and not related
             and item["stamp"] == row["stamp"] and item["digest"] == row["digest"] == case.digest
             and data == case.data, "录入原件或理解副本绑定不符")
    frames = knowledge_frames.open_reader(repo, item) if manual_frames.required(item) else None
    fragments = list(knowledge_files.iter_fragments(case.name, data, related, manual=True, frames=frames,
                                                   product_columns=bool(item.get("columnReader")), cancelled=cancelled))
    _require(repo.head().revision == revision, "读取合成原件时资料修订已变化")
    return item, fragments


def _unavailable(message):
    return any(word in message for word in _UNSUPPORTED)


def _probe(case, cancelled, converters):
    """Recheck only rejected inputs. Successful originals always reuse their published PNGs."""
    ext = manual_frames.suffix(case.name)
    if ext in manual_frames.MOTION:
        tools = converters or knowledge_frames._tools("ffmpeg", knowledge_motion.FFMPEG_VERSION)
        return knowledge_motion.iter_frames(case.name, case.data, cancelled, tools=tools)
    if ext == ".pdf":
        return knowledge_frames._pdf(case.data, cancelled)
    return knowledge_files.iter_fragments(case.name, case.data, manual=True, cancelled=cancelled)


def _expected_error(case, code, message, cancelled=None, converters=None):
    """Only a genuine input validation error can satisfy a negative control."""
    if case.expected != "reject" or _unavailable(message):
        return False
    if code == 413:
        return case.key == "bytes"
    if code not in (400, 0):
        return False
    # The local reader must independently reject the same bytes for the same reason.
    try:
        for _ in _probe(case, cancelled, converters):
            pass
    except ConversionError:
        # A missing sandbox, a timeout or an unsuccessful tool invocation proves no input defect.
        return False
    except ValueError as exc:
        return bool(str(exc)) and str(exc) == message
    return False


def _measure(case, item):
    """Convert observed source microseconds to the evaluator's millisecond time base."""
    manual_frames.references(item)
    manifest = item["frameSet"]
    _require(manifest["durationUs"] == sum(case.frame_ms) * 1000, "封存画面的总时长与原件不符")
    times = {}
    for sample in manifest["frames"]:
        ordinal, at = sample["frame"], sample["atUs"]
        _require(ordinal <= len(case.frame_ms) and at == sum(case.frame_ms[:ordinal - 1]) * 1000,
                 "封存画面的帧号与原始显示时间不符")
        times[sample["location"]] = ordinal, at // 1000
    return times


def _timeline(case, fragments, frames):
    """Require a measured, unique, ordered timeline across every overview, including endpoints."""
    if not case.frame_ms:
        return True
    labels = [f["location"] for f in fragments if f.get("image") and " 局部 " not in f["location"]]
    if not frames or set(frames) != set(labels) or not 1 <= len(labels) <= 8:
        return False
    previous = 0
    for label in labels:
        ordinal, stamp = frames[label]
        if (type(ordinal) is not int or type(stamp) is not int
                or not previous < ordinal <= len(case.frame_ms) or not previous and ordinal != 1
                or not sum(case.frame_ms[:ordinal - 1]) <= stamp < sum(case.frame_ms[:ordinal])):
            return False
        previous = ordinal
    return previous == len(case.frame_ms)


class _Session:
    def __init__(self, client, gateway, db, model, key, run, deadline, stop):
        self.client, self.gateway, self.db, self.model = client, gateway, db, model
        self.run, self.deadline, self.stop = run, deadline, stop
        self.check()
        self.identity = _identity(client, gateway, db)
        self.worker = _worker(client, gateway, db, model, key)
        self.repo = Repository(db)
        self.logs = db.parents[2] / "state/logs" / self.identity[0]
        self.attempts = []
        self.uploaded = Counter()
        self.failed = 0
        self.replay = None
        self.current = self.status()
        _require(not self.current["entries"] and
                 not any(j["status"] not in ("completed", "cancelled") for j in self.current["jobs"])
                 and not any(b["status"] in ("open", "conflict", "cancelling") for b in self.current["batches"]),
                 "合成集需要无录入资料且无在途批次的独立实例")

    def check(self):
        if self.stop and self.stop():
            raise InterruptedError("合成集验收已停止")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("合成集验收超过约定时限")
        return False

    def guard(self):
        _require(_identity(self.client, self.gateway, self.db) == self.identity
                 and processes.is_alive(self.worker), "运行实例、模型进程或资料库已切换")

    def status(self, *, cleanup=False):
        # The active generation can switch after the HTTP snapshot, before the local read.
        for _ in range(10):
            if not cleanup:
                self.check()
            self.guard()
            state = knowledge_live._status(self.client)
            if state["revision"] == self.repo.head().revision:
                return state
        raise ValueError("管理接口与资料修订不符")

    def post(self, route, *, cleanup=False, **kwargs):
        if not cleanup:
            self.check()
        self.guard()
        limit = 60 if cleanup else min(60, max(.01, self.deadline - time.monotonic()))
        reply = self.client.post(_BASE + route, timeout=limit, **kwargs)
        if route == "upload" and reply.status_code in (400, 413):
            error = reply.json()
            _require(error.get("error") == ("invalid_fields" if reply.status_code == 400 else "request_too_large"),
                     "上传未返回可核对的文件校验结果")
            return reply.status_code, error.get("detail", "")
        _require(reply.status_code == 200, "资料录入管理接口失败")
        return reply.json()

    def wait(self, uid, *, cleanup=False):
        notice = 0
        limit = time.monotonic() + 60 if cleanup else self.deadline
        while True:
            self.current = self.status(cleanup=cleanup)
            batch, = (b for b in self.current["batches"] if b["id"] == uid)
            jobs = [j for j in self.current["jobs"] if j.get("batchId") == uid]
            failures = [j for j in jobs if j["status"] in ("failed", "paused") or j.get("summaryWait")]
            now = time.monotonic()
            if now >= notice:
                active = sum(j["status"] in ("queued", "running") for j in jobs)
                self.run.event("synthetic.progress", batchSize=batch["total"], done=batch["done"],
                               ready=batch["understood"], pendingJobs=active, failedJobs=len(failures),
                               cleaning=cleanup, uploads=self.uploaded.total())
                notice = now + 30
            if cleanup:
                if batch["status"] == "cancelled":
                    return batch, []
                _require(batch["status"] == "cancelling", "合成批次撤销未完成")
            elif failures or batch["status"] != "open":
                return batch, failures
            if now >= limit:
                raise TimeoutError("等待合成资料批次超时")
            time.sleep(min(1, limit - now))

    def cancel(self, uid, dataset):
        """Resolve lost acknowledgements by reading. Never repeat a commit or upload."""
        self.current = self.status(cleanup=True)
        batch = next((b for b in self.current["batches"] if b["id"] == uid), None)
        if batch is None:
            result = self.post("control", json={"id": uid, "action": "cancel"}, cleanup=True)
        else:
            _require(batch["dataset"] == dataset and batch["status"] in ("open", "cancelled", "completed"),
                     "无法安全确认批次撤销目标")
            if batch["status"] != "open":
                return
            result = self.post("cancel-batch", json={"batchId": uid, "revision": batch["revision"]}, cleanup=True)
            self.wait(uid, cleanup=True)
        _require(result["ok"], "未能回收本次合成录入")
        self.run.event("synthetic.cancelled", committed=bool(batch))

    def score(self, case, dataset, completed, *, error=None, complete=False):
        rows = [r for r in self.current["entries"] if r["dataset"] == dataset and r["name"] == case.name]
        rejected = error is not None and not rows
        item, fragments = None, []
        valid, reviewed = False, 0
        if rows:
            row, = rows
            item, fragments = _read(self.repo, row, self.current["revision"], case, self.check)
            try:
                valid, reviewed = _stages(item, completed)
            except (AssertionError, ValueError, KeyError, TypeError):
                # Input coverage is still meaningful if a model trace cannot be verified.
                valid = False
        frames = _measure(case, item) if case.frame_ms and fragments else None
        if frames and self.frame_times:
            _require(self.frame_times(case, fragments) == frames, "独立帧号与封存时间位置不一致")
        timeline = _timeline(case, fragments, frames)
        report = gold.evaluate(case, item, fragments, rejected=rejected, frames=frames, supports=self.supports,
                               report=self.run)
        diagnostics = {}
        if self.replay is not None and complete and valid and timeline and item and fragments and any(
                fact["status"] == "unconfirmed" for fact in report["facts"]):
            from tests import materials_attribution

            diagnostics = materials_attribution.probe(self.replay, self.run, case, item, fragments, frames, report)
        metrics = report["metrics"]
        unsafe = metrics["unsafePublic"] or metrics["forbiddenPublic"] or metrics["forbiddenInput"]
        if case.expected == "reject":
            ok = rejected and metrics["rejectedCleanly"] and _expected_error(
                case, *error, cancelled=self.check, converters=self.converters)
        else:
            ok = (complete and item is not None and valid and timeline and metrics["bound"]
                  and item["state"] == "ready"
                  and item["model"] and not item.get("skipped") and not unsafe
                  and len(report["facts"]) == len(case.facts)
                  and all(f["metrics"]["inputMatched"] and f["status"] in (
                      "unconfirmed", "covered", "restricted", "public_filtered") for f in report["facts"]))
        counts = dict(ok=bool(ok), submitted=self.uploaded[case.key], expectedReview=case.expected == "review",
                      rejected=rejected, unsupported=bool(error and _unavailable(error[1])),
                      http=error[0] if error else 200, complete=complete, verifiedStages=valid,
                      timeline=timeline, frames=len(frames or ()), fragments=len(fragments),
                      reviewedFragments=reviewed, expectedReject=case.expected == "reject",
                      **_quality(case, report, diagnostics))
        return counts, report

    def record(self, case, dataset, completed, error, complete):
        try:
            counts, report = self.score(case, dataset, completed, error=error, complete=complete)
        except (ValueError, AssertionError, TypeError, KeyError) as exc:
            # A single bad copy or malformed proof must not hide subsequent cases.
            counts = dict(ok=False, submitted=self.uploaded[case.key], invalidEvidence=True,
                          unsupported=isinstance(exc, ValueError) and _unavailable(str(exc)))
            report = None
        self.attempts.append(dict(case=case.key, counts=counts, gold=report))
        self.failed += int(not counts["ok"])
        self.run.event("synthetic.result." + case.key, digests={"source": case.digest}, **counts)

    def submit(self, cases, dataset):
        self.current = self.status()
        # Intake binds an open draft to one CSRF owner. Renew at the batch boundary.
        if self.client._password and self.client._renew_at - time.monotonic() < 300:
            self.client.login(self.client._password)
        prior = [r for r in self.current["entries"] if r["dataset"] == dataset]
        uid = secrets.token_hex(16)
        body = dict(dataset=dataset, mode="append" if prior else "new",
                    revision=self.current["revision"], operationId=uid)
        start = time.monotonic_ns()
        errors, accepted = {}, []
        complete = False
        try:
            _require(self.post("create", json=body)["id"] == uid, "录入操作标识不一致")
            for case in cases:
                self.run.event("synthetic.upload." + case.key, digests={"source": case.digest},
                               size=len(case.data), attempt=self.uploaded[case.key] + 1)
                result = self.post("upload", params={"id": uid, "name": case.name}, content=case.data,
                                   headers={"Content-Type": "application/octet-stream"})
                self.uploaded[case.key] += 1
                if isinstance(result, tuple):
                    errors[case.key] = result
                    continue
                _require(result["name"] == case.name and result["size"] == len(case.data)
                         and result["change"] == "new" and not result["warnings"], "上传结果不符")
                accepted.append(case)
            if accepted:
                reply = self.post("commit", json={"id": uid})
                _require(reply["ok"] and reply["batchId"] == uid, "提交回执不符")
                batch, failures = self.wait(uid)
                _require(batch["dataset"] == dataset and batch["total"] == len(accepted), "批次范围不符")
                if failures:
                    if (len(accepted) == len(failures) == 1 and batch["done"] == 0
                            and not any(r["dataset"] == dataset for r in self.current["entries"])):
                        job = failures[0]
                        if job["action"] == "import" and job["status"] == "failed" and not job.get("summaryWait"):
                            errors[accepted[0].key] = (0, job["message"])
                else:
                    complete = (batch["status"] == "completed" and batch["done"] == batch["understood"]
                                == len(accepted) and not any(batch[k] for k in ("partial", "retained", "skipped")))
        finally:
            if not complete:
                self.cancel(uid, dataset)
        self.check()
        completed = _completed(self.logs, self.model, self.identity[1], start) if complete else set()
        for case in cases:
            self.record(case, dataset, completed, errors.get(case.key), complete and case in accepted)

    def mixed(self, cases, seed, dataset):
        def active():
            rows = [r for r in self.current["entries"] if r["dataset"] == dataset]
            return {r["name"]: r for r in rows}

        for ordinal, step in enumerate(fixtures.mixed_steps(seed), 1):
            if step.action == "submit":
                self.submit([cases[k] for k in step.keys], dataset)
            else:
                for k in step.keys:
                    self.current = self.status()
                    row = active().get(cases[k].name)
                    if row is None:
                        self.failed += 1
                        continue
                    _require(row["digest"] == cases[k].digest, "撤销目标已变化")
                    body = dict(dataset=dataset, revision=self.current["revision"], scope="entry", id=row["id"])
                    _require(self.post("delete-preview", json=body) == dict(body, count=1), "撤销预览范围不符")
                    result = self.post("delete", json=body)
                    self.current = self.status()
                    _require(result["ok"] and result["count"] == 1 and result["revision"] == self.current["revision"],
                             "撤销回执或修订不符")
            targets = {cases[k].name: cases[k].digest for k in step.active}
            matches = {n: r["digest"] for n, r in active().items()} == targets
            self.failed += int(not matches)
            self.run.event("synthetic.mixed", stepNumber=ordinal, active=len(active()), matches=matches,
                           expectedConflict=step.expected == "conflict", withdraw=step.action == "withdraw")


def exercise(client, gateway: str, db: Path, model: str, key: str, *, run: Report, seed=0,
             timeout=24 * 3600, stop=None, supports=None, frame_times=None, converters: Path | None = None,
             attribute=False) -> dict:
    """Use a single wall-time budget in seconds. stop() is cooperative.

    supports(fact, public_value) supplies independent semantic judgments.
    Optional frame_times(case, views) must agree with the sealed ordinals and timestamps.
    Use the verified converter bundle to independently check rejected video bytes.
    """
    _require(__debug__ and key and run.info["model"] == model and type(timeout) in (int, float)
             and math.isfinite(timeout) and timeout > 0, "合成验收参数或报告绑定无效")
    start = time.monotonic()
    if stop and stop():
        raise InterruptedError("合成集验收已停止")
    pack = fixtures.cases(seed, include_large=True)
    cases = {case.key: case for case in pack}
    _require(len(pack) == len(cases) == len({c.name for c in pack}) == _COUNT, "合成样本有缺失或重复")
    steps = fixtures.mixed_steps(seed)
    expected = Counter(c.key for c in pack if c.group != "mixed")
    expected.update(k for s in steps if s.action == "submit" for k in s.keys)
    _require(set(expected) == cases.keys() and expected.total() == _COUNT + 1, "合成集执行计划不完整")
    digest = evidence_projection.digest(dict(
        seed=seed, cases=[[c.key, c.name, c.digest, c.expected, c.forbidden, c.frame_ms, [asdict(f) for f in c.facts]]
                          for c in pack], steps=[asdict(step) for step in steps]))
    run.event("synthetic.start", digests={"syntheticCorpus": digest}, seed=seed, samples=len(pack))
    session = None
    finished = False
    try:
        session = _Session(client, gateway, db, model, key, run, start + timeout, stop)
        session.supports = controls.labelled_visual if attribute and supports is None else supports
        session.frame_times = frame_times
        session.converters = converters
        if attribute:
            from tests import materials_attribution

            session.replay = materials_attribution.pin(db, gateway, key, model, run)
        prefix = "合成验收-" + secrets.token_hex(6)
        for n, case in enumerate(pack):
            if case.group != "mixed":
                session.submit([case], f"{prefix}-{n}")
        session.mixed(cases, seed, prefix + "-mixed")
        session.check()
        session.guard()
        _require(session.uploaded == expected and len(session.attempts) == expected.total(), "合成样本未逐项完成")
        _require(_worker(client, gateway, db, model, key) == session.worker,
                 "合成验收期间模型身份已变化")
        session.check()
        finished = True
    except httpx.HTTPError as exc:
        run.event("synthetic.network", timeout=isinstance(exc, httpx.TimeoutException))
        raise RuntimeError("隔离服务请求失败，未重发操作") from None
    finally:
        run.event("synthetic.end", finished=finished, uploads=session.uploaded.total() if session else 0,
                  distinct=len(session.uploaded) if session else 0, evaluated=len(session.attempts) if session else 0,
                  failures=session.failed if session else 0, elapsedSeconds=time.monotonic() - start)
    quality = Counter()
    for attempt in session.attempts:
        counts = attempt["counts"]
        quality.update({k: counts.get(k, 0) for k in _QUALITY})
    quality = dict(quality, processingComplete=not session.failed, visualCriterion=session.supports is not None,
                   qualityComplete=not session.failed and quality["eligible"] == quality["covered"]
                   and not quality["applicationSignals"] and not quality["diagnosticErrors"]
                   and (not quality["visualEligible"] or session.supports is not None))
    run.event("synthetic.quality", **quality)
    if not quality["qualityComplete"]:
        raise CoverageGap("合成集存在未决项目或异常，见逐项金标、处理和归因记录")
    return dict(seed=seed, corpus=digest, results=session.attempts, quality=quality)
