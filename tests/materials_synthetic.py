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
import json
import math
from pathlib import Path
import re
import secrets
import time

import httpx

from tests import materials_controls as controls
from tests import knowledge_live, materials_evidence as evidence, materials_gold as gold
from tests import materials_installed as installed, materials_schedule, materials_stages as stages
from tests import materials_poll, materials_traces as traces, scenario_fixtures as fixtures
from tests.validation_report import Report
from vastarmorai_mcp_materials import database, evidence_projection, manual_frames
from vastarmorai_service_manager import processes
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_frames, knowledge_motion, knowledge_store, knowledge_understand, reasoning_policy,
)
from vastarmorai_service_manager.materials_sync.conversion_sandbox import ConversionError
from vastarmorai_service_manager.materials_sync.pipeline import assessment
from vastarmorai_service_manager.materials_sync.repository import Repository
from vastarmorai_service_manager.materials_sync.vision_execution import digest as wire_digest


_BASE = knowledge_live._BASE
_COUNT = 44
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
    profile = current["reasoning"]
    levels, saved = profile["levels"], profile["savedByStage"]
    info = knowledge_live._model(runtime, db.parents[2] / "state/logs", current["visionProgress"],
                                 diagnostic=True, key=key, model=model, requested=saved)
    _require(profile["ready"] and profile["model"] == model and profile["multimodal"]
             and re.fullmatch("[a-f0-9]{64}", profile["identity"]) and info["valid"] == levels
             and stages.effective(levels, saved) == profile["effectiveByStage"], "合成模型或有效推理档位不符")
    return processes.identity(info["workerPid"]), profile["identity"], levels, saved


def _allowed_empty(case, fragments):
    """Only predeclared, completely clipped runs of a single filler character can be empty."""
    if case.empty_range is None:
        return set()
    first, last = case.empty_range
    assert type(first) is type(last) is int and 1 <= first <= last < len(fragments)
    assert case.expected == "accept" and case.name.endswith(".txt")
    protected = {f.location for f in case.facts} | {f.condition.location for f in case.facts if f.condition}
    allowed = set()
    for view in fragments[first - 1:last]:
        text = view["text"]
        assert view["location"] not in protected and not view["image"] and not view["records"]
        assert view.get("continuedAfter") is True and len(text) > 1 and len(set(text)) == 1
        literal = knowledge_understand.extract(view)
        assert not literal["candidates"] and literal["unreviewedText"] == [[0, len(text)]]
        allowed.add(view["location"])
    return allowed


def _empty_inputs(view, readings, earlier):
    """Plain text gaps have no stored part. Match the exact dispatched source and prior summaries."""
    data = {"位置": view["location"][:256], "原文": view["text"]}
    screen = assessment.PROMPT + "\n" + json.dumps(data, ensure_ascii=False)
    assert readings[0].wire == wire_digest(screen)
    for call in readings[1:]:
        # A later summary round may have added an earlier neighbour since the first attempt.
        prior = [summary for end, summary in earlier if end <= call.request]
        context = "\n".join(prior[:1] + prior[-1:] if len(prior) > 1 else prior)
        prompt, _ = knowledge_understand._reading(view, view["text"], context)
        assert call.wire == wire_digest(prompt)


def _reading(calls, policy, views):
    """A missing summary may retry its interpretation without repeating the initial screen."""
    assert calls and calls[0].purpose == "validity"
    visual = any(view.get("image") for view in views)
    readings, reviews = [], []
    for call in calls:
        channel = "visual" if visual else "text"
        if call.purpose in ("verify", "align"):
            channel = "visual" if call.purpose == "verify" else "text"
            assert channel == "text" or visual
            reviews.append(call)
        else:
            assert not reviews
            readings.append(call)
        expected = reasoning_policy.execution(policy.inputs, call.effort, purpose=call.purpose)
        assert call.execution == expected[channel]
    assert len(readings) <= 1 + 2 * evidence_projection.MAX_ATTEMPTS
    route = "".join({"understand": "u", "confirm": "c"}[call.purpose] for call in readings[1:])
    highest = policy.budgets["understand"] == policy.budgets["confirm"]
    assert re.fullmatch(r"c+|u+" if highest else r"c+|(?:uc?)+", route)
    attempts = route.count("u") or len(route)
    assert 1 <= attempts <= evidence_projection.MAX_ATTEMPTS
    # The worker may later revisit a missing summary, but completes the first attempt in source order.
    first_end = calls[-1].end
    if attempts > 1:
        first_end = readings[2 if route.startswith("uc") else 1].end
    return readings, reviews, attempts, first_end


def _kept(entry, part, view, fingerprint, readings, reviews):
    assert gold._matched_input(entry, part, view, fingerprint)
    literal = knowledge_understand.extract(view)
    n = literal["literalCount"]
    assert (part["literalCount"] == n and part["candidates"][:n] == literal["candidates"]
            and part["rows"][:n] == literal["rows"] and part["unreviewedText"] == literal["unreviewedText"])
    actual = part["actualByStage"]
    assert {k: v for k, v in actual.items() if k != "verify"} == {c.purpose: c.effort for c in readings}
    assert bool(part.get("confirmReason")) == (readings[-1].purpose == "confirm")
    assert part.get("safety") in ("allowed", "blocked", "unknown")
    held = part["safety"] != "allowed"
    if held:
        # A hold before dispatch, or a blind reply rejected by the parser, need
        # not produce a verify stage. Neither can be credited as approval.
        assert not any(part.get(k) for k in ("approved", "automatic", "facts", "observations"))
    proposed = any(part.get(k) for k in ("candidates", "records", "observationCandidates"))
    if part.get("proofs") or (not held and proposed):
        assert "verify" in actual
    if "verify" in actual:
        assert reviews and all(call.effort == actual["verify"] for call in reviews)
    events = {call.proof() for call in (*readings, *reviews)}
    for proof in part.get("proofs", ()):
        assert not proof.get("manual") and proof["stage"] == "verify" and proof["effort"] == actual["verify"]
        matching = [call for call in reviews if call.wire == proof["input"] and call.execution == proof["execution"]]
        assert matching
        if proof["decision"] == "supported":
            evidence._link(dict(proof, sourcePosition=fingerprint, actualByStage=actual), events)
            if proof.get("blindInput"):
                assert any(blind.purpose == "verify" and blind.wire == proof["blindInput"]
                           and any(blind.end <= call.request for call in matching) for blind in reviews)
    return int("verify" in actual)


def _stages(case, entry, fragments, trace, metrics):
    """Reconcile every physical position against its exact input and completed, ordered requests."""
    parts = entry["fragments"]
    skipped, details = entry.get("skipped", []), entry.get("skipDetails", [])
    metrics.update(keptPositions=len(parts), skippedPositions=len(skipped),
                   heldPositions=sum(p.get("safety") in ("blocked", "unknown") for p in parts),
                   emptyPositions=sum(d["reason"] == "empty" for d in details),
                   exhaustedPositions=sum(d["reason"] == "missing" for d in details),
                   unsupportedPositions=sum(d["reason"] == "unsupported" for d in details),
                   missingDetails=sum(d["reason"] == "detail" for d in details))
    labels = [view["location"] for view in fragments]
    assert parts and len(labels) == len(set(labels)) and len(labels) == len(parts) + len(skipped)
    gaps = {d["location"]: d for d in details}
    assert len(gaps) == len(details) and list(gaps) == skipped == [k for k in labels if k in gaps]
    assert [part["location"] for part in parts] == [k for k in labels if k not in gaps]
    assert gaps.keys() <= _allowed_empty(case, fragments)
    kept = {part["location"]: part for part in parts}
    completed = trace.completed()
    earlier = []
    assert entry["revision"].split(":")[0] == trace.initial.split(":")[0] == trace.policy.library
    first_epoch = int(trace.initial.rsplit(":", 1)[1])
    published = int(entry["revision"].rsplit(":", 1)[1])
    cursor = previous = 0
    while cursor < len(fragments):
        position, views = gold._request(entry, fragments, cursor)
        assert position.number == cursor
        fingerprint = position.fingerprint(views)
        calls = completed[evidence.position_digest(fingerprint)]
        readings, reviews, attempts, first_end = _reading(calls, trace.policy, views)
        # Each synthetic upload is new. Only the pending edition can be enriched.
        assert all(first_epoch < int(call.revision.rsplit(":", 1)[1]) < published for call in calls)
        assert readings[0].request >= previous
        previous = first_end
        for view in views:
            label = view["location"]
            if label in gaps:
                detail = gaps[label]
                assert (len(views) == 1 and not reviews and type(detail["attempts"]) is int
                        and detail == dict(location=label, reason="empty", attempts=attempts)
                        and (readings[-1].effort or "webui-max") == trace.policy.budgets["confirm"])
                _empty_inputs(view, readings, earlier)
                metrics["tracedEmptyPositions"] += 1
            else:
                metrics["reviewedFragments"] += _kept(entry, kept[label], view, fingerprint, readings, reviews)
                if gaps and kept[label].get("safety") == "allowed":
                    earlier.append((calls[-1].end, kept[label]["summary"]))
            metrics["tracedPositions"] += 1
        cursor += len(views)
    return metrics["tracedPositions"] == len(labels) and metrics["tracedEmptyPositions"] == len(skipped)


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
        from tests import materials_attribution

        self.client, self.gateway, self.db, self.model = client, gateway, db, model
        self.run, self.deadline, self.stop = run, deadline, stop
        self.check()
        self.identity = _identity(client, gateway, db)
        self.worker, self.model_id, self.levels, self.saved = _worker(client, gateway, db, model, key)
        self.binding = materials_attribution.pin(db, gateway, key, model, run)
        _require(self.binding is not None, "无法绑定合成测试的执行身份")
        deployment = self.binding.deployment
        _require((deployment.identity.run, deployment.identity.library) == self.identity
                 and deployment.worker[1] == self.worker["pid"] and deployment.target.name == model
                 and all(deployment.inputs.get(k) for k in ("text", "visual")),
                 "推理工作进程或输入策略不符")
        self.policy = traces.Policy(model, self.identity[1], stages.outbound(self.levels, self.saved),
                                    deployment.inputs)
        signature = evidence_projection.digest([self.policy.inputs, self.policy.budgets])
        run.event("synthetic.policy", digests={"identity": self.model_id, "execution": signature},
                  levels=len(self.levels), automatic=all(v == "auto" for v in self.saved.values()))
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

    def _snapshot(self):
        self.guard()
        state = self.client.get(_BASE + "status").raise_for_status().json()
        if state["revision"] == self.repo.head().revision:
            return state

    def status(self, *, cleanup=False):
        # The active generation can switch after the HTTP snapshot, before the local read.
        for _ in range(10):
            if not cleanup:
                self.check()
            if (state := materials_poll.snapshot(self._snapshot)) is not None:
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

    def wait(self, uid, *, cleanup=False, trace=None):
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
                               cleaning=cleanup, uploads=self.uploaded.total(), **(trace.poll() if trace else {}))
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

    def score(self, case, dataset, trace, *, error=None, complete=False):
        rows = [r for r in self.current["entries"] if r["dataset"] == dataset and r["name"] == case.name]
        rejected = error is not None and not rows
        item, fragments = None, []
        valid = False
        phases = dict(reviewedFragments=0, tracedPositions=0, tracedEmptyPositions=0)
        if rows:
            row, = rows
            item, fragments = _read(self.repo, row, self.current["revision"], case, self.check)
            try:
                if trace is not None:
                    valid = _stages(case, item, fragments, trace, phases)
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
                  and item["model"] and not unsafe
                  and len(report["facts"]) == len(case.facts)
                  and all(f["metrics"]["inputMatched"] and f["status"] in (
                      "unconfirmed", "covered", "restricted", "public_filtered") for f in report["facts"]))
        counts = dict(ok=bool(ok), submitted=self.uploaded[case.key], expectedReview=case.expected == "review",
                      rejected=rejected, unsupported=bool(error and _unavailable(error[1])),
                      http=error[0] if error else 200, complete=complete, verifiedStages=valid,
                      timeline=timeline, frames=len(frames or ()), fragments=len(fragments),
                      expectedReject=case.expected == "reject", **phases,
                      **_quality(case, report, diagnostics))
        return counts, report

    def record(self, case, dataset, trace, error, complete):
        try:
            counts, report = self.score(case, dataset, trace, error=error, complete=complete)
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
        trace = None
        errors, accepted = {}, []
        complete = False
        try:
            _require(self.post("create", json=body)["id"] == uid, "录入操作标识不一致")
            for case in cases:
                self.run.event("synthetic.upload." + case.key, digests={"source": case.digest},
                               size=len(case.data), attempt=self.uploaded[case.key] + 1,
                               ordinal=self.uploaded.total() + 1)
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
                trace = traces.Batch(self.logs, self.policy, self.current["revision"])
                reply = self.post("commit", json={"id": uid})
                _require(reply["ok"] and reply["batchId"] == uid, "提交回执不符")
                batch, failures = self.wait(uid, trace=trace)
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
            if trace:
                counts = trace.poll()
                self.run.event("synthetic.stages", digests={"requests": trace.digest()},
                               uploads=self.uploaded.total(), **counts)
        self.check()
        for case in cases:
            self.record(case, dataset, trace, errors.get(case.key), complete and case in accepted)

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
             attribute=False, public_controls=False) -> dict:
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
    separate = run.info["case"] in ("public-controls", "public-controls-minimum")
    _require(separate is public_controls, "补充对照必须有独立运行记录")
    if separate:
        from tests import scenario_public_controls

        pack = scenario_public_controls.cases(seed)
        _require({row.key for row in pack} == {"public_docx", "public_xlsx", "public_pptx", "public_pdf"}
                 and all(row.expected == "accept" and row.facts for row in pack), "公开对照样本不完整")
    else:
        pack = fixtures.cases(seed, include_large=True)
    cases = {case.key: case for case in pack}
    _require(len(pack) == len(cases) == len({c.name for c in pack}) == (4 if separate else _COUNT), "合成样本有缺失或重复")
    steps = () if separate else fixtures.mixed_steps(seed)
    singles = [c.key for c in pack if c.group != "mixed" and c.key != "limit_fragments"]
    order = singles if separate else [*singles, *(k for s in steps if s.action == "submit" for k in s.keys), "limit_fragments"]
    expected = Counter(order)
    _require(set(expected) == cases.keys() and expected.total() == (4 if separate else _COUNT + 1), "合成集执行计划不完整")
    manifest = [[c.key, c.name, c.digest, c.expected, c.forbidden, c.frame_ms, c.empty_range,
                 [asdict(f) for f in c.facts]] for c in pack]
    digest = evidence_projection.digest(dict(seed=seed, order=order, cases=manifest,
                                              steps=[asdict(step) for step in steps]))
    run.event("synthetic.start", digests={"syntheticCorpus": digest}, seed=seed, samples=len(pack))
    session = None
    finished = False
    try:
        session = _Session(client, gateway, db, model, key, run, start + timeout, stop)
        session.supports = controls.labelled_visual if attribute and supports is None else supports
        session.frame_times = frame_times
        session.converters = converters
        if attribute:
            session.replay = session.binding
        prefix = "合成验收-" + secrets.token_hex(6)
        for n, name in enumerate(singles):
            session.submit([cases[name]], f"{prefix}-{n}")
        if not separate:
            session.mixed(cases, seed, prefix + "-mixed")
            session.submit([cases["limit_fragments"]], prefix + "-last")
        session.check()
        session.guard()
        _require(session.uploaded == expected and [a["case"] for a in session.attempts] == order,
                 "合成样本未按次序逐项完成")
        session.binding.deployment.check()
        _require(_worker(client, gateway, db, model, key)
                 == (session.worker, session.model_id, session.levels, session.saved),
                 "合成验收期间模型身份已变化")
        session.check()
        finished = True
    except httpx.HTTPError as exc:
        run.event("synthetic.network", timeout=isinstance(exc, httpx.TimeoutException),
                  **materials_poll.diagnostic(exc, __name__))
        raise RuntimeError("隔离服务请求失败，未重发操作") from None
    except Exception as exc:
        run.event("synthetic.incomplete", **materials_poll.diagnostic(exc, __name__))
        raise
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
