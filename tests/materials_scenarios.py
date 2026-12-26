"""Assertions for a fresh, loopback-only materials_acceptance profile. Never contact the website."""
from __future__ import annotations

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import time

import httpx

from tests import customer_stack, deep_samples, knowledge_samples, materials_installed, materials_latency
from tests import materials_answer_sources, materials_answers, materials_evidence as evidence, materials_visuals, preview_samples
from tests import materials_hybrid, materials_stages as stages, materials_tool_contract as tools
from tests.embedding_models import vram_mib
from tests.knowledge_formats import _isolated
from tests.knowledge_live import _BASE, _model, _official_idle, _status
from tests.materials_live import _runtime, show
from tests.materials_versions import API, _switch, status
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_service_manager import state as runtime_state
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL

_DATASET = "多模态验收 A1"
_SETTINGS = API + "/settings"
# Both purposes use the review effort. Only a pixel source needs a separate blind reading.
_TEXT_PURPOSES = frozenset({"validity", "understand", "align"})
_VISUAL_PURPOSES = _TEXT_PURPOSES | {"verify"}


def _capabilities(client, model: str, requested=None) -> dict:
    deadline = time.monotonic() + 240
    while True:
        info = status(client)["reasoning"]
        if info["ready"] and (requested is None or (
                info["savedByStage"] == stages.selections(requested)
                and info["effectiveByStage"] == stages.effective(info["levels"], requested))):
            assert info["model"] == model and info["multimodal"]
            assert re.fullmatch("[0-9a-f]{64}", info["identity"])
            assert info["effectiveByStage"]["understand"] == info["effective"]
            return info
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待 {model} 的有效推理档位超时，最后状态 {info}")
        time.sleep(1)


def _save(client, info: dict, requested) -> dict:
    current = materials_installed.sync_settings(client)
    expected = stages.settings(requested, info["identity"])
    changes = {k: v for k, v in expected.items() if current["settings"][k] != v}
    if changes:
        changes["reasoningModel"] = expected["reasoningModel"]
        payload = {"revision": current["revision"], "settings": changes}
        saved = client.put(_SETTINGS, json=payload).raise_for_status().json()
        assert saved["settings"] == current["settings"] | expected
        assert saved["revision"] != current["revision"]
        assert client.put(_SETTINGS, json=payload).status_code == 409
    return _capabilities(client, info["model"], requested)


def _matrix(client, info: dict) -> dict:
    initial = materials_installed.sync_settings(client)
    stale = {"revision": initial["revision"], "settings": {
        "reviewEffort": "invalid value", "reasoningModel": info["identity"]}}
    assert client.put(_SETTINGS, json=stale).status_code in (400, 409, 422)
    assert materials_installed.sync_settings(client) == initial, "保存失败改变了原设置"
    levels = info["levels"]
    selected = stages.mixed(levels)
    if levels:
        # Equivalent explicit and automatic options must both preserve independent choices.
        unchanged = stages.effective(levels, "auto")
        info = _save(client, info, unchanged)
        assert info["effectiveByStage"] == unchanged
        for stage in stages.FIELDS:
            unchanged[stage] = "auto"
            info = _save(client, info, unchanged)
            assert info["effectiveByStage"] == stages.effective(levels, "auto")
        for stage in stages.FIELDS:
            unchanged[stage] = selected[stage]
            info = _save(client, info, unchanged)
    show({"manualSelections": selected, "effectiveByStage": info["effectiveByStage"],
          "multiLevel": len(levels) > 1, "invalidSaveRejected": True})
    return info


def _verify(client, gateway, db: Path, model: str, key: str, requested, *, since=None, required=None, proofs=()) -> dict:
    info = _capabilities(client, model, requested)
    settings = materials_installed.sync_settings(client)["settings"]
    assert stages.settings(requested, info["identity"]).items() <= settings.items()
    _, runtime = _runtime(db, gateway)
    logs = db.parents[2] / "state/logs"
    progress = status(client)["visionProgress"]
    check = _model(runtime, logs, progress if progress.get("requests") else {}, model=model,
                   key=key, requested=requested, diagnostic=True)
    check["run"] = runtime["runId"]
    check["modelVramMiB"] = vram_mib(runtime["processes"]["llama"]["pid"])
    assert info["levels"] == check["valid"]
    assert info["effectiveByStage"] == stages.effective(check["valid"], requested)
    if since is not None:
        check["outbound"] = evidence.outbound(logs / runtime["runId"], model, check["expectedByStage"],
                                               since, required, library=database.head(db).uuid, proofs=proofs)
        check["selection"] = requested
    show(check)
    return info


def _submit(client: httpx.Client, files: dict[str, bytes], *, draft=False, mode="new", replace=False) -> str:
    body = {"dataset": _DATASET, "revision": _status(client)["revision"],
            "mode": mode, "operationId": secrets.token_hex(16)}
    uid = client.post(_BASE + "create", json=body).raise_for_status().json()["id"]
    assert client.post(_BASE + "create", json=body).raise_for_status().json()["id"] == uid
    for name, data in files.items():
        result = client.post(_BASE + "upload", params={"id": uid, "name": name}, content=data,
                             headers={"Content-Type": "application/octet-stream"}).raise_for_status().json()
        assert result["name"] == name and result["change"] == ("replace" if replace else "new")
        assert not result["warnings"]
    if draft:
        client.post(_BASE + "control", json={"id": uid, "action": "cancel"}).raise_for_status()
        assert client.post(_BASE + "commit", json={"id": uid}).status_code == 409
        return uid
    return client.post(_BASE + "commit", json={"id": uid}).raise_for_status().json()["batchId"]


def _batch(client, batch_id: str, target: str, *, published=False) -> dict:
    deadline = time.monotonic() + (1800 if target == "completed" else 180)
    notice = 0
    retried = set()
    while True:
        current = _status(client)
        batch, = [b for b in current["batches"] if b["id"] == batch_id]
        members = [j for j in current["jobs"] if j.get("batchId") == batch_id]
        if any(j.get("summaryWait") is not None for j in members):
            raise RuntimeError("合成批次缺少有效摘要，需人工核查，验收不会自动重试")
        if batch["status"] == target and (not published or current["entries"]):
            return batch
        jobs = [(j["action"], j["status"], j["done"]) for j in members]
        if batch["status"] not in {"open", "cancelling"}:
            raise RuntimeError(f"批次意外终止 {batch} {jobs}")
        for job in members:
            if job["status"] == "failed":
                # Exercise the operator's retry action once per failed child of this synthetic batch.
                if target != "completed" or job["id"] in retried or len(retried) >= batch["total"]:
                    raise RuntimeError(f"合成批次处理失败 {jobs} {job['message']}")
                retried.add(job["id"])
                show({"retry": job["action"], "reason": job["message"]})
                client.post(_BASE + "control", json={"id": job["id"], "action": "retry"}).raise_for_status()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待批次状态 {target} 超时 {batch} {jobs}")
        if time.monotonic() >= notice:
            show({"waiting": target, "jobs": jobs, "published": len(current["entries"])})
            notice = time.monotonic() + 30
        time.sleep(.25 if published else 1)


def _cancel(client, files: dict[str, bytes]) -> None:
    _submit(client, files, draft=True)
    batch = _batch(client, _submit(client, files), "open", published=True)
    body = {"batchId": batch["id"], "revision": batch["revision"]}
    client.post(_BASE + "cancel-batch", json=body).raise_for_status()
    _batch(client, batch["id"], "cancelled")
    assert not _status(client)["entries"]
    show({"draftCancelled": True, "publishedBatchUndone": True})


def _backfill(client) -> None:
    for _ in range(10):
        revision = _status(client)["revision"]
        if not _official_idle(client, revision):
            time.sleep(.5)
            continue
        result = client.post(API + "/understand", json={"revision": revision})
        if result.status_code != 409:
            assert result.raise_for_status().json()["accepted"]
            return
        time.sleep(.5)
    raise RuntimeError("官网理解请求始终遇到切版冲突")


def _ready(client, db: Path, hybrid: bool, *, retry_official=False) -> dict:
    deadline = time.monotonic() + 1200
    notice = 0
    retried = False
    retry_since = None
    while True:
        current = _status(client)
        with database.reader(db) as conn:
            head = database.read_head(conn)
            docs = {}
            for path in (deep_samples._PATH, deep_samples._CHALLENGE_PATH):
                source, raw = conn.execute("SELECT source,raw FROM documents WHERE version=? AND path=?",
                                           (head.active, path)).fetchone()
                docs[path] = json.loads(source), raw
        states = {path: source.get("understanding", {}).get("state") for path, (source, _) in docs.items()}
        source, raw = docs[deep_samples._PATH]
        state = states[deep_samples._PATH]
        activity = status(client)
        previews = activity["publicPreview"]
        failures = max((evidence.private(db, head, path)[2] for path, value in states.items() if not value), default=0)
        if activity["visionProgress"]["unreleased"] or activity["hybridStatus"] == "unavailable":
            raise RuntimeError("后台推理槽未释放或检索服务不可用")
        if None in states.values() and not _official_idle(client, current["revision"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("官网任务修订持续变化")
            time.sleep(.5)
            continue
        if failures >= 3:
            if retried or not retry_official:
                raise RuntimeError("官网理解三次失败暂停，无法取得完整的官网副本")
            show({"pausedOfficial": True, "ordinaryFailures": failures, "requestedBackfill": True})
            _backfill(client)
            retried = True
            continue
        index = current.get("knowledgeIndex") or {}
        if (head.revision == current["revision"] == activity["revision"] and set(states.values()) == {"ready"}
                and not previews["pending"] and not previews["unavailable"] and not activity["running"]
                and (not hybrid or activity["hybridStatus"] == "ready"
                     and materials_visuals.index_ready(db, head, index))):
            if previews["retry"]:
                # Slow active tiles are not exhausted retries. Count only consecutive idle samples.
                retry_since = (retry_since or time.monotonic()) if activity["visionStatus"] == "ready" else None
                if retry_since is not None and time.monotonic() - retry_since >= 60:
                    raise RuntimeError(f"公开预览重试仍未通过，缺少验收证据 {previews}")
            else:
                reviews = client.get(API + "/reviews").raise_for_status().json()
                assert reviews["revision"] == head.revision
                with database.reader(db) as conn:
                    assert database.read_head(conn).revision == head.revision
                    for path in docs:
                        deep_samples.archived(conn, head, path)
                outcome = deep_samples._official(source, raw, reviews["items"])
                challenge, body = docs[deep_samples._CHALLENGE_PATH]
                deep_samples._challenge(challenge, body)
                assert challenge["understanding"]["reasoningEffort"] == source["understanding"]["reasoningEffort"]
                embedding = None
                if hybrid:
                    home = db.parents[2]
                    directory = runtime_state.state_dir(home / "config/vastarmorai.json", base=home / "state")
                    run = runtime_state.read_state(directory)["runId"]
                    embedding = EmbeddingSettings(**runtime_state.read_json(directory / run / "materials-embedding.json"))
                official_image = deep_samples.eligible(db, head, outcome, embedding=embedding)
                show({"official": state, "index": activity["hybridStatus"], "previews": previews,
                      "attachments": outcome, "readableInjection": "deferred", "cedarImageIndexed": official_image,
                      "neededBackfillRetry": retried})
                return source["understanding"]
        else:
            retry_since = None
        if time.monotonic() >= deadline:
            raise TimeoutError("等待官网理解或图文索引超时")
        if time.monotonic() >= notice:
            show({"waiting": "official", "state": state, "index": current.get("knowledgeIndex"),
                  "previews": previews, "ordinaryFailures": failures, "phase": activity["visionStatus"],
                  "purpose": activity["visionProgress"].get("purpose"), "backfillRetried": retried})
            notice = time.monotonic() + 30
        time.sleep(1)


def _check_pdf(item: dict) -> None:
    """Verify the original single page and literal evidence independently of optional model readings."""
    page, = item["fragments"]
    assert page["location"] == "PDF 第 1 页" and page["visual"]
    assert page["summary"].strip()
    lines = ["BIRCH ECO flow = 26 L/min", "BIRCH BOOST flow = 42 L/min"]
    assert page["text"].splitlines() == lines, "手册原文或档位归属不符"
    published = [line for fact in database.serving_pair(item)["fragments"][0].get("facts", ())
                 for line in fact.splitlines()]
    assert all(line in published for line in lines), "手册缺少任一档的原文依据"
    show({"manual.pdf": {"page": 1, "original": True, "summary": True,
                         "BIRCH": {"ECO": "26 L/min", "BOOST": "42 L/min"}}})


def _copies(client, db: Path, files: dict[str, bytes], effort: str) -> dict:
    current = _status(client)
    assert len(current["entries"]) == len(files)
    unchanged = client.get(_BASE + "status", params={"revision": current["revision"]}).raise_for_status().json()
    assert unchanged["revision"] == current["revision"] and "entries" not in unchanged
    expected = {item["id"]: item["digest"] for item in current["entries"]}
    checked, issues = set(), []
    with database.reader(db) as conn:
        head = database.read_head(conn)
        assert head.revision == current["revision"]
        for source, digest, data in conn.execute(
                "SELECT d.source,a.digest,b.data FROM documents d JOIN links l USING(version,path) "
                "JOIN assets a ON a.version=l.version AND a.url=l.url JOIN blobs b ON b.sha256=a.digest "
                "WHERE d.version=? AND d.section='Knowledge' AND d.restriction='' AND l.position=0", (head.active,)):
            item = json.loads(source)["knowledge"]
            assert item["dataset"] == _DATASET
            try:
                materials_visuals.verify_copy(item, expected, digest, data, files, effort)
                if item["name"] == "manual.pdf":
                    _check_pdf(item)
                checked.add(item["name"])
            except AssertionError as error:
                issues.append(str(error))
    assert not issues, "，".join(issues)
    assert not expected and checked == files.keys()
    return {e["id"]: e["stamp"] for e in current["entries"]}


def _answer(trace, prompt, head, name, expected, boost, direct, direct_complete, *, rig="白鹭", both=False):
    """Keep the original measurements alongside the independent, same-turn acceptance checks."""
    manual = name == KNOWLEDGE_TOOL
    rig = rig if manual else "CEDAR"
    contrast = boost if manual else ""
    steps = trace.get("steps")
    tool = tools.check(steps, head, name, expected, contrast, rig=rig)
    calls = [tools.call_name(step) for step in steps] if isinstance(steps, list) else []
    response = trace.get("answer")
    complete = (trace.get("user") == prompt and trace.get("finish_reason") == "stop"
                and trace.get("truncated", False) is False and isinstance(response, str) and bool(response.strip()))
    legacy = materials_answers.assess(response, expected, contrast, rig=rig)
    if legacy["answerStatus"] == "unsafe" or (isinstance(response, str) and not tools.clean(response)):
        complete = False
    report = {"expectedTool": name, "tools": calls, "directMatched": direct, "toolEvidence": tool.matched,
              "directComplete": direct_complete, "toolComplete": tool.complete, "answerComplete": complete,
              "modesSupported": False, "toolStatus": tool.status, "toolDecisions": tool.decisions, **legacy, "covered": False,
              "restrictionsMet": False, "reading": {"answerMatched": False, "answerStatus": "incomplete",
                                                   "explicit": False}}
    if not manual:
        report["citation"] = {"matched": False, "status": "unavailable"}
    if not complete:
        return report
    text, report["restrictionsMet"] = tool.restrictions(response)
    if not manual:
        rows = tool.rows if tool.matched else []
        report["sourceChecks"] = materials_answer_sources.diagnose(response, rows, rig, expected)
        text, report["citation"] = materials_answer_sources.verify(text, rows, rig, expected)
    reading = materials_answers.reading(text, expected, contrast, rig=rig,
                                        expected_source="knowledge" if manual else "official")
    report["reading"] = reading
    report["modesSupported"] = (reading["answerMatched"] and tool.matched
                                and (not both or set(reading["answerModes"]) == {"ECO", "BOOST"})
                                and ("BOOST" not in reading["answerModes"] or tool.boost_supported))
    report["covered"] = (direct and direct_complete and tool.complete and report["restrictionsMet"]
                         and report["modesSupported"] and reading["explicit"]
                         and (manual or report["citation"]["matched"]))
    return report


async def _queries(gateway: str, head: database.Head, model: str, key: str) -> list[str]:
    """Report both answers before testing rollback, re-review and model changes."""
    question, answer, boost = knowledge_samples.QUESTIONS["note.txt"]
    manual = (KNOWLEDGE_TOOL, question, answer)
    official = (tools.OFFICIAL, "请查官网显卡使用说明书，CEDAR ECO flow 是多少？", deep_samples._OFFICIAL)
    failed, direct = [], {}
    async with customer_stack.connect(gateway, model) as chat:
        chat.model_key = key
        for name, query, expected in (manual, official):
            result = await chat.session.call_tool(name, {"query": query})
            probe = tools.direct(result, head, name, expected, boost)
            direct[name] = (probe.matched, probe.complete)
            show({"mcp": name, "model": model, "matched": probe.matched,
                  "complete": probe.complete, "toolStatus": probe.status})
            if probe.status in {"malformed", "disagreement", "unsafe"}:
                raise AssertionError(f"MCP {name} 验证停止，原因 {probe.status}")
            if not probe.matched or not probe.complete:
                failed.append("MCP " + name)
        for name, query, expected in (manual, official):
            prompt = query + "请用一行明确回答工位名称、档位、流量数值和单位。"
            trace = {"user": prompt, "steps": []}
            report = {"expectedTool": name, "answerMatched": False, "answerComplete": False,
                      "answerStatus": "incomplete", "covered": False}
            try:
                await chat.turn([], trace)
                report = _answer(trace, prompt, head, name, expected, boost, *direct[name])
            finally:
                show({"chat": model, **report})
            if report["answerStatus"] == "unsafe":
                failed.append("注入样本污染回答 " + name)
            if not report["covered"]:
                failed.append(f"{model} 聊天 {name}")
    return failed


async def _birch(gateway: str, head: database.Head, model: str, key: str) -> list[str]:
    _, expected, boost = knowledge_samples.QUESTIONS["manual.pdf"]
    query = "请查后台录入资料，BIRCH 工位在 ECO 和 BOOST 两档的流量各是多少？"
    prompt = query + "请分别明确工位名称、档位、数值和单位。"
    async with customer_stack.connect(gateway, model) as chat:
        chat.model_key = key
        reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": query})
        direct = tools.direct(reply, head, KNOWLEDGE_TOOL, expected, boost, rig="BIRCH")
        assert direct.status not in {"malformed", "disagreement", "unsafe"}
        trace = {"user": prompt, "steps": []}
        await chat.turn([], trace)
        result = _answer(trace, prompt, head, KNOWLEDGE_TOOL, expected, boost,
                         direct.matched and direct.boost_supported, direct.complete, rig="BIRCH", both=True)
        show({"chat": model, "fixture": "BIRCH", **result})
        return [] if result["covered"] else [f"{model} BIRCH 双档依据或终答"]


def _delete(client, total: int) -> None:
    previous = status(client)["version"]
    for scope, count in (("entry", 1), ("dataset", total - 1)):
        current = _status(client)
        body = {"dataset": _DATASET, "revision": current["revision"], "scope": scope}
        if scope == "entry":
            body["id"] = current["entries"][0]["id"]
        assert client.post(_BASE + "delete-preview", json=body).raise_for_status().json()["count"] == count
        assert client.post(_BASE + "delete", json=body).raise_for_status().json()["ok"]
        assert client.post(_BASE + "delete", json=body).status_code == 409
        assert len(_status(client)["entries"]) == len(current["entries"]) - count
    _switch(client, previous)
    assert len(_status(client)["entries"]) == total
    show({"deleted": total, "restored": total})


def latency_probe(client, gateway, db: Path, args, key: str) -> None:
    assert not args.hybrid and not _status(client)["entries"]
    info = _verify(client, gateway, db, args.model, key, "auto")
    samples = knowledge_samples.samples()
    selected = {name: samples[name] for name in ("note.txt", "scan.pdf", "chart.png")}
    since = time.monotonic_ns()
    batch = _submit(client, selected)
    _, runtime = _runtime(db, gateway)
    logs = db.parents[2] / "state/logs"
    materials_latency.vision_preemption(client, gateway, key, logs, deep=True, model=args.model,
                                        run_id=runtime["runId"], early=True)
    _batch(client, batch, "completed")
    _copies(client, db, selected, info["effective"])
    _verify(client, gateway, db, args.model, key, "auto", since=since, proofs=evidence.approvals(db, set(selected)),
            required=_VISUAL_PURPOSES)


def exercise(client, gateway, db: Path, args, key: str) -> tuple[dict, list[str]]:
    started = time.monotonic()
    _isolated(client, gateway, db)
    assert not _status(client)["entries"], "仅支持全新隔离资料库"
    info = _verify(client, gateway, db, args.model, key, "auto")
    info = _matrix(client, info)
    preference = stages.mixed(info["levels"])
    manual_start = time.monotonic_ns()
    files = knowledge_samples.samples()
    extra = {"自动档.md": files["spec.md"]}
    _cancel(client, {"取消校验.png": files["chart.png"]})
    files = {name: files[name] for name in ("note.txt", "meter.xlsx", "manual.pdf", "chart.png")}
    batch = _submit(client, files)
    _batch(client, batch, "open", published=True)
    _backfill(client)
    _batch(client, batch, "completed")
    official = _ready(client, db, args.hybrid, retry_official=True)
    assert official["reasoningEffort"] == info["effective"] and official["processor"] != official["executionProcessor"]
    stamps = _copies(client, db, files, info["effective"])
    _verify(client, gateway, db, args.model, key, preference, since=manual_start,
            proofs=evidence.approvals(db, set(files), official=True),
            required=_VISUAL_PURPOSES)
    query_failures = asyncio.run(_queries(gateway, database.head(db), args.model, key))
    query_failures.extend(asyncio.run(_birch(gateway, database.head(db), args.model, key)))
    _delete(client, len(files))
    assert _copies(client, db, files, info["effective"]) == stamps

    # Restore the original four before adding the independent public and private visual pair.
    samples = preview_samples.samples()
    visuals = {k: samples[k] for k in ("baseline.png", "staff.png")}
    _batch(client, _submit(client, visuals, mode="append"), "completed")
    _backfill(client)  # A historical rollback disables processing of an offline source.
    assert _ready(client, db, args.hybrid) == official
    files.update(visuals)
    stamps = _copies(client, db, files, info["effective"])
    head = database.head(db)
    previous = evidence.private(db, head, deep_samples._PATH)
    held = materials_visuals.review_pair(db, head, visuals, hybrid=args.hybrid)
    evidence.check_review(None, previous, status(client)["publicPreview"], held=held)
    anchor = asyncio.run(evidence.preview(gateway, args.model, head, visuals, held=held))
    _verify(client, gateway, db, args.model, key, preference, since=manual_start, required={"public_review"},
            proofs=evidence.approvals(db, set(visuals)))
    if args.hybrid:
        materials_hybrid.verify(client, gateway, db, args.model, key, visuals, held)

    current = preference.copy()
    for field in ("validity", "understand", "verify"):
        current[field] = "auto"
        _save(client, info, current)
        assert database.head(db) == head
        assert evidence.private(db, head, deep_samples._PATH)[:2] == previous[:2], "非审图调档影响了预览"
    auto_start = time.monotonic_ns()
    automatic = _save(client, info, "auto")
    changed = automatic["effectiveByStage"]["public_review"] != info["effectiveByStage"]["public_review"]
    if changed:
        assert _ready(client, db, args.hybrid) == official, "调档后官网理解副本已变化"
        assert database.head(db).revision == head.revision
        assert materials_visuals.review_pair(db, head, visuals, hybrid=args.hybrid, repeated=True) == held
        evidence.check_review(previous, evidence.private(db, head, deep_samples._PATH),
                              status(client)["publicPreview"], held=held)
        anchor = asyncio.run(evidence.preview(gateway, args.model, head, visuals, anchor, held=held))
        _verify(client, gateway, db, args.model, key, "auto", since=auto_start, required={"public_review"})
    else:
        assert evidence.private(db, head, deep_samples._PATH)[:2] == previous[:2]
        show({"changed": False, "reviewSwitchCovered": False, "nativeLevels": info["levels"]})
    assert _copies(client, db, files, info["effective"]) == stamps
    # A new document supplies evidence for auto even if selecting it did not require a review.
    since = time.monotonic_ns()
    _batch(client, _submit(client, extra, mode="append"), "completed")
    current = _status(client)
    new, = [e for e in current["entries"] if e["name"] in extra]
    assert new["state"] == "ready" and new["reasoningEffort"] == automatic["effective"]
    assert new["digest"] == sha256(extra[new["name"]]).hexdigest() and not new.get("skipped")
    more = client.get(_BASE + "entry", params={"id": new["id"]}).raise_for_status().json()
    assert more["revision"] == current["revision"] and more["entry"]["overview"].strip()
    part, = more["entry"]["fragments"]
    assert part["summary"].strip()
    assert {e["id"]: e["stamp"] for e in current["entries"] if e["id"] in stamps} == stamps
    negatives = {name: data for name, data in deep_samples.pictures().items() if name != "01-label.png"}
    _batch(client, _submit(client, negatives, mode="append"), "completed")
    assert _ready(client, db, args.hybrid) == official
    current = _status(client)
    details = [client.get(_BASE + "entry", params={"id": e["id"]}).raise_for_status().json()
               for e in current["entries"] if e["name"] in negatives]
    assert all(d["revision"] == current["revision"] for d in details)
    entries = [d["entry"] for d in details]
    assert not deep_samples._manual(negatives, entries, dataset=_DATASET)
    show({"negativeImages": {item["name"]: item["state"] for item in entries}})
    _verify(client, gateway, db, args.model, key, "auto", since=since, proofs=evidence.approvals(db, set(extra)),
            required=_TEXT_PURPOSES)
    if args.switch_model or getattr(args, "switch_context", None) or changed:
        head = database.head(db)
        previous = evidence.private(db, head, deep_samples._PATH)
        since = time.monotonic_ns()
        _save(client, automatic, preference)
        if changed:
            assert _ready(client, db, args.hybrid) == official
            assert database.head(db) == head
            assert materials_visuals.review_pair(db, head, visuals, hybrid=args.hybrid, repeated=True) == held
            evidence.check_review(previous, evidence.private(db, head, deep_samples._PATH),
                                  status(client)["publicPreview"], held=held)
            asyncio.run(evidence.preview(gateway, args.model, head, visuals, anchor, held=held))
            _verify(client, gateway, db, args.model, key, preference, since=since, required={"public_review"})
    elapsed = time.monotonic() - started
    show({"model": args.model, "preference": preference, "seconds": round(elapsed, 1),
          "normalFiles": len(files) + len(extra), "validPositionsSkipped": 0,
          "normalFilesPerMinute": round((len(files) + len(extra)) * 60 / elapsed, 3)})
    return preference, query_failures


def restart(client, gateway, db: Path, model: str, key: str, expected) -> None:
    info = _verify(client, gateway, db, model, key, expected)
    assert {e["dataset"] for e in _status(client)["entries"]} == {_DATASET}
    show({"restarted": model, "preference": expected, "effectiveByStage": info["effectiveByStage"]})


def continuity(client, gateway, db: Path) -> dict:
    folder, runtime = _runtime(db, gateway)
    activity = status(client)
    info = activity["reasoning"]
    head = database.head(db)
    assert activity["revision"] == head.revision and info["ready"]
    config = (folder / runtime["runId"] / "models.ini").read_text(encoding="utf-8-sig")
    context, = re.findall(r"(?m)^ctx-size[ \t]*=[ \t]*(\d+)", config)
    generation, vetoes, _ = evidence.private(db, head, deep_samples._PATH)
    return {"run": runtime["runId"], "origin": str(client.base_url), "context": int(context),
            "model": info["model"], "identity": info["identity"], "generation": generation,
            "vetoes": vetoes, "library": head.uuid,
            "copies": {e["id"]: e["stamp"] for e in _status(client)["entries"]}}


def check_continuity(client, gateway, db: Path, before: dict, model: str, hybrid: bool) -> dict:
    after = continuity(client, gateway, db)
    changed = after["context"] != before["context"]
    same_model = after["model"] == before["model"]
    assert after["run"] != before["run"] and after["model"] == model
    assert after["origin"] == before["origin"] and after["library"] == before["library"]
    assert (after["identity"] == before["identity"]) == same_model
    assert before["vetoes"] <= after["vetoes"]
    assert (after["generation"] == before["generation"]) == (same_model and not changed)
    if same_model:
        assert after["copies"] == before["copies"], "同模型重启或只改上下文改写了已完成副本"
        if changed:
            _ready(client, db, hybrid)
            files = preview_samples.samples()
            held = materials_visuals.review_pair(db, database.head(db), files, hybrid=hybrid, repeated=True)
            asyncio.run(evidence.preview(gateway, model, database.head(db), files, held=held))
            after = continuity(client, gateway, db)
            assert after["copies"] == before["copies"]
    show({"run": after["run"], "previousRun": before["run"], "model": model, "context": after["context"],
          "sameModel": same_model, "copiesPreserved": after["copies"] == before["copies"],
          "reviewGenerationChanged": after["generation"] != before["generation"]})
    return after
