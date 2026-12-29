"""Short Linux DEB comparison. Supply two public excerpts in a UTF-8 JSON file.

.venv/bin/python -B -m tests.model_trials PACKAGE SHA256 --llama-install DIR
    --models-root DIR --samples FILE [--work-root DIR] [--model NAME]

Each of product and service contains url, text, question and expected. The URL is
provenance only. Never fetch it. Redirect stdout only to a temporary test log.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import sys
import tempfile
import time
import traceback
import unicodedata
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import profile_environment
from tests import customer_stack, knowledge_live, materials_installed, materials_live, materials_stages, model_presets
from tests.materials_versions import API
from tests.model_stream import StreamTrace, replay
from vastarmorai_mcp_materials import database, knowledge
from vastarmorai_mcp_materials.knowledge_conflicts import disputes
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager.admin_auth import API_PATH


_MODELS = ("Qwen3.8-27B", "Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B")
_DATASET = "隔离小样本"
_QUEUES = {"automatic", "pending", "conflict", "deferred", "restricted"}


def _public(value):
    """Check the entire field before matching or logging, including any private suffix."""
    if not isinstance(value, str) or not knowledge._public(value) or re.search(
            r"(?i)\bbearer\s|(?:api[-_ ]?key|password|authorization|secret|cookie|token)\s*['\"]?\s*[:=]", value):
        return "[filtered]"
    return value


def _emit(event, **fields):
    def excerpt(value):
        if isinstance(value, dict):
            return {k: excerpt(v) for k, v in value.items()}
        if isinstance(value, list):
            return [excerpt(v) for v in value]
        return value[:1024] if isinstance(value, str) else value

    print(json.dumps(excerpt({"event": event, **fields}), ensure_ascii=False, allow_nan=False), flush=True)


def _failure(stage, exc):
    """HTTP exception messages can contain private URLs and response details."""
    fields = dict(stage=stage, error=type(exc).__name__)
    if isinstance(exc, httpx.HTTPStatusError):
        fields["httpStatus"] = int(exc.response.status_code)
    if notes := getattr(exc, "__notes__", ()):
        # Report only known categories. A cleanup note can contain private paths.
        labels = {materials_installed.DIAGNOSTIC_FAILURE: "diagnostics",
                  materials_installed.CLEANUP_FAILURE: "cleanup"}
        fields["secondaryFailures"] = sorted({
            next((label for prefix, label in labels.items() if note.startswith(prefix)), "other")
            for note in notes
        })
    return fields


@dataclass(frozen=True)
class Case:
    name: str
    source: bytes
    question: str
    expected: str
    url: str = ""


def _chart() -> bytes:
    """One raster only. The compared models get no text layer, alt text or expected value."""
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["trials", "-platform", "offscreen"])
    image = QImage(920, 350, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    font = QFont("sans-serif")
    font.setPixelSize(34)
    with QPainter(image) as painter:
        painter.setFont(font)
        painter.drawText(36, 58, "Synthetic test   /   Peak power (W)")
        for label, value, y in (("AX12", 235, 116), ("BX24", 184, 230)):
            painter.drawText(36, y + 39, label)
            painter.fillRect(190, y, 2 * value, 54, QColor("#087d92"))
            painter.drawText(710, y + 39, f"{value} W")
    buf = QBuffer()
    if not app or not buf.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buf, "PNG"):
        raise RuntimeError("无法生成图表")
    return bytes(buf.data())


def _text_cases(source: dict) -> list[Case]:
    if not isinstance(source, dict) or source.keys() != {"product", "service"}:
        raise ValueError("需要产品及服务两份官网样本")
    cases = []
    for kind in ("product", "service"):
        item = source[kind]
        if (not isinstance(item, dict) or item.keys() != {"url", "text", "question", "expected"}
                or not all(isinstance(v, str) and v.strip() for v in item.values())
                or len(item["text"]) > 4096 or item["expected"] not in item["text"]):
            raise ValueError(f"{kind} 需要小段原文、题目、原文中的明确答案及来源")
        url = urlsplit(item["url"])
        if (url.scheme != "https" or url.netloc not in ("www.vastarmor.com.cn", "vastarmor.com.cn")
                or url.query or url.fragment or not all(_public(item[k]) == item[k] for k in ("question", "expected"))):
            raise ValueError("仅接收瀚铠官网公开资料")
        cases.append(Case(kind + ".txt", item["text"].encode(), item["question"], item["expected"], item["url"]))
    return cases


def _upload(client, files, sample):
    state = knowledge_live._status(client)
    if state["entries"] or state["jobs"] or state["batches"]:
        raise RuntimeError("后台录入测试必须从空白配置开始")
    knowledge_live._upload(client, _DATASET, state["revision"], files)
    deadline = time.monotonic() + 1200
    previous = None
    while time.monotonic() < deadline:
        state = knowledge_live._status(client)
        batch, = state["batches"]
        assert batch["dataset"] == _DATASET and batch["total"] == len(files)
        progress = batch["status"], batch["done"]
        if progress != previous:
            _emit("batch", status=batch["status"], done=batch["done"], total=batch["total"],
                  understood=batch["understood"], partial=batch["partial"], skipped=batch["skipped"])
            sample()
            previous = progress
        jobs = [job for job in state["jobs"] if job["batchId"] == batch["id"]]
        if batch["status"] == "completed":
            assert batch["done"] == batch["total"] and all(job["status"] == "completed" for job in jobs)
            assert {e["name"]: e["digest"] for e in state["entries"]} == {
                name: sha256(data).hexdigest() for name, data in files.items()}
            return state
        if batch["status"] != "open" or any(j["status"] in {"failed", "cancelled", "paused"} for j in jobs):
            raise RuntimeError("录入未正常完成")
        time.sleep(.5)
    raise TimeoutError("未在短测时间内完成录入")


def _knowledge_ready(client, revision):
    """The general materials index and the independently built intake index have different lifetimes."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = knowledge_live._status(client)
        if status["revision"] != revision:
            raise RuntimeError("等待录入索引时资料已切版")
        progress = status.get("knowledgeIndex") or {}
        if progress.get("revision") == revision:
            if progress.get("reason"):
                raise RuntimeError("录入索引不可用")
            if (progress["textDone"] == progress["textTotal"]
                    and progress["imageDone"] == progress["imageTotal"]):
                return {key: progress[key] for key in ("textDone", "textTotal", "imageDone", "imageTotal")}
        time.sleep(.5)
    raise TimeoutError("未取得本修订的录入索引")


def _pages(client, path, **query):
    items = []
    field = "counts" if path else "totals"
    stamp = None
    page = 1
    while True:
        params = dict(query, page=page, pageSize=50)
        body = client.get(API + "/review-sheets" + path, params=params).raise_for_status().json()
        assert body["revision"] == query["revision"] and body["version"] == query["version"]
        current = body["epoch"], body["total"], body.get("snapshot"), body[field]
        assert body[field].keys() == _QUEUES and (stamp is None or current == stamp)
        stamp = current
        items.extend(body["items"])
        if len(items) >= body["total"]:
            assert len(items) == body["total"]
            return items, body[field]
        assert len(body["items"]) == 50
        page += 1


def _reviews(client, state):
    rows = {}
    for entry in state["entries"]:
        rows[entry["name"]] = []
        restricted = bool(entry["restriction"])
        assert entry.get("restricted", restricted) is restricted
        _emit("entry", restricted=restricted, skipped=len(entry.get("skipped", ())),
              **{k: entry[k] for k in ("name", "state", "fragments", "unverifiedCount", "unreviewedTextCount")})
    query = dict(version=state["entries"][0]["version"], revision=state["revision"])
    sheets, totals = _pages(client, "", **query, state="all", origin="manual")
    observed = Counter()
    for sheet in sheets:
        name = next(e["name"] for e in state["entries"] if e["id"] == sheet["entryId"])
        items, counts = _pages(client, "/" + sheet["sheetId"], **query)
        actual = Counter(i["queue"] for i in items if i["queue"] is not None)
        assert sheet["counts"] == counts and Counter(counts) == actual
        observed.update(actual)
        for item in items:
            rows[name].append(dict(state=item["state"], queue=item["queue"], text=_public(item.get("text")),
                                   location=_public(item.get("location")), reason=_public(item.get("reason"))))
        _emit("review", name=name, counts=counts, items=rows[name])
    assert observed == Counter(totals)
    _emit("reviewTotals", counts=totals)


def _published(db, state, cases):
    """The workbench lists opinions. Only the verified serving copy can bind a literal to its source."""
    snapshot = database.snapshot(db)
    if snapshot.head.pending is not None or snapshot.head.revision != state["revision"]:
        raise ValueError("检索资料修订已变化")
    expected = {case.name: sha256(case.source).hexdigest() for case in cases}
    if (len(state["entries"]) != len(expected)
            or {entry["name"]: entry["digest"] for entry in state["entries"]} != expected):
        raise ValueError("录入清单与样本不一致")
    rows = {name: [] for name in expected}
    blocked = disputes(snapshot.knowledge)
    for entry in state["entries"]:
        name, uid = entry["name"], entry["id"]
        if entry["version"] != snapshot.version or entry["revision"] != state["revision"]:
            raise ValueError("录入条目与检索资料版本不一致")
        item = snapshot.knowledge.get(uid)
        if entry["restriction"] or entry["state"] not in {"ready", "partial"} or not item:
            continue
        if (item["id"] != uid or item["name"] != name or item["digest"] != expected[name]
                or item["dataset"] != _DATASET or item["state"] != entry["state"] or item.get("restriction")):
            raise ValueError("发布事实与录入原件不一致")
        for index, part in enumerate(item["fragments"]):
            denied = blocked.get((uid, index), ())
            for fact in part.get("facts", ()):
                if fact not in denied and _public(fact) == fact:
                    rows[name].append({"location": _public(part["location"]), "text": fact})
    for name, facts in rows.items():
        _emit("published", name=name, count=len(facts), facts=facts)
    return rows


def _normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _pattern(expected):
    # Avoid matching e.g. 32 GB within 132 GB. Variants and negations still require human review.
    value = _normalize(expected)
    pattern = (r"(?<![\d.])" if value[0].isdigit() else "") + re.escape(value)
    if value[-1].isdigit():
        pattern += r"(?![\d.])"
    return re.compile(pattern)


def _contains(text, expected):
    return bool(_pattern(expected).search(_normalize(text)))


def _late_hits(public_text, expected):
    """Log bounded context for hits lost from the excerpt, preserving unit spacing."""
    if len(public_text) <= 1024:
        return []
    plain = unicodedata.normalize("NFKC", public_text)
    offsets = [i for i, char in enumerate(plain) for token in char.casefold() if not token.isspace()]
    hits = []
    for match in _pattern(expected).finditer(_normalize(public_text)):
        start, end = offsets[match.start()], offsets[match.end() - 1] + 1
        if end > 1024:
            hits.append(plain[max(start - 72, 0):end + 72])
            if len(hits) == 3:
                break
    return hits


def _evidence(case, trace, rows):
    """Report literal matches only. A tool call or a matching number alone proves no citation."""
    tools, contents = [], []
    for step in trace["steps"]:
        tool = step["call"]["function"]
        tools.append({"name": tool["name"] if tool["name"] in customer_stack.TOOL_CATEGORIES
                      or tool["name"] == KNOWLEDGE_TOOL else "unknown"})
        if tool["name"] == KNOWLEDGE_TOOL and step.get("result"):
            tools[-1]["query"] = _public(customer_stack.tool_arguments(tool).get("query"))
            contents.extend(_public(r["content"]) for r in step["result"]["results"])
    answer = _public(trace.get("answer")) if trace.get("answer") else ""
    parts = re.split(r"依据\s*[：:]", answer, maxsplit=1)
    quote = parts[1].strip(' *“”「」"\n。') if len(parts) == 2 else ""
    hits = [text for text in contents if _contains(text, case.expected)]
    matched = [row for row in rows if _contains(row["text"], case.expected)
               and any(_normalize(row["text"]).strip("。") in _normalize(t) for t in hits)]
    quoted = (_contains(quote, case.expected) and _normalize(quote) != _normalize(case.expected)
              and any(_normalize(quote) in _normalize(row["text"]) for row in matched))
    return dict(tools=tools, answer=answer, evidence=contents,
                matchesAnswer=_contains(parts[0], case.expected), matchesTool=bool(hits),
                answerTailHits=_late_hits(answer, case.expected),
                toolTailHits=[dict(result=index, excerpts=tail) for index, text in enumerate(contents)
                              if (tail := _late_hits(text, case.expected))],
                locations=[row["location"] for row in matched], matchesQuote=quoted)


async def _turn(chat, case, rows, trial):
    trace = {"steps": [], "user": "只查后台录入资料。" + case.question +
             "先用一句话作答，另起一行写“依据：”并逐字摘录工具返回的相关短句。查无依据请明确说明。"}
    stream = StreamTrace(chat.client)
    failure = {"error": None}
    try:
        async with asyncio.timeout(240):
            await replace(chat, client=stream).turn([], trace)
    except (ValueError, KeyError, TypeError, TimeoutError, httpx.HTTPError) as exc:
        failure = _failure("answer" if trial else "warmup", exc)
    last = stream.calls[-1] if stream.calls else {}
    row = dict(model=chat.model, trial=trial, name=case.name, **failure, calls=stream.calls,
               firstAnswerMs=last.get("firstAnswerMs"), tokensPerSecond=last.get("tokensPerSecond"),
               elapsedMs=round(1000 * (time.monotonic() - stream.started), 2), **_evidence(case, trace, rows))
    if trial and (row["error"] or not row["matchesAnswer"] or not row["matchesQuote"]):
        row["replay"] = await replay(chat, stream.replies, trace)
    _emit("warmup" if not trial else "answer", **row)
    return row


async def _questions(model, gateway, cases, rows, sample):
    replies = []
    async with customer_stack.connect(gateway, model) as chat:
        if not any(tool["function"]["name"] == KNOWLEDGE_TOOL for tool in chat.tools):
            raise RuntimeError("发布后未提供后台资料检索工具")
        warmup = await _turn(chat, cases[0], rows[cases[0].name], 0)
        for trial in range(1, 4):
            for case in cases:
                replies.append(await _turn(chat, case, rows[case.name], trial))
                sample()
    stats = {}
    for key in ("firstAnswerMs", "tokensPerSecond", "elapsedMs"):
        data = [row[key] for row in replies if not row["error"] and row[key] is not None]
        stats[key] = {"count": len(data), "median": median(data) if data else None}
    _emit("summary", model=model, completed=sum(not r["error"] for r in replies), timings=stats,
          literalMatches={key: sum(bool(r[key]) for r in replies)
                          for key in ("matchesAnswer", "matchesTool", "locations", "matchesQuote")})
    return not warmup["error"] and all(not r["error"] for r in replies)


def _background(logs):
    batches, missing, outbound = Counter(), Counter(), Counter()
    request = re.compile(r"materials-vision outbound model=\S+ purpose=(\w+) reasoning=\S+ monotonic_ns=\d+ "
                         r"wave=\d+ request=\d+ slot=\d+ field=\w+ stage=(\w+)")
    for path in logs.glob("supervisor.log*"):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = re.search(r"materials-review-retry kind=(\w+) missing=(\d+)", line)
                if match:
                    batches[match[1]] += 1
                    missing[match[1]] += int(match[2])
                if sent := request.search(line):
                    assert materials_stages.stage(sent[1]) == sent[2]
                    outbound[sent[2]] += 1
    return dict(supplements=dict(batches=batches, candidates=missing), outboundByStage=outbound)


def _trial(cli, profile, args, cases):
    start = time.monotonic()
    with materials_installed.deployment(cli, profile, args, None) as (client, gateway, db, _):
        _, runtime = materials_live._runtime(db, gateway)
        _emit("started", model=args.model, run=runtime["runId"], seconds=round(time.monotonic() - start, 3))
        peak = {}
        params = {}

        def sample():
            previous = args.trial_stage
            args.trial_stage = "resources"
            report = client.get(API_PATH + "/resources", params=params).raise_for_status().json()
            params["cursor"] = report["cursor"]
            for point in report["samples"]:
                for name in ("cpuPercent", "ramUsed"):
                    if point.get(name) is not None:
                        peak[name] = max(peak.get(name, 0), point[name])
                for gpu in point["gpus"]:
                    if gpu.get("vramUsed") is not None:
                        key = gpu["pci"]
                        peak[key] = max(peak.get(key, 0), gpu["vramUsed"])
            args.trial_stage = previous
            return report

        sample()
        upload = time.monotonic()
        args.trial_stage = "upload"
        state = _upload(client, {case.name: case.source for case in cases}, sample)
        indexed = time.monotonic()
        args.trial_stage = "materialsIndex"
        _, vectors = materials_installed._index_ready(client, gateway, db)
        args.trial_stage = "knowledgeIndex"
        intake_index = _knowledge_ready(client, state["revision"])
        assert materials_installed.status(client)["revision"] == state["revision"]
        _emit("indexed", vectors=vectors, knowledge=intake_index, processingSeconds=round(indexed - upload, 3),
              indexSeconds=round(time.monotonic() - indexed, 3))
        args.trial_stage = "reviews"
        _reviews(client, state)
        args.trial_stage = "published"
        rows = _published(db, state, cases)
        sample()
        args.trial_stage = "questions"
        complete = asyncio.run(_questions(args.model, gateway, cases, rows, sample))
        args.trial_stage = "verification"
        assert materials_installed.status(client)["revision"] == state["revision"]
        report = sample()
        services = [{k: service[k] for k in ("id", "status", "restarts")} for service in report["services"]]
        storage = {k: report["storage"][k] for k in ("state", "lastWriteAt", "dropped")}
        _emit("resources", peakHost=peak, services=services, storage=storage,
              stale=report["stale"], servicesStale=report["servicesStale"])
        args.trial_stage = "shutdown"
    _emit("stopped", model=args.model, totalSeconds=round(time.monotonic() - start, 3),
          **_background(profile / "home/state/logs" / runtime["runId"]))
    return complete


class _SharedInputs(argparse.ArgumentParser):
    def error(self, message):
        # preflight can include absolute paths to a failing model or executable.
        super().error("请检查隔离目录、推理程序、模型根目录和公共嵌入预设")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path)
    parser.add_argument("sha256")
    for name in ("llama-install", "models-root", "samples"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--model", choices=_MODELS, action="append")
    parser.set_defaults(hybrid=True, installed=False, live=True, latency=False, full_update=False,
                        manual_update=False, materials_only=True)
    args = parser.parse_args()
    if sys.platform != "linux" or not __debug__:
        parser.error("需要启用断言的 Linux 环境")
    models = args.model or _MODELS
    args.model = None
    model_presets.preflight(_SharedInputs(prog=parser.prog), args)
    if not args.package.is_file() or args.package.is_symlink() or not re.fullmatch("[a-fA-F0-9]{64}", args.sha256):
        parser.error("需要有效的本地安装包和 SHA-256 摘要")
    try:
        samples = _text_cases(json.loads(args.samples.read_bytes()))
    except (OSError, ValueError, RecursionError):
        parser.error("无法读取产品和服务两份官网公开样本")

    def interrupt(sig, _frame):
        raise SystemExit(128 + sig)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    passed, cases = True, None
    for args.model in models:
        try:
            model_presets.expected(model_presets.reference(args.model), args.models_root, args.model)
        except (OSError, ValueError) as exc:
            _emit("trialFailed", model=args.model, stage="preflight", error=type(exc).__name__)
            passed = False
            continue
        # The identical digest and inputs cross trials. No workspace or server does.
        with (materials_installed.workspace(args.work_root, "model-trials-") as root,
              verified_bundle(args.package.absolute(), args.sha256, work_root=root) as bundle):
            if cases is None:
                with patch.dict(os.environ, profile_environment(root) | {"XDG_RUNTIME_DIR": str(root)}):
                    chart = Case("chart.png", _chart(), "合成测试图表中 BX24 的峰值功率是多少？请带上单位。", "184 W")
                    cases = [*samples, chart]
                _emit("input", packageSha256=args.sha256, cases=[
                    dict(name=c.name, source=c.url, digest=sha256(c.source).hexdigest(),
                         question=c.question, expected=c.expected) for c in cases])
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
            args.trial_stage = "startup"
            try:
                passed &= _trial(bundle / "bin/vastarmorai-cli", root / "stack", args, cases)
            except Exception as exc:
                passed = False
                _emit("trialFailed", model=args.model, **_failure(args.trial_stage, exc),
                      frames=[(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
                if getattr(exc, "__notes__", ()):
                    # Preserve the stop on a secondary failure without printing raw exception notes.
                    return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
