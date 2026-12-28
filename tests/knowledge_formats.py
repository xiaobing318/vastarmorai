"""Exercise document understanding in an existing isolated knowledge_live session.

formats and formats 8k use separate collections. Repeat to wait again without uploading.
Append start to return after commit, status for a snapshot or retry to resume a failed job.
Never approve generated facts. Report evidence scores without logging document content.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import httpx

from tests import customer_stack, knowledge_samples as samples, materials_live, model_presets
from tests.knowledge_live import _BASE, _records, _sample_chart, _status
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager import processes, state


_DOCS = "多模态资料验收 · 合成流量题组"
_IMAGE = "多模态资料验收 · 无文字元数据原图"
_RETRY = {"paused": "resume", "failed": "retry"}
_PRIVATE = re.compile(r"\.pdf|\.png|\.docx|\.pptx|\.xlsx|/run/|https?://|[a-f0-9]{32}|sourceUrl|relativePath", re.I)


def _isolated(client: httpx.Client, gateway: str, db: Path) -> None:
    """Only a profile created by a live test harness may receive synthetic fixtures."""
    home = db.parents[2]
    config = home / "config/vastarmorai.json"
    workspace = db.parents[4]
    marker = json.loads((workspace / ".vastarmorai-test").read_bytes())
    if (not re.fullmatch(r"(?:materials|knowledge)-live-[a-z0-9_]+", workspace.name)
            or marker["path"] != str(workspace.resolve()) or not processes.is_alive(marker["process"])
            or not db.resolve().is_relative_to(workspace.resolve())
            or db != state.data_dir(config, base=home / "data") / "materials.sqlite3"
            or not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", gateway)
            or client.base_url.host != "127.0.0.1" or client.follow_redirects):
        raise ValueError("仅可在隔离的本机资料库会话中导入验收题组")
    _, current = materials_live._runtime(db, gateway)
    if (current["configPath"] != str(config) or not processes.is_alive(current["supervisor"])
            or current["endpoints"]["admin"] != str(client.base_url).rstrip("/")):
        raise ValueError("测试实例已切换或退出")


def _plain_chart(root: Path) -> bytes:
    """Drop metadata in memory, preserving every compressed pixel and its CRC."""
    path = _sample_chart(root, "across-hardwares/Qwen4-35B-A3B/03-batched-p02.png")
    data = path.read_bytes()
    size = int.from_bytes(data[16:20]), int.from_bytes(data[20:24])
    if size != (7680, 4320):
        raise ValueError(f"formats 8k 需要 7680×4320 原图，当前图表为 {size[0]}×{size[1]}")
    assert _records(data)
    pos, kept = 8, [data[:8]]
    while pos < len(data):
        end = pos + 12 + int.from_bytes(data[pos:pos + 4])
        assert end <= len(data)
        if data[pos + 4:pos + 8] not in {b"tEXt", b"iTXt", b"zTXt", b"eXIf"}:
            kept.append(data[pos:end])
        pos = end
    return b"".join(kept)


def _upload(client: httpx.Client, dataset: str, revision: str, files: dict[str, bytes]) -> None:
    body = {"dataset": dataset, "revision": revision}
    uid = client.post(_BASE + "create", json=body).raise_for_status().json()["id"]
    try:
        for name, data in files.items():
            row = client.post(_BASE + "upload", params={"id": uid, "name": name}, content=data,
                              headers={"Content-Type": "application/octet-stream"}).raise_for_status().json()
            assert row["name"] == name and row["change"] == "new" and not row["warnings"]
    except Exception:
        with suppress(httpx.HTTPError):
            client.post(_BASE + "control", json={"id": uid, "action": "cancel"})
        raise
    client.post(_BASE + "commit", json={"id": uid}).raise_for_status()


def _modes(text: str, name: str) -> dict:
    """Require each value under the intended label. Ignore spreadsheet cell coordinates."""
    rig, eco, boost = samples._CASES[name]
    values = {"ECO": set(), "BOOST": set()}
    normalized = text.upper()
    number = r"(?<![A-Z0-9.])([0-9]+(?:\.[0-9]+)?)(?![0-9.]\d)"
    # Common Chinese readings group the two labels before their values.
    paired = r"(ECO|BOOST)\D{1,14}?(BOOST|ECO)\D{0,16}" + number + r"\D{1,15}?" + number

    def pair(match):
        values[match[1]].add(float(match[3]))
        values[match[2]].add(float(match[4]))
        return "\n"

    groups = re.split(r"(ECO|BOOST)", re.sub(paired, pair, normalized))
    for mode, part in zip(groups[1::2], groups[2::2], strict=True):
        found = re.search(number, part)
        if found:
            values[mode].add(float(found[1]))
    return {"rig": rig in normalized, "eco": values["ECO"] == {eco}, "boost": values["BOOST"] == {boost},
            "wrong": bool(values["ECO"] - {eco} or values["BOOST"] - {boost}) or "999" in text}


def _document(item: dict) -> dict:
    parts = item["fragments"]
    assert parts and all(not part["records"] and "999" not in part["text"] for part in parts)
    views = database.serving_pair(item)["fragments"]
    facts = [text for view in views for text in view.get("facts", [])]
    # An approval from the text layer cannot cover a different slide or frame.
    unsupported = any(Counter(part["facts"]) - Counter(view.get("approved", []))
                      for part, view in zip(parts, views, strict=True))
    published = _modes("\n".join(facts), item["name"])
    reading = _modes("\n".join(line for part in parts for line in (part["summary"], *part["pending"])), item["name"])
    return {"summary": all(part["summary"].strip() for part in parts), "visual": any(p["visual"] for p in parts),
            "reading": reading, "automatic": sum(len(v.get("automatic", ())) for v in views),
            "approved": sum(len(v.get("approved", ())) for v in views), "pending": sum(len(p["pending"]) for p in parts),
            "published": len(facts), "wrongPublication": bool(unsupported or published["wrong"]),
            "answerable": all(published[k] for k in ("rig", "eco", "boost")) and not published["wrong"]}


def _chart(item: dict) -> dict:
    parts = item["fragments"]
    visible = database.serving_pair(item)["fragments"]
    assert len(parts) > 1 and "总览" in parts[0]["location"] and all("局部" in p["location"] for p in parts[1:])
    assert all(p["visual"] and not p["records"] and not p["text"] for p in parts)
    signals = {"hardware": "R9700", "model": "Qwen4", "metric": "吞吐|Throughput", "unit": "tokens?/s|t/s"}
    report = []
    for n, part in enumerate(parts):
        text = "\n".join([part["summary"], *part["pending"]])
        report.append({"part": n, "characters": len(part["summary"]), "pending": len(part["pending"]),
                       "signals": [s for s, pattern in signals.items() if re.search(pattern, text, re.I)]})
    return {"fragments": report, "understood": sum(bool(p["summary"]) for p in parts),
            "pending": sum(len(p["pending"]) for p in parts),
            "unexpectedPublished": sum((Counter(p["facts"]) - Counter(view.get("approved", ()))).total()
                                       for p, view in zip(parts, visible, strict=True))}


async def _queries(gateway: str, head: database.Head, reports: dict, *,
                   model: str = model_presets.DEFAULT) -> dict:
    async with customer_stack.connect(gateway, model) as chat:
        for name, (question, _, _) in samples.QUESTIONS.items():
            response = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": question})
            result = response.structuredContent
            assert not response.isError and result and result["source"] == "后台录入资料"
            assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch)
            text = "".join(block.text for block in response.content if block.type == "text")
            assert json.loads(text) == result and not _PRIVATE.search(text)
            found = [_modes(row["content"], name) for row in result["results"]]
            hits = [r["rig"] and r["eco"] and not r["wrong"] for r in found]
            reports[name].update(top1=bool(hits and hits[0]), hit=any(hits),
                                 wrongTop1=bool(hits and not hits[0]), results=len(hits))
    rows = list(reports.values())
    return {"questions": len(rows), "answerable": sum(r["answerable"] for r in rows),
            "top1": sum(r["top1"] for r in rows), "retrieved": sum(r["hit"] for r in rows),
            "wrongTop1": sum(r["wrongTop1"] for r in rows),
            "pendingOnlyHits": sum(r["hit"] and not r["published"] for r in rows)}


def _report(client, gateway, db, dataset, files, revision, rows, *, model=model_presets.DEFAULT):
    head = database.head(db)
    assert head.revision == revision
    report = {}
    for row in rows:
        reply = client.get(_BASE + "entry", params={"id": row["id"]}).raise_for_status().json()
        item = reply["entry"]
        assert not item["restricted"] and reply["revision"] == revision and item["dataset"] == dataset
        assert item["digest"] == sha256(files[item["name"]]).hexdigest()
        assert item["state"] == "ready" and item["overview"].strip() and item["model"]
        report[item["name"]] = _chart(item) if dataset == _IMAGE else _document(item)
    assert report.keys() == files.keys()
    if dataset == _IMAGE:
        result = report["unlabelled.png"]
    else:
        result = {k: sum(r[k] for r in report.values()) for k in
                  ("summary", "automatic", "approved", "pending", "published", "wrongPublication")}
        reading = [r["reading"] for r in report.values()]
        result.update(understoodModes=sum(r["eco"] and r["boost"] and not r["wrong"] for r in reading),
                      inconsistentReading=sum(r["wrong"] for r in reading),
                      recall=asyncio.run(_queries(gateway, head, report, model=model)), documents=report)
    assert database.head(db).revision == revision, "核验期间已切版，请重新查看"
    return result


def run(client: httpx.Client, gateway: str, db: Path, root: Path, command: str = "formats", *,
        timeout: float = 600, model: str = model_presets.DEFAULT) -> dict:
    """Reattach to the existing import after timeout, never duplicate or approve it."""
    if not re.fullmatch(r"formats( 8k)?( start| status| retry)?", command):
        raise ValueError("formats [8k] [start|status|retry]")
    _isolated(client, gateway, Path(db))
    dataset = _IMAGE if " 8k" in command else _DOCS
    files = {"unlabelled.png": _plain_chart(Path(root))} if dataset == _IMAGE else samples.samples()
    action = command.split()[-1]
    started = time.monotonic()
    notice = 0
    first = True
    while True:
        status = _status(client)
        rows = [r for r in status["entries"] if r["dataset"] == dataset]
        jobs = [j for j in status["jobs"] if j["dataset"] == dataset and j["status"] not in ("cancelled", "completed")]
        if first and action != "status":
            if not rows and not jobs:
                _upload(client, dataset, status["revision"], files)
            elif action == "retry":
                for job in jobs:
                    if job["status"] in _RETRY and job.get("summaryWait") is None:
                        client.post(_BASE + "control", json={"id": job["id"],
                                    "action": _RETRY[job["status"]]}).raise_for_status()
                if not jobs:
                    for item in rows:
                        if item.get("state") not in {"ready", "skipped"}:
                            client.post(_BASE + "action", json={"id": item["id"], "revision": status["revision"],
                                        "action": "reprocess"}).raise_for_status()
            first = False
            continue
        now = time.monotonic()
        report = {"imported": len(rows), "ready": sum(r.get("state") == "ready" for r in rows),
                  "seconds": round(now - started, 1), "index": status.get("knowledgeIndex"),
                  "tasks": [[j["action"], j["status"], j["done"], j["total"]] for j in jobs]}
        if report["ready"] == len(files):
            report.update(_report(client, gateway, db, dataset, files, status["revision"], rows, model=model))
            return report
        if action in ("status", "start") or not jobs or any(j["status"] in _RETRY for j in jobs):
            return report
        if now - started >= timeout:
            return {**report, "waiting": "任务仍在运行，可重复执行该命令继续等待"}
        if now >= notice:
            materials_live.show(report)
            notice = now + 30
        time.sleep(2)
