"""在本机隔离的候选 DEB 或源码环境中验证外部性能测试资料。只调用本机录入和资料查询接口。

.venv/bin/python -B -m tests.knowledge_live --package FILE --sha256 HEX \
    --llama-install DIR --models-root DIR --samples DIR --hybrid

源码验收时将 --package 和 --sha256 换为 --cli .venv/bin/vastarmorai-cli。校准只接受候选包。
--samples 指向含 SystemInfo.md 和两个图表目录的目录，也支持原 SystemInfo.pdf 与性能测试图表子目录。
--small 只导入一份环境说明和七张指定图表，单独核验这八份资料的记录与测量条件。
--small --browser 下用 import 自动录入，summaries 查看理解，endpoints 查看本机端点。
--deep 在该隔离会话中加载合成官网样本，deep start 提交测试，deep 查看结果。
模型驻留后用 model 诊断档位与预算，verify 强制核对候选包的实际档位，latency deep 验证抢占。
--browser 下用 wave import N 导入 N 张隔离扫描图，latency wave N 验收 N 路流式抢占。
latency prefill N 单测预填阶段，独立于常规二十轮。--calibrate N 启用 width N 动态切换校准宽度。
写入校准时两组命令都须追加同一用途，如 latency wave 2 understand 和 latency prefill 2 understand。
已通过管理页导入时，可以在 tests.materials_live 会话中直接调用 check。
使用 --browser 时，先在 97 件资料完成索引后运行 recall，再运行 formats 或 formats 8k。
两者均可追加 start 仅提交、status 查看进度和结果、retry 恢复暂停或失败的测试任务。
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit
import zlib

import httpx
import psutil

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import _directory_id, _recover, temporary_workspace
from tests import customer_stack, materials_installed, materials_latency, materials_live
from tests import knowledge_recall, materials_stages as stages, materials_watch, model_presets
from tests.materials_versions import API
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import __version__, processes
from vastarmorai_service_manager.analytics_sampler import loaded_workers


_BASE = API + "/knowledge/"
_OPEN = "是否有 R9700 性能测试数据，详细解释说明一下"
_EXACT = "R9700 双卡和三卡 Qwen4-35B-A3B Q6_K 原生批量总吞吐，输入2048 生成128 上下文98304 并发8"
_VERIFY = "请核对原件，R9700 测试环境使用什么操作系统和处理器？"
_VERIFY_ENVIRONMENT = "请核对原件，测试环境使用什么操作系统、处理器和系统内存？"
_CHART_CONFIRMATION = "本次仅核读一处原件，以下为选中的已确认记录。"
_SMALL_CHARTS = (
    "across-hardwares/Qwen4-35B-A3B/02-decode.png",
    "across-hardwares/Qwen4-35B-A3B/03-batched.png",
    "across-hardwares/Qwen4-35B-A3B/03-batched-p02.png",
    "across-hardwares/Qwen4-35B-A3B/04-fixed.png",
    "across-models/01-prefill-p03.png",
    "across-models/03-batched-p06.png",
    "across-models/07-speed-latency-p03.png",
)
_GAPS = {
    ("R9600D", 2, "GLM-4.7-Flash-Q8_0"), ("R9600D", 2, "GLM-4.7-Flash-Q4_K_M"),
    ("R9600D", 1, "GLM-4.7-Flash-Q4_K_M"), ("8060S", 1, "GLM-4.7-Flash-Q4_K_M"),
}


def _sample_chart(root: Path, name: str) -> Path:
    """Numbered model directories are not stable. Match every record in the requested chart."""
    if not (root / "SystemInfo.md").is_file():
        return root / "性能测试图表" / name
    if name.startswith("across-models/"):
        return root / name
    group, model, filename = name.split("/")
    matches = []
    for path in sorted((root / group).glob("*/" + filename)):
        records = _records(path.read_bytes())
        if {(row["model"], row["quantization"]) for row in records} == {(model, "Q6_K")}:
            matches.append(path)
    assert len(matches) == 1, f"小样本图表缺失或归属不唯一 {name}"
    return matches[0]


def _files(root: Path, *, small: bool = False) -> dict[str, Path]:
    markdown = (root / "SystemInfo.md").is_file()
    charts = root if markdown else root / "性能测试图表"
    system = root / ("SystemInfo.md" if markdown else "SystemInfo.pdf")
    files = {system.name: system}
    if small:
        for name in _SMALL_CHARTS:
            path = _sample_chart(root, name)
            files[path.relative_to(charts).as_posix()] = path
        missing = [name for name, path in files.items() if not path.is_file()]
        assert len(files) == 8 and not missing, f"缺少小样本资料 {missing}"
        return files
    files.update({p.relative_to(charts).as_posix(): p for p in sorted(charts.rglob("*.png"))})
    assert system.is_file() and len(files) == 97, "需要 1 份环境说明和 96 张测试图"
    assert Counter(p.split("/")[0] for p in files if p.endswith(".png")) == {
        "across-hardwares": 72, "across-models": 24,
    }
    return files


def _records(data: bytes) -> list[dict]:
    """Independent oracle over the supplied chart evidence, without calling the importer."""
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    start = 8
    while start + 12 <= len(data):
        size = int.from_bytes(data[start:start + 4])
        body = data[start + 4:start + 8 + size]
        start += 12 + size
        if body.startswith(b"tEXtRecords\0"):
            assert zlib.crc32(body) == int.from_bytes(data[start - 4:start])
            return json.loads(body[12:])
    raise AssertionError("测试图缺少 Records")


def _counts(rows: list[dict], *, small: bool = False) -> dict:
    counts = Counter(json.dumps(row, sort_keys=True) for row in rows)
    if small:
        assert len(rows) == 400 and len(counts) == 392 and Counter(counts.values()) == {1: 384, 2: 8}
    else:
        assert len(rows) == 2648 and len(counts) == 1324 and set(counts.values()) == {2}
    unique = [json.loads(k) for k in counts]
    assert {r["rounds"] for r in unique} == {1}
    assert {r["sample_count"] for r in unique} == {1, 2, 4, 8}
    devices = {r["gpu"] for r in unique}
    groups = {(r["gpu"], r["cards"], r["model"], r["quantization"]) for r in unique}
    assert len(groups) == (23 if small else 37) and len(devices) == 3
    if small:
        assert Counter(r["metric"] for r in unique) == {
            "prompt_tps": 168, "decode_tps": 16, "total_tps": 108, "output_tps": 16, "latency_s": 84,
        }
    for metric in (() if small else ("latency_s", "output_tps")):
        actual = {(r["gpu"], r["cards"], r["model"], r["quantization"]) for r in unique
                  if r["split"] == "throughput_8k" and r["metric"] == metric}
        missing = {(next(k for k in ("R9700", "R9600D", "8060S") if k in gpu), cards, model)
                   for gpu, cards, model, _ in groups - actual}
        assert missing == _GAPS
    scope = _r9700(unique)
    assert scope["R9700"] == (360 if small else 756) and scope["coverage"] == [3, 9, 9]
    assert scope["throughput"] == [(2, 1737.015747), (3, 1698.837158)]
    return {"raw": len(rows), "unique": len(unique), "combinations": len(groups),
            "missing8k": None if small else len(_GAPS), **scope}


def _throughput(rows: list[dict], pp: int) -> list[tuple]:
    return sorted((r["cards"], r["median"]) for r in rows
                  if "R9700" in r["gpu"] and r["model"] == "Qwen4-35B-A3B" and r["quantization"] == "Q6_K"
                  and r["metric"] == "total_tps" and r["mode"] == "native" and r["channel"] == "batched"
                  and (r["pp"], r["tg"], r["ctx"], r["concurrency"]) == (pp, 128, 98304, 8))


def _r9700(unique: list[dict]) -> dict:
    tested = [r for r in unique if "R9700" in r["gpu"]]
    coverage = [len({(r["model"], r["quantization"]) for r in tested if r["cards"] == n}) for n in (1, 2, 3)]
    return {"R9700": len(tested), "coverage": coverage, "throughput": _throughput(tested, 2048)}


class _Recall(dict):
    """Keep the approved reference lines in memory. Only booleans belong in the JSON report."""

    def __init__(self, lines: dict[str, set[str]], throughput: dict[int, str]):
        self.lines = lines
        self.throughput = throughput
        super().__init__((name, bool(values)) for name, values in lines.items())

    def matches(self, name: str, answer: str) -> bool:
        expected = self.lines[name]
        if name in ("platform", "paraphrase") and not knowledge_recall._OS.search(answer):
            return False
        if name == "matrix" and knowledge_recall._PDF_HEADER not in " ".join(answer.split()):
            expected = {line for line in expected if line.startswith("模型 ")}
        if name in ("short", "long"):
            other = "866.98291" if name == "long" else "1737.015747"
            if other + " tokens/s" in answer:
                return False
        return not expected.isdisjoint(answer.splitlines())


def _measurement(row: dict) -> str:
    channel = {"batched": "批量", "fixed": "固定负载", "speed": "SPEED-Bench"}[row["channel"]]
    label, unit = ("批量总吞吐量", "tokens/s") if row["metric"] == "total_tps" else ("延迟", "秒")
    parts = [f'{row["gpu"]} × {row["cards"]}', row["model"], row["quantization"], channel,
             row["mode"], row["category"], row["split"]]
    for name, key in (("输入", "pp"), ("生成", "tg"), ("上下文", "ctx"), ("并发", "concurrency")):
        if row[key]:
            parts.append(f"{name} {row[key]}")
    parts.extend([f'{label}中位数 {row["median"]} {unit}',
                  f'{row["rounds"]} 轮', f'{row["sample_count"]} 个样本。'])
    return "，".join(filter(None, parts))


def _readings(answer: str) -> Counter:
    """Ignore coverage and optional sample notes, but retain extra and duplicate readings."""
    return Counter(line for line in answer.splitlines() if "中位数" in line or re.search(r"× \d+，", line))


def _eligible(rows: list[dict], environment: list[dict]) -> dict:
    """Keep original coverage separate from the evidence actually released for this run."""
    unique = list({json.dumps(row, sort_keys=True): row for row in rows}.values())
    lines = {case.name: set() for case in knowledge_recall._CASES if case.target is not None}
    throughput = {}
    for part in environment:
        for name, values in knowledge_recall._table_rows(part).items():
            lines[name].update(values)
    for row in unique:
        if metric := knowledge_recall._metric(row):
            reading = _measurement(row)
            lines["bars" if metric == "total_tps" else "latency"].add(reading)
            if (2, 866.98291) in _throughput([row], 512):
                lines["short"].add(reading)
            if row["cards"] in (2, 3) and _throughput([row], 2048):
                assert row["cards"] not in throughput, "同一卡数的获准读数不唯一"
                throughput[row["cards"]] = reading
                if (row["cards"], row["median"]) == (2, 1737.015747):
                    lines["long"].add(reading)
    return {"unique": len(unique), **_r9700(unique), "recall": _Recall(lines, throughput)}


def _pairs(db: Path, head: database.Head, files: dict[str, Path], entries: list[dict], *, small: bool = False) -> dict:
    from tests.materials_visuals import reviewed_records

    originals = {sha256(path.read_bytes()).hexdigest(): name for name, path in files.items()}
    assert len(originals) == (8 if small else 97)
    matches = [i for i in entries if i["digest"] in originals and not i["restricted"]]
    assert len(matches) == len(originals) and len({i["dataset"] for i in matches}) == 1
    linked = {i["id"]: i["digest"] for i in matches}
    rows, models = [], set()
    projections = {"across-hardwares": Counter(), "across-models": Counter()}
    released = {key: Counter() for key in projections}
    ready = citable = empty = fragments = omitted = held = 0
    approved, environment = [], []
    with database.reader(db) as conn:
        assert database.read_head(conn).revision == head.revision
        for source, digest, data in conn.execute(
            "SELECT d.source,a.digest,b.data FROM documents d JOIN links l USING(version,path) "
            "JOIN assets a ON a.version=l.version AND a.url=l.url JOIN blobs b ON b.sha256=a.digest "
            "WHERE d.version=? AND d.section='Knowledge' AND d.restriction='' AND l.position=0", (head.active,),
        ):
            if digest not in originals:
                continue
            source = json.loads(source)
            item = source["knowledge"]
            assert source["sourceKind"] == "manual"
            assert linked.pop(item["id"]) == item["digest"] == sha256(data).hexdigest() == digest
            name = originals.pop(digest)
            assert item["name"] == name or item["name"].endswith("/" + name)
            parts = item["fragments"]
            fragments += len(parts)
            if name.endswith(".png"):
                records = _records(data)
                view = name.split("/")[0]
                projections[view].update(json.dumps(r, sort_keys=True) for r in records)
                rows.extend(records)
            if not parts and item["state"] in ("pending", "skipped"):
                assert not item["model"] and not item["overview"]
                empty += 1
                continue
            if name.endswith(".png"):
                assert all(part["visual"] for part in parts)
                assert "总览" in parts[0]["location"] and parts[0]["records"] == records
                if max(int.from_bytes(data[16:20]), int.from_bytes(data[20:24])) <= 2048:
                    assert len(parts) == 1 and not item.get("skipped")
                elif len(parts) == 1:
                    detail, = item["skipDetails"]
                    assert item["skipped"] == [detail["location"]] and "局部" in detail["location"]
                    assert detail["reason"] == "detail" and detail["attempts"] > 0
                    omitted += 1
                else:
                    assert len(parts) == 2 and "局部" in parts[1]["location"] and not parts[1]["records"]
            elif name.endswith(".md"):
                part, = parts
                assert part["location"] == "正文" and not part["visual"] and not part["records"]
                assert part["text"] == data.decode("utf-8-sig").strip()
                assert all(term in part["text"] for term in ("Ubuntu 26.04.1", "7965WX", "有实测"))
            else:
                assert len(parts) == 2 and all(part["visual"] for part in parts)
                assert "Ubuntu 26.04.1" in parts[0]["text"] and "有实测" in parts[1]["text"]
            if item["state"] == "ready":
                assert re.fullmatch("[a-f0-9]{64}", item["model"])
                visible = database.serving_pair(item)["fragments"]
                citable += knowledge_recall._citable(visible)
                if all(p.get("safety") in ("blocked", "unknown") for p in parts):
                    assert not item["overview"].strip()
                    assert all(not p.get("facts") and not p.get("records") for p in visible)
                    held += 1
                else:
                    assert item["overview"].strip() and all(p["summary"].strip() for p in parts)
                if name.endswith(".png"):
                    published = [row for part in visible for row in part.get("records", ())]
                    assert len(published) == reviewed_records(item)
                    released[view].update(json.dumps(r, sort_keys=True) for r in published)
                    approved.extend(published)
                else:
                    environment.extend(visible)
                models.add(item["model"])
                ready += 1
    assert not originals and not linked
    if small:
        assert sum((projections["across-hardwares"] & projections["across-models"]).values()) == 8
    else:
        assert projections["across-hardwares"] == projections["across-models"]
    assert all(released[key] <= raw for key, raw in projections.items())
    coverage = {key: {"raw": raw.total(), "approved": released[key].total(),
                      "withheld": raw.total() - released[key].total()} for key, raw in projections.items()}
    return {"verifiedOriginals": len(matches), "fragments": fragments, "understood": ready, "originalsOnly": empty,
            "models": len(models), "citable": citable, "held": held, "omittedDetails": omitted,
            "byProjection": coverage, "approvedInBoth": len(released["across-hardwares"] & released["across-models"]),
            "approvedRecords": len(approved), "withheldRecords": len(rows) - len(approved),
            "eligible": {**_eligible(approved, environment), "markdown": "SystemInfo.md" in files},
            **_counts(rows, small=small)}


def _verification_events(logs: Path) -> list[str]:
    events = []
    for log in logs.glob("supervisor.log*"):
        with log.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if "原件核读" in line:
                    events.append(line.partition("原件核读")[2].strip())
    return events


async def _recall_answers(ask, eligible: _Recall) -> dict:
    """Exercise the actual tool including eligibility, ranking, projection and time limits."""
    matched = {}
    for case in knowledge_recall._CASES:
        if case.target is not None and not eligible[case.name]:
            matched[case.name] = None
            continue
        answer = await ask(case.question, first_only=True)
        matched[case.name] = not answer if case.target is None else eligible.matches(case.name, answer)
    assert False not in matched.values(), f"MCP 首位命中或负例验证失败 {matched}"
    return matched


async def _questions(gateway: str, head: database.Head, logs: Path, strict: bool, *, eligible: dict,
                     recall: bool = False, small: bool = False, model: str = model_presets.DEFAULT) -> dict:
    async with customer_stack.connect(gateway, model) as chat:
        async def call(question):
            reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": question})
            result = reply.structuredContent
            assert not reply.isError and result and result["source"] == "后台录入资料"
            assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch)
            text = "".join(block.text for block in reply.content if block.type == "text")
            assert json.loads(text) == result
            assert not re.search(r"\.pdf|\.md\b|\.png|/run/|https?://|[a-f0-9]{32}|sourceUrl|relativePath", text, re.I)
            return result

        async def ask(question, *, first_only=False):
            rows = (await call(question))["results"]
            return "\n".join(i["content"] for i in (rows[:1] if first_only else rows))

        async def readback(question):
            # Completion is logged before delivery. The client may still have fallen back.
            before = Counter(_verification_events(logs))
            started = time.monotonic()
            result = await call(question)
            elapsed = round((time.monotonic() - started) * 1000)
            events = list((Counter(_verification_events(logs)) - before).elements())
            timings = [int(match[1]) for event in events if (match := re.match(r"已完成 (\d+)ms", event))]
            positions = re.findall(r"本次原件核读仅确认第 (\d+) 项结果中", result.get("answerGuidance", ""))
            answers = [row["content"] for row in result["results"]]
            return answers, positions == ["1"], timings, elapsed, bool(events)

        broad = await ask(_OPEN)
        count = eligible["R9700"]
        assert re.findall(r"匹配 (\d+) 条去重记录", broad) == ([str(count)] if count else [])
        coverage = [(str(n), str(k)) for n, k in enumerate(eligible["coverage"], 1) if k]
        assert re.findall(r"× (\d+) 覆盖 (\d+) 种模型预设", broad) == coverage
        exact = await ask(_EXACT)
        targets = eligible["recall"].throughput
        assert _readings(exact) == Counter(targets.values()), "双卡或三卡实测记录与获准原件不符"
        if small:
            assert not await ask(_EXACT.replace("双卡和三卡", "四卡"))
        else:
            for gpu, cards, tested in sorted(_GAPS):
                for metric in ("输出吞吐", "延迟"):
                    assert not await ask(f"{gpu} {cards}卡 {tested} SPEED-Bench throughput_8k {metric}")
        outcomes = []
        platform = eligible["recall"].lines["platform"]
        if not eligible.get("markdown"):
            # Only the original PDF verification question explicitly asks for R9700.
            platform = {line for line in platform if line.startswith(knowledge_recall._DEVICES[:3])}
        verified = False
        attempts = 3 if strict else 1
        for attempt in range(attempts if platform else 0):
            if attempt:
                await asyncio.sleep(1)
            # Markdown lists the OS separately from the hardware-specific table.
            question = _VERIFY_ENVIRONMENT if eligible.get("markdown") else _VERIFY
            answers, confirmed, timings, elapsed, observed = await readback(question)
            answer = answers[0] if answers else ""
            verified = bool(timings and confirmed and knowledge_recall._OS.search(answer)
                            and platform.intersection(answer.splitlines()))
            outcomes.append({"result": "verified" if verified else "fallback" if observed else "unobserved",
                             "toolMs": elapsed, "verifyMs": timings, "confirmed": confirmed})
            if verified:
                break
        charts = []
        if strict:
            assert not platform or verified, f"原件核读未确认成功 {outcomes}"
            for n, cards in ((2, "双卡"), (3, "三卡")):
                if n not in targets:
                    charts.append({"cards": cards, "verified": False, "result": "notApproved"})
                    continue
                question = "请核对原图中" + _EXACT.replace("双卡和三卡", cards) + "，给出数值及单位"
                answers, delivered, timings, elapsed, _ = await readback(question)
                answer = answers[0] if answers else ""
                matched = _readings(answer) == Counter([targets[n]]) and not any(map(_readings, answers[1:]))
                confirmed = delivered and answer.startswith(_CHART_CONFIRMATION + "\n")
                charts.append({"cards": cards, "verified": bool(timings) and confirmed and matched,
                               "toolMs": elapsed, "verifyMs": timings, "confirmed": confirmed, "exact": matched})
                assert charts[-1]["verified"], f"图表原件核读未确认成功 {charts}"
        ranked = await _recall_answers(ask, eligible["recall"]) if recall else None
        return {"overview": bool(count), "exact": len(targets) == 2, "missingQueries": 1 if small else 8,
                "verification": outcomes if platform else [{"result": "notApproved"}],
                "chartVerification": charts, "recall": ranked,
                "covered": verified and len(charts) == 2 and all(c["verified"] for c in charts)
                           and (not recall or all(ranked.values()))}


def _status(client: httpx.Client) -> dict:
    for _ in range(10):
        response = client.get(_BASE + "status")
        if response.status_code != 409:
            return response.raise_for_status().json()
        time.sleep(.25)
    raise RuntimeError("资料正在切版，无法取得一致状态")


def _official_idle(client: httpx.Client, revision: str) -> bool:
    """Return False on a stale read. An exhausted summary must be checked by a person."""
    result = client.get(_BASE + "official-wait", params={"revision": revision})
    if result.status_code == 409:
        return False
    status = result.raise_for_status().json()
    if status["count"]:
        raise RuntimeError("官网资料缺少有效摘要，需人工核查，验收不会自动重试")
    if status["total"]:
        raise RuntimeError("官网合成资料被跳过，未取得完整理解副本")
    return True


def _indexed(status: dict, db: Path, current: dict, *, release: str = "") -> bool:
    from tests import materials_visuals

    index = status.get("knowledgeIndex") or {}
    if (index.get("revision") != status["revision"] or current["revision"] != status["revision"]
            or current["hybridStatus"] != "ready"):
        return False
    if release == "0.19.0":
        return all(index[k + "Done"] == index[k + "Total"] > 0 for k in ("text", "image"))
    review = current["publicPreview"]
    if review["pending"] or review["retry"] or review["unavailable"]:
        return False
    if not materials_visuals.index_ready(db, database.head(db), index):
        return False
    if not index["imageTotal"]:
        raise RuntimeError("本轮原件没有获准进入图像索引的画面，无法验证图像检索")
    return True


def check(client: httpx.Client, gateway: str, db: Path, samples: Path, *, require_ready: bool = False,
          small: bool = False, release: str = "", key: str = "", model: str = model_presets.DEFAULT) -> dict:
    """Check an already imported data set, leaving the operator's session intact."""
    db = Path(db)
    assert urlsplit(gateway).hostname == client.base_url.host == "127.0.0.1"
    _, runtime = materials_live._runtime(db, gateway)
    assert runtime["endpoints"]["admin"] == str(client.base_url).rstrip("/")
    current = materials_live.check_snapshot(client, db)
    status = _status(client)
    head = database.head(db)
    assert current["revision"] == status["revision"] == head.revision
    result = _pairs(db, head, _files(Path(samples), small=small), status["entries"], small=small)
    result.update(version=head.active, hybrid=current["hybridStatus"], index=status.get("knowledgeIndex"))
    logs = db.parents[2] / "state/logs"
    if require_ready:
        assert result["understood"] == result["verifiedOriginals"] and result["models"] == 1
        if current["hybridStatus"] != "disabled":
            assert _indexed(status, db, current, release=release), "当前版本的图文向量尚未就绪"
        if release != "0.19.0":
            result["model"] = _model(runtime, logs, current.get("visionProgress", {}), key=key, model=model)
    recall = not small and require_ready and len(status["entries"]) == 97 and current["hybridStatus"] != "disabled"
    if result["understood"] == result["verifiedOriginals"]:
        result["mcp"] = asyncio.run(_questions(gateway, head, logs / runtime["runId"], require_ready,
                                              eligible=result["eligible"], recall=recall, small=small, model=model))
    else:
        result["mcp"] = {"covered": False, "reason": "样本尚无完整理解副本"}
    assert database.head(db).revision == head.revision, "核验过程中资料已切版，请重新核验"
    return result


def _import(client: httpx.Client, root: Path, *, small: bool = False) -> None:
    assert client.base_url.host == "127.0.0.1"
    initial = _status(client)
    assert all(re.fullmatch(r"隔离并发验收-[0-9A-F]{6}", row["dataset"]) for row in initial["entries"]), (
        "只能在空的临时资料库或仅含校准扫描图的隔离实例中运行自动导入"
    )
    post = {"dataset": "AMDGPU 大模型性能测试", "revision": initial["revision"]}
    uid = client.post(_BASE + "create", json=post).raise_for_status().json()["id"]
    for name, path in _files(root, small=small).items():
        row = client.post(_BASE + "upload", params={"id": uid, "name": name}, content=path.read_bytes(),
                          headers={"Content-Type": "application/octet-stream"}).raise_for_status().json()
        assert row["name"] == name and row["change"] == "new" and not row["warnings"]
    client.post(_BASE + "commit", json={"id": uid}).raise_for_status()


def _wait(client: httpx.Client, db: Path, hybrid: bool, *, small: bool = False, release: str = "") -> None:
    notice = 0
    started = time.monotonic()
    while True:
        status = _status(client)
        rows = status["entries"]
        ready = sum(row.get("state") == "ready" for row in rows)
        jobs = status["jobs"]
        if time.monotonic() >= notice:
            materials_live.show({"seconds": round(time.monotonic() - started), "imported": len(rows),
                                 "ready": ready, "index": status.get("knowledgeIndex"),
                                 "tasks": [[j["action"], j["status"], j["done"], j["total"]] for j in jobs]})
            notice = time.monotonic() + 30
        if any(row.get("state") == "skipped" for row in rows):
            raise RuntimeError("样本被跳过，未取得完整理解副本")
        for job in jobs:
            if job.get("summaryWait") is not None:
                raise RuntimeError("样本缺少有效摘要，需人工核查")
            if job["status"] in ("failed", "cancelled", "paused"):
                raise RuntimeError(f"{job['action']} 任务中断 {job['message']}")
        current = materials_live.status(client)
        progress = current.get("visionProgress") or {}
        if progress.get("unreleased") or progress.get("reasonCode") == "unreleased":
            raise RuntimeError("后台槽位归属或释放未获确认，本轮已停派，请核对请求与取消日志")
        if ready == (8 if small else 97) and (
                not hybrid or _indexed(status, db, current, release=release)):
            return
        time.sleep(2)


def _summaries(db: Path) -> None:
    with database.reader(db) as conn:
        version = database.read_head(conn).active
        for source, in conn.execute(
                "SELECT source FROM documents WHERE version=? AND section='Knowledge' AND restriction='' "
                "ORDER BY path", (version,)):
            item = json.loads(source)["knowledge"]
            fragments = item["fragments"]
            materials_live.show({
                "name": item["name"], "state": item["state"], "overview": item["overview"],
                "fragments": [{key: p[key] for key in ("location", "summary", "uncertain", "automatic", "deferred")
                               if p.get(key)} for p in fragments],
            })


def _model(runtime: dict, logs: Path, progress: dict, *, diagnostic: bool = False, key: str = "",
           model: str = model_presets.DEFAULT, requested: str | dict[str, str] = "auto") -> dict:
    """Report only the local worker's public capabilities and numeric budgets."""
    origin = runtime["endpoints"]["llama"]
    assert re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", origin)
    router, port = runtime["processes"]["llama"], urlsplit(origin).port
    if key:
        assert processes.listener_ownership("127.0.0.1", port, router, expected_pid=router["pid"]) == "owned"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(base_url=origin, headers=headers, timeout=5, trust_env=False) as client:
        models = client.get("/models").raise_for_status().json()
        workers = loaded_workers(router, port, models)
        _, pid, created = workers[model]
        props = client.get("/props", params={"model": model, "autoload": "false"}).raise_for_status().json()
    process = psutil.Process(pid)
    assert process.create_time() == created
    command = process.cmdline()
    flags = {}
    for index, option in enumerate(command):
        name, sep, value = option.partition("=")
        if name.replace("_", "-") in ("-n", "--predict", "--n-predict", "--reasoning-budget", "--thinking-budget"):
            flags[name] = int(value if sep else command[index + 1])
    for name, value in process.environ().items():
        if name in ("LLAMA_ARG_N_PREDICT", "LLAMA_ARG_THINK_BUDGET", "LLAMA_ARG_REASONING_BUDGET"):
            flags[name] = int(value)
    defaults = props["default_generation_settings"]["params"]
    bounds = ("max_tokens", "max_completion_tokens", "n_predict", "reasoning_budget_tokens", "thinking_budget_tokens")
    limits = {k: defaults[k] for k in bounds if k in defaults}
    assert limits, "模型未报告默认生成上限"
    assert all(v == -1 for v in (*flags.values(), *limits.values())), "存在额外的后台任务上限"
    caps = props.get("chat_template_caps", {})
    levels, rejected = caps.get("reasoning_effort_levels", []), caps.get("reasoning_effort_rejected", [])
    ignored = {"none", "off", "disabled", "default", "auto", *rejected}
    valid = list(dict.fromkeys(v for v in levels if v not in ignored))
    budgets = stages.outbound(valid, requested)
    expected = budgets["understand"]
    rows = progress.get("requests", ())
    for row in rows:
        stage = stages.stage(row["purpose"])
        assert row["stage"] == stage and row["effort"] == budgets[stage], "当前槽位与实发档位不一致"
    effort = rows[0]["effort"] if rows else progress.get("reasoningEffort")
    actual_stage = rows[0]["stage"] if rows else stages.stage(
        progress.get("stage") or progress.get("purpose") or "understand")
    if not diagnostic or effort:
        assert effort, "未观察到实际的后台推理档位"
        assert effort == budgets[actual_stage], f"{actual_stage} 实际推理档位 {effort} 与预期档位 {budgets[actual_stage]} 不一致"
    assert props.get("model_alias") == model, "模型别名与所选模型不一致"
    seconds = materials_latency.stream_durations(logs, runtime["runId"])
    modalities = props.get("modalities")
    return {"model": model, "aliasMatches": props["model_alias"] == model,
            "vision": modalities.get("vision") if isinstance(modalities, dict) else None,
            "workerPid": pid, "budgets": flags, "defaults": limits, "levels": levels,
            "rejected": rejected, "valid": valid,
            "expected": expected, "expectedByStage": budgets, "observed": effort, "observedStage": actual_stage,
            "longestCompletedStreamSeconds": seconds,
            "supervisorPeakBytes": materials_latency.supervisor_peak(runtime)}


def _calibration_width(workspace: Path, width: int) -> None:
    if not 1 <= width <= 7:
        raise ValueError("校准宽度必须为 1 到 7")
    with TemporaryDirectory(dir=workspace) as directory:
        marker = Path(directory) / "calibration-width"
        marker.write_text(str(width), encoding="ascii")
        marker.chmod(0o600)
        marker.replace(workspace / marker.name)


def _calibration_release(release: str) -> None:
    if release != __version__:
        raise ValueError(f"校准程序需要 {__version__} 安装包")


def _recover_calibration(folder: Path, owner: dict) -> None:
    if folder != Path(owner["path"]):
        return
    build = checked_path(folder / "build")
    if build.exists():
        _directory_id(build)
        _recover(build, "knowledge-live-p3_", strict=True, recover=materials_watch.recover)
        if any(build.iterdir()):
            raise RuntimeError("无法确认校准工作区已回收，已保留现场")


def _workspace(stack: ExitStack, parent: Path, calibrate: int) -> Path:
    # The packaged supervisor accepts calibration-width only in build/knowledge-live-*/stack/home.
    if calibrate and parent.name != "build":
        isolated = stack.enter_context(temporary_workspace(
            checked_path(parent), "knowledge-calibration-p3_", strict=True,
            recover=_recover_calibration, before_cleanup=_recover_calibration,
        ))
        parent = Path(isolated) / "build"
        parent.mkdir(mode=0o700)
    return stack.enter_context(materials_installed.workspace(parent, "knowledge-live-"))


def _wave_import(client, gateway, db, count: int) -> dict:
    """Submit only rendered pixels. Each run has a new dataset and distinct scan labels."""
    from tests.deep_samples import _page
    from tests.knowledge_formats import _isolated, _upload
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
    from vastarmorai_service_manager.materials_sync.knowledge_intake import _MAX_COUNT

    if not 1 <= count <= _MAX_COUNT:
        raise ValueError(f"单批可导入 1 到 {_MAX_COUNT} 张扫描图")
    _isolated(client, gateway, db)
    batch = secrets.token_hex(3).upper()
    dataset = f"隔离并发验收-{batch}"
    files = {}
    for n in range(1, count + 1):
        text = f"{batch}-{n:03d} ECO flow: {20 + n % 70} L/min"
        scan, = iter_fragments("scan.pdf", _page(text))
        files[f"{n:03d}.png"] = scan["image"]
    _upload(client, dataset, _status(client)["revision"], files)
    return {"dataset": dataset, "submitted": count}


def _browser(client, gateway, db, password, args):
    """Keep only the temporary localhost profile alive while the operator uses the UI."""
    login = db.parents[4] / "browser-login"
    with open(login, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        file.write(password)
    print(f"临时后台登录文件 {login}", flush=True)
    baseline = None
    print("status | endpoints | model | summaries | check | verify | recall | formats [8k] [start|status|retry] | "
          "latency idle | latency vision | latency deep | latency crawl [ID] | import | quit | "
          "wave import N | latency wave N [purpose] | latency prefill N [purpose]"
          + (" | width N" if args.calibrate else "")
          + (" | deep start | deep" if args.deep else ""), flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        try:
            if cmd == "quit":
                return
            if cmd == "endpoints":
                _, runtime = materials_live._runtime(db, gateway)
                materials_live.show({"endpoints": runtime["endpoints"], "version": runtime.get("version"),
                                     "runId": runtime["runId"], "logs": str(db.parents[2] / "state/logs")})
            elif cmd == "model":
                _, runtime = materials_live._runtime(db, gateway)
                materials_live.show(_model(runtime, db.parents[2] / "state/logs",
                                           materials_live.status(client).get("visionProgress", {}), diagnostic=True,
                                           model=args.model))
            elif cmd == "summaries":
                _summaries(db)
            elif cmd == "status":
                state = _status(client)
                current = materials_live.status(client)
                fields = ("hybridStatus", "indexProgress", "visionStatus", "visionProgress",
                          "taskId", "progress", "error")
                materials_live.show({"entries": len(state["entries"]), "jobs": state["jobs"][:6],
                                     "states": Counter(e.get("state") for e in state["entries"]),
                                     "index": state.get("knowledgeIndex"),
                                     **{k: current.get(k) for k in fields}})
            elif cmd in ("check", "verify"):
                materials_live.show(check(client, gateway, db, args.samples, require_ready=cmd == "verify",
                                          small=args.small, release=args.release, model=args.model))
            elif args.deep and cmd in ("deep", "deep start"):
                from tests import deep_samples

                result = deep_samples.run(client, gateway, db, start=cmd == "deep start", model=args.model)
                if result.get("verified"):
                    _, runtime = materials_live._runtime(db, gateway)
                    result["model"] = _model(runtime, db.parents[2] / "state/logs",
                                              materials_live.status(client).get("visionProgress", {}),
                                              model=args.model)
                materials_live.show(result)
            elif cmd == "recall":
                materials_live.show(knowledge_recall.measure(db, gateway))
            elif cmd == "formats" or cmd.startswith("formats "):
                from tests.knowledge_formats import run

                materials_live.show(run(client, gateway, db, args.samples, cmd, model=args.model))
            elif cmd == "import":
                _import(client, args.samples, small=args.small)
                print("已提交录入任务", flush=True)
            elif cmd.startswith("width "):
                from tests.knowledge_formats import _isolated

                if not args.calibrate:
                    raise ValueError("需要在启动时指定 --calibrate")
                _isolated(client, gateway, db)
                width = int(cmd[6:])
                _calibration_width(db.parents[4], width)
                materials_live.show({"calibrationWidth": width})
            elif cmd.startswith("wave import "):
                materials_live.show(_wave_import(client, gateway, db, int(cmd[12:])))
            elif cmd.startswith(("latency wave ", "latency prefill ")):
                _, mode, width, *extra = cmd.split()
                purpose, = extra or [None]
                _, runtime = materials_live._runtime(db, gateway)
                width = int(width)
                try:
                    result = materials_latency.wave_preemption(
                        client, gateway, "", runtime, db.parents[2] / "state/logs", width, prefill=mode == "prefill",
                        purpose=purpose, model=args.model)
                    if args.calibrate and purpose:
                        args.session.record(width, mode == "prefill", result)
                except Exception:
                    if args.calibrate and purpose:
                        args.session.failed(width)
                    raise
                materials_live.show({"passed": cmd, **result})
            elif cmd == "latency deep":
                _, runtime = materials_live._runtime(db, gateway)
                materials_latency.vision_preemption(client, gateway, "", db.parents[2] / "state/logs",
                                                    deep=True, run_id=runtime["runId"], model=args.model)
                materials_live.show({"passed": cmd})
            elif cmd.startswith("latency "):
                baseline = materials_live.latency(client, gateway, db, "", cmd[8:], baseline, model=args.model)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:1200], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--package", type=Path)
    source.add_argument("--cli", type=Path, help="使用源码环境的本地启动器")
    for name in ("llama-install", "models-root", "samples"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256")
    model_presets.arguments(parser)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--database", type=Path, help="通过 CLI 导入测试库，验证迁回和派生索引重建")
    parser.add_argument("--browser", action="store_true", help="等待在本机管理后台导入，并交互核验")
    parser.add_argument("--small", action="store_true", help="仅验证指定的八份资料")
    parser.add_argument("--timeout-hours", type=int, default=6, metavar="HOURS",
                        help="整个隔离会话的最长时数，1 至 24 的整数，默认 6")
    parser.add_argument("--deep", action="store_true", help="仅在小样本交互模式加载合成官网样本")
    parser.add_argument("--calibrate", type=int, choices=range(1, 8), default=0,
                        help="在交互会话中启用多槽校准并指定初始宽度")
    parser.add_argument("--calibration-target", type=Path, help="已停服的本机受管配置，省略时仅输出报告")
    parser.add_argument("--calibration-ticket", type=Path, help="暂存合格记录，供同版同安装代次离线合并应用")
    parser.set_defaults(installed=False, live=True, latency=False, full_update=False, manual_update=False,
                        materials_only=True)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    if not 1 <= args.timeout_hours <= 24:
        parser.error("--timeout-hours 需要 1 至 24 的整数")
    if args.deep and (not args.small or not args.browser or args.database):
        parser.error("--deep 需配合 --small --browser 使用，不能传入外部资料库")
    if bool(args.package) != bool(args.sha256):
        parser.error("--package 与 --sha256 必须成对使用")
    if args.calibrate and (not args.browser or not args.package):
        parser.error("--calibrate 需要 --browser、--package 及 --sha256")
    if args.calibration_ticket and not args.calibration_target or args.calibration_target and not args.calibrate:
        parser.error("校准应用需要 --calibrate 及 --calibration-target")
    model_presets.preflight(parser, args)
    _files(args.samples, small=args.small)
    if args.calibrate:
        from tests.vision_calibrate import Calibration

        args.session = Calibration(args.calibration_target)

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(args.timeout_hours * 3600)
    try:
        with ExitStack() as stack:
            root = _workspace(stack, args.work_root, args.calibrate)
            cli, args.release = args.cli, __version__
            if args.package:
                bundle = stack.enter_context(verified_bundle(args.package.absolute(), args.sha256, work_root=root))
                args.release = (bundle / "VERSION.txt").read_text().strip()
                stage_test_launchers(bundle, args.release)
                cli = bundle / "bin/vastarmorai-cli"
            key = "" if args.browser else secrets.token_urlsafe(24)
            if args.calibrate:
                _calibration_release(args.release)
                _calibration_width(Path(root), args.calibrate)
            if args.deep:
                from tests import deep_samples

                args.database = deep_samples.snapshot(Path(root) / "deep-fixture", export=True)
            with materials_installed.deployment(cli, root / "stack", args,
                                                args.database, key=key) as (client, gateway, db, password):
                if args.browser:
                    with args.session.observe_index(db, gateway) if args.calibrate and args.hybrid else nullcontext():
                        try:
                            _browser(client, gateway, db, password, args)
                        finally:
                            (root / "browser-login").unlink(missing_ok=True)
                else:
                    if not args.database:
                        _import(client, args.samples, small=args.small)
                    _wait(client, db, args.hybrid, small=args.small, release=args.release)
                    if args.small:
                        _summaries(db)
                    materials_live.show(check(client, gateway, db, args.samples, require_ready=True, small=args.small,
                                              release=args.release, key=key, model=args.model))
            if args.calibrate:
                args.session.collect(Path(root))
        if args.calibration_ticket:
            args.session.export(args.calibration_ticket)
        elif args.calibration_target:
            args.session.apply()
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
