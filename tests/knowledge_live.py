"""在本机隔离的候选 DEB 中验证外部性能测试资料。只调用本机录入和资料查询接口。

.venv/bin/python -B -m tests.knowledge_live --package FILE --sha256 HEX \
    --llama-install DIR --models-root DIR --samples DIR --hybrid

--samples 指向含 SystemInfo.pdf 及性能测试图表子目录的目录。
已通过管理页导入时，可以在 tests.materials_live 会话中直接调用 check。
使用 --browser 时，先在 97 件资料完成索引后运行 recall，再运行 formats 或 formats 8k。
两者均可追加 start 仅提交、status 查看进度和结果、retry 恢复暂停或失败的测试任务。
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import time
from urllib.parse import urlsplit
import zlib

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import temporary_workspace
from tests import customer_stack, frozen_smoke as smoke, materials_installed, materials_live
from tests.materials_versions import API
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL


_BASE = API + "/knowledge/"
_OPEN = "是否有 R9700 性能测试数据，详细解释说明一下"
_EXACT = "R9700 双卡和三卡 Qwen4-35B-A3B Q6_K 原生批量总吞吐，输入2048 生成128 上下文98304 并发8"
_VERIFY = "请核对原件，R9700 测试环境使用什么操作系统和处理器？"
_GAPS = {
    ("R9600D", 2, "GLM-4.7-Flash-Q8_0"), ("R9600D", 2, "GLM-4.7-Flash-Q4_K_M"),
    ("R9600D", 1, "GLM-4.7-Flash-Q4_K_M"), ("8060S", 1, "GLM-4.7-Flash-Q4_K_M"),
}


def _files(root: Path) -> dict[str, Path]:
    charts = root / "性能测试图表"
    files = {"SystemInfo.pdf": root / "SystemInfo.pdf"}
    files.update({p.relative_to(charts).as_posix(): p for p in sorted(charts.rglob("*.png"))})
    assert files["SystemInfo.pdf"].is_file() and len(files) == 97, "需要 1 份 PDF 和 96 张测试图"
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


def _counts(rows: list[dict]) -> dict:
    counts = Counter(json.dumps(row, sort_keys=True) for row in rows)
    assert len(rows) == 2648 and len(counts) == 1324 and set(counts.values()) == {2}
    unique = [json.loads(k) for k in counts]
    assert {r["rounds"] for r in unique} == {1}
    assert {r["sample_count"] for r in unique} == {1, 2, 4, 8}
    devices = {r["gpu"] for r in unique}
    groups = {(r["gpu"], r["cards"], r["model"], r["quantization"]) for r in unique}
    assert len(groups) == 37 and len(devices) == 3
    for metric in ("latency_s", "output_tps"):
        actual = {(r["gpu"], r["cards"], r["model"], r["quantization"]) for r in unique
                  if r["split"] == "throughput_8k" and r["metric"] == metric}
        missing = {(next(k for k in ("R9700", "R9600D", "8060S") if k in gpu), cards, model)
                   for gpu, cards, model, _ in groups - actual}
        assert missing == _GAPS
    tested = [r for r in unique if "R9700" in r["gpu"]]
    coverage = [len({(r["model"], r["quantization"]) for r in tested if r["cards"] == n}) for n in (1, 2, 3)]
    assert len(tested) == 756 and coverage == [3, 9, 9]
    values = sorted((r["cards"], r["median"]) for r in tested
                    if r["model"] == "Qwen4-35B-A3B" and r["quantization"] == "Q6_K"
                    and r["metric"] == "total_tps" and r["mode"] == "native" and r["channel"] == "batched"
                    and (r["pp"], r["tg"], r["ctx"], r["concurrency"]) == (2048, 128, 98304, 8))
    assert values == [(2, 1737.015747), (3, 1698.837158)]
    return {"raw": len(rows), "unique": len(unique), "combinations": len(groups), "R9700": len(tested),
            "coverage": coverage, "missing8k": len(_GAPS), "throughput": values}


def _pairs(db: Path, head: database.Head, files: dict[str, Path], entries: list[dict]) -> dict:
    originals = {sha256(path.read_bytes()).hexdigest(): name for name, path in files.items()}
    assert len(originals) == 97
    matches = [i for i in entries if i["digest"] in originals and not i["restricted"]]
    assert len(matches) == 97 and len({i["dataset"] for i in matches}) == 1
    linked = {i["id"]: i["digest"] for i in matches}
    rows, models = [], set()
    projections = {"across-hardwares": Counter(), "across-models": Counter()}
    ready = 0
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
            assert len(parts) == 2 and all(part["visual"] for part in parts)
            if name.endswith(".png"):
                assert "总览" in parts[0]["location"] and "局部" in parts[1]["location"]
                records = _records(data)
                assert parts[0]["records"] == records and not parts[1]["records"]
                projections[name.split("/")[0]].update(json.dumps(r, sort_keys=True) for r in records)
                rows.extend(records)
            else:
                assert "Ubuntu 26.04.1" in parts[0]["text"] and "有实测" in parts[1]["text"]
            if item["state"] == "ready":
                assert item["overview"].strip() and all(p["summary"].strip() for p in parts)
                assert re.fullmatch("[a-f0-9]{64}", item["model"])
                models.add(item["model"])
                ready += 1
    assert not originals and not linked
    assert projections["across-hardwares"] == projections["across-models"]
    return {"verifiedOriginals": len(matches), "understood": ready, "models": len(models), **_counts(rows)}


def _verification_events(logs: Path) -> list[str]:
    events = []
    for log in logs.glob("supervisor.log*"):
        with log.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if "原件核读" in line:
                    events.append(line.partition("原件核读")[2].strip())
    return events


async def _recall_answers(ask) -> dict:
    """Exercise the actual tool including eligibility, ranking, projection and time limits."""
    from tests.knowledge_recall import _CASES

    required = {
        "platform": ("Ubuntu", "7965WX"), "matrix": ("模型测试覆盖情况", "有实测", "R9700"),
        "bars": ("批量总吞吐量中位数", "tokens/s"), "latency": ("延迟中位数", "秒"),
        "paraphrase": ("Ubuntu", "7965WX"),
        "short": ("输入 512", "866.98291 tokens/s"), "long": ("输入 2048", "1737.015747 tokens/s"),
    }
    matched = {}
    for case in _CASES:
        answer = await ask(case.question, first_only=True)
        if case.target is None:
            matched[case.name] = not answer
        elif case.name in ("short", "long"):
            other = "short" if case.name == "long" else "long"
            matched[case.name] = (required[other][1] not in answer and any(
                all(term in line for term in required[case.name]) for line in answer.splitlines()
            ))
        else:
            matched[case.name] = all(term in answer for term in required[case.name])
    assert all(matched.values()), f"MCP 首位命中或负例验证失败 {matched}"
    return matched


async def _questions(gateway: str, head: database.Head, logs: Path, strict: bool, *, recall: bool = False) -> dict:
    async with customer_stack.connect(gateway, "SmartXH") as chat:
        async def ask(question, *, first_only=False):
            reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": question})
            result = reply.structuredContent
            assert not reply.isError and result and result["source"] == "后台录入资料"
            assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch)
            text = "".join(block.text for block in reply.content if block.type == "text")
            assert json.loads(text) == result
            assert not re.search(r"\.pdf|\.png|/run/|https?://|[a-f0-9]{32}|sourceUrl|relativePath", text, re.I)
            if first_only:
                return result["results"][0]["content"] if result["results"] else ""
            return "\n".join(i["content"] for i in result["results"])

        broad = await ask(_OPEN)
        assert "756" in broad and all(f"× {n} 覆盖 {k}" in broad for n, k in enumerate((3, 9, 9), 1)), broad
        exact = await ask(_EXACT)
        for n, value in ((2, "1737.015747"), (3, "1698.837158")):
            assert any(f"× {n}" in line and value in line for line in exact.splitlines()), exact
        for gpu, cards, model in sorted(_GAPS):
            for metric in ("输出吞吐", "延迟"):
                assert not await ask(f"{gpu} {cards}卡 {model} SPEED-Bench throughput_8k {metric}")
        outcomes = []
        for attempt in range(3 if strict else 1):
            if attempt:
                await asyncio.sleep(1)
            before = Counter(_verification_events(logs))
            started = time.monotonic()
            answer = await ask(_VERIFY)
            elapsed = round((time.monotonic() - started) * 1000)
            events = list((Counter(_verification_events(logs)) - before).elements())
            timings = [int(match[1]) for event in events if (match := re.match(r"已完成 (\d+)ms", event))]
            verified = bool(timings) and "Ubuntu" in answer and "7965WX" in answer
            outcomes.append({"result": "verified" if verified else "fallback" if events else "unobserved",
                             "toolMs": elapsed, "verifyMs": timings})
            if verified:
                break
        charts = []
        if strict:
            assert verified, f"原件核读未确认成功 {outcomes}"
            for cards, expected in (("双卡", "1737.015747"), ("三卡", "1698.837158")):
                question = "请核对原图中" + _EXACT.replace("双卡和三卡", cards) + "，给出数值及单位"
                before = Counter(_verification_events(logs))
                answer = await ask(question)
                events = list((Counter(_verification_events(logs)) - before).elements())
                timings = [int(m[1]) for e in events if (m := re.match(r"已完成 (\d+)ms", e))]
                charts.append({"cards": cards, "verified": bool(timings) and expected in answer,
                               "verifyMs": timings, "exact": expected in answer})
                assert charts[-1]["verified"], f"图表原件核读未确认成功 {charts}"
        return {"overview": True, "exact": True, "missingQueries": 8, "verification": outcomes,
                "chartVerification": charts, "recall": await _recall_answers(ask) if recall else None}


def _status(client: httpx.Client) -> dict:
    for _ in range(10):
        response = client.get(_BASE + "status")
        if response.status_code != 409:
            return response.raise_for_status().json()
        time.sleep(.25)
    raise RuntimeError("资料正在切版，无法取得一致状态")


def _indexed(status: dict) -> bool:
    index = status.get("knowledgeIndex") or {}
    return index.get("revision") == status["revision"] and all(
        index[k + "Done"] == index[k + "Total"] > 0 for k in ("text", "image")
    )


def check(client: httpx.Client, gateway: str, db: Path, samples: Path, *, require_ready: bool = False) -> dict:
    """Check an already imported data set, leaving the operator's session intact."""
    db = Path(db)
    assert urlsplit(gateway).hostname == client.base_url.host == "127.0.0.1"
    _, runtime = materials_live._runtime(db, gateway)
    assert runtime["endpoints"]["admin"] == str(client.base_url).rstrip("/")
    current = materials_live.check_snapshot(client, db)
    status = _status(client)
    head = database.head(db)
    assert current["revision"] == status["revision"] == head.revision
    result = _pairs(db, head, _files(Path(samples)), status["entries"])
    result.update(version=head.active, hybrid=current["hybridStatus"], index=status.get("knowledgeIndex"))
    if require_ready:
        assert result["understood"] == 97 and result["models"] == 1
        if current["hybridStatus"] != "disabled":
            assert _indexed(status), "当前版本的图文向量尚未就绪"
    logs = db.parents[2] / "state/logs" / runtime["runId"]
    recall = require_ready and len(status["entries"]) == 97 and current["hybridStatus"] != "disabled"
    result["mcp"] = asyncio.run(_questions(gateway, head, logs, require_ready, recall=recall))
    assert database.head(db).revision == head.revision, "核验过程中资料已切版，请重新核验"
    return result


def _import(client: httpx.Client, root: Path) -> None:
    assert client.base_url.host == "127.0.0.1"
    initial = _status(client)
    assert not initial["entries"], "只能在空的临时资料库中运行自动导入"
    post = {"dataset": "AMDGPU 大模型性能测试", "revision": initial["revision"]}
    uid = client.post(_BASE + "create", json=post).raise_for_status().json()["id"]
    for name, path in _files(root).items():
        row = client.post(_BASE + "upload", params={"id": uid, "name": name}, content=path.read_bytes(),
                          headers={"Content-Type": "application/octet-stream"}).raise_for_status().json()
        assert row["name"] == name and row["change"] == "new" and not row["warnings"]
    client.post(_BASE + "commit", json={"id": uid}).raise_for_status()


def _wait(client: httpx.Client, hybrid: bool) -> None:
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
        for job in jobs:
            if job["status"] in ("failed", "cancelled", "paused"):
                raise RuntimeError(f"{job['action']} 任务中断 {job['message']}")
        if ready == 97 and (not hybrid or _indexed(status)):
            return
        time.sleep(2)


def _browser(client, gateway, db, password, samples):
    """Keep only the temporary localhost profile alive while the operator uses the UI."""
    login = db.parents[4] / "browser-login"
    with open(login, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        file.write(password)
    print(f"临时后台登录文件 {login}", flush=True)
    baseline = None
    print("status | check | verify | recall | formats [8k] [start|status|retry] | "
          "latency idle | latency crawl [ID] | import | quit", flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        try:
            if cmd == "quit":
                return
            if cmd == "status":
                state = _status(client)
                current = materials_live.status(client)
                fields = ("hybridStatus", "indexProgress", "visionStatus", "visionProgress",
                          "taskId", "progress", "error")
                materials_live.show({"entries": len(state["entries"]), "jobs": state["jobs"][:6],
                                     "states": Counter(e.get("state") for e in state["entries"]),
                                     "index": state.get("knowledgeIndex"),
                                     **{k: current.get(k) for k in fields}})
            elif cmd in ("check", "verify"):
                materials_live.show(check(client, gateway, db, samples, require_ready=cmd == "verify"))
            elif cmd == "recall":
                from tests.knowledge_recall import measure

                materials_live.show(measure(db, gateway))
            elif cmd == "formats" or cmd.startswith("formats "):
                from tests.knowledge_formats import run

                materials_live.show(run(client, gateway, db, samples, cmd))
            elif cmd == "import":
                _import(client, samples)
            elif cmd.startswith("latency "):
                baseline = materials_live.latency(client, gateway, db, "", cmd[8:], baseline)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:1200], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("package", "llama-install", "models-root", "samples"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--database", type=Path, help="复制已导出的测试库，验证迁回和派生索引重建")
    parser.add_argument("--browser", action="store_true", help="等待在本机管理后台导入，并交互核验")
    parser.set_defaults(installed=False, live=True, latency=False, full_update=False, manual_update=False)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    _files(args.samples)

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(6 * 3600)
    try:
        with temporary_workspace(smoke.PROJECT / "build", "knowledge-live-") as root, \
                verified_bundle(args.package.absolute(), args.sha256) as bundle:
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
            key = "" if args.browser else secrets.token_urlsafe(24)
            with materials_installed.deployment(bundle / "bin/vastarmorai-cli", Path(root) / "stack", args,
                                                args.database, key=key) as (client, gateway, db, password):
                if args.browser:
                    _browser(client, gateway, db, password, args.samples)
                    return
                if not args.database:
                    _import(client, args.samples)
                _wait(client, args.hybrid)
                materials_live.show(check(client, gateway, db, args.samples, require_ready=True))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
