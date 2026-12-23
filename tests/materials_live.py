"""在专用的 Linux 本机配置中反复核对管理后台、SQLite、MCP 和 SmartXH。

.venv/bin/python -B -m tests.materials_live --installed --llama-install DIR --models-root DIR
验证候选包时将 --installed 换为 --package FILE --sha256 HEX。加 --hybrid 启用混合检索。
更新和切换版本须在本机管理界面操作。控制台只观察已启动的资料任务，不写入官网。
索引就绪后执行 latency idle，再从本机后台启动更新，采集期间执行 latency crawl [ID]。
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import time

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import temporary_workspace
from tests import customer_stack, frozen_smoke as smoke, materials_benchmark, materials_installed as installed
from tests import materials_latency
from tests.materials_versions import API, catalog, save_snapshot, status
from vastarmorai_mcp_materials import database, vector_store
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, TOOL_CATEGORIES
from vastarmorai_service_manager import state


HELP = """status | versions | history | report [ID] | stats [ID]（性能简报） | wait [ID] | index | sections [栏目] | routing
ask 问题（新会话） | follow 问题（追问） | tool 工具名 问题 | find 关键词（本地库）
latency idle（后台启动更新前） | latency crawl [ID]（更新采集期间）
latency index（重建本轮私有索引） | latency vision（需有待识别图片）
benchmark（测量同一资料库的混合与常规检索后退出）
help | quit（或 EOF，自动停服清理）"""

# Ask for real evidence without supplying the answer. Review the model's claims against the public site.
SECTIONS = {
    "首页": ("瀚铠官网列出的客服热线是多少？", "从官网首页能确认微信公众号目前有多少关注者吗？"),
    "产品": ("AH-9060XTLP16TSSB3N 的显存位宽是多少？", "瀚铠 AH-9999XT99T 的尺寸是多少？"),
    "驱动": ("AH-R970032SVCSBR 的 Windows 10 64 位驱动版本和下载地址是什么？", "它的 FreeBSD 驱动版本呢？"),
    "手册": ("瀚铠说明书写了怎样取出旧显卡？", "这份手册里给出了拆装螺丝的精确扭矩吗？"),
    "质保": ("瀚铠显卡个人送修时应该寄哪些物品？", "个人送保上传照片的大小上限能确定吗？"),
    "壁纸": ("瀚铠合金壁纸有哪些分辨率？", "下载按钮的标注和文件的实际像素完全相同吗？"),
    "新闻": ("瀚铠首款矮版刀卡的发布新闻是哪天的？", "能确认这篇新闻中产品今天的售价吗？"),
    "微信": ("瀚铠官方微信的产品评测专辑入口在哪里？", "能确认最新一篇文章的正文和核验日期吗？"),
    "视频": ("瀚铠官方产品视频有哪些可访问的入口？", "能逐字复述第一段视频开头说的话吗？"),
    "店铺": ("瀚铠提供了哪些官方网店入口？", "能从官网确认每家网店的实时库存吗？"),
    "经销商": ("安徽地区的瀚铠经销业务找谁联系？", "官网有新西兰地区的经销电话吗？"),
    "品牌": ("瀚铠有哪些技术研发地点？", "各地技术团队现在分别有多少人？"),
    "条款": ("瀚铠官网使用哪些工具统计访问量？", "官网的隐私条款和使用条款标题与正文一致吗？"),
}


def show(item: object) -> None:
    print(json.dumps(item, ensure_ascii=False), flush=True)


def observe(client: httpx.Client, task: str, *, wait: bool) -> dict:
    """固定任务 ID，防止后续任务完成时读到错误的结果。"""
    if not task:
        rows = client.get(API + "/history").raise_for_status().json()["items"]
        if not rows:
            raise ValueError("还没有资料任务，请先在后台操作")
        task = rows[0]["id"]
    minutes = installed.wait_minutes(installed.sync_settings(client)) if wait else 0
    deadline = time.monotonic() + minutes * 60
    next_notice = 0
    while not wait or time.monotonic() < deadline:
        row = client.get(API + "/report", params={"id": task}).raise_for_status().json()
        assert row["id"] == task
        if not wait or row["status"] != "running":
            return row
        if time.monotonic() >= next_notice:
            show({"taskId": task, "progress": row["progress"]})
            next_notice = time.monotonic() + 60
        time.sleep(2)
    raise TimeoutError(f"等待任务 {task} 超过 {minutes} 分钟")


def check_snapshot(client: httpx.Client, db: Path) -> dict:
    current = status(client)
    head = database.head(db)
    if (current["version"], current["revision"]) != (head.active, head.revision):
        raise ValueError("管理接口与 SQLite 版本不一致，可能正在切版，请重新核对")
    return current


def find(client: httpx.Client, db: Path, keyword: str) -> dict:
    """Compare the active SQLite rows with the deployed admin's evidence flags."""
    if not 1 <= len(keyword) <= 512:
        raise ValueError("请指定 1 至 512 字符的检索词")
    with database.reader(db) as connection:
        head = database.read_head(connection)
        scope = {"version": head.active, "revision": head.revision}
        stored = dict(connection.execute(
            "SELECT path,restriction FROM documents WHERE version=? AND instr(lower(raw),lower(?)) > 0",
            (head.active, keyword)))
    page = client.get(API + "/documents", params={**scope, "q": keyword, "pageSize": 30}).raise_for_status().json()
    assert all(page[k] == v for k, v in scope.items())
    assert len(stored) == page["total"] and len(page["items"]) == min(30, len(stored))
    matches = []
    for row in page["items"]:
        path = row["path"]
        matches.append({"path": path, "sqliteRestricted": bool(stored[path]),
                        "restricted": row["restricted"], "citable": row.get("citable")})
    return {**scope, "count": page["total"], "matches": matches}


def _runtime(db: Path, gateway: str) -> tuple[Path, dict]:
    home = db.parents[2]
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    current = state.read_state(directory)
    assert current["endpoints"]["gateway"] == gateway
    return directory, current


def stats(task: dict, runtime: dict) -> dict:
    report = task["report"]
    return {"taskId": task["id"], "kind": task["kind"], "status": task["status"],
            "startedAt": task["startedAt"], "finishedAt": task["finishedAt"], "progress": task["progress"],
            "complete": report.get("complete"), "counts": report.get("counts"), "published": report.get("published"),
            "collection": report.get("collection"), "runId": runtime["runId"],
            "supervisorRunPeakRssBytes": materials_latency.supervisor_peak(runtime)}


def latency(client: httpx.Client, gateway: str, db: Path, key: str, mode: str,
            baseline: dict | None = None) -> dict | None:
    directory, current = _runtime(db, gateway)
    logs = db.parents[2] / "state/logs"
    name, _, task = mode.partition(" ")
    if mode == "idle" or name == "crawl":
        if name == "crawl" and (not baseline or baseline["runId"] != current["runId"]
                                or baseline["modelPid"] != current["processes"]["llama"]["pid"]):
            raise ValueError("请在本次服务运行期间、启动更新之前先执行 latency idle")
        sample = materials_latency.crawl_latency(client, gateway, key, current, logs,
                                                 task.strip() if name == "crawl" else None)
        if name == "idle":
            baseline = sample
        else:
            # Retain the nanosecond precision of the original timer at the 300 ms boundary.
            increment = round(sample["p95Ms"] - baseline["p95Ms"], 6)
            sample.update(idleP95Ms=baseline["p95Ms"], incrementP95Ms=increment)
        show(sample)
        if name == "crawl" and sample["incrementP95Ms"] > 300:
            raise AssertionError("采集期间首字延迟 P95 增量超过 300 ms")
    elif mode in ("vision", "index") and status(client)["running"]:
        raise ValueError("请等待资料任务结束")
    elif mode == "vision":
        materials_latency.vision_preemption(client, gateway, key, logs)
    elif mode == "index":
        generation, total = installed._index_ready(client, gateway, db)
        descriptor = directory / current["runId"] / "materials-embedding.json"
        settings = EmbeddingSettings(**state.read_json(descriptor))
        assert settings.pid == current["processes"]["embedding"]["pid"]
        increment, overlap = materials_latency.preemption(
            client, gateway, key, vector_store.cache_path(db), logs, settings)
        rebuilt, count = installed._index_ready(client, gateway, db)
        assert rebuilt != generation and total == count and overlap and increment <= 300
    else:
        raise ValueError("请选择 latency idle、latency crawl [ID]、latency index 或 latency vision")
    show({"passed": name})
    return baseline


async def query(gateway: str, key: str, command: str, argument: str, messages: list,
                problems: list | None = None) -> list:
    if not argument or command == "follow" and not messages:
        raise ValueError("请先输入 ask 问题，或使用 tool 工具名 问题")
    if command == "tool":
        tool, _, question = argument.partition(" ")
        public_tools = (*TOOL_CATEGORIES, KNOWLEDGE_TOOL)
        if tool not in public_tools or not question.strip():
            raise ValueError(f"请提供问题，支持的资料工具为 {', '.join(public_tools)}")
    async with customer_stack.connect(gateway, "SmartXH") as chat:
        if command == "tool":
            reply = await chat.session.call_tool(tool, {"query": question.strip()})
            if reply.isError or not reply.structuredContent:
                raise ValueError("资料工具未返回有效的结构化结果")
            show(reply.structuredContent)
            return messages
        chat.model_key = key
        history = messages.copy() if command == "follow" else []
        trace = {"user": argument, "steps": []}
        await chat.turn(history, trace)
        problem = customer_stack.check_turn(trace, offline=False)
        if problem and problems is not None:
            problems.append({"question": argument, "reason": problem})
        show({"question": argument, "answer": trace["answer"], "problem": problem,
              "calls": [{"function": s["call"]["function"], "status": s["result"]["status"],
                         "sources": [[r.get("sourceUrl"), r.get("verifiedAt")] for r in s["result"]["results"]]}
                        for s in trace["steps"]]})
        return history


async def sections(gateway: str, key: str, section: str) -> None:
    if section and section not in SECTIONS:
        raise ValueError(f"可选栏目为 {', '.join(SECTIONS)}")
    failed, problems = [], []
    for name, (primary, boundary) in SECTIONS.items():
        if section and name != section:
            continue
        try:
            show({"section": name})
            history = await query(gateway, key, "ask", primary, [], problems)
            await query(gateway, key, "follow", boundary, history, problems)
        except Exception as exc:
            failed.append(name)
            show({"failed": name, "error": type(exc).__name__})
    show({"incomplete": failed, "problems": problems, "needsReview": True})


def console(client: httpx.Client, gateway: str, db: Path, key: str) -> bool:
    messages = []
    baseline = None
    print(HELP, flush=True)
    for line in sys.stdin:
        command, _, args = line.strip().partition(" ")
        args = args.strip()
        try:
            if command in ("quit", "exit"):
                return False
            if command == "benchmark":
                current = check_snapshot(client, db)
                if current["running"] or current["hybridStatus"] != "ready":
                    raise ValueError("请等待更新结束并确认混合检索已就绪")
                return True
            if command == "status":
                show(check_snapshot(client, db))
            elif command == "history":
                show(client.get(API + "/history").raise_for_status().json())
            elif command == "versions":
                show(catalog(client))
            elif command == "stats":
                show(stats(observe(client, args, wait=False), _runtime(db, gateway)[1]))
            elif command in ("report", "wait"):
                task = observe(client, args, wait=command == "wait")
                if command == "wait":
                    # A full first sync can carry hundreds of long diffs. Retain them in /report.
                    report = task["report"]
                    task = {**task, "report": {k: v for k, v in report.items() if k != "changes"},
                            "changeCount": len(report.get("changes", []))}
                show(task)
                show(check_snapshot(client, db))
            elif command == "index":
                installed._index_ready(client, gateway, db)
            elif command == "find":
                show(find(client, db, args))
            elif command == "latency":
                if args == "idle":
                    baseline = None
                baseline = latency(client, gateway, db, key, args, baseline)
            elif command == "sections":
                asyncio.run(sections(gateway, key, args))
            elif command == "routing":
                failed = asyncio.run(customer_stack.audit_routing(gateway, model_key=key))
                show({"routingPassed": not failed})
            elif command in ("ask", "follow", "tool"):
                messages = asyncio.run(query(gateway, key, command, args, messages))
            else:
                print(HELP, flush=True)
        except Exception as exc:
            # Preserve the session so a failed probe does not lose a long-running test.
            show({"failed": command, "error": f"{type(exc).__name__} {exc}".replace(key, "[hidden]")})
    return False


def run(args: argparse.Namespace) -> None:
    with ExitStack() as stack:
        root = Path(stack.enter_context(temporary_workspace(smoke.PROJECT / "build", "materials-live-")))
        cli = Path("/usr/bin/vastarmorai-cli")
        if args.package:
            bundle = stack.enter_context(verified_bundle(args.package.absolute(), args.sha256))
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
            cli = bundle / "bin/vastarmorai-cli"
        key = secrets.token_urlsafe(24)
        with installed.deployment(cli, root / "stack", args, None, key=key) as (client, gateway, db, password):
            home = db.parents[2]
            config = home / "config/vastarmorai.json"
            runtime = state.read_state(state.state_dir(config, base=home / "state"))
            assert home == root / "stack/home" and runtime["configPath"] == str(config)
            assert runtime["runId"] and runtime["endpoints"]["gateway"] == gateway
            login = root / "browser-login"
            with open(login, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
                file.write(password)
            try:
                show({"cli": str(cli), "runId": runtime["runId"], "configPath": str(config),
                      "admin": runtime["endpoints"]["admin"], "temporaryPasswordFile": str(login)})
                show(check_snapshot(client, db))
                if not console(client, gateway, db, key):
                    return
            finally:
                login.unlink(missing_ok=True)
            snapshot = root / "benchmark.sqlite3"
            mixed = asyncio.run(materials_benchmark.measure(gateway, db))
            assert status(client)["hybridStatus"] == "ready"
            save_snapshot(client, db, snapshot)
        # Close the hybrid stack before loading the control to avoid competing for GPU memory.
        control = argparse.Namespace(**{**vars(args), "hybrid": False})
        with installed.deployment(cli, root / "control", control, snapshot, key=key) as (client, gateway, db, _):
            assert status(client)["hybridStatus"] == "disabled"
            lexical = asyncio.run(materials_benchmark.measure(gateway, db))
            assert materials_benchmark.compare(lexical, mixed) == 0, "检索质量或延迟验收未通过"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--installed", action="store_true")
    source.add_argument("--package", type=Path)
    parser.add_argument("--worktree-preset", action="store_true",
                        help="旧版对照时仅在临时配置内使用仓库的 SmartXH.ini")
    parser.add_argument("--sha256")
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--hybrid", action="store_true")
    parser.set_defaults(live=True, latency=False, full_update=False, manual_update=False)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    if bool(args.package) != bool(args.sha256):
        parser.error("--package 与 --sha256 必须成对使用")
    if args.worktree_preset and not args.installed:
        parser.error("--worktree-preset 只适用于 --installed 旧版对照")
    for path in (args.llama_install / "bin/llama-server",
                 *(args.models_root / name for name in customer_stack.SMARTXH_FILES)):
        if not path.is_file():
            parser.error(f"缺少本机运行文件 {path}")

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    for signum in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(signum, stop)
    signal.alarm(6 * 3600)
    try:
        run(args)
    finally:
        signal.alarm(0)
    print("隔离服务已退出，临时资料库、凭据和缓存已清理", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
