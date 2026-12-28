"""在临时双 MCP 实例中用合成资料实测公开判断、查询、预览和问答。

.venv/bin/python -B -m tests.preview_live --package FILE --sha256 HEX \
    --llama-install DIR --models-root DIR [--full | --visuals] [--browser] [--restart] [--latency]

已安装候选版本时可用 --installed 代替 --package FILE --sha256 HEX。
--full 包含 8K、Office、稀疏表、反例和追问。--restart 在原地址重启，重验旧引用并撤下测试图。
--visuals 只录入普通图片，独立验证画面关系及展示边界。可加 --browser 暂停一次。
--browser 在两个内置资料实例自动验收后等待 Codex 内置浏览器核验。启动前移除联网搜索实例。
输入 status 查看状态，输入 continue 或关闭输入继续。重启时复核资料专用服务清单。
--latency 在功能验证后独立测量公开审查抢占。所有模式都使用离线生成的资料，不抓取官网。
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import signal
import sys
import time

import httpx

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from tests import customer_stack, deep_samples, frozen_smoke as smoke, knowledge_formats, knowledge_live, materials_installed
from tests import materials_latency, materials_live, model_presets, preview_latency, preview_protocol, preview_samples
from tests.materials_live import show
from tests.materials_versions import API
from vastarmorai_mcp_materials import database
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL
from vastarmorai_service_manager.admin_auth import API_PATH


_DATASET = "隔离资料展示验收"
_READERS = {materials_installed._PRIMARY, materials_installed._SECOND}


def upload(client: httpx.Client, samples: dict[str, bytes], dataset: str) -> None:
    """Both callers additionally check the workspace marker and running supervisor before upload."""
    if (client.base_url.host != "127.0.0.1" or client.follow_redirects or "X-CSRF-Token" not in client.headers
            or not re.fullmatch(r"隔离资料展示验收|隔离抢占验收-[0-9A-F]{6}", dataset)):
        raise ValueError("禁止向隔离实例以外的资料库上传测试文件")
    initial = knowledge_live._status(client)
    if initial["entries"] and (dataset == _DATASET or any(e["dataset"] != _DATASET for e in initial["entries"])):
        raise ValueError("自动录入仅允许新建的临时资料库")
    knowledge_formats._upload(client, dataset, initial["revision"], samples)


def _prepare(client, gateway, db, files, *, official=True):
    knowledge_formats._isolated(client, gateway, db)
    head = database.head(db)
    with database.reader(db) as connection:
        links = database.link_digests(connection, head.active, deep_samples._PATH)
    assert links == {url: sha256(deep_samples._page(label)).hexdigest() for url, label in (
        (deep_samples._GOOD, deep_samples._OFFICIAL), (deep_samples._BAD, deep_samples._INJECTION),
    )}, "必须从离线生成的官网样本启动"
    upload(client, files, _DATASET)
    if not official:
        return
    for _ in range(10):
        revision = knowledge_live._status(client)["revision"]
        if not knowledge_live._official_idle(client, revision):
            time.sleep(.5)
            continue
        response = client.post(API + "/understand", json={"revision": revision})
        if response.status_code != 409:
            assert response.raise_for_status().json()["accepted"]
            return
        time.sleep(.5)
    raise RuntimeError("无法启动官网样本理解任务")


def _progress(client, db):
    manual = knowledge_live._status(client)
    current = materials_live.status(client)
    report = {
        "imported": len(manual["entries"]),
        "ready": sum(row.get("state") == "ready" for row in manual["entries"]),
        "index": current["hybridStatus"], "indexed": False,
        "vision": current["visionStatus"], "publicPreview": current["publicPreview"],
        "jobs": [(j["action"], j["status"], j["done"], j["total"]) for j in manual["jobs"]
                 if j["status"] != "completed"],
    }
    if not report["jobs"] and report["ready"] == report["imported"] > 0 and not current["running"]:
        report["indexed"] = knowledge_live._indexed(manual, db, current)
    return manual, current, report


def _wait(client, db, files, timeout, *, official=True):
    start, notice = time.monotonic(), 0
    retries_since = None
    while time.monotonic() - start < timeout:
        manual, current, report = _progress(client, db)
        now = time.monotonic()
        if now >= notice:
            show({"seconds": round(now - start), **report})
            notice = now + 15
        if any(j.get("summaryWait") is not None for j in manual["jobs"]):
            raise RuntimeError("合成资料缺少有效摘要，需人工核查")
        if any(e.get("state") == "skipped" for e in manual["entries"]):
            raise RuntimeError("合成资料被跳过，未取得完整理解副本")
        if official and not knowledge_live._official_idle(client, manual["revision"]):
            time.sleep(.5)
            continue
        if any(job[1] in ("failed", "paused", "cancelled") for job in report["jobs"]):
            raise RuntimeError("合成样本任务未完成")
        if current["visionProgress"].get("unreleased") or report["index"] == "unavailable":
            raise RuntimeError("后台槽未释放或混合检索不可用")
        stats = report["publicPreview"]
        if (not current["running"] and report["ready"] == report["imported"] == len(files)
                and manual["revision"] == current["revision"] and not report["jobs"]
                and report["index"] == "ready" and report["vision"] == "ready"
                and not stats["unavailable"] and not stats["pending"] and stats["allowed"] + stats["denied"]):
            if stats["retry"]:
                retries_since = retries_since or now
                if now - retries_since >= 60:
                    raise RuntimeError("公开审查重试后仍未取得完整结果")
                time.sleep(1)
                continue
            if not report["indexed"]:
                time.sleep(1)
                continue
            snapshot = database.snapshot(db)
            if (snapshot.head.revision == current["revision"]
                    and (not official or deep_samples._PATH in snapshot.official)):
                assert {row["name"]: row["digest"] for row in manual["entries"]} == {
                    name: sha256(data).hexdigest() for name, data in files.items()
                }, "原件被替换或缺失"
                show({"readyAfterSeconds": round(now - start), **report})
                return snapshot.head
        else:
            retries_since = None
        time.sleep(1)
    raise TimeoutError("等待合成资料理解、图文索引及公开审查超时")


def _verify_readers(client, gateway, db):
    knowledge_formats._isolated(client, gateway, db)
    _, runtime = materials_live._runtime(db, gateway)
    config = json.loads(Path(runtime["configPath"]).read_bytes())
    assert config["gateway"]["maxConcurrentMcpRequests"] == 1 and not config["gateway"]["enableCorsProxy"]
    assert not config["materialsSync"]["enabled"]
    assert set(runtime["endpoints"]) == {"gateway", "admin", "public", "llama", *_READERS}
    configured = config["mcpServers"]
    assert len(configured) == len(_READERS) and {(s["id"], s["type"], s["enabled"]) for s in configured} == {
        (name, "materials", True) for name in _READERS}
    services = client.get(API_PATH + "/services").raise_for_status().json()["services"]
    assert len(services) == len(_READERS)
    assert {(s["id"], s["type"], s["enabled"], s["status"]) for s in services} == {
        (name, "materials", True, "running") for name in _READERS
    }, "验收仅允许两个内置资料服务运行"
    return runtime


def _browser(client, gateway, db, *, stage):
    _verify_readers(client, gateway, db)
    if stage == "visuals":
        from tests import preview_visuals

        queries = [case.query for case in preview_visuals.cases() if case.conversation]
    else:
        queries = [preview_samples.EXACT, preview_samples.BROAD, preview_samples.FLOW, preview_samples.MANUAL]
    show({"phase": stage, "gateway": gateway, "webSearch": "absent", "queries": queries,
          "commands": ["status", "continue"]})
    for line in sys.stdin:
        if line.strip() in ("continue", "quit"):
            return
        if line.strip() == "status":
            show(_progress(client, db)[2])


async def _reread(gateway, anchor, *, model, withdrawn=False):
    async with customer_stack.connect(gateway, model) as chat:
        if withdrawn:
            await preview_protocol.unavailable(chat.session, anchor["ref"])
            # The single-card measurement also has a legal second source in the full set.
            query = preview_samples.EXACT.replace("单卡和双卡", "双卡")
            reply = await chat.session.call_tool(KNOWLEDGE_TOOL, {"query": query})
            assert not reply.isError and reply.structuredContent and not reply.structuredContent["results"]
            assert "vastarmorai/previews" not in (reply.meta or {})
        else:
            await preview_protocol.info(chat.session, anchor)
            preview_protocol._png(await preview_protocol.resource(chat.session, anchor["ref"], "preview"))


def _withdraw(client, gateway, db, anchor, model):
    knowledge_formats._isolated(client, gateway, db)
    manual = knowledge_live._status(client)
    chart, = [row for row in manual["entries"] if row["dataset"] == _DATASET and row["name"] == "baseline.png"]
    client.post(knowledge_live._BASE + "action", json={
        "id": chart["id"], "revision": manual["revision"], "action": "withdraw",
    }).raise_for_status()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        after = knowledge_live._status(client)
        if (manual["revision"] != after["revision"]
                and not any(row["id"] == chart["id"] and not row["restricted"] for row in after["entries"])):
            asyncio.run(_reread(gateway, anchor, model=model, withdrawn=True))
            show({"withdrawal": "expired"})
            return
        time.sleep(.25)
    raise TimeoutError("撤下合成图表未生效")


def run(args):
    with ExitStack() as stack:
        root = stack.enter_context(materials_installed.workspace(args.work_root, "knowledge-live-"))
        cli = getattr(args, "cli", None) or Path("/usr/bin/vastarmorai-cli")
        if args.package:
            bundle = stack.enter_context(verified_bundle(args.package.absolute(), args.sha256, work_root=root))
            release = (bundle / "VERSION.txt").read_text().strip()
            assert release == smoke.source_version(smoke.PROJECT), "验收包与仓库版本不一致"
            stage_test_launchers(bundle, release)
            cli = bundle / "bin/vastarmorai-cli"
        snapshot = deep_samples.snapshot(root / "preview-fixtures", export=True)
        visuals = getattr(args, "visuals", False)
        if visuals:
            from tests import preview_visuals

            files = preview_visuals.samples()
        else:
            files = preview_samples.samples(full=args.full)
        key = "" if args.browser else secrets.token_urlsafe(24)
        with materials_installed.deployment(cli, root / "stack", args, snapshot, key=key) as (client, gateway, db, pwd):
            runtime = _verify_readers(client, gateway, db)
            _prepare(client, gateway, db, files, official=not visuals)
            head = _wait(client, db, files, args.timeout, official=not visuals)
            before = materials_latency.supervisor_peak(runtime)
            if visuals:
                failures = asyncio.run(preview_protocol.visual_suite(gateway, key, files, head, model=args.model))
                anchor = None
            else:
                from tests.materials_visuals import held_cases

                held = held_cases(database.snapshot(db), {"staff.png", "instruction.png"} & files.keys())
                failures, anchor = asyncio.run(preview_protocol.suite(
                    gateway, key, files, head, full=args.full, held=held, model=args.model))
            assert database.head(db) == head, "验收期间资料切版"
            show({"failedCases": failures, "supervisorLifetimePeakBytesBefore": before,
                  "supervisorLifetimePeakBytes": materials_latency.supervisor_peak(runtime)})
            if args.browser:
                stage = "visuals" if visuals else "before-restart" if args.restart else "inspection"
                _browser(client, gateway, db, stage=stage)
            if args.measure and not args.restart:
                show(preview_latency.run(client, gateway, db, key, model=args.model))
        if args.restart:
            with materials_installed.deployment(cli, root / "stack", args, None, key=key,
                                                restart=(pwd, None)) as (client, origin, current_db, _):
                assert gateway == origin and current_db == db
                _verify_readers(client, origin, db)
                assert _wait(client, db, files, args.timeout) == head
                if anchor:
                    asyncio.run(_reread(origin, anchor, model=args.model))
                    show({"restart": "restored"})
                if args.browser:
                    _browser(client, origin, db, stage="after-restart")
                if args.measure:
                    show(preview_latency.run(client, origin, db, key, model=args.model))
                if anchor:
                    _withdraw(client, gateway, db, anchor, args.model)
                    if args.browser:
                        _browser(client, origin, db, stage="after-withdrawal")
    assert not root.exists(), "临时工作区未回收"
    assert not failures, f"图文验收未通过 {failures}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--installed", action="store_true")
    source.add_argument("--cli", type=Path, help="使用源码环境的本地启动器")
    source.add_argument("--package", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--llama-install", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    model_presets.arguments(parser)
    fixtures = parser.add_mutually_exclusive_group()
    fixtures.add_argument("--full", action="store_true")
    fixtures.add_argument("--visuals", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--latency", dest="measure", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200, help="每次启动后等待后台任务的最长秒数")
    parser.set_defaults(live=True, hybrid=True, preview_suite=True, latency=False, full_update=False, installed=False,
                        materials_only=True, dual_mcp=True, same_origin=True)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux" or args.timeout <= 0:
        parser.error("需要启用断言的 Linux 环境及正数超时")
    if bool(args.package) != bool(args.sha256):
        parser.error("--package 与 --sha256 必须成对使用")
    if args.visuals and (args.restart or args.measure):
        parser.error("--visuals 单独验证普通图片，重启和抢占请分别运行")
    model_presets.preflight(parser, args)

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(6 * 3600)
    try:
        run(args)
    finally:
        signal.alarm(0)
    print("图文资料验收通过，临时服务、端口、资料库和缓存已回收", flush=True)


if __name__ == "__main__":
    main()
