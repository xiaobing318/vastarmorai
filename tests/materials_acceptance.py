"""Run a real packaged model on synthetic data, using only an isolated localhost stack.

.venv/bin/python -B -m tests.materials_acceptance --package FILE --sha256 HEX \
    --llama-install DIR --models-root DIR --model Qwen3.8-27B

Use --installed for the system package or --cli .venv/bin/vastarmorai-cli for a checkout.
--browser waits for info, run or quit. It opens no external browsers.
--soak 30 or --soak 480 uses a separate profile for the sustained load and restart checks.
--hybrid compares both MCP readers before, during and after removal of the derived catalog.
--hybrid --migrate also tests both backup formats, retraction and withdrawal on new profiles.
--transitions changes live selections and tests scanned, blank and contradictory evidence.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import secrets
import signal
import sys

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from tests import deep_samples, knowledge_live, materials_installed, materials_live
from tests import model_presets
from tests.knowledge_formats import _isolated


def _console(client, gateway, db, password, model) -> bool:
    login = db.parents[4] / "browser-login"
    with open(login, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(password)
    try:
        materials_live.show({"admin": str(client.base_url), "gateway": gateway, "temporaryPasswordFile": str(login)})
        print("info | run | quit", flush=True)
        for line in sys.stdin:
            command = line.strip()
            if command in ("run", "quit"):
                return command == "run"
            if command == "info":
                _, runtime = materials_live._runtime(db, gateway)
                try:
                    detail = knowledge_live._model(runtime, db.parents[2] / "state/logs", {},
                                                   model=model, diagnostic=True)
                    materials_live.show(detail)
                except KeyError:
                    print("等待所选模型就绪", flush=True)
        return False
    finally:
        login.unlink(missing_ok=True)


def _exercise(cli, root: Path, args: argparse.Namespace) -> list[str] | None:
    from tests import materials_scenarios as cases

    key = "" if args.browser else secrets.token_urlsafe(24)
    snapshot = deep_samples.snapshot(root / "合成 官网", challenge=True, sales=getattr(args, "hybrid", False), export=True)
    profile = root / "隔离 服务"
    if getattr(args, "soak", None):
        from tests import materials_soak

        materials_soak.run(cli, profile, args, snapshot, key)
        return []
    switch_context = getattr(args, "switch_context", None)
    with materials_installed.deployment(cli, profile, args, snapshot, key=key,
                                        model_name=args.model) as (client, gateway, db, password):
        _isolated(client, gateway, db)
        if args.browser and not _console(client, gateway, db, password, args.model):
            return None
        if getattr(args, "transitions", False):
            from tests import materials_transitions

            materials_transitions.run(client, gateway, db, args, key)
            return []
        if getattr(args, "latency", False):
            cases.latency_probe(client, gateway, db, args, key)
            return []
        preference, failures = cases.exercise(client, gateway, db, args, key)
        if getattr(args, "migrate", False):
            from tests import materials_migration

            backups = materials_migration.export(client, db, root)
        if switch_context or getattr(args, "same_origin", False) and args.switch_model:
            continuity = cases.continuity(client, gateway, db)
    if args.switch_model or switch_context:
        restarts = [(args.model, getattr(args, "context", None))]
        if switch_context:
            restarts.append((args.model, switch_context))
        if args.switch_model:
            restarts.append((args.switch_model, switch_context or getattr(args, "context", None)))
        for model, context in restarts:
            updated = argparse.Namespace(**(vars(args) | {"context": context}))
            with materials_installed.deployment(cli, profile, updated, None, key=key,
                                                restart=(password, None), model_name=model) as restored:
                client, next_gateway, current, _ = restored
                _isolated(client, next_gateway, current)
                assert current == db
                expected = preference if model == args.model else "auto"
                cases.restart(client, next_gateway, db, model, key, expected)
                if switch_context or getattr(args, "same_origin", False):
                    assert next_gateway == gateway
                    continuity = cases.check_continuity(client, gateway, db, continuity, model, args.hybrid)
    if getattr(args, "migrate", False):
        materials_migration.verify(cli, root, args, backups)
    return failures


def run(args: argparse.Namespace) -> None:
    with ExitStack() as stack:
        root = stack.enter_context(materials_installed.workspace(args.work_root, "materials-live-"))
        cli = getattr(args, "cli", None) or Path("/usr/bin/vastarmorai-cli")
        if args.package:
            bundle = stack.enter_context(verified_bundle(args.package.absolute(), args.sha256, work_root=root))
            stage_test_launchers(bundle, (bundle / "VERSION.txt").read_text().strip())
            cli = bundle / "bin/vastarmorai-cli"
        source = "verifiedFrozenPackage" if args.package else "checkout" if getattr(args, "cli", None) else "installed"
        materials_live.show({"model": args.model, "contextOverride": getattr(args, "context", None),
                             "deployment": source, "systemInstallation": source == "installed",
                             "packageSha256": args.sha256.lower() if args.package else None})
        query_failures = _exercise(cli, root, args)
    assert not root.exists()
    if query_failures is None:
        print("浏览器会话已关闭，隔离服务已回收，未执行自动验收", flush=True)
        return
    print("临时服务、端口与资料库已回收。MCP、聊天命中和重审覆盖见分项记录", flush=True)
    assert not query_failures, f"资料查询未通过 {query_failures}"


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
    parser.add_argument("--switch-model", help="重启核验后，再用相同的隔离配置切至另一模型")
    parser.add_argument("--context", type=int, help="仅修改临时预设副本中的上下文大小")
    parser.add_argument("--switch-context", type=int, help="使用同模型、同源地址修改上下文并复核手选和已完成副本")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--migrate", action="store_true", help="与 --hybrid 同用，分别迁入单版和全库，复验撤销和撤下")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--hybrid", action="store_true", help="开启嵌入并等待文本和图像索引")
    probe.add_argument("--latency", action="store_true", help="20 次基线、20 次后台深度推理抢占")
    probe.add_argument("--transitions", action="store_true", help="首次出站和流中切档，检查空白页、浅色扫描和冲突记录")
    probe.add_argument("--soak", type=int, metavar="MINUTES", help="三类停机重启，持续负载至少 30 分钟")
    parser.set_defaults(live=True, materials_only=True, full_update=False, manual_update=False)
    args = parser.parse_args()
    args.same_origin = True
    args.dual_mcp = bool(args.soak or args.hybrid)
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    if bool(args.package) != bool(args.sha256):
        parser.error("--package 与 --sha256 必须成对使用")
    if (any(n is not None and n <= 0 for n in (args.context, args.switch_context))
            or args.model == args.switch_model or args.switch_context and args.context == args.switch_context):
        parser.error("上下文需为正数，两次预设需不同")
    if args.soak is not None and (args.soak < 30 or args.browser):
        parser.error("--soak 需要至少 30 分钟，单独运行")
    if args.migrate and not args.hybrid:
        parser.error("--migrate 需要 --hybrid 以核验迁入后的图文向量")
    if (args.soak or args.latency or args.transitions) and (args.switch_model or args.switch_context):
        parser.error("长测、切档和延迟采样需保持同一模型与上下文")
    model_presets.preflight(parser, args)

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(3 * 3600 + 60 * (args.soak or 0))
    try:
        run(args)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
