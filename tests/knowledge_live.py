"""使用同版 Linux 候选包和独立的临时配置校准本机后台并发。

.venv/bin/python -B -m tests.knowledge_live --package FILE --sha256 HEX \
    --llama-install DIR --models-root DIR --hybrid --browser --calibrate 1

在隔离控制台用 width 2 调整宽度，wave import 4 提交临时图像，按需补充。
同一用途分别执行 latency prefill 2 understand 和 latency wave 2 understand。
另用 latency pressure 6 3 understand 观测六路后台遇到三路前台时的部分降档和排队。
latency early 6 understand 单测最后一条已提交但尚未确权的请求，不写入校准。
调度须实际重叠并完成，只有通过全部核验的连续档位可在退出清理后应用。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext, suppress
import os
from pathlib import Path
import re
import secrets
import signal
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

import httpx
import psutil

from scripts.linux_package import stage_test_launchers
from scripts.package_validation import verified_bundle
from scripts.temporary_workspace import _directory_id, _recover, temporary_workspace
from tests import materials_installed, materials_latency, materials_live
from tests import materials_stages as stages, materials_watch, model_presets
from tests.materials_versions import API
from tests.vision_calibrate import Calibration
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path
from vastarmorai_service_manager import __version__, processes, state
from vastarmorai_service_manager.analytics_sampler import loaded_workers
from vastarmorai_service_manager.materials_sync.vision_calibration import MAX_WIDTH


_BASE = API + "/knowledge/"


def _status(client: httpx.Client) -> dict:
    for _ in range(10):
        response = client.get(_BASE + "status")
        if response.status_code != 409:
            return response.raise_for_status().json()
        time.sleep(.25)
    raise RuntimeError("资料正在切版，无法取得一致状态")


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
        worker_port, pid, created = workers[model]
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
    return {"model": model, "aliasMatches": props["model_alias"] == model, "slots": props.get("total_slots"),
            "vision": modalities.get("vision") if isinstance(modalities, dict) else None,
            "workerPid": pid, "workerPort": worker_port, "workerStarted": created,
            "budgets": flags, "defaults": limits, "levels": levels,
            "rejected": rejected, "valid": valid,
            "expected": expected, "expectedByStage": budgets, "observed": effort, "observedStage": actual_stage,
            "longestCompletedStreamSeconds": seconds,
            "supervisorPeakBytes": materials_latency.supervisor_peak(runtime)}


def _calibration_width(workspace: Path, width: int) -> None:
    if type(width) is not int or not 1 <= width <= MAX_WIDTH:
        raise ValueError(f"校准宽度必须为 1 到 {MAX_WIDTH}")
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


def _isolated(client: httpx.Client, gateway: str, db: Path) -> None:
    """Only the caller's private calibration stack may accept uploads or change its width."""
    stack = ordinary_path(db.parents[3])
    materials_installed._workspace(stack)
    home = stack / "home"
    config = home / "config/vastarmorai.json"
    database = ordinary_path(state.data_dir(config, base=home / "data")) / "materials.sqlite3"
    if (stack.name != "stack" or not stack.parent.name.startswith("knowledge-live-p3_")
            or stack.parent.parent.name != "build"
            or ordinary_path(checked_path(db)) != database
            or not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}", gateway)
            or client.base_url.host != "127.0.0.1" or client.follow_redirects):
        raise ValueError("仅可操作当前隔离校准实例")
    _, current = materials_live._runtime(db, gateway)
    if (ordinary_path(Path(current["configPath"])) != config or not processes.is_alive(current["supervisor"])
            or current["endpoints"]["admin"] != str(client.base_url).rstrip("/")):
        raise ValueError("隔离实例已切换或退出")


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


def _wave_import(client, gateway, db, count: int) -> dict:
    """Submit distinct, legible batch and item numbers without a text layer or answer key."""
    from tests.fixtures.manual_inputs import _pdf
    from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
    from vastarmorai_service_manager.materials_sync.knowledge_intake import _MAX_COUNT

    if not 1 <= count <= _MAX_COUNT:
        raise ValueError(f"单批可导入 1 到 {_MAX_COUNT} 张扫描图")
    _isolated(client, gateway, db)
    batch = secrets.token_hex(4).upper()
    dataset = f"校准-{batch}"
    files = {}
    for n in range(1, count + 1):
        page = f"BT /F1 12 Tf 8 46 Td (Batch {batch}) Tj 0 -22 Td (Item {n:03d}) Tj ET"
        scan, = iter_fragments("scan.pdf", _pdf([page.encode("ascii")]))
        files[f"{n:03d}.png"] = scan["image"]
    _upload(client, dataset, _status(client)["revision"], files)
    return {"dataset": dataset, "submitted": count}


def _browser(client, gateway, db, password, args):
    """Keep only the private localhost profile alive while the operator uses the UI."""
    login = db.parents[4] / "browser-login"
    with open(login, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        file.write(password)
    print(f"临时后台登录文件 {login}", flush=True)
    print("status | endpoints | model | width N | wave import N | latency wave N [purpose] | "
          "latency prefill N [purpose] | latency pressure N F purpose | latency early N purpose | quit\n"
          "省略用途仅作诊断，不计入校准。", flush=True)
    logs = db.parents[2] / "state/logs"
    for line in sys.stdin:
        cmd = line.strip()
        try:
            if cmd == "quit":
                return
            if cmd == "endpoints":
                _, runtime = materials_live._runtime(db, gateway)
                materials_live.show({"endpoints": runtime["endpoints"], "version": runtime.get("version"),
                                     "runId": runtime["runId"], "logs": str(logs)})
            elif cmd == "model":
                _, runtime = materials_live._runtime(db, gateway)
                materials_live.show(_model(runtime, logs, materials_live.status(client).get("visionProgress", {}),
                                           diagnostic=True, model=args.model))
            elif cmd == "status":
                current = materials_live.status(client)
                progress = current.get("visionProgress") or {}
                materials_live.show({"index": current.get("hybridStatus"), "status": current.get("visionStatus"),
                                     **{key: progress.get(key) for key in ("parallelTarget", "parallelLimit",
                                        "width", "active", "waiting", "purpose", "done", "total", "unreleased")}})
            elif cmd.startswith("width "):
                _isolated(client, gateway, db)
                width = int(cmd[6:])
                _calibration_width(db.parents[4], width)
                materials_live.show({"calibrationWidth": width})
            elif cmd.startswith("wave import "):
                materials_live.show(_wave_import(client, gateway, db, int(cmd[12:])))
            elif cmd.startswith("latency early "):
                _, _, width, purpose = cmd.split()
                _, runtime = materials_live._runtime(db, gateway)
                materials_latency.wave_preemption(client, gateway, "", runtime, logs, int(width),
                                                  early=True, purpose=purpose, model=args.model)
                materials_live.show({"passed": cmd, "recorded": False})
            elif cmd.startswith("latency pressure "):
                _, _, width, foreground, purpose = cmd.split()
                _, runtime = materials_live._runtime(db, gateway)
                # An explicit pressure diagnostic cannot authorize a calibration tier.
                materials_latency.wave_preemption(client, gateway, "", runtime, logs, int(width),
                                                  foreground=int(foreground), purpose=purpose, model=args.model)
                materials_live.show({"passed": cmd, "recorded": False})
            elif cmd.startswith(("latency wave ", "latency prefill ")):
                _, mode, width, *extra = cmd.split()
                purpose, = extra or [None]
                _, runtime = materials_live._runtime(db, gateway)
                width = int(width)
                attempted_bindings = set()
                try:
                    result = materials_latency.wave_preemption(
                        client, gateway, "", runtime, logs, width, prefill=mode == "prefill",
                        purpose=purpose, model=args.model, attempt_bindings=attempted_bindings)
                    if purpose:
                        args.session.record(width, mode == "prefill", result)
                except Exception:
                    if purpose:
                        args.session.failed(width, bindings=attempted_bindings, purpose=purpose)
                    raise
                materials_live.show({"passed": cmd, "recorded": bool(purpose)})
            elif cmd:
                print("未知校准命令", flush=True)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:1200], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("package", "llama-install", "models-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    model_presets.arguments(parser)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--browser", action="store_true", required=True, help="在隔离的管理后台交互校准")
    parser.add_argument("--timeout-hours", type=int, default=6, metavar="HOURS",
                        help="整个隔离会话的最长时数，1 至 24 的整数，默认 6")
    parser.add_argument("--calibrate", type=int, required=True, help="指定初始并发宽度，受模型实际槽数限制")
    parser.add_argument("--calibration-target", type=Path, help="已停服的本机受管配置，省略时仅输出报告")
    parser.add_argument("--calibration-ticket", type=Path, help="暂存合格记录，供同版同安装代次离线合并应用")
    parser.set_defaults(installed=False, live=True, latency=False, full_update=False, manual_update=False,
                        materials_only=True)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux":
        parser.error("需要启用断言的 Linux 环境")
    if not 1 <= args.timeout_hours <= 24:
        parser.error("--timeout-hours 需要 1 至 24 的整数")
    if not 1 <= args.calibrate <= MAX_WIDTH:
        parser.error(f"--calibrate 需要 1 至 {MAX_WIDTH} 的整数")
    if args.calibration_ticket and not args.calibration_target:
        parser.error("导出校准记录需要 --calibration-target")
    model_presets.preflight(parser, args)
    args.session = Calibration(args.calibration_target)

    def stop(sig, _frame):
        signal.alarm(0)
        raise SystemExit(128 + sig)

    with ExitStack() as signals:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            previous = signal.signal(sig, stop)
            if previous is not None:
                signals.callback(signal.signal, sig, previous)
        signal.alarm(args.timeout_hours * 3600)
        signals.callback(signal.alarm, 0)
        with ExitStack() as stack:
            root = _workspace(stack, args.work_root, args.calibrate)
            bundle = stack.enter_context(verified_bundle(args.package.absolute(), args.sha256, work_root=root))
            args.release = (bundle / "VERSION.txt").read_text().strip()
            _calibration_release(args.release)
            stage_test_launchers(bundle, args.release)
            _calibration_width(root, args.calibrate)
            cli = bundle / "bin/vastarmorai-cli"
            deployment = materials_installed.deployment(cli, root / "stack", args, None, key="")
            with deployment as (client, gateway, db, password):
                with args.session.observe_index(db, gateway) if args.hybrid else nullcontext():
                    try:
                        _browser(client, gateway, db, password, args)
                    finally:
                        (root / "browser-login").unlink(missing_ok=True)
            args.session.collect(root)
        if args.calibration_ticket:
            args.session.export(args.calibration_ticket)
        elif args.calibration_target:
            args.session.apply()


if __name__ == "__main__":
    main()
