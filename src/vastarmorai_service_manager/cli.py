"""User commands and private frozen-executable service roles."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.paths import bind_home, checked_path, home_environment, home_lease

from . import processes, state
from .supervisor import live_records, role_command, run_supervisor, stop_orphaned


_MODIFIERS = {
    "--RuntimeConfig": {"start", "restart", "stop", "status", "doctor", "logs", "importmaterials"},
    "--Replace": {"importmaterials"},
    "--Package": {"verifypackage"},
    "--Sha256": {"verifypackage"},
    "--Tag": {"verifypackage"},
    "--Detach": {"start", "restart"},
    "--RunId": {"stop"},
    "--Json": {"status"},
    "--Role": {"logs"},
    "--Lines": {"logs"},
    "--Follow": {"logs"},
}


def _check_log_role(value: str) -> None:
    from .providers import is_service_id

    if value not in {"supervisor", "llama", "embedding", "gateway", "launcher"} and not is_service_id(value):
        raise ValueError("--Role 必须是启动器角色或有效的 MCP 服务 ID")


def _line_count(value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value) or not 1 <= int(value) <= sys.maxsize:
        raise argparse.ArgumentTypeError("请输入正整数")
    return int(value)


def _check_run_id(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("--RunId 必须是 32 位小写十六进制运行标识")


class CommandParser(argparse.ArgumentParser):
    """Accept only exact switch names and separate argument values."""

    def parse_args(self, args=None, namespace=None):
        arguments = list(sys.argv[1:] if args is None else args)
        switches = set()
        for token in arguments:
            if not token.strip():
                self.error("参数不能为空")
            if token.startswith("-"):
                if not re.fullmatch(r"--[A-Z][A-Za-z0-9]*", token):
                    self.error("请使用 --ParameterCamel 参数名，参数值以空格分隔")
                if token in switches:
                    self.error(f"{token} 不可重复")
                switches.add(token)
        result = super().parse_args(arguments or ["--Start"], namespace)
        if result.source is not None:
            result.command = "importmaterials"
        for option, commands in _MODIFIERS.items():
            if option in switches and result.command not in commands:
                command = next(name for name in switches if name[2:].lower() == result.command)
                self.error(f"{option} 不能与 {command} 一起使用")
        if result.command == "verifypackage":
            if not result.package or not re.fullmatch(r"[a-fA-F0-9]{64}", result.sha256 or ""):
                self.error("--VerifyPackage 需要 --Package FILE 和 64 位十六进制 --Sha256 HASH")
            if result.tag is not None and not re.fullmatch(r"vastarmorai-v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", result.tag):
                self.error("--Tag 必须使用 vastarmorai-vX.Y.Z 格式")
        try:
            if result.role is not None:
                _check_log_role(result.role)
            if result.run_id is not None:
                _check_run_id(result.run_id)
        except ValueError as exc:
            self.error(str(exc))
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = CommandParser(
        prog="vastarmorai-cli", description="vastarmorai 本地服务与公网同源网关。无参数时前台启动。"
        "可用 VASTARMORAI_HOME 指定数据根目录。Linux 优先读取 ~/.config/vastarmorai/vastarmorai.conf。",
        add_help=False, allow_abbrev=False,
    )
    commands = parser.add_mutually_exclusive_group(required=True)
    for name, help_text in (
        ("Help", "显示帮助，须单独使用"),
        ("Version", "显示版本"),
        ("VerifyPackage", "只读核验安装包身份、版本、架构和摘要"),
        ("Initialize", "初始化用户目录，保留已有配置和数据"),
        ("Start", "启动服务，默认前台，Ctrl+C 停止"),
        ("Stop", "停止此配置对应的服务"),
        ("Status", "读取服务状态，不重新验证业务配置"),
        ("Restart", "停止并重新启动服务"),
        ("Doctor", "只读检查配置、路径和端口"),
        ("Logs", "显示本次或最近一次运行的日志"),
    ):
        commands.add_argument("--" + name, action="store_const", const=name.lower(), dest="command", help=help_text)
    commands.add_argument("--ImportMaterials", dest="source", type=Path, metavar="FILE",
                          help="导入单版或整库资料，等待当前任务完成后停服，导入后需手动启动")
    parser.add_argument("--Replace", action="store_true", dest="replace",
                        help="仅用于 --ImportMaterials，明确同意先备份再替换已有资料库")
    parser.add_argument("--Package", dest="package", type=Path, metavar="FILE", help="本机 MSI 或 DEB 文件")
    parser.add_argument("--Sha256", dest="sha256", metavar="HASH", help="预期安装包 SHA-256")
    parser.add_argument("--Tag", dest="tag", metavar="TAG", help="预期发行标签 vastarmorai-vX.Y.Z")
    parser.add_argument("--RuntimeConfig", dest="config", metavar="FILE",
                        help="指定当前数据目录的默认配置或已登记配置")
    parser.add_argument("--Detach", action="store_true", dest="detach", help="--Start 或 --Restart 在后台启动")
    parser.add_argument("--Json", action="store_true", dest="json_output", help="--Status 输出 JSON")
    parser.add_argument("--RunId", dest="run_id", metavar="ID", help="--Stop 仅停止指定运行实例")
    parser.add_argument("--Lines", type=_line_count, dest="lines", metavar="N", default=100,
                        help="--Logs 显示末尾行数，默认 100")
    parser.add_argument("--Role", dest="role", metavar="ROLE",
                        help="--Logs 指定服务 ID 或 supervisor、llama、embedding、gateway、launcher")
    parser.add_argument("--Follow", action="store_true", dest="follow", help="--Logs 持续查看，Ctrl+C 仅退出查看")
    return parser


def _managed_config(value: str | None) -> Path:
    return state.require_managed_config(Path(value) if value is not None else state.default_config_path())


def _private_role(argv: list[str]) -> int:
    level = os.environ.get("VASTARMORAI_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, level, logging.INFO))
    # SSE debug chunks include complete tool responses and preview data.
    for name in ("httpx", "httpcore", "sse_starlette.sse"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    if argv[0] == "_mcp":
        from .providers import is_service_id, run_service

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--type", required=True)
        parser.add_argument("--service-id", required=True)
        parser.add_argument("--run-directory", type=Path, required=True)
        parser.add_argument("--builtin-materials", action="store_true")
        parser.add_argument("--materials-hybrid", action="store_true")
        args = parser.parse_args(argv[1:])
        if not is_service_id(args.service_id):
            raise ValueError("非法 MCP 服务 ID")
        directory = state.require_run_directory(args.run_directory)
        with home_lease():
            extra = []
            if args.builtin_materials:
                if args.type != "materials":
                    raise ValueError("仅资料服务可加载内置资料库")
                database = state.io_directory(state.paths().data / directory.parent.name / "materials.sqlite3")
                extra = ["--materials-database", str(state.checked_database(database))]
                if args.materials_hybrid:
                    extra.extend(("--materials-embedding-state", str(directory / "materials-embedding.json")))
            run_service(args.type, [
                "--config", str(checked_path(directory / f"{args.service_id}.config.json")),
                "--runtime-file", str(checked_path(directory / f"{args.service_id}.runtime.json")),
                *extra,
            ])
        return 0
    if argv[0] == "_gateway":
        from .gateway import read_gateway_config, running_gateway, serve_gateway
        from .ui_assets import ui_read_lock

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", required=True)
        parser.add_argument("--llama-url", required=True)
        args = parser.parse_args(argv[1:])
        state.require_run_directory(Path(args.config).parent)
        with home_lease(), ui_read_lock():
            raw = read_gateway_config(Path(args.config), managed=True)
            app = running_gateway(raw, args.llama_url)
            serve_gateway(app, host=raw["gateway"]["host"], port=raw["gateway"]["port"],
                          log_level=level.lower(), access_log=False)
        return 0
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--startup-deadline", type=float)
    args = parser.parse_args(argv[1:])
    _check_run_id(args.run_id)
    if args.startup_deadline is not None and not math.isfinite(args.startup_deadline):
        raise ValueError("非法启动截止时间")
    config = _managed_config(args.config)
    with home_lease():
        return run_supervisor(config, args.run_id, startup_deadline=args.startup_deadline)


def _wait_supervisor_exit(child: subprocess.Popen, log_directory: Path) -> None:
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"监控器尚未确认退出，运行记录和日志已保留。日志：{log_directory}") from exc


def start(config_path: Path, *, detach: bool = False, restart: bool = False) -> int:
    from .installation import prepare_config
    from .ui_assets import ui_read_lock

    config_path = state.require_managed_config(config_path)
    # Hold both leases through restart and until the child reports readiness.
    with home_lease(), ui_read_lock():
        prepare_config(config_path)
        return _start_with_assets(config_path, detach=detach, restart=restart)


def _start_with_assets(config_path: Path, *, detach: bool, restart: bool) -> int:
    from .lifecycle_gate import recover_retirement
    from .materials_sync.import_materials import recover_import_locked
    from .config import load_config, startup_timeout
    from .logging_utils import check_log_directory, close_logger, create_role_logger, log_opener

    config = load_config(config_path, validate_mcp_files=restart)
    if restart:
        check_log_directory(config.log_dir, verify_write=True)
        stop(config.path)
    root = state.state_dir(config.path)
    old = state.read_state(root)
    if old and not processes.is_alive(old.get("supervisor")) and live_records(old):
        raise RuntimeError("发现失去监控的旧实例，请先执行 --Stop 清理已登记的进程")
    if not detach:
        return run_supervisor(config.path)
    run_id = uuid.uuid4().hex
    with state.LauncherLock(root):
        recover_import_locked(config.path)
        old = state.read_state(root)
        if old and live_records(old):
            raise RuntimeError("vastarmorai 已经运行，请使用 --Status 或 --Restart")
        if old and not stop_orphaned(root, old, locked=True):
            raise RuntimeError("无法退役上次运行记录，请先执行 --Stop")
        recover_retirement(config.path, root)
        log_directory = config.log_dir / run_id
        launcher_log = create_role_logger(config.log_dir, run_id, "launcher", config.raw["logging"])
        launcher_log.info("启动后台监控器")
        close_logger(launcher_log)
        options: dict[str, Any] = {}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True
        with (
            open(state.io_directory(log_directory) / "launcher.log", "ab", buffering=0, opener=log_opener) as bootstrap,
            processes.startup_handoff(options),
        ):
            environment = home_environment(os.environ.copy(), internal=True)
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            environment["PYTHONUTF8"] = "1"
            if getattr(sys, "frozen", False):
                environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
            deadline = time.monotonic() + startup_timeout(config.raw)
            child = subprocess.Popen(
                role_command(
                    "_supervisor", "--config", str(config.path), "--run-id", run_id,
                    "--startup-deadline", str(deadline),
                ),
                cwd=state.application_root(), stdin=subprocess.DEVNULL,
                stdout=bootstrap, stderr=bootstrap, env=environment, shell=False, **options,
            )
        try:
            record = processes.identity(child.pid, "supervisor")
            state.write_state(root, {
                "runId": run_id, "status": "launching", "configPath": str(config.path),
                "logDirectory": str(log_directory), "supervisor": record, "processes": {},
            })
        except BaseException:
            child.terminate()
            child.wait(timeout=5)
            raise
    startup = config.raw["startup"]
    try:
        while time.monotonic() < deadline:
            current = state.read_state(root)
            if current and current.get("runId") == run_id and current.get("status") == "running":
                print(f"服务已启动：{config.raw['publicUrl']}\n"
                      f"本机管理：http://127.0.0.1:{config.raw['admin']['port']}/\n日志：{log_directory}")
                return 0
            previous = state.read_json(checked_path(root / "last-run.json"))
            if previous and previous.get("runId") == run_id and previous.get("status") in {
                "failed", "stopped", "cleanup_failed"
            }:
                _wait_supervisor_exit(child, log_directory)
                raise RuntimeError(f"后台启动失败：{previous.get('error', previous['status'])}。日志：{log_directory}")
            if child.poll() is not None:
                if current and current.get("runId") == run_id:
                    stop_orphaned(root, current)
                raise RuntimeError(f"后台监控器提前退出，退出码 {child.returncode}。日志：{log_directory}")
            time.sleep(min(0.25, startup["pollIntervalMilliseconds"] / 1000))
        try:
            stop(config.path, expected_run_id=run_id)
            _wait_supervisor_exit(child, log_directory)
        except (RuntimeError, OSError, processes.psutil.Error) as exc:
            raise RuntimeError(
                f"等待后台启动超时，无法确认本次实例清理完成：{exc}。日志：{log_directory}"
            ) from exc
        raise RuntimeError(f"等待后台启动超时，本次实例及所属进程已停止。日志：{log_directory}")
    except KeyboardInterrupt:
        stop(config.path, expected_run_id=run_id)
        _wait_supervisor_exit(child, log_directory)
        return 130


def stop(
    config_path: Path, *, timeout: float | None = None, expected_run_id: str | None = None,
    maintenance_token: str | None = None,
) -> int:
    config_path = state.require_managed_config(config_path)
    root = state.state_dir(config_path)
    if not root.exists():
        if maintenance_token is not None:
            raise RuntimeError("维护目标运行目录不存在")
        print("服务未运行")
        return 0
    with home_lease():
        return _stop(config_path, root, timeout, expected_run_id, maintenance_token)


def _stop(
    config_path: Path, root: Path, timeout: float | None, expected_run_id: str | None, maintenance_token: str | None,
) -> int:
    from . import lifecycle_gate

    with state.LauncherLock(root):
        current = state.read_state(root)
        if maintenance_token is not None and (
            not current or not expected_run_id or current.get("runId") != expected_run_id
            or current.get("status") not in {"running", "degraded"}
            or current.get("configPath") != str(config_path)
            or processes.identity_state(current.get("supervisor")) != "alive"
        ):
            raise RuntimeError("维护目标实例已变化，未提交停机")
        if current is None:
            print("服务未运行")
            return 0
        run_id = current["runId"]
        if expected_run_id is not None and run_id != expected_run_id:
            return 0
        recovering = current.get("status") == "cleanup_failed" and (
            processes.identity_state(current.get("supervisor")) == "dead")
        if maintenance_token is not None:
            state.request_maintenance_stop(root, run_id, maintenance_token)
        else:
            if lifecycle_gate.maintenance_pending():
                raise RuntimeError("维护期间不能提交普通停机")
            pending = state.stop_request(root, run_id)
            if pending and pending.get("maintenance") is True:
                # Keep a committed stop intact while its supervisor may still
                # consume it. Only explicit post-transaction recovery may retire it.
                supervisor = current.get("supervisor")
                if (current.get("configPath") != str(config_path) or not supervisor
                        or processes.identity_state(supervisor) != "dead"):
                    raise RuntimeError("维护停机尚未完成或无法核验监管器身份，已保留运行记录")
                if not stop_orphaned(root, current, locked=True):
                    raise RuntimeError("维护后的进程清理未完成，运行记录和日志已保留")
                print("已清理上次维护遗留的进程，请核对日志后重试维护")
                return 0
            state.request_stop(root, run_id)
        supervisor = current.get("supervisor")
        if timeout is None:
            # Each tree can need 5s to terminate, 3s to kill and 11s to drain
            # its output and join. Maintenance also reserves 35s for gateway
            # admission, 20s for its exit and time for the sampler and Job cleanup.
            timeout = 90.0 + 20.0 * len(current.get("processes", {}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        latest = state.read_state(root)
        if latest is None or latest.get("runId") != run_id:
            if processes.identity_state(supervisor) == "dead":
                print("服务已停止")
                return 0
            time.sleep(0.1)
            continue
        if latest.get("stopError") and not state.stop_requested(root, run_id):
            with state.LauncherLock(root):
                # Another stop may already have superseded a failed attempt.
                current = state.read_state(root)
                if (current and current.get("runId") == run_id and current.get("stopError")
                        and not state.stop_requested(root, run_id)):
                    raise RuntimeError(current["stopError"])
        if not processes.is_alive(latest.get("supervisor")):
            if maintenance_token is not None:
                raise RuntimeError("维护停机未确认，保留运行记录以便恢复")
            if latest.get("status") == "cleanup_failed" and not recovering:
                raise RuntimeError("停机或写入未完成，运行记录和日志已保留：" +
                                   latest.get("cleanupError", "有进程尚待回收"))
            if stop_orphaned(root, latest):
                print("已回收遗留进程，请核对上次未完成的写入和日志")
                return 0
            raise RuntimeError("进程回收或聊天任务恢复未完成，运行记录和日志已保留")
        time.sleep(0.1)
    raise RuntimeError("等待停止超时，停止请求和进程记录已保留，请查看日志后重试")


def status(config_path: Path, *, json_output: bool = False) -> int:
    root = state.state_dir(config_path)
    current = state.read_state(root)
    if current is None:
        value: dict[str, Any] = {"status": "stopped", "configPath": str(config_path)}
    else:
        from .admin_setup import CODE_NAME
        from .logging_utils import recorded_log_directory

        value = dict(current)
        if "logDirectory" in current:
            value["logDirectory"] = str(recorded_log_directory(config_path, current))
        value["supervisorAlive"] = processes.is_alive(current.get("supervisor"))
        value["supervisorState"] = processes.identity_state(current.get("supervisor"))
        run_id = current.get("runId")
        if (value["supervisorAlive"] and isinstance(run_id, str) and re.fullmatch("[0-9a-f]{32}", run_id)
                and current.get("status") in {"running", "degraded"}):
            code_path = root / run_id / CODE_NAME
            if checked_path(code_path).is_file():
                value["adminSetupCodePath"] = str(code_path)
        value["processStates"] = {
            role: {"alive": "running", "dead": "stopped", "unknown": "unknown"}[
                processes.identity_state(record)
            ]
            for role, record in current.get("processes", {}).items()
        }
        if current.get("status") == "running" and (
            not value["supervisorAlive"]
            or any(status != "running" for status in value["processStates"].values())
        ):
            value["status"] = "degraded"
    if json_output:
        print(json.dumps(value, ensure_ascii=False, indent=2))
    else:
        print(f"状态：{value['status']}")
        instances = value.get("services", {})
        for role, process_state in value.get("processStates", {}).items():
            if role not in instances:
                print(f"{role}：{process_state}")
        for name, service in instances.items():
            port = f"，端口 {service['port']}" if service.get("port") else ""
            print(f"{name}：{service.get('status', 'unknown')}{port}")
        for name, endpoint in value.get("endpoints", {}).items():
            print(f"{name}：{endpoint}")
        if value.get("adminSetupCodePath"):
            print(f"管理员一次性设置码文件（过期后刷新后台页面）：{value['adminSetupCodePath']}")
        if value.get("logDirectory"):
            print(f"日志：{value['logDirectory']}")
    return 0


def doctor(config_path: Path) -> int:
    from .config import load_config
    from .logging_utils import check_log_directory
    from .ui_assets import require_ui_assets

    config = load_config(config_path, validate_files=False)
    failed = False
    try:
        require_ui_assets()
        print("OK 管理与聊天前端入口")
    except ValueError as exc:
        failed = True
        print(f"FAIL {exc}")
    for name, path, kind in (
        ("llama-server", config.executable, "file"),
        ("模型根目录", config.models_root, "directory"),
        ("模型预设", config.preset, "file"),
    ):
        valid = path.is_file() if kind == "file" else path.is_dir()
        if name == "llama-server" and os.name != "nt":
            valid = valid and os.access(path, os.X_OK)
        failed = failed or not valid
        print(f"{'OK' if valid else 'FAIL'} {name}：{path}")
    for service in config.raw["mcpServers"]:
        if not service.get("enabled", True):
            print(f"INFO {service['id']} 已停用，启动时将检查资源")
            continue
        try:
            config.mcp_config(service, validate_files=True)
            print(f"OK {service['id']} 服务配置和资源")
        except (OSError, ValueError) as exc:
            failed = True
            print(f"FAIL {service['id']}：{exc}")
    try:
        config.render_preset()
        print("OK 模型预设中的文件路径")
    except (ValueError, OSError) as exc:
        failed = True
        print(f"FAIL 模型预设：{exc}")
    if config.raw["materialsSync"]["hybrid"]:
        from .diagnostics import embedding_device
        from .materials_sync.embedding_model import read_preset

        try:
            preset = read_preset(config)
            print(f"OK 嵌入模型预设：{config.embedding_preset}（{preset.name}）")
            print(f"OK 检索配置：{config.embedding_preset.with_suffix('.embedding.json')}")
            device = embedding_device(config)
            print(f"{'WARN' if device.level == 'warning' else 'INFO'} 嵌入设备：{device.detail}")
        except (ValueError, OSError) as exc:
            print(f"WARN 嵌入模型不可用，资料库保留关键词和结构化检索：{exc}")
    else:
        print("INFO 已停用混合检索")
    gateway = config.raw["gateway"]
    # Only inspect listeners. Do not bind a socket during the read-only doctor.
    listeners = [item.laddr for item in processes.psutil.net_connections(kind="tcp")
                 if item.status == processes.psutil.CONN_LISTEN]
    for name, host, port in (("网关", gateway["host"], gateway["port"]),
                             ("本机管理", "127.0.0.1", config.raw["admin"]["port"])):
        occupied = any(addr.port == port and addr.ip in (host, "0.0.0.0", "::") for addr in listeners)
        print(f"{'INFO 已监听' if occupied else 'OK 未监听'} {name}端口：{port}")
    print(f"公网入口：{config.raw['publicUrl']}\n日志目录：{config.log_dir}")
    try:
        check_log_directory(config.log_dir)
        print(f"OK 日志目录写入权限预检查：{config.log_dir}（未执行写入）")
    except (OSError, ValueError) as exc:
        failed = True
        print(f"FAIL {exc}")
    print("Cloudflare 隧道和 GPU 驱动由外部维护，此检查不会启动服务或验证模型推理")
    return 1 if failed else 0


def logs(config_path: Path, *, role: str | None = None, lines: int = 100, follow: bool = False) -> int:
    from .admin_logs import open_log_file
    from .lifecycle_gate import maintenance_pending
    from .logging_utils import recorded_log_directory

    if lines < 1:
        raise ValueError("--Lines 必须大于 0")
    if role is not None:
        _check_log_role(role)
    root = state.state_dir(config_path)
    current = state.read_state(root)
    if current is None:
        current = state.read_json(checked_path(root / "last-run.json"))
    if current is None:
        print("没有运行日志记录")
        return 0
    log_directory = recorded_log_directory(config_path, current)
    print(f"日志目录：{log_directory}")
    directory = state.io_directory(log_directory)
    offsets: dict[Path, tuple[int, int]] = {}
    first = True
    while True:
        paths = [directory / f"{role}.log"] if role else sorted(directory.glob("*.log"))
        for path in paths:
            try:
                with open_log_file(checked_path(path)) as (stream, info):
                    # Use the actual descriptor and read offset. Rotation or an append
                    # during the initial tail must not skip data on the next poll.
                    if first:
                        print(f"\n[{path.name}]")
                        for line in deque(stream, maxlen=lines):
                            print(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                    else:
                        inode, offset = offsets.get(path, (info.st_ino, 0))
                        if info.st_ino == inode and info.st_size >= offset:
                            stream.seek(offset)
                        for line in stream:
                            print(line.decode("utf-8", errors="replace"), end="")
                    offsets[path] = (info.st_ino, stream.tell())
            except FileNotFoundError:
                continue
        if not follow or maintenance_pending():
            break
        first = False
        sys.stdout.flush()
        time.sleep(0.25)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments == ["_vision_hip"]:
            # A short-lived device probe needs no application home or runtime lease.
            from .materials_sync.vision_resources import hip_probe

            return hip_probe()

        from .lifecycle_gate import runtime_lease

        if arguments and arguments[0] == "_maintenance_stop":
            if len(arguments) not in {3, 5} or arguments[1] != "--RunId" or (
                len(arguments) == 5 and arguments[3] != "--RuntimeConfig"
            ):
                raise ValueError("维护停机参数无效")
            _check_run_id(arguments[2])
            stream = getattr(sys.stdin, "buffer", None)
            token = stream.read(33) if stream else b""
            if not re.fullmatch(rb"[0-9a-f]{32}", token):
                raise ValueError("缺少有效的维护停机令牌")
            with bind_home(internal=True), runtime_lease(readonly=True):
                config = _managed_config(arguments[4] if len(arguments) == 5 else None)
                return stop(config, expected_run_id=arguments[2], maintenance_token=token.decode("ascii"))
        if arguments and arguments[0] in {"_supervisor", "_mcp", "_gateway"}:
            with bind_home(internal=True), runtime_lease(readonly=False):
                return _private_role(arguments)
        parser = build_parser()
        try:
            args = parser.parse_args(arguments)
        except SystemExit as exc:
            return int(exc.code)
        command = args.command
        if command == "help":
            parser.print_help()
            return 0
        with runtime_lease(readonly=command in {"version", "verifypackage", "stop", "status", "logs", "doctor"}):
            if command == "version":
                from . import __version__

                print(f"vastarmorai-cli {__version__}")
                return 0
            if command == "verifypackage":
                from .update_package import inspect_package

                package = inspect_package(args.package, expected_sha256=args.sha256.lower())
                if args.tag and args.tag != f"vastarmorai-v{package.version}":
                    raise ValueError("安装包版本与发行标签不匹配")
                print(f"vastarmorai {package.version} x86_64  SHA-256 {package.sha256}")
                return 0
            internal = command in {"start", "stop"} and args.config is not None
            with bind_home(internal=internal):
                if command == "initialize":
                    from .installation import initialize

                    print(initialize())
                    return 0
                config_path = _managed_config(args.config)
                if command == "importmaterials":
                    from .materials_import_ui import import_from_cli

                    return import_from_cli(config_path, args.source, replace=args.replace)
                if command in {"start", "restart"}:
                    result = start(config_path, detach=args.detach, restart=command == "restart")
                    if result == 1:
                        _pause_after_failure(arguments)
                    return result
                if command == "stop":
                    return stop(config_path, expected_run_id=args.run_id)
                if command == "status":
                    return status(config_path, json_output=args.json_output)
                if command == "doctor":
                    return doctor(config_path)
                return logs(config_path, role=args.role, lines=args.lines, follow=args.follow)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, processes.psutil.Error) as exc:
        print(f"vastarmorai: {exc}", file=sys.stderr)
        _pause_after_failure(arguments)
        return 1


def _pause_after_failure(arguments: list[str]) -> None:
    if _double_clicked(arguments):
        try:
            input("启动失败，请查看以上信息。按 Enter 关闭窗口…")
        except (EOFError, OSError, KeyboardInterrupt):
            pass


def _double_clicked(arguments: list[str]) -> bool:
    if arguments or os.name != "nt" or not getattr(sys, "frozen", False):
        return False
    import ctypes

    ids = (ctypes.c_uint32 * 8)()
    return ctypes.windll.kernel32.GetConsoleProcessList(ids, len(ids)) == 1


if __name__ == "__main__":
    raise SystemExit(main())
