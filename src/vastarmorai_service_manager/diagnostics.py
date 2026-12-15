"""Read-only desktop preflight using the same rules and paths as the launcher."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import psutil
from vastarmorai_mcp_websearch.references import load_reference_template

from . import config, logging_utils, ui_assets
from .admin_settings import AdminSettings

PATH_LABELS = {
    "installDirectory": "llama.cpp 安装目录",
    "modelsRoot": "模型根目录",
    "modelsDirectory": "模型扫描目录",
    "modelsPreset": "模型预设文件",
}


@dataclass(frozen=True)
class Check:
    name: str
    detail: str
    level: Literal["ok", "error", "warning", "info"] = "ok"


@dataclass
class Report:
    paths: dict[str, str]
    revision: str
    checks: list[Check] = field(default_factory=list)
    log_dir: Path | None = None

    @property
    def ready(self) -> bool:
        return not any(item.level == "error" for item in self.checks)


def _ports(launcher: config.LauncherConfig) -> list[Check]:
    try:
        listeners = [item for item in psutil.net_connections(kind="tcp") if item.status == psutil.CONN_LISTEN]
    except (OSError, psutil.Error) as exc:
        return [Check("服务端口", f"无法检查监听进程，启动前会再次核验。{exc}", "warning")]
    result = []
    raw = launcher.raw
    for name, settings, fixed in (
        ("管理后台", raw["admin"], True),
        ("聊天网关", raw["gateway"], True),
        ("llama.cpp", raw["llamaServer"], False),
        *((service["id"], service, False) for service in raw["mcpServers"] if service["enabled"]),
    ):
        port = settings["port" if fixed else "preferredPort"]
        host = settings.get("host", "127.0.0.1")
        pids = {
            f"PID {item.pid}" if item.pid else "未知进程"
            for item in listeners
            if item.laddr.port == port and item.laddr.ip in (host, "0.0.0.0", "::")
        }
        endpoint = f"{host}:{port}"
        if not pids:
            result.append(Check(name, endpoint + "  ·  未监听"))
        else:
            detail = endpoint + "  ·  已被" + "、".join(sorted(pids)) + "占用"
            if fixed:
                result.append(Check(name, detail, "error"))
            else:
                result.append(Check(name, detail + "，启动时按配置查找可用端口", "warning"))
    return result


def inspect_config(path: Path) -> Report:
    """Keep all broken paths editable even when strict launcher validation fails."""
    document, revision = AdminSettings(path).launch_snapshot()
    llama = document.get("llamaServer")
    values = {key: llama[key] for key in PATH_LABELS if isinstance(llama, dict) and isinstance(llama.get(key), str)}
    report = Report(values, revision)
    checks = report.checks
    try:
        launcher = config.load_config(path, validate_files=False, validate_mcp_files=False)
    except (ValueError, OSError) as exc:
        checks.append(Check("运行配置", str(exc), "error"))
        return report

    for name, location, directory in (
        ("llama-server", launcher.executable, False),
        ("模型根目录", launcher.models_root, True),
        ("扫描目录", launcher.models_dir, True),
        ("模型预设", launcher.preset, False),
    ):
        if not (location.is_dir() if directory else location.is_file()):
            checks.append(Check(name, f"找不到{'目录' if directory else '文件'}  ·  {location}", "error"))
        elif location == launcher.executable and os.name != "nt" and not os.access(location, os.X_OK):
            checks.append(Check(name, f"没有执行权限  ·  {location}", "error"))
        else:
            checks.append(Check(name, str(location)))

    if launcher.preset.is_file():
        try:
            launcher.render_preset()
            checks.append(Check("模型文件", "预设引用的文件均可访问"))
        except (OSError, ValueError) as exc:
            checks.append(Check("模型文件", str(exc), "error"))

    for service in launcher.raw["mcpServers"]:
        name = service["id"]
        if not service["enabled"]:
            checks.append(Check(name, "已停用", "info"))
            continue
        try:
            child = launcher.mcp_config(service, validate_files=True)
            if template := child.get("websearch", {}).get("referencesFile"):
                try:
                    load_reference_template(Path(template))
                except (OSError, ValueError) as exc:
                    checks.append(Check(name, f"推荐清单无法使用  ·  {template}（{exc}）", "warning"))
                    continue
            checks.append(Check(name, "配置和资源检查通过"))
        except (ValueError, OSError) as exc:
            checks.append(Check(name, f"{exc}。可进入管理后台修复", "warning"))

    checks.extend(_ports(launcher))
    report.log_dir = launcher.log_dir
    try:
        logging_utils.check_log_directory(launcher.log_dir)
        checks.append(Check("日志目录", str(launcher.log_dir)))
    except (ValueError, OSError) as exc:
        checks.append(Check("日志目录", str(exc), "error"))
    try:
        ui_assets.require_ui_assets()
        checks.append(Check("前端资源", "管理后台和聊天界面可用"))
    except (ValueError, OSError) as exc:
        checks.append(Check("前端资源", str(exc), "error"))
    return report
