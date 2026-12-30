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
from .materials_sync import embedding_model

PATH_LABELS = {
    "installDirectory": "llama.cpp 安装目录",
    "modelsRoot": "模型根目录",
    "modelsPreset": "主模型预设文件",
}
EMBEDDING_LABELS = {"modelsPreset": "嵌入模型预设文件"}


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
    embedding: dict[str, str] = field(default_factory=dict)
    hybrid: bool = True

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


def _embedding_checks(launcher: config.LauncherConfig) -> list[Check]:
    if not launcher.raw["materialsSync"]["hybrid"]:
        return [Check("资料混合检索", "已关闭，保留关键词和结构化检索。", "info")]

    ini = launcher.embedding_preset
    fallback = "仍可启动主模型，资料库保留关键词和结构化检索。"
    if not ini.is_file():
        return [Check("嵌入模型", f"找不到预设文件 {ini}。{fallback}", "warning")]

    try:
        preset = embedding_model.read_preset(launcher)
    except (ValueError, OSError, RuntimeError) as exc:
        return [Check("嵌入模型", f"{exc}。{fallback}", "warning"), Check("嵌入预设", str(ini), "info")]

    checks = [Check("嵌入预设", str(ini))]
    files = f"{preset.name}  ·  {preset.model}"
    if preset.mmproj:
        files += f"\n投影  ·  {preset.mmproj}"
    options = preset.options
    profile = preset.profile
    max_bytes = min(profile["inputBytes"], preset.input_bytes_limit)
    checks.append(Check("嵌入模型", files))
    checks.append(Check(
        "检索配置",
        f"{ini.with_suffix('.embedding.json')}  ·  文字阈值 {profile['minSimilarity']}"
        f"  ·  图片阈值 {profile['imageMinSimilarity']}  ·  后台时限 {profile['backgroundTimeoutSeconds']} 秒",
    ))
    checks.append(Check(
        "嵌入参数",
        f"池化 {options.get('pooling', '模型默认')}  ·  上下文 {options['ctx-size']}  ·  并行 {options['parallel']}"
        f"  ·  批次 {options['batch-size']}  ·  微批次 {options['ubatch-size']}  ·  输入不超过 {max_bytes} 字节",
    ))
    checks.append(embedding_device(launcher))
    return checks


def embedding_device(launcher: config.LauncherConfig) -> Check:
    """Check only availability. The supervisor measures free memory after chat loads."""
    if launcher.raw["embeddingServer"]["device"] == "cpu":
        return Check("嵌入设备", "仅使用 CPU，跳过显存评估。", "info")
    from .materials_sync.embedding_placement import supports_gpu
    from .materials_sync.vision_resources import hip_backend, local_tool

    fit = launcher.executable.with_name("llama-fit-params" + launcher.executable.suffix)
    if not local_tool(fit) or (os.name != "nt" and not os.access(fit, os.X_OK)):
        return Check("嵌入设备", f"需要非符号链接的可执行文件 {fit}，GPU 模式将回退到 CPU。", "warning")
    if not supports_gpu(launcher.executable):
        return Check("嵌入设备", "当前 GPU 分配仅支持 Linux 本机 ROCm 版 llama-server，此环境将回退到 CPU。", "warning")
    if not local_tool(launcher.executable) or not os.access(launcher.executable, os.X_OK):
        return Check("嵌入设备", f"需要非符号链接的可执行文件 {launcher.executable}，GPU 模式将回退到 CPU。", "warning")
    try:
        hip_backend(launcher.executable)
    except ValueError as exc:
        return Check("嵌入设备", f"{exc}，GPU 模式将回退到 CPU。", "warning")
    return Check("嵌入设备", "主模型就绪后按每卡剩余显存自动分配 GPU 层，"
                 "无法安全分配或评估失败时回退到 CPU。", "info")


def inspect_config(path: Path) -> Report:
    """Keep all broken paths editable even when strict launcher validation fails."""
    document, revision = AdminSettings(path).launch_snapshot()

    def fields(name: str, keys: tuple[str, ...]) -> dict[str, str]:
        section = document.get(name)
        if not isinstance(section, dict):
            return {}
        return {key: section[key] for key in keys if isinstance(section.get(key), str)}

    schedule = document.get("materialsSync")
    report = Report(
        fields("llamaServer", tuple(PATH_LABELS)), revision,
        embedding=fields("embeddingServer", (*EMBEDDING_LABELS, "device")),
        hybrid=not isinstance(schedule, dict) or schedule.get("hybrid") is not False,
    )
    checks = report.checks
    try:
        launcher = config.load_config(path, validate_files=False, validate_mcp_files=False)
    except (ValueError, OSError, RuntimeError) as exc:
        checks.append(Check("运行配置", str(exc), "error"))
        return report

    for name, location, directory in (
        ("llama-server", launcher.executable, False),
        ("模型根目录", launcher.models_root, True),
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
        except (OSError, ValueError, RuntimeError) as exc:
            checks.append(Check("模型文件", str(exc), "error"))

    checks.extend(_embedding_checks(launcher))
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
