"""Deployment paths shared by the launcher and the standalone maintenance helper."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath

from vastarmorai_mcp_runtime.paths import UserPaths, ordinary_path

CONFIGURATION_VERSION = 7
LAYOUT_VERSION = 1
DATA_FORMATS = {
    "configurationVersion": CONFIGURATION_VERSION,
    "sessionVersion": 3,
    "sessionApplicationId": "0x56415349",
    "analyticsVersion": "0.11.0",
    "credentialAlgorithm": "pbkdf2-sha256",
}


def catalog_profiles(document: dict) -> list[dict]:
    """核验登记结构后，安装和卸载才能使用历史保护路径与预存文件清单。"""
    records = document.get("profiles")
    if type(document.get("version")) is not int or document["version"] != 1 or not isinstance(records, list):
        raise ValueError("用户配置登记记录损坏")
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get("preexisting"), dict)
                or not isinstance(record.get("protectedPaths", []), list)):
            raise ValueError("用户配置登记记录损坏")
        paths = [record.get(name) for name in ("config", "data", "runtime", "logs")]
        paths.extend(record.get("protectedPaths", []))
        if not all(isinstance(p, str) and Path(p).is_absolute() and ".." not in Path(p).parts for p in paths):
            raise ValueError("用户资源登记路径无效")
        for area in ("data", "runtime", "logs"):
            prior = record["preexisting"].get(area)
            if not isinstance(prior, list) or not all(isinstance(name, str) for name in prior):
                raise ValueError("用户配置登记缺少预存文件清单")
    return records


def resolve_path(value: str, base: Path) -> Path:
    windows_path = PureWindowsPath(value)
    if windows_path.drive and not windows_path.root:
        raise ValueError(f"Drive-relative paths are not supported: {value}")
    # Do not silently interpret a Windows drive path as a relative POSIX path.
    if os.name != "nt" and windows_path.is_absolute():
        raise ValueError(f"Windows path is not valid on this platform: {value}")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def protected_paths(user: UserPaths, config: Path, raw: dict, managed: set[str], *, strict: bool = True) -> set[Path]:
    """安装和清理使用同一组物理路径，包括停用混合检索时的嵌入模型。"""
    if raw.get("configurationVersion") != CONFIGURATION_VERSION:
        raise ValueError(f"仅支持 configurationVersion {CONFIGURATION_VERSION}，请在空目录初始化新配置，原文件已保留")
    protected: set[Path] = set()

    def resource(section: object, key: str) -> Path | None:
        value = section.get(key) if isinstance(section, dict) else None
        try:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"无效的配置路径：{key}")
            return ordinary_path(resolve_path(value, config.parent))
        except (ValueError, OSError, RuntimeError):
            # 桌面诊断允许修复路径，升级和清理则必须完整核验。
            if strict:
                raise
            return None

    llama = raw.get("llamaServer")
    models = resource(llama, "modelsRoot")
    for path in (models, resource(llama, "installDirectory")):
        if path is not None:
            protected.add(path)
    presets = ordinary_path(user.config) / "configure"
    for section_name in ("llamaServer", "embeddingServer"):
        section = raw.get(section_name)
        # A renumbered legacy profile is unsafe to enroll or purge.
        if isinstance(section, dict) and "modelsDirectory" in section:
            raise ValueError("配置含已停用的 modelsDirectory，已保留原文件")
        preset = resource(section, "modelsPreset")
        if preset is None:
            continue
        if not (preset.is_relative_to(presets) and preset.suffix.lower() == ".ini"
                and f"config/configure/{preset.relative_to(presets).as_posix()}" in managed):
            protected.add(preset)
        if section_name == "embeddingServer" and preset.name:
            profile = ordinary_path(preset.with_suffix(".embedding.json").resolve())
            if not (profile.is_relative_to(presets)
                    and f"config/configure/{profile.relative_to(presets).as_posix()}" in managed):
                protected.add(profile)
    builtin = {ordinary_path(user.data) / "src" / name for name in ("vastarmorai-materials", "data")}
    services = raw.get("mcpServers")
    if not isinstance(services, list):
        if strict:
            raise ValueError("无效的 MCP 服务配置")
        return protected
    for service in services:
        if not isinstance(service, dict) or not isinstance(service.get("type"), str):
            if strict:
                raise ValueError("无效的 MCP 服务配置")
        elif service["type"] == "materials":
            root = resource(service.get("settings"), "root")
            if root is not None and root not in builtin:
                protected.add(root)
    return protected
