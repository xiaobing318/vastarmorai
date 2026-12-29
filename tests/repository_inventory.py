"""Produce a revision-specific inventory. Static links are evidence of references, never test coverage."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[1]
# The final column identifies the regression area. Test outcomes belong to separate run records.
AREAS = (
    ("src/vastarmorai-materials/", "官网种子与维护清单", "来源、摘要、公开范围", "seed / official adapters"),
    ("tests/", "场景与回归测试", "隔离、真实输入、跨目录清理", "pytest / real deployment"),
    ("ui/admin/", "管理后台", "本机认证、并发、旧响应", "admin tests / Chrome"),
    ("ui/chat/", "聊天页面", "任务恢复与工具授权", "chat tests / Chrome"),
    ("ui/", "界面共享模块", "构建顺序、版本一致性", "BuildUi"),
    ("src/vastarmorai-mcp-materials/", "资料 MCP 与运行时", "检索、引用、旧快照", "materials MCP tests"),
    ("src/vastarmorai-mcp-websearch/", "搜索 MCP", "超时、限流、缓存", "websearch MCP tests"),
    ("materials_sync/knowledge", "后台资料", "原件、转换、录入队列、撤销", "test_knowledge / knowledge_live"),
    ("materials_sync/preview", "资料原件预览", "权限、过期、跨版本", "test_preview / test_knowledge_previews"),
    ("materials_sync/vision", "后台模型", "能力、抢占、指纹", "test_vision / materials_latency"),
    ("materials_sync/embedding", "混合检索", "驻留身份、索引、资源", "test_embedding"),
    ("materials_sync/pipeline", "资料理解与复核", "证据、重试、模型输入", "pipeline / verification tests"),
    ("materials_sync/", "资料同步与存储", "官网更新、事务、发布、限制", "test_materials / materials_installed"),
    ("resource_", "资源采集", "时效、计量、隐私", "test_resource / resource_live"),
    ("gateway", "请求网关", "准入、断线与路由", "test_gateway"),
    ("request_gate", "业务准入", "维护与排空", "test_gate / maintenance drain"),
    ("session_", "会话记录", "身份、分片与回收", "test_session / live-session-stack"),
    ("desktop", "桌面入口", "启动、关闭与权限", "test_desktop / frozen_smoke"),
    ("admin", "管理接口", "鉴权、读写约束", "test_admin"),
    ("update", "更新与恢复", "归属、回滚与上限", "test_updater / package tests"),
    ("maintenance", "维护", "归属、锁与清理", "test_maintenance"),
    ("src/vastarmorai_service_manager/", "服务监管与启动", "身份、配置、进程与租约", "test_lifecycle / installation"),
    ("configure/", "模型预设", "身份及实际参数", "test_model_presets / resource_live"),
    ("docs/", "使用与设计说明", "行为与实现一致性", "docs tests / Mermaid"),
    ("packaging/", "原生安装器", "打包完整性与可恢复性", "DEB / MSI verification"),
    ("scripts/", "构建与发布工具", "校验、依赖、清理", "test_build / CI package"),
    (".github/", "持续集成", "来源、运行批次及制品边界", "test_ci_release"),
    ("", "项目入口与配置", "默认值、版本、引用", "setup / configuration / docs"),
)


def area(path: str) -> tuple[str, str, str]:
    relative = path.removeprefix("src/vastarmorai_service_manager/")
    return next((role, risk, checks) for prefix, role, risk, checks in AREAS
                if relative.startswith(prefix) or path.startswith(prefix))


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _module(path: str) -> str:
    return path.rsplit("src/", 1)[-1].removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def references(path: str, body: bytes) -> tuple[set[str], int]:
    """Resolve statically named imports, including package-relative imports."""
    tree = ast.parse(body, path)
    package = _module(path).split(".")
    if not path.endswith("/__init__.py"):
        package.pop()
    names = set()
    tests = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = package[:len(package) + 1 - node.level] if node.level else []
            base = ".".join([*parts, *([node.module] if node.module else [])])
            names.add(base)
            names.update(f"{base}.{item.name}" for item in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            tests += 1
    return names, tests


def inventory(revision: str, base: str):
    def commit(rev: str) -> str:
        return _git("rev-parse", "--verify", "--end-of-options", rev + "^{commit}").strip().decode()
    current, baseline = commit(revision), commit(base)
    changes = set(_git("diff", "--no-renames", "--name-only", "-z", baseline, current).decode().split("\0"))
    listing = _git("ls-tree", "-rz", current).split(b"\0")
    files = {}
    for line in filter(None, listing):
        meta, name = line.decode().split("\t", 1)
        mode, kind, obj = meta.split()
        if kind != "blob" or mode == "120000":
            raise ValueError(f"请单独核对链接或子模块 {name}")
        files[name] = obj
    modules = {_module(path): path for path in files if path.endswith(".py")}
    records = {}
    tests = defaultdict(set)
    # Read committed bytes through a single Git process to avoid worktree changes during a run.
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as objects:
        for name, obj in files.items():
            objects.stdin.write(obj.encode() + b"\n")
            objects.stdin.flush()
            oid, kind, length = objects.stdout.readline().decode().split()
            body = objects.stdout.read(int(length))
            if oid != obj or kind != "blob" or len(body) != int(length) or objects.stdout.read(1) != b"\n":
                raise ValueError(f"无法完整读取 {name}")
            suffix = PurePosixPath(name).suffix
            refs, count = set(), 0
            validation = "bytes"
            if suffix == ".py":
                refs, count = references(name, body)
                validation = "ast"
            elif suffix == ".json":
                json.loads(body)
                validation = "json"
            elif suffix == ".toml" or name == "uv.lock":
                tomllib.loads(body.decode())
                validation = "toml"
            elif suffix in {".svelte", ".mjs", ".js", ".ts", ".css"}:
                for ref in re.findall(r"""(?:from\s*|import\s*\(?\s*)['"](\.[^'"]+)['"]""", body.decode()):
                    target = posixpath.normpath((PurePosixPath(name).parent / ref).as_posix())
                    for candidate in (target, target + ".ts", target + ".js", target + ".svelte"):
                        if candidate in files:
                            refs.add(candidate)
            deps = sorted({modules.get(r, r) for r in refs if r in modules or r in files} - {name})
            if count or "/tests/" in name or ".test." in name:
                for dep in deps:
                    tests[dep].add(name)
            role, risk, checks = area(name)
            records[name] = dict(commit=current, base=baseline, path=name, size=len(body),
                                 sha256=sha256(body).hexdigest(), module=role, risk=risk, checks=checks,
                                 decision="已调整" if name in changes else "保留", validation=validation,
                                 testDefinitions=count, directReferences=deps)
    if objects.returncode:
        raise RuntimeError("Git object stream closed before the inventory was complete")
    for name, item in records.items():
        yield {**item, "directTests": sorted(tests[name])}
    for name in sorted(changes - set(files) - {""}):
        role, risk, checks = area(name)
        yield dict(commit=current, base=baseline, path=name, decision="移除", module=role, risk=risk,
                   checks=checks, validation="removed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--revision", default="HEAD")
    cli.add_argument("--base", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    items = list(inventory(args.revision, args.base))
    with args.out.open("x", encoding="utf-8") as dest:
        for item in items:
            print(json.dumps(item, ensure_ascii=False, sort_keys=True), file=dest)
    print(dict(Counter(i["validation"] for i in items)), dict(Counter(i["decision"] for i in items)))


if __name__ == "__main__":
    main()
