"""One-off Linux test installation reset. Never invoked by the installer or the app.

With services stopped, run before upgrading with --home PATH --uuid OLD_UUID.
After installing 0.19.1 repeat with --execute TICKET. Use --resume TICKET only
after interruption. The ticket pins the preflight file identities across apt.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

from vastarmorai_mcp_materials import database
from vastarmorai_mcp_runtime.paths import UserPaths, home_lease
from vastarmorai_service_manager import lifecycle_gate as gate, maintenance_data, maintenance_system, state
from vastarmorai_service_manager.deployment_paths import catalog_profiles
from vastarmorai_service_manager.materials_sync import VECTOR_DATABASE, VECTOR_REGISTRATION, ownership


def _identity(info: os.stat_result) -> list[int]:
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
        raise RuntimeError("清理目标不是当前用户的独立普通文件")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _stamp(path: Path) -> list[int] | None:
    maintenance_data._safe(path)
    try:
        return _identity(path.lstat())
    except FileNotFoundError:
        return None


def _directory(path: Path) -> list[int]:
    maintenance_data._safe(path)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise RuntimeError(f"资料目录异常：{path}")
    return [info.st_dev, info.st_ino]


def _targets(user: UserPaths, uid: str) -> list[Path]:
    """Order dependants first. Never take a target path from the saved inventory."""
    config = user.config / "vastarmorai.json"
    data = state.data_dir(config, base=user.data)
    cache = user.cache / data.name
    return [
        cache / f"materials-reviews-{uid}.json", cache / f"materials-wechat-{uid}.json",
        data / f"knowledge-intake-{uid}.sqlite3",
        cache / VECTOR_DATABASE, cache / VECTOR_REGISTRATION,
        cache / "knowledge" / VECTOR_DATABASE, cache / "knowledge" / VECTOR_REGISTRATION,
        data / "materials.sqlite3", data / "materials.registration.json",
    ]


def _snapshot(user: UserPaths, uid: str, targets: list[Path]) -> dict:
    config = user.config / "vastarmorai.json"
    catalog = user.config / "managed-configs.json"
    runtime = state.state_dir(config, base=user.state)
    if os.path.lexists(runtime / "runtime.json") or os.path.lexists(runtime / "stop-request.json"):
        raise RuntimeError("实例停机未确认")
    if (state.read_json(config) or {}).get("materialsSync", {}).get("enabled") is not False:
        raise RuntimeError("定时同步未关闭")
    entries = [e for e in catalog_profiles(state.read_json(catalog) or {}) if e["config"] == str(config)]
    if (len(entries) != 1 or entries[0]["data"] != str(targets[-1].parent)
            or entries[0]["runtime"] != str(runtime)
            or any(entries[0].get(k) is not True for k in
                   ("materialsEnrolled", "vectorCacheEnrolled", "knowledgeCacheEnrolled"))):
        raise RuntimeError("默认资料库或向量缓存未登记")
    parents = {p.parent for p in targets}
    prefixes = ("materials.", "materials-vectors.", "knowledge-intake-", "materials-reviews-", "materials-wechat-")
    for folder in parents:
        _directory(folder)
        for file in folder.iterdir():
            # Interrupted seed creation and JSON publication leave anonymous staging names.
            if file.name.startswith(".materials-") or file.match(".*.tmp"):
                raise RuntimeError(f"存在未确认的资料暂存项：{file}")
            if (file not in targets and file.name.lstrip(".").startswith(prefixes)
                    and file.name != "materials.activation.json"):
                raise RuntimeError(f"存在未确认的资料文件或事务：{file}")
    guards = [config, catalog, user.config / "layout.json", runtime / "last-run.json",
              targets[-1].parent / "materials.activation.json"]
    return {"home": str(user.home), "uuid": uid, "profile": runtime.name,
            "directories": {str(p): _directory(p) for p in parents | {user.home}},
            "guards": [_stamp(p) for p in guards], "files": [_stamp(p) for p in targets]}


def _owned(user: UserPaths, uid: str, targets: list[Path], *, resume: bool) -> None:
    db, marker = targets[-2:]
    present = {path for path in targets if path.exists()}
    if not resume and (db not in present or marker not in present):
        raise RuntimeError("缺少原测试资料库或登记")
    if marker in present and (ownership.registration(db) or {}).get("uuid") != uid:
        raise RuntimeError("资料库 UUID 不匹配")
    if db in present:
        if not ownership.is_owned(db):
            raise RuntimeError("资料库的登记与文件身份不匹配")
        with database.reader(db) as conn:
            if (database.read_head(conn).pending is not None
                    or conn.execute("SELECT 1 FROM tasks WHERE status='running'").fetchone()
                    or conn.execute("SELECT 1 FROM maintenance WHERE name='unconfirmed'").fetchone()):
                raise RuntimeError("资料库存在未完成的事务")
    # Include all protection rules for other profiles and pre-existing files.
    # Once the primary database is gone only its pinned marker can remain.
    _, known = maintenance_data.managed_roots(user=user)
    if resume and db not in present and present <= {marker}:
        return
    # A malformed template inventory must not authorize an unregistered queue or cache.
    templates = set(state.read_json(user.config / "layout.json")["managedFiles"])
    if not present <= known or any(p.relative_to(user.home).as_posix() in templates for p in present):
        raise RuntimeError("存在未通过归属核验或受保护的资料文件")
    for index in (3, 5):
        if not resume and (targets[index] in present) != (targets[index + 1] in present):
            raise RuntimeError("向量缓存登记不完整")


def _ticket(receipt: Path) -> str:
    before = _stamp(receipt)
    if not before or receipt.stat().st_mode & 0o077:
        raise RuntimeError("缺少受限的清理清单")
    value = sha256(receipt.read_bytes() + repr(before).encode()).hexdigest()
    if before != _stamp(receipt):
        raise RuntimeError("读取中清单被替换")
    return value


def _unlink(path: Path, stamp: list[int], parent: list[int]) -> None:
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(folder)
        if ([info.st_dev, info.st_ino] != parent or _stamp(path) != stamp
                or _identity(os.stat(path.name, dir_fd=folder, follow_symlinks=False)) != stamp):
            raise RuntimeError(f"文件身份已变化：{path}")
        os.unlink(path.name, dir_fd=folder)
        os.fsync(folder)
    finally:
        os.close(folder)


def reset(home: Path, uid: str, *, execute: str | None = None, resume: str | None = None) -> str:
    user = state.paths()
    if (sys.platform != "linux" or os.geteuid() == 0 or home != user.home or not user.home.is_dir()
            or not re.fullmatch("[a-f0-9]{32}", uid)):
        raise ValueError("仅支持当前普通用户的 Linux 默认实例和完整旧库 UUID")
    token = execute if execute is not None else resume
    receipt = home / ".test-materials-reset.json"
    # CLI --Version needs a shared lease. Recheck its generation under exclusive ownership.
    installed = maintenance_system.verify_installation("0.19.0" if token is None else "0.19.1")
    with gate._lease(exclusive=True), state.LauncherLock(gate._catalog(), timeout=0), home_lease(home, exclusive=True):
        gate._check_retired()
        if (maintenance_system.registration() != installed or (gate._package() / "maintenance").exists()
                or (gate._catalog() / "intent.json").exists() or any((gate._catalog() / "windows").glob("*.json"))):
            raise RuntimeError("安装代次已变化或维护、窗口未退出")
        targets = _targets(user, uid)
        current = _snapshot(user, uid, targets)
        _owned(user, uid, targets, resume=resume is not None)
        if token is None:
            if os.path.lexists(receipt):
                raise RuntimeError("已存在清理清单，请核对上一次操作")
            current["generation"] = installed.generation
            with os.fdopen(os.open(receipt, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as stream:
                json.dump(current, stream)
                stream.flush()
                os.fsync(stream.fileno())
            folder = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
            return _ticket(receipt)

        if _ticket(receipt) != token:
            raise RuntimeError("清理清单与预检票据不符")
        receipt_stamp = _stamp(receipt)
        expected = state.read_json(receipt)
        if expected.pop("generation") == installed.generation:
            raise RuntimeError("未确认安装代次更新")
        files = expected["files"]
        if resume is not None:
            for i, stamp in enumerate(current["files"]):
                if stamp is not None:
                    break
                files[i] = None
        # Check the entire remaining set before every unlink, including already removed names.
        for index, path in enumerate([*targets, receipt]):
            if _ticket(receipt) != token or _snapshot(user, uid, targets) != expected:
                raise RuntimeError("资料清单、目录或文件身份已变化")
            stamp = files[index] if path != receipt else receipt_stamp
            if stamp is not None:
                _unlink(path, stamp, expected["directories"][str(path.parent)])
                if path != receipt:
                    files[index] = None
        return "测试资料清理完成"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--uuid", required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute", metavar="TICKET")
    actions.add_argument("--resume", metavar="TICKET")
    args = parser.parse_args()
    print(reset(args.home, args.uuid, execute=args.execute, resume=args.resume))
