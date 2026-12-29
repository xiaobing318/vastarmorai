"""One same-volume transaction. Its journal has no user-supplied file names or paths."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from vastarmorai_mcp_materials import database, vector_store
from vastarmorai_mcp_runtime.paths import checked_path

from .. import __version__, lifecycle_gate, state
from . import VECTOR_FILES, import_idle, ownership, portable, vector_cache

_DB = "materials.sqlite3"
_REG = "materials.registration.json"
_NEW = {_DB: "incoming.sqlite3", _REG: "incoming.registration.json"}
_ACTIVATION = "materials.activation.json"
_FORMAT = f"vastarmorai-import-{__version__}-{database.FORMAT}"
_BAD = "资料导入记录或文件身份不符，已保留现场"


def _paths(target: Path, uid: str | None) -> dict[str, Path]:
    files = {_DB: target, _REG: target.with_name(_REG)}
    if uid:
        for suffix in (".sqlite3", ".preview.json"):
            name = f"knowledge-intake-{uid}{suffix}"
            files[name] = target.with_name(name)
        root = vector_store.cache_path(target).parent
        for name in ("materials-reviews", "materials-wechat"):
            path = root / f"{name}-{uid}.json"
            files[path.name] = path
        for directory, prefix in ((root, "cache-"), (root / "knowledge", "knowledge-")):
            for name in sorted(VECTOR_FILES):
                files[prefix + name] = directory / name
    return {name: checked_path(path) for name, path in files.items()}


def _inventory(target: Path, uid: str | None) -> dict[str, Path]:
    from .. import maintenance_data
    from .knowledge_intake import owned_files

    _no_sidecars(target)
    if not uid:
        return {}
    paths = _paths(target, uid)
    selected = {key: path for key, path in paths.items() if path.exists()}
    root = vector_store.cache_path(target).parent
    allowed = {target, paths[_REG]} | owned_files(target) | maintenance_data._materials_caches(root, target)
    for directory in (root, root / "knowledge"):
        allowed.update(maintenance_data._vector_cache_files(directory))
    device = target.stat().st_dev
    if (set(selected.values()) != allowed
            or any(path.stat().st_dev != device for path in allowed)
            or any(p.with_name(p.name + "-journal").exists() for p in allowed if p.suffix == ".sqlite3")):
        raise ValueError("原库、私有队列或缓存未完成恢复、归属不符或不在同一卷")
    return selected


def _no_sidecars(path: Path) -> None:
    database.checked_file(path)
    if path.with_name(path.name + "-journal").exists():
        raise ValueError("存在待恢复的数据库日志，请先在原实例核对后再导入")


def _stamp(info) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _fingerprint(path: Path) -> list:
    with checked_path(path).open("rb") as stream:
        stamp = _stamp(os.fstat(stream.fileno()))
        digest = file_digest(stream, "sha256").hexdigest()
    if not stamp[1] or _stamp(checked_path(path).lstat()) != stamp:
        raise ValueError(_BAD)
    return [*stamp, digest]


def _move(source: Path, target: Path, expected: list) -> None:
    if _stamp(checked_path(source).lstat()) != expected[:4]:
        raise ValueError(_BAD)
    vector_cache._publish(source, checked_path(target))
    vector_cache._sync_parent(target)
    vector_cache._sync_parent(source)


def _write(journal: Path, data: dict) -> None:
    state.write_json(journal, data)
    vector_cache._sync_parent(journal)


def _new_file(path: Path):
    return open(checked_path(path), "xb", opener=lambda p, flags: os.open(p, flags, 0o600))


def _copy(plan, path: Path, check_cancelled) -> None:
    digest = sha256()
    with database.checked_file(plan.source).open("rb") as source, _new_file(path) as staged:
        if _stamp(os.fstat(source.fileno())) != list(plan.source_identity[:4]):
            raise ValueError(_BAD)
        remaining = plan.transfer.size
        while remaining:
            check_cancelled()
            data = source.read(min(remaining, 1024 * 1024))
            if not data:
                raise ValueError("导入原件长度已变化")
            remaining -= len(data)
            digest.update(data)
            staged.write(data)
        if (source.read(1) or digest.hexdigest() != plan.transfer.sha256
                or portable._identity(plan.source) != plan.source_identity):
            raise ValueError("导入原件已变化")
        staged.flush()
        os.fsync(staged.fileno())


def _registration(plan, work: Path, uid: str) -> None:
    from . import knowledge_store, repository

    marker = {**ownership.identity(work / _NEW[_DB]), "uuid": uid, "owned": False, "lastSlot": None}
    if plan.exists:
        with database.reader(plan.target) as db:
            prior = repository._local_state(plan.target, db)
            marker["lastSlot"] = prior["lastSlot"]
            if holds := knowledge_store.local_holds(db, prior):
                marker["knowledgeHolds"] = holds
        activation = checked_path(plan.target.with_name(_ACTIVATION))
        if activation.exists():
            from .scheduler import _activation

            _activation(plan.config)
            with _new_file(work / _ACTIVATION) as out:
                out.write(activation.read_bytes())
                out.flush()
                os.fsync(out.fileno())
    with _new_file(work / _NEW[_REG]) as out:
        out.write(json.dumps(marker).encode())
        out.flush()
        os.fsync(out.fileno())
    vector_cache._sync_parent(work / _NEW[_REG])


def _verify(target: Path, uid: str | None) -> None:
    from .repository import _validate

    _no_sidecars(target)
    marker = ownership.registration(target)
    if not uid:
        if marker or target.exists():
            raise ValueError(_BAD)
        return
    if not marker or marker["uuid"] != uid or not ownership.registered(target, marker):
        raise ValueError(_BAD)
    with database.reader(target) as db:
        if _validate(db, full=True) != uid or db.execute("SELECT 1 FROM transfer_manifest").fetchone():
            raise ValueError(_BAD)


@contextmanager
def _commit_guard():
    # The shared runtime lease pins binaries. Serialize the decision with maintenance intent.
    if lifecycle_gate._installed():
        with state.LauncherLock(lifecycle_gate._catalog()):
            if lifecycle_gate._pending_locked() or (lifecycle_gate._package() / "maintenance").exists():
                raise RuntimeError("安装程序正在维护，已停止导入")
            yield
    else:
        if lifecycle_gate.maintenance_pending():
            raise RuntimeError("正在维护，已停止导入")
        yield


def _read(journal: Path) -> tuple[dict, Path]:
    data = state.read_json(journal)
    if (not data or set(data) != {"format", "profile", "token", "directory", "uid", "phase", "old", "new"}
            or data["format"] != _FORMAT or data["profile"] != journal.parent.name
            or not isinstance(data["token"], str) or not re.fullmatch("[a-f0-9]{32}", data["token"])
            or data["uid"] is not None and (
                not isinstance(data["uid"], str) or not re.fullmatch("[a-f0-9]{32}", data["uid"]))
            or data["phase"] not in ("copy", "switch")
            or not isinstance(data["old"], dict) or not isinstance(data["new"], dict)):
        raise ValueError(_BAD)
    work = checked_path(journal.with_name("materials-backup-" + data["token"]))
    info = work.lstat()
    if (not stat.S_ISDIR(info.st_mode) or not info.st_ino
            or data["directory"] != [info.st_dev, info.st_ino]
            or info.st_dev != journal.parent.stat().st_dev
            or os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077)):
        raise ValueError(_BAD)
    old, new = data["old"], data["new"]
    allowed = set(_NEW.values()) | {_ACTIVATION}
    if data["phase"] == "copy":
        if old or new:
            raise ValueError(_BAD)
        allowed.add(_NEW[_DB] + "-journal")
    else:
        enrolled = _NEW.keys() <= old.keys() if data["uid"] else not old
        if (set(new) != set(_NEW) or not set(old) <= _paths(journal.with_name(_DB), data["uid"]).keys()
                or not enrolled):
            raise ValueError(_BAD)
        for stamp in (*old.values(), *new.values()):
            if (not isinstance(stamp, list) or len(stamp) != 5 or not all(type(x) is int for x in stamp[:4])
                    or stamp[0] != info.st_dev or not stamp[1] or not isinstance(stamp[4], str)
                    or not re.fullmatch("[0-9a-f]{64}", stamp[4])):
                raise ValueError(_BAD)
        allowed.update(old)
    if any(entry.name not in allowed or not checked_path(entry).is_file() for entry in work.iterdir()):
        raise ValueError(_BAD)
    return data, work


def _rollback(target: Path, work: Path, data: dict) -> None:
    """Preflight every move before acting. A second crash may interrupt this rollback too."""
    old, new = data["old"], data["new"]
    remove, restore = [], []
    for key, path in _paths(target, data["uid"]).items():
        if path.suffix == ".sqlite3":
            _no_sidecars(path)
        saved = work / key
        live = _fingerprint(path) if path.exists() else None
        if key in new:
            incoming = work / _NEW[key]
            if live == new[key]:
                if incoming.exists():
                    raise ValueError(_BAD)
                remove.append((path, incoming, live))
                live = None
            elif incoming.exists() and _fingerprint(incoming) != new[key]:
                raise ValueError(_BAD)
        if saved.exists():
            if live is not None or _fingerprint(saved) != old.get(key):
                raise ValueError(_BAD)
            restore.append((saved, path, old[key]))
        elif live != old.get(key):
            raise ValueError(_BAD)
    for move in remove + restore:
        _move(*move)
    _verify(target, data["uid"])
    _inventory(target, data["uid"])


def recover(journal: Path) -> None:
    """A durable journal always means undo. Its removal is the sole commit point."""
    data, work = _read(journal)
    if data["phase"] == "switch":
        _rollback(journal.with_name(_DB), work, data)
    for name in (*_NEW.values(), _NEW[_DB] + "-journal", _ACTIVATION):
        checked_path(work / name).unlink(missing_ok=True)
    vector_cache._sync_parent(work / _NEW[_DB])
    checked_path(journal).unlink()
    vector_cache._sync_parent(journal)
    work.rmdir()


def _commit(journal: Path, work: Path) -> None:
    """Retain the undo record until both directory updates have reached disk."""
    retired = checked_path(work / ".validated-import.json")
    vector_cache._publish(checked_path(journal), retired)
    try:
        vector_cache._sync_parent(retired)
        vector_cache._sync_parent(journal)
        retired.unlink()
    except BaseException:
        vector_cache._publish(retired, journal)
        raise


def install(plan, progress, check_cancelled) -> tuple[Path | None, str, str]:
    target = plan.target
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal = checked_path(target.with_suffix(".import.json"))
    if journal.exists():
        raise RuntimeError(_BAD)
    token = uuid4().hex
    work = checked_path(target.with_name("materials-backup-" + token))
    work.mkdir(mode=0o700)
    info = work.lstat()
    data = dict(format=_FORMAT, profile=target.parent.name, token=token, directory=[info.st_dev, info.st_ino],
                uid=plan.target_uuid, phase="copy", old={}, new={})
    try:
        _write(journal, data)
        progress("正在同盘暂存和复核导入文件…")
        staged = work / _NEW[_DB]
        _copy(plan, staged, check_cancelled)
        check_cancelled()
        old = _inventory(target, plan.target_uuid)
        stamps = {key: _fingerprint(path) for key, path in old.items()}
        if plan.exists and tuple(stamps[_DB][:2]) != plan.identity[:2]:
            raise RuntimeError(_BAD)
        progress("正在核对已发布版本、原件和本机安全限制…")
        uid = portable.prepare_import(staged, target if plan.exists else None, sha256=plan.transfer.sha256)
        _registration(plan, work, uid)
        incoming = {key: _fingerprint(work / name) for key, name in _NEW.items()}
        progress("正在备份原资料库和配套文件并切换…")
        check_cancelled()
        if (portable._identity(plan.source) != plan.source_identity
                or _inventory(target, plan.target_uuid) != old or import_idle.busy(target, plan.target_uuid)):
            raise RuntimeError(_BAD)
        import_idle.stopped(plan.config, plan.run_id)
        _no_sidecars(staged)
        _write(journal, {**data, "phase": "switch", "old": stamps, "new": incoming})
        paths = _paths(target, plan.target_uuid)
        with _commit_guard():
            for key, path in old.items():
                _move(path, work / key, stamps[key])
            for key, name in _NEW.items():
                _move(work / name, paths[key], incoming[key])
        _verify(target, uid)
        with _commit_guard():
            if (_stamp(checked_path(target).stat()) != incoming[_DB][:4]
                    or _fingerprint(paths[_REG]) != incoming[_REG]):
                raise RuntimeError(_BAD)
            _commit(journal, work)
    except BaseException:
        try:
            if checked_path(journal).exists():
                recover(journal)
            else:
                work.rmdir()
        except Exception as exc:
            raise RuntimeError(f"未能确认完整回滚，请保留现场并核查 {journal}") from exc
        raise
    if plan.exists:
        return work, uid, ""
    # The journal is retired. Failure to remove an empty directory cannot undo the import.
    try:
        work.rmdir()
    except OSError as exc:
        warning = f"未能删除暂存目录 {work}（{exc.strerror or exc}）。请确认该目录为空后再手动删除。"
        return None, uid, warning
    return None, uid, ""
