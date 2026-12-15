"""Coordinate installed processes, the per-user helper and native package transactions."""

from __future__ import annotations

import atexit
import copy
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import Any

from . import __version__, processes, state

_LINUX_PACKAGE = Path("/var/lib/vastarmorai")
_LINUX_PROGRAMS = Path("/usr/lib/vastarmorai")
_RUN_ID = re.compile(r"[a-f0-9]{32}")
_AUTH = ("LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE")
_boot_handle: int | None = None
_boot_generation: str | None = None
_active_transaction: str | None = None
_window_snapshot: dict[str, dict[str, Any]] | None = None
_window_ids: set[str] = set()


@cache
def local_app_data() -> Path:
    import ctypes

    # Use the same known folder as the per-user MSI, irrespective of process env.
    value = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 0x1C, None, 0, value) != 0 or not value.value:
        raise RuntimeError("无法读取当前用户的本地应用目录")
    return Path(value.value).resolve()


@cache
def _staged() -> Path | None:
    """Extracted test executables require their own locks. Never redirect an installed copy."""
    if not getattr(sys, "frozen", False):
        return None
    executable = Path(sys.executable).resolve()
    if executable.stem not in {"vastarmorai-gui", "vastarmorai-cli"}:
        return None  # the independent maintenance helper always uses the native gate
    programs = local_app_data() / "Programs/vastarmorai" if os.name == "nt" else _LINUX_PROGRAMS
    if executable.is_relative_to(programs.resolve()):
        return None
    return executable.parent / ".vastarmorai-test-gate"


@cache
def _catalog() -> Path:
    """Outside all four removable roots, independent of per-terminal overrides."""
    if staged := _staged():
        return staged / "catalog"
    if os.name == "nt":
        return local_app_data() / ".vastarmorai-lifecycle"
    import pwd

    return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local/state/.vastarmorai-lifecycle"


def result_path() -> Path:
    return _catalog() / "maintenance-result.json"


def _package() -> Path:
    return _staged() or (_catalog() if os.name == "nt" else _LINUX_PACKAGE)


def _installed() -> bool:
    return bool(getattr(sys, "frozen", False))


def generation() -> str:
    path = _package() / "generation"
    value = path.read_text(encoding="ascii").strip()
    if not _RUN_ID.fullmatch(value):
        raise RuntimeError("安装代际记录损坏，请修复安装")
    return value


def _check_handoff(current: str) -> None:
    if _boot_generation is not None and _boot_generation != current:
        raise RuntimeError("程序已被重新安装，请重新打开 vastarmorai")
    if os.name == "nt":
        return
    path = _package() / "generation"
    try:
        target = os.readlink("/proc/self/fd/8")
    except FileNotFoundError:
        return  # Internal roles inherit their parent's lease instead of the public launcher.
    if target in {str(path), f"{path} (deleted)"}:
        if not os.path.samestat(os.fstat(8), path.stat()) or os.pread(8, 34, 0).strip() != current.encode():
            raise RuntimeError("启动期间安装代际已变化，请重新打开 vastarmorai")


def _verify_recovery() -> None:
    """Never recursively run --Version while recovering the startup gate."""
    from .maintenance_system import registration

    registered = registration()
    if (registered is None or registered.version != __version__ or registered.generation != generation()):
        raise RuntimeError("系统安装登记与当前程序不符，请修复安装")
    bundle = registered.directory
    suffix = ".exe" if os.name == "nt" else ""
    manifest = state.read_json(bundle / "manifest.json")
    expected = {"product": "vastarmorai", "version": __version__, "architecture": "x86_64",
                "platform": "windows" if os.name == "nt" else "linux", "bundleFormat": "installer"}
    if (not manifest or not expected.items() <= manifest.items()
            or (bundle / "VERSION.txt").read_text(encoding="utf-8").strip() != __version__
            or not (bundle / "_internal").is_dir() or not (bundle / "defaults/vastarmorai.json").is_file()
            or not all((bundle / f"vastarmorai-{role}{suffix}").is_file()
                       for role in ("gui", "cli", "maintenance"))
            or not all(registered.command(role).is_file() for role in ("gui", "cli"))):
        raise RuntimeError("维护中断后程序文件不完整，请修复安装")


def _check_package() -> None:
    if (_package() / "maintenance").exists():
        raise RuntimeError("安装包维护尚未完成，请先完成系统安装或修复")
    current = generation()
    _check_handoff(current)
    if os.name == "nt" and not _staged():
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\vastarmorai", 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            version = winreg.QueryValueEx(key, "Version")[0]
            directory = Path(winreg.QueryValueEx(key, "InstallDir")[0])
        if directory.resolve() != (local_app_data() / "Programs/vastarmorai" / __version__).resolve():
            raise RuntimeError("安装路径与当前版本不一致，请修复安装")
        if (directory / "VERSION.txt").read_text(encoding="utf-8").strip() != version:
            raise RuntimeError("程序与安装记录不一致，请修复安装")
    elif _staged():
        version = (_package() / "version").read_text(encoding="utf-8").strip()
    else:
        # postinst can complete before dpkg durably promotes the package to installed.
        # Query registration directly. Running --Version here would recurse.
        from .maintenance_system import registration

        try:
            package = registration()
        except subprocess.SubprocessError as exc:
            raise RuntimeError("无法确认 dpkg 安装状态，请修复安装后重试") from exc
        if package is None or package.generation != current:
            raise RuntimeError("dpkg 未登记当前安装代际，请修复安装")
        version = package.version
    if version != __version__:
        raise RuntimeError("安装版本已变化，请重新打开 vastarmorai")
    pending = _catalog() / "reboot.json"
    reboot = state.read_json(pending)
    if reboot is not None:
        if reboot.get("generation") == current and (
                reboot.get("target") != __version__ or processes.psutil.boot_time() <= reboot["created"]):
            raise RuntimeError("系统要求重启，请重启或修复安装后再启动")
        # A subsequent successful repair issues a new generation, even at the same version.
        _verify_recovery()
        pending.unlink(missing_ok=True)


@contextmanager
def _lease(*, exclusive: bool, create: bool = False) -> Iterator[int]:
    """Only the native installer can create the lock. Never replace its inode."""
    path = _package() / "runtime.lock"
    if os.name == "nt":
        import _winapi

        if create:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            # GENERIC_READ and FILE_SHARE_READ for runtimes. OPEN_ALWAYS only during installation.
            handle = _winapi.CreateFile(str(path), 0x80000000, 0 if exclusive else 1, 0, 4 if create else 3, 0, 0)
        except OSError as exc:
            if exc.winerror == 32:
                raise BlockingIOError("应用仍在运行或系统正在维护") from exc
            raise
        try:
            yield handle
        finally:
            _winapi.CloseHandle(handle)
    else:
        import fcntl

        with path.open("rb") as stream:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(stream.fileno(), mode | fcntl.LOCK_NB)
            yield stream.fileno()


def bootstrap() -> None:
    """Hold the lease across imports, child startup and final interpreter cleanup."""
    global _boot_handle, _boot_generation
    if not _installed() or _boot_handle is not None:
        return
    with ExitStack() as lease:
        handle = lease.enter_context(_lease(exclusive=False))
        _check_package()
        _boot_generation = generation()
        _boot_handle = handle
        atexit.register(lease.pop_all().close)


def boot_handle() -> int | None:
    return _boot_handle


def _pending_locked() -> bool:
    path = _catalog() / "intent.json"
    intent = state.read_json(path)
    if intent is None:
        return False
    if (not _RUN_ID.fullmatch(str(intent.get("transaction", "")))
            or not _RUN_ID.fullmatch(str(intent.get("generation", "")))
            or not intent.get("owner") or processes.identity_state(intent["owner"]) != "dead"):
        return True
    _check_package()
    if intent["generation"] == generation() and intent.get("source") != __version__:
        raise RuntimeError("中断的维护记录与当前安装代际不符，请修复安装")
    _verify_recovery()
    path.unlink()
    return False


def maintenance_pending() -> bool:
    """Fast path for HTTP admission and GUI polling. Recover stale owners under the lock."""
    if not _installed():
        return False
    try:
        if (_package() / "maintenance").exists():
            return True
        if not (_catalog() / "intent.json").exists():
            return False
        with state.LauncherLock(_catalog(), timeout=0):
            return _pending_locked()
    except (OSError, ValueError, RuntimeError):
        return True


@contextmanager
def runtime_lease(*, readonly: bool = False) -> Iterator[None]:
    """Pin the generation until the GUI, supervisor or CLI role has fully exited."""
    if not _installed():
        yield
        return
    with ExitStack() as lease:
        try:
            lease.enter_context(_lease(exclusive=False))
        except BlockingIOError as exc:
            raise RuntimeError("安装程序正在维护 vastarmorai") from exc
        _check_package()
        if not readonly and maintenance_pending():
            raise RuntimeError("vastarmorai 正在维护，暂时无法启动")
        yield


def _launch_context(config: Path, directory: Path) -> dict[str, Any]:
    roots = state.paths()
    return {
        "authVariables": [name for name in _AUTH if name in os.environ],
        "runtimeConfig": str(state.canonical_config(config)),
        "stateDir": str(directory),
        "stateOverride": str(directory.parent) if os.environ.get("VASTARMORAI_STATE_DIR") else "",
        "stateHome": str(roots.state.parent) if os.name != "nt" else "",
        "dataHome": str(roots.data.parent) if os.name != "nt" else "",
        "configHome": str(roots.config.parent) if os.name != "nt" else "",
        "cacheHome": str(roots.cache.parent) if os.name != "nt" else "",
    }


def _completed(last: dict | None, run_id: str, config: Path) -> bool:
    return bool(last and last.get("runId") == run_id and last.get("status") in {"stopped", "failed"}
                and not last.get("cleanupError") and last.get("configPath") == str(config)
                and last.get("supervisor") and processes.identity_state(last["supervisor"]) == "dead")


def recover_retirement(config: Path, directory: Path) -> None:
    """Recover a crash between finish_state and retire before publishing a new run.

    The caller holds this profile's launcher lock, including for a detached reservation.
    Only the matching last-run proof can authorize removal from the shared catalog.
    """
    if not _installed():
        return
    last = state.read_json(directory / "last-run.json")
    if not last or not _RUN_ID.fullmatch(str(last.get("runId", ""))):
        return
    run_id = last["runId"]
    path = _catalog() / "runs" / f"{run_id}.json"
    with state.LauncherLock(_catalog()):
        entry = state.read_json(path)
        if entry is None:
            return
        if (entry.get("runId") != run_id or entry.get("stateDir") != str(directory)
                or entry.get("runtimeConfig") != str(config) or not _completed(last, run_id, config)):
            raise RuntimeError(f"上次停机尚未确认，已保留运行登记和日志：{directory}")
        path.unlink()


def register(config: Path, directory: Path, run_id: str) -> None:
    """Serialize the last startup check with the maintenance snapshot."""
    if not _installed():
        return
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("运行标识无效")
    entry = {"runId": run_id, **_launch_context(config, directory)}
    with state.LauncherLock(_catalog()):
        if _pending_locked():
            raise RuntimeError("vastarmorai 正在维护，暂时无法启动")
        state.write_json(_catalog() / "runs" / f"{run_id}.json", entry)


def retire(run_id: str) -> None:
    if not _installed() or not _RUN_ID.fullmatch(run_id):
        return
    with state.LauncherLock(_catalog()):
        (_catalog() / "runs" / f"{run_id}.json").unlink(missing_ok=True)


def _registrations(folder: str, key: str) -> Iterator[tuple[Path, dict[str, Any]]]:
    try:
        files = sorted((_catalog() / folder).iterdir())
    except FileNotFoundError:
        return
    homes = ("stateHome", "dataHome", "configHome", "cacheHome")
    for path in files:
        if path.suffix != ".json":
            continue
        entry = state.read_json(path)
        if (not entry or not _RUN_ID.fullmatch(path.stem) or entry.get(key) != path.stem
                or not isinstance(entry.get("authVariables"), list)
                or any(name not in _AUTH for name in entry["authVariables"])
                or not all(isinstance(entry.get(k), str) for k in
                           ("runtimeConfig", "stateDir", "stateOverride", *homes))):
            raise RuntimeError(f"运行登记损坏，请先核验 {path}")
        config = Path(entry["runtimeConfig"])
        root = Path(entry["stateDir"])
        if os.name == "nt":
            base = local_app_data() / "vastarmorai/state"
        else:
            if not all(Path(entry[k]).is_absolute() for k in homes):
                raise RuntimeError(f"运行登记中的 XDG 路径无效，请核验 {path}")
            base = Path(entry["stateHome"]) / "vastarmorai"
        if entry["stateOverride"]:
            base = Path(entry["stateOverride"])
        if (not config.is_absolute() or not root.is_absolute() or not base.is_absolute()
                or root != state.state_dir(config, base=base)):
            raise RuntimeError(f"运行登记目录与配置不一致，请先核验 {path}")
        yield path, entry


def _registered() -> list[dict[str, Any]]:
    result = []
    for path, entry in _registrations("runs", "runId"):
        config = Path(entry["runtimeConfig"])
        root = Path(entry["stateDir"])
        record = state.read_state(root)
        if not record or record.get("runId") != path.stem:
            if _completed(state.read_json(root / "last-run.json"), path.stem, config):
                path.unlink()
                continue
            raise RuntimeError(f"运行登记与实际运行记录不一致，请先核验 {root}")
        if record.get("configPath") != str(config):
            raise RuntimeError(f"运行登记与实际运行记录不一致，请先核验 {root}")
        if (record.get("status") not in {"starting", "running", "degraded", "stopping"}
                or processes.identity_state(record.get("supervisor")) != "alive"):
            raise RuntimeError(f"监管器身份无法确认，请先核验 {root} 并执行 --Stop")
        entry["status"] = record["status"]
        entry["supervisor"] = record["supervisor"]
        result.append(entry)
    return result


@contextmanager
def register_window(config: Path) -> Iterator[None]:
    """Register only the primary window, after the single-instance check."""
    if not _installed():
        yield
        return
    identifier = uuid.uuid4().hex
    path = _catalog() / "windows" / f"{identifier}.json"
    entry = {
        **_launch_context(config, state.state_dir(config)), "windowId": identifier,
        "gui": processes.identity(os.getpid(), "gui"), "generation": generation(),
    }
    with state.LauncherLock(_catalog()):
        if _pending_locked():
            raise RuntimeError("vastarmorai 正在维护，暂时无法打开新窗口")
        state.write_json(path, entry)
        _window_ids.add(identifier)
    try:
        yield
    finally:
        _window_ids.discard(identifier)
        with state.LauncherLock(_catalog()):
            if state.read_json(path) == entry:
                path.unlink()


def _windows() -> dict[str, dict[str, Any]]:
    windows = {}
    for path, entry in _registrations("windows", "windowId"):
        gui = entry.get("gui")
        if not isinstance(gui, dict) or gui.get("name") != "gui":
            raise RuntimeError(f"无法确认窗口登记：{path}")
        status = processes.identity_state(gui)
        if status == "dead":
            path.unlink()
            continue
        if status != "alive" or entry.get("generation") != generation():
            raise RuntimeError(f"无法确认窗口身份或代际：{path}")
        if not _staged():
            programs = local_app_data() / "Programs/vastarmorai" if os.name == "nt" else _LINUX_PROGRAMS
            executable = "vastarmorai-gui.exe" if os.name == "nt" else "vastarmorai-gui"
            if Path(gui["executablePath"]) != (programs / __version__ / executable).resolve():
                raise RuntimeError(f"窗口不属于当前程序：{path}")
        windows[path.stem] = entry
    return windows


def registered_windows() -> list[dict[str, Any]]:
    """Collect launch contexts before handing off. Never persist credential values."""
    global _window_snapshot
    with state.LauncherLock(_catalog()):
        _owned_intent()
        _window_snapshot = _windows()
        return copy.deepcopy(list(_window_snapshot.values()))


def commit_windows() -> list[dict[str, Any]]:
    """Only tell verified windows to close after all instances have drained."""
    with state.LauncherLock(_catalog()):
        intent = _owned_intent()
        windows = _windows()
        if (_window_snapshot is None or intent.get("generation") != generation()
                or any(_window_snapshot.get(key) != value for key, value in windows.items())):
            raise RuntimeError("窗口登记已变化，已取消关闭其他窗口")
        state.write_json(_catalog() / "intent.json", {**intent, "closeWindows": list(windows)})
        return list(windows.values())


def windows_should_exit() -> bool:
    if not _window_ids:
        return False
    try:
        intent = state.read_json(_catalog() / "intent.json")
        return bool(intent and isinstance(intent.get("closeWindows"), list)
                    and not _window_ids.isdisjoint(intent["closeWindows"])
                    and intent.get("generation") == generation()
                    and processes.identity_state(intent.get("owner")) == "alive")
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


@contextmanager
def maintenance_intent(*, target_version: str | None = None) -> Iterator[list[dict[str, Any]]]:
    """Allow in-flight work and authenticated stop operations until confirm_idle."""
    global _active_transaction, _window_snapshot
    path = _catalog() / "intent.json"
    with _lease(exclusive=False), state.LauncherLock(_catalog()):
        _check_package()
        if _pending_locked():
            raise RuntimeError("另一个维护助手仍在运行")
        records = _registered()
        intent = {
            "owner": processes.identity(os.getpid(), "maintenance"),
            "transaction": uuid.uuid4().hex, "generation": generation(),
            "source": __version__, "target": target_version,
        }
        state.write_json(path, intent)
        _active_transaction = intent["transaction"]
    try:
        yield records
    finally:
        _active_transaction = None
        _window_snapshot = None
        with state.LauncherLock(_catalog()):
            current = state.read_json(path)
            if current:
                current.pop("closeWindows", None)
            if current == intent:
                path.unlink()


def _check_retired() -> None:
    # A retained entry after the last lease exited means shutdown was not confirmed.
    try:
        files = list((_catalog() / "runs").iterdir())
    except FileNotFoundError:
        return
    if any(path.suffix == ".json" for path in files):
        raise RuntimeError("部分运行实例未确认完成停机或数据持久化，请检查运行日志")


def _check_windows_processes() -> None:
    if os.name == "nt" and not processes.windows_programs_idle(local_app_data() / "Programs/vastarmorai"):
        raise BlockingIOError("尚未确认所有程序已退出")


def _owned_intent() -> dict[str, Any]:
    intent = state.read_json(_catalog() / "intent.json")
    if (not intent or not _active_transaction or intent.get("transaction") != _active_transaction
            or intent.get("owner") != processes.identity(os.getpid(), "maintenance")):
        raise RuntimeError("维护意图已失效")
    return intent


def maintenance_transaction() -> str:
    """Only the helper that reserved this generation can issue a drain token."""
    intent = _owned_intent()
    if intent.get("source") != __version__ or intent.get("generation") != generation():
        raise RuntimeError("维护期间安装代际已发生变化")
    return intent["transaction"]


def valid_transaction(token: str) -> bool:
    """Check an atomic intent snapshot before consuming a maintenance stop request."""
    if not _installed() or not isinstance(token, str) or not _RUN_ID.fullmatch(token):
        return False
    try:
        intent = state.read_json(_catalog() / "intent.json")
        return bool(intent and intent.get("transaction") == token and intent.get("source") == __version__
                    and intent.get("generation") == generation()
                    and isinstance(intent.get("owner"), dict) and intent["owner"].get("name") == "maintenance"
                    and processes.identity_state(intent["owner"]) == "alive")
    except (OSError, ValueError, RuntimeError):
        return False


def confirm_idle(timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            with _lease(exclusive=True), state.LauncherLock(_catalog()):
                _check_package()
                maintenance_transaction()
                _check_retired()
                _check_windows_processes()
                return
        except BlockingIOError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError("仍有用户或进程正在使用 vastarmorai，已中止维护") from exc
            time.sleep(0.1)


@contextmanager
def purge_lease() -> Iterator[None]:
    """Fence reinstall throughout user-data cleanup, including the post-remove recheck."""
    with _lease(exclusive=True), state.LauncherLock(_catalog()):
        if _owned_intent().get("target") is not None or any(
            (_package() / name).exists() for name in ("version", "generation", "maintenance", "reboot.json")
        ):
            raise RuntimeError("安装状态已变化或维护尚未完成，已保留用户数据")
        _check_retired()
        _check_windows_processes()
        yield


def require_reboot(target_version: str | None) -> None:
    state.write_json(_catalog() / "reboot.json", {
        "target": target_version, "created": time.time(),
        "generation": generation() if (_package() / "generation").exists() else None,
    })


def _client(client_pid: int) -> dict[str, Any]:
    if not client_pid:
        # Some system-initiated MSI sessions have no external client process.
        for parent in processes.psutil.Process().parents():
            if parent.name().lower() == "msiexec.exe":
                client_pid = parent.pid
                break
    if client_pid <= 0:
        raise RuntimeError("无法确认 Windows Installer 事务发起进程")
    return processes.identity(client_pid, "msi")


def _msi_source() -> str:
    path = _package() / "generation"
    return generation() if path.exists() else ""


def msi_enter(owner: str, version: str, client_pid: int, *, remove: bool,
              expected_generation: str = "") -> None:
    """Called by Windows Installer before the versioned program tree is replaced."""
    try:
        with _lease(exclusive=True, create=True), state.LauncherLock(_catalog()):
            _check_retired()
            _check_windows_processes()
            source = _msi_source()
            if expected_generation and expected_generation != source:
                raise RuntimeError("源安装代际已变化，已中止维护")
            marker = _package() / "maintenance"
            previous = state.read_json(marker)
            if previous is not None:
                if (not previous.get("client") or processes.identity_state(previous["client"]) != "dead"
                        or not _RUN_ID.fullmatch(str(previous.get("transaction", "")))
                        or (source not in {previous.get("source"), previous.get("transaction")}
                            and not (previous.get("remove") is True and not source))):
                    raise RuntimeError("前一安装事务尚未确认结束，请重启后修复安装")
                state.write_json(_package() / "interrupted-msi.json", previous)
            state.write_json(marker, {
                "productCode": owner, "version": version, "remove": remove, "source": source,
                "transaction": uuid.uuid4().hex, "client": _client(client_pid),
                "recoveryOf": previous["transaction"] if previous else None,
            })
    except BlockingIOError as exc:
        raise RuntimeError("请先关闭 vastarmorai 窗口并停止后台服务") from exc


def msi_leave(owner: str, version: str, client_pid: int, *, remove: bool, abort: bool = False,
              purge: Callable[[], None] | None = None, pending_reboot: bool = False) -> bool:
    """Only the initiating MSI may commit, roll back or purge during this generation."""
    marker = _package() / "maintenance"
    with _lease(exclusive=True), state.LauncherLock(_catalog()):
        record = state.read_json(marker)
        if (not record or record.get("productCode") != owner or record.get("version") != version
                or record.get("remove") != remove or record.get("client") != _client(client_pid)
                or record.get("source") != _msi_source()
                or not _RUN_ID.fullmatch(str(record.get("transaction", "")))):
            return False
        if abort and record.get("recoveryOf"):
            interrupted = state.read_json(_package() / "interrupted-msi.json")
            if not interrupted or interrupted.get("transaction") != record["recoveryOf"]:
                return False
            state.write_json(marker, interrupted)
            return True
        if not abort:
            path = _package() / "generation"
            if remove:
                path.unlink(missing_ok=True)
            else:
                temporary = path.with_suffix(".new")
                with temporary.open("w", encoding="ascii", newline="\n") as stream:
                    stream.write(record["transaction"] + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            if pending_reboot:
                require_reboot(None if remove else version)
        try:
            if purge is not None and remove and not abort and not pending_reboot:
                purge()
        finally:
            marker.unlink()
            (_package() / "interrupted-msi.json").unlink(missing_ok=True)
        return True
