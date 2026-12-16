"""Hand off a confirmed GUI operation to a private, independent maintenance process."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from vastarmorai_mcp_runtime.paths import bind_home, home_environment, home_lease

from . import __version__, lifecycle_gate, maintenance_data, maintenance_system as system, state
from .maintenance_runtime import capture_auth, drained
from .update_package import Package

_HELPER = "vastarmorai-maintenance" + (".exe" if system.WINDOWS else "")
_PREFIX = "vastarmorai-maintenance-"


def available() -> bool:
    if not getattr(sys, "frozen", False):
        return False
    root = state.application_root()
    helper = root / _HELPER
    return (root == system.Installation(__version__).directory and helper.is_file()
            and not helper.is_symlink())


def _journal() -> Path:
    return lifecycle_gate.result_path()


def result_message() -> str | None:
    """Consume a completed result once. Never replay a package or cleanup after a crash."""
    if not available():
        return None
    path = _journal()
    try:
        result = state.read_json(path)
        if result is None:
            return None
        message = result.get("message")
        if not isinstance(message, str) or not message:
            # The launch gate has verified the installed version. Do not trust an
            # interrupted snapshot to auto-start arbitrary configs from disk.
            message = f"上次维护中断，当前版本为 {__version__}。请检查配置后手动启动。"
        path.unlink(missing_ok=True)
        return message
    except (ValueError, OSError):
        return f"维护记录无法读取或清除，请先检查 {path}"


def _start(
    command: list[Path | str], directory: Path, *, environment: dict[str, str] | None = None,
) -> subprocess.Popen:
    if environment is None:
        application = Path(command[0]).name.startswith("vastarmorai-")
        environment = system.child_environment(preserve_auth=application)
        if application:
            environment = home_environment(environment, internal=True)
    return subprocess.Popen(
        command, cwd=directory, env=environment, close_fds=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=system.NO_WINDOW, start_new_session=not system.WINDOWS,
    )


def launch(
    config_path: Path, *, package: Path | None = None, sha256: str | None = None,
    version: str | None = None, size: int | None = None, purge: bool = False,
) -> None:
    """Return only after the new process has verified the request and reserved the gate."""
    if not available():
        raise RuntimeError("仅原生安装版可执行维护操作")
    user = state.paths()
    config = state.require_managed_config(config_path, user)
    request = {
        "operation": "remove" if package is None else "upgrade", "config": str(config),
        "home": str(user.home), "purge": purge, "package": None,
    }
    if package is None and any(value is not None for value in (version, size, sha256)):
        raise ValueError("未指定更新安装包")
    if package is not None:
        if purge or not sha256 or not version or not size:
            raise ValueError("安装更新需要已确认的版本、大小和 SHA-256")
        request["package"] = {
            "path": str(package.absolute()), "version": version, "sha256": sha256, "size": size,
        }
    folder = Path(tempfile.mkdtemp(prefix=_PREFIX))
    try:
        helper = folder / _HELPER
        shutil.copy(state.application_root() / _HELPER, helper)
        state.write_json(folder / "request.json", request)
        child = _start([helper, "--run"], folder)
    except BaseException:
        shutil.rmtree(folder)
        raise
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        reply = state.read_json(folder / "ready.json")
        if reply:
            if reply.get("error"):
                state.write_json(folder / "cancel.json", {"cancel": True})
                raise RuntimeError(reply["error"])
            state.write_json(folder / "accepted.json", {"accepted": True})
            return
        if child.poll() is not None:
            shutil.rmtree(folder, ignore_errors=True)
            raise RuntimeError(f"维护助手提前退出，退出码 {child.returncode}")
        time.sleep(0.1)
    raise RuntimeError("维护助手未就绪，未执行安装或卸载")


def _handoff(folder: Path, error: str = "") -> bool:
    state.write_json(folder / "ready.json", {"error": error})
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if (folder / "cancel.json").exists():
            break
        if not error and state.read_json(folder / "accepted.json") == {"accepted": True}:
            return True
        time.sleep(0.1)
    return False


def _environment(record: dict, auth: dict[str, str] | None) -> dict[str, str]:
    user = state.paths(Path(record["home"]))
    state.require_managed_config(Path(record["runtimeConfig"]), user)
    env = home_environment(system.child_environment(), user.home, internal=True)
    if auth:
        env.update(auth)
    return env


def _service(
    installation: system.Installation, record: dict, *, stop: bool, token: str | None = None,
    auth: dict[str, str] | None = None,
) -> None:
    env = _environment(record, auth)
    if stop:
        if not token or not re.fullmatch(r"[0-9a-f]{32}", token):
            raise RuntimeError("缺少有效的维护停机令牌")
        action = ["_maintenance_stop", "--RunId", record["runId"]]
        source = {"input": token.encode("ascii")}
    else:
        action = ["--Start", "--Detach"]
        source = {"stdin": subprocess.DEVNULL}
    result = subprocess.run(
        [installation.command("cli"), *action, "--RuntimeConfig", record["runtimeConfig"]],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=system.NO_WINDOW, **source,
    )
    if result.returncode:
        action_name = "停止" if stop else "恢复"
        raise RuntimeError(f"服务{action_name}失败：{record['runtimeConfig']}。请检查日志：{record['stateDir']}")


def _finish(
    installation: system.Installation, config: Path, restore: list[dict], message: str,
    credentials: dict[str, dict[str, str]], windows: list[tuple[dict, dict[str, str]]],
) -> None:
    messages = [message]
    for record in restore:
        try:
            _service(installation, record, stop=False, auth=credentials[record["runId"]])
        except (RuntimeError, ValueError, OSError) as exc:
            messages.append(str(exc))
    for window, auth in windows:
        try:
            _start(
                [installation.command("gui"), "--RuntimeConfig", window["runtimeConfig"], "--ResumeWindow"],
                installation.directory, environment=_environment(window, auth),
            )
        except (RuntimeError, ValueError, OSError):
            messages.append(f"未能恢复窗口：{window['runtimeConfig']}")
    try:
        state.require_managed_config(config)
    except (RuntimeError, ValueError, OSError) as exc:
        _report("\n".join([*messages, f"未能恢复窗口：{exc}"]))
        return
    state.write_json(_journal(), {"message": "\n".join(messages)})
    _start([installation.command("gui"), "--RuntimeConfig", str(config)], installation.directory)


def _report(message: str) -> None:
    with contextlib.suppress(OSError):
        state.write_json(_journal(), {"message": message})
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        system.notify(message)


def _report_retained(paths: tuple[Path, ...]) -> None:
    if paths:
        _report("卸载已完成。部分更新缓存无法核验，已保留关联数据。请核查以下路径：\n"
                + "\n".join(map(str, paths)))


def _maintain(folder: Path, config: Path, package: Package | None, purge: bool) -> None:
    user = state.paths()
    config = state.require_managed_config(config, user)
    previous = system.verify_installation(__version__)
    if package:
        system.verify_package(package)
    accepted = False
    removed = False
    retained = ()
    restore = []
    windows = []
    try:
        target = package.version if package else None
        with lifecycle_gate.maintenance_intent(target_version=target) as records:
            snapshot = lifecycle_gate.registered_windows()
            instances = (*records, *snapshot)
            configs = (config, *(Path(item["runtimeConfig"]) for item in instances if Path(item["home"]) == user.home))
            # The drain protocol writes to each participating HOME. Release all
            # shared leases before trying to acquire the exclusive cleanup lease.
            with contextlib.ExitStack() as leases:
                for home in {user.home, *(Path(item["home"]) for item in instances)}:
                    leases.enter_context(home_lease(home))
                if purge:
                    maintenance_data.managed_roots(configs, user=user)
                credentials = {
                    item["runId"]: capture_auth(previous, item)
                    for item in records if item["status"] != "stopping"
                }
                own_directory = state.state_dir(config)
                other_windows = {
                    item["windowId"]: (item, capture_auth(previous, item))
                    for item in snapshot if Path(item["stateDir"]) != own_directory
                }
                with drained(records) as tokens:
                    fields = ("runtimeConfig", "home", "stateDir", "runId")
                    state.write_json(_journal(), {
                        "previous": previous.version, "target": package.version if package else None,
                        "runtimeConfig": str(config), "home": str(user.home),
                        "runs": [{key: item[key] for key in fields} for item in records],
                    })
                    accepted = _handoff(folder)
                    if not accepted:
                        _journal().unlink(missing_ok=True)
                        return
                    # Closing independent windows is committed only after every drain
                    # and the initiating window's handshake both succeeded.
                    for item in lifecycle_gate.commit_windows():
                        if item["windowId"] in other_windows:
                            windows.append(other_windows[item["windowId"]])
                    for record in records:
                        if record["status"] != "stopping":
                            _service(previous, record, stop=True, token=tokens[record["runId"]])
            lifecycle_gate.confirm_idle()
            restore = [record for record in records if record["status"] != "stopping"]
            with home_lease(user.home, exclusive=True) if purge else contextlib.nullcontext():
                if purge:
                    maintenance_data.managed_roots(configs, user=user)
                system.apply(previous, package)
                if package:
                    current = system.verify_installation(package.version)
                else:
                    system.verify_removed(previous)
                    removed = True
                    if purge:
                        with lifecycle_gate.purge_lease():
                            system.verify_removed(previous)
                            retained = maintenance_data.purge(configs, user=user)
                    _journal().unlink(missing_ok=True)
        if retained:
            _report_retained(retained)
        if package:
            _finish(current, config, restore, f"已更新至 vastarmorai {current.version}", credentials, windows)
    except Exception as exc:
        if not accepted:
            raise
        if removed:
            _report(f"卸载已完成，用户数据未能全部清理。{exc}")
            return
        if isinstance(exc, system.RebootRequired):
            _report(str(exc))
            return
        message = f"维护未完成，请检查系统安装状态。{exc}"
        if not restore and records:
            message += "\n停机未全部确认，以下配置未自动恢复，请检查后按需启动：\n"
            message += "\n".join(item["runtimeConfig"] for item in records)
        # After a cancelled native transaction the original installation must still
        # match, including its generation. Never launch a concurrent replacement.
        try:
            if system.verify_installation(previous.version) == previous:
                _finish(previous, config, restore, message, credentials, windows)
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
        _report(message)


def _run(folder: Path) -> int:
    try:
        request = state.read_json(folder / "request.json")
        if not request or type(request.get("purge")) is not bool:
            raise ValueError("无效的维护请求")
        with bind_home(internal=True) as user:
            if request.get("home") != str(user.home):
                raise ValueError("维护请求与当前数据目录不一致")
            config = Path(request["config"])
            data = request["package"]
            package = None
            if request["operation"] != ("remove" if data is None else "upgrade"):
                raise ValueError("维护操作与安装包不匹配")
            if data is not None:
                package = Package(Path(data["path"]), data["version"], data["sha256"], data["size"])
                if request["purge"] or not package.path.is_absolute():
                    raise ValueError("更新不能与卸载合并")
            if not config.is_absolute():
                raise ValueError("需要运行配置的绝对路径")
            _maintain(folder, config, package, request["purge"])
            return 0
    except Exception as exc:
        if not (folder / "ready.json").exists():
            _handoff(folder, str(exc) or "无法启动维护助手")
        return 1


def _cleanup(folder: Path) -> None:
    # Only delete the known handoff files, never recursively delete a directory
    # supplied to the command line. The onefile bootloader still owns the EXE.
    os.chdir(folder.parent)
    for name in ("request", "ready", "cancel", "accepted"):
        (folder / f"{name}.json").unlink(missing_ok=True)
    if not system.WINDOWS:
        (folder / _HELPER).unlink()
        folder.rmdir()
        return
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    command = f"""
Wait-Process -Id {os.getppid()} -Timeout 120 -ErrorAction SilentlyContinue
Remove-Item -LiteralPath '{folder.name}\\{_HELPER}' -Force
[System.IO.Directory]::Delete((Join-Path (Get-Location) '{folder.name}'))
"""
    _start([powershell, "-NoProfile", "-NonInteractive", "-Command", command], folder.parent)


def _msi(arguments: list[str]) -> int:
    if len(arguments) < 5:
        return 2
    operation, owner, version, pid, mode, *options = arguments
    if (not system.GUID.fullmatch(owner) or version != __version__
            or not re.fullmatch("[0-9]{0,10}", pid) or mode not in {"--install", "--remove"}):
        return 2
    remove = mode == "--remove"
    client = int(pid or 0)
    if operation == "--msi-begin":
        if options and (len(options) != 1 or not re.fullmatch("[a-f0-9]{32}", options[0])):
            return 2
        lifecycle_gate.msi_enter(owner, version, client, remove=remove,
                                 expected_generation=options[0] if options else "")
        return 0
    if operation not in {"--msi-end", "--msi-abort"} or (operation == "--msi-abort" and options):
        return 2
    pending = bool(options and options[-1] == "--pending-reboot")
    if pending:
        options.pop()
    if options and (not remove or options != ["--purge-after-uninstall"]):
        return 2

    retained = ()

    def cleanup() -> None:
        nonlocal retained
        previous = system.Installation(version, owner)
        if system.registration() is not None or any(previous.command(role).exists() for role in ("cli", "gui")):
            raise RuntimeError("无法确认卸载完成")
        # MSI can only authorize deletion at the OS-known location, irrespective
        # of the installer process environment or the user's custom HOME.
        user = state.paths(lifecycle_gate.local_app_data() / "vastarmorai")
        if user.home.is_dir():
            with home_lease(user.home, exclusive=True):
                retained = maintenance_data.purge(user=user)

    try:
        if not lifecycle_gate.msi_leave(
            owner, version, client, remove=remove, abort=operation == "--msi-abort",
            pending_reboot=pending, purge=cleanup if options and not pending else None,
        ):
            raise RuntimeError("无法确认卸载事务归属")
        _report_retained(retained)
        if pending and options:
            _report("系统需要重启，已保留用户数据。请重启后检查安装状态。")
    except Exception as exc:
        if options:
            _report(f"未能清理用户数据。{exc}")
        return 1
    return 0


def main() -> int:
    if not getattr(sys, "frozen", False):
        return 2
    if system.WINDOWS:
        import ctypes

        ctypes.windll.kernel32.SetDllDirectoryW(None)
    arguments = sys.argv[1:]
    if arguments == ["--run"]:
        folder = state.application_root()
        if (not re.fullmatch(_PREFIX + r"[a-z0-9_]{8,}", folder.name)
                or folder.parent != Path(tempfile.gettempdir()).resolve()):
            return 2
        try:
            return _run(folder)
        finally:
            with contextlib.suppress(OSError):
                _cleanup(folder)
    if system.WINDOWS:
        try:
            return _msi(arguments)
        except Exception:
            return 1
    return 2
