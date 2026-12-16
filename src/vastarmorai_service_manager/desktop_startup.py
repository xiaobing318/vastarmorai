"""Start the CLI without a terminal and authenticate the local service before opening it."""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vastarmorai_mcp_runtime.paths import checked_path, home_environment

from . import installation, processes, state
from .admin_auth import API_PATH
from .logging_utils import recorded_log_directory
from .maintenance_runtime import window_key


def instance_key(path: Path) -> str:
    return window_key(state.state_dir(path))


def cli_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [str(state.application_root() / ("vastarmorai-cli.exe" if os.name == "nt" else "vastarmorai-cli"))]
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    return [str(python), "-m", "vastarmorai_service_manager"]


class ServiceCommand:
    """Keep CLI output bounded in memory, including while the GUI has been closed."""

    def __init__(self, path: Path, *, stop_run_id: str | None = None) -> None:
        path = state.require_managed_config(path)
        self.stopping = stop_run_id is not None
        args = ["--Stop", "--RunId", stop_run_id] if self.stopping else ["--Start", "--Detach"]
        env = home_environment(os.environ.copy(), internal=True)
        env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        if getattr(sys, "frozen", False):
            env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        self.output = tempfile.TemporaryFile()
        options = {}
        try:
            with processes.startup_handoff(options):
                self.child = subprocess.Popen(
                    [*cli_command(), *args, "--RuntimeConfig", str(path)], env=env,
                    stdin=subprocess.DEVNULL, stdout=self.output, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt",
                    **options,
                )
        except BaseException:
            self.output.close()
            raise

    def result(self) -> str | None:
        if self.child.poll() is None:
            return None
        with self.output:
            if self.child.returncode == 0:
                return ""
            self.output.seek(0)
            text = self.output.read(4096).decode("utf-8", "replace").strip()
            return text or f"服务命令退出，退出码 {self.child.returncode}"


@dataclass(frozen=True)
class Runtime:
    run_id: str
    supervisor: dict[str, Any]
    status: str
    log_dir: Path
    port: int | None
    warnings: tuple[str, ...]

    def origin(self) -> str:
        if self.port is None:
            raise RuntimeError("管理后台尚未就绪")
        return f"http://127.0.0.1:{self.port}/"


def _is_admin(port: int) -> bool:
    # No system proxies, redirect following, or transfer of browser credentials.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", API_PATH + "/session")
        response = connection.getresponse()
        return (
            response.status == 200 and response.headers.get_content_type() == "application/json"
            and json.loads(response.read(4096)) == {"authenticated": False}
        )
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def inspect_runtime(path: Path) -> Runtime | None:
    """Read the CLI's runtime record. A successful HTTP response alone never establishes identity."""
    root = state.state_dir(path)
    record = state.read_state(root)
    if record is None:
        return None
    run_id = record.get("runId")
    supervisor = record.get("supervisor")
    if (
        record.get("configPath") != str(path) or not isinstance(run_id, str)
        or not re.fullmatch("[a-f0-9]{32}", run_id) or not isinstance(supervisor, dict)
        or supervisor.get("name") != "supervisor"
    ):
        raise RuntimeError(f"运行记录与当前配置不匹配，请检查 {root}")
    log_directory = recorded_log_directory(path, record)
    executable = Path(supervisor["executablePath"])
    expected = {Path(cli_command()[0]).resolve()}
    if not getattr(sys, "frozen", False):
        expected.add(Path(sys.executable).resolve())
        expected.add(Path(getattr(sys, "_base_executable", sys.executable)).resolve())
    if executable not in expected:
        raise RuntimeError(f"监控器路径不匹配，已拒绝连接到 {executable}")
    life = processes.identity_state(supervisor)
    if life == "dead":
        from .supervisor import live_records

        if not live_records(record):
            return None
        raise RuntimeError("监控器已退出，仍有登记的子进程。请通过 CLI --Stop 清理后重新检查")
    if life != "alive":
        raise RuntimeError("无法核验监控器的身份，请检查进程访问权限")

    status = record["status"]
    port = None
    if status in {"running", "degraded"}:
        endpoint = record.get("endpoints", {}).get("admin", "")
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", endpoint)
        if not match or int(match[1]) > 65535:
            raise RuntimeError("管理地址无效，只允许本机回环地址")
        port = int(match[1])
        owner = processes.listener_ownership("127.0.0.1", port, supervisor, expected_pid=supervisor["pid"])
        if owner != "owned":
            raise RuntimeError(f"无法确认端口 {port} 归当前监控器所有，已拒绝连接")
        if not _is_admin(port):
            raise RuntimeError(f"端口 {port} 的管理会话检查失败")
        latest = state.read_state(root)
        if not latest or latest.get("runId") != run_id or not processes.is_alive(supervisor):
            raise RuntimeError("管理后台正在切换，请稍候")
    warnings = tuple(
        f"{name}：{item.get('error') or '启动失败'}"
        for name, item in record.get("services", {}).items() if item.get("status") == "failed"
    )
    return Runtime(run_id, supervisor, status, log_directory, port, warnings)


def open_profile(path: Path) -> None:
    """Open an imported profile independently, preserving the original window and its service."""
    path = state.require_managed_config(path)
    env = home_environment(os.environ.copy(), internal=True)
    command = [sys.executable]
    if getattr(sys, "frozen", False):
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    else:
        command.extend(["-m", "vastarmorai_service_manager.desktop"])
    options = {}
    with processes.startup_handoff(options):
        subprocess.Popen(
            [*command, "--RuntimeConfig", str(path)], env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt",
            **options,
        )


def profile_directory(path: Path) -> Path:
    """Only directories created by this launcher may be purged as managed WebEngine data."""
    cache = installation.paths().cache
    directory = checked_path(cache / "webengine" / instance_key(path))
    for name in ("cache", "storage"):
        checked_path(directory / name)
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    except FileExistsError:
        if not directory.is_dir():
            raise
    else:
        state.write_json(directory / ".vastarmorai-webengine.json", {"version": 1, "key": directory.name})
    return directory
