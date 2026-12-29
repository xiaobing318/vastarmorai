"""Request a normal stop for an isolated Linux workload if its test runner is killed."""

from collections.abc import Callable
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
import re
import socket

import psutil

from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager import processes, state


def _owned(runtime: dict, config: Path, created: float) -> bool:
    """Confirm the original launcher arguments in the live process, not just the saved PID."""
    supervisor = runtime["supervisor"]
    run = runtime["runId"]
    if (not re.fullmatch("[0-9a-f]{32}", run) or runtime["configPath"] != str(config)
            or not processes.is_alive(supervisor)):
        return False
    process = psutil.Process(supervisor["pid"])
    command = process.cmdline()[1:]
    if command[:2] == ["-m", "vastarmorai_service_manager"]:
        command = command[2:]
    expected = ["_supervisor", "--config", str(config), "--run-id", run]
    return (process.create_time() >= created - 1 and (os.name != "posix" or process.uids().effective == os.geteuid())
            and command[:5] == expected and process.environ().get("HOME") == str(config.parents[2] / "profile")
            and processes.is_alive(supervisor))


def recover(folder: Path, owner: dict, *, profile_name: str | None = None,
            verify: Callable[[dict], None] | None = None) -> None:
    """The workspace lock already verified the dead creator and the directory identity."""
    from tests import frozen_smoke

    if folder != Path(owner["path"]):
        # A renamed directory was already checked for live users. Never follow its old path.
        return
    for root in folder.iterdir():
        if profile_name is not None and root.name != profile_name:
            continue
        if not root.is_dir() or root.is_symlink():
            continue
        home = root / "home"
        config = home / "config/vastarmorai.json"
        if not config.is_file():
            continue
        checked_path(config)
        directory = state.state_dir(config, base=home / "state")
        if not directory.is_dir():
            continue
        identities = [_identity(p) for p in (root, home, directory)]
        lock = state.LauncherLock(directory, timeout=0) if verify is not None else state.LauncherLock(directory)
        with lock:
            runtime = state.read_state(directory)
            if runtime and verify is not None:
                verify(runtime)
            if not runtime or not processes.is_alive(runtime.get("supervisor")):
                continue
            if (identities != [_identity(p) for p in (root, home, directory)]
                    or not _owned(runtime, config, owner["created"])):
                raise RuntimeError("无法确认遗留验收服务的归属，已保留现场")
            state.request_stop(directory, runtime["runId"])
        frozen_smoke.require_stopped([runtime], timeout=90)
        for value in runtime.get("endpoints", {}).values():
            address = urlsplit(value)
            if address.hostname != "127.0.0.1" or not address.port:
                raise RuntimeError("遗留验收服务端口不属于本地测试")
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((address.hostname, address.port))


def _identity(path: Path) -> list[int]:
    info = checked_path(path).stat()
    if not path.is_dir() or info.st_uid != os.geteuid():
        raise ValueError("Unexpected test profile owner")
    return [info.st_dev, info.st_ino]


def _request(record: dict) -> bool:
    root = Path.cwd()
    home = root / "home"
    config = home / "config/vastarmorai.json"
    directory = state.state_dir(config, base=home / "state")
    if (Path.home() != root / "profile" or os.environ.get("VASTARMORAI_HOME") != str(home)
            or record["directories"] != [_identity(path) for path in (root, home, directory)]):
        return False
    with state.LauncherLock(directory):
        runtime = state.read_state(directory) or {}
        if (runtime.get("configPath") != str(config) or runtime.get("runId") != record["runId"]
                or not record["supervisor"].items() <= (runtime.get("supervisor") or {}).items()
                or not processes.is_alive(record["supervisor"])):
            return False
        state.request_stop(directory, record["runId"])
    return True


@contextmanager
def watching(root: Path, env: dict, runtime: dict):
    """Keep ownership evidence in a private pipe, never trust a PID from a stale directory."""
    home = root / "home"
    directory = state.state_dir(home / "config/vastarmorai.json", base=home / "state")
    owner = {key: runtime["supervisor"][key] for key in ("pid", "createTime", "executablePath")}
    record = dict(runId=runtime["runId"], supervisor=owner,
                  directories=[_identity(path) for path in (root, home, directory)])
    environment = {k: v for k, v in env.items() if k != "LLAMA_API_KEY"}
    with subprocess.Popen([sys.executable, "-I", "-B", Path(__file__).resolve()], cwd=root,
                          env=environment, stdin=subprocess.PIPE, start_new_session=True) as child:
        child.stdin.write(json.dumps(record).encode() + b"\n")
        child.stdin.flush()
        try:
            yield
        finally:
            child.stdin.write(b"done\n")
            child.stdin.close()
            if child.wait(timeout=10):
                raise RuntimeError("验收停机监视进程意外退出")


if __name__ == "__main__":
    captured = json.loads(sys.stdin.buffer.readline())
    if not sys.stdin.buffer.readline():
        # The owner cannot send a completion record after SIGKILL. Let the supervisor
        # drain its own children. The next run reclaims the directory once it is idle.
        _request(captured)
