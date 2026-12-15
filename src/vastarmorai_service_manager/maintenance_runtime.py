"""Capture only the two launcher-managed model credentials and drain all active runs."""

from __future__ import annotations

import hashlib
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psutil

from . import lifecycle_gate, processes, state
from .maintenance_system import Installation

AUTH_NAMES = ("LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE")


def window_key(directory: Path) -> str:
    """Map a per-user runtime directory to the desktop IPC and browser cache key."""
    key = os.path.normcase(str(directory))
    user = str(os.getuid()) if os.name != "nt" else psutil.Process().username()
    return hashlib.sha256(f"{user}\0{key}".encode()).hexdigest()[:32]


def capture_auth(installation: Installation, record: dict) -> dict[str, str]:
    """Keep credentials in process memory, separate from serializable launch records."""
    names = record["authVariables"]
    if not names:
        return {}
    role = "gui" if "windowId" in record else "supervisor"
    identity = record[role]
    executable = "vastarmorai-gui" if role == "gui" else "vastarmorai-cli"
    expected = installation.directory / (executable + (".exe" if os.name == "nt" else ""))
    try:
        if (identity["name"] != role or Path(identity["executablePath"]) != expected.resolve()
                or processes.identity_state(identity) != "alive"):
            raise ValueError
        process = psutil.Process(identity["pid"])
        if process.username() != psutil.Process().username():
            raise ValueError
        env = process.environ()
        if os.name == "nt":
            env = {key.upper(): value for key, value in env.items()}
        values = {key: env[key] for key in AUTH_NAMES if key in env}
        if set(values) != set(names) or processes.identity_state(identity) != "alive":
            raise ValueError
        return values
    except (KeyError, ValueError, OSError, psutil.Error):
        raise RuntimeError("无法确认进程身份或模型鉴权环境，请先关闭其他窗口并从原启动终端停止服务") from None


@contextmanager
def drained(records: list[dict], timeout: float = 35.0) -> Iterator[dict[str, str]]:
    """Do not send the first stop until all serving instances confirm quiescence."""
    requests = {}
    transaction = lifecycle_gate.maintenance_transaction()
    try:
        for record in records:
            if record["status"] == "stopping":
                continue
            if record["status"] not in {"running", "degraded"}:
                raise RuntimeError("服务仍在启动或清理，请稍候重试")
            root = Path(record["stateDir"])
            token = {"runId": record["runId"], "token": transaction}
            state.write_json(root / "maintenance-request.json", token)
            requests[root] = token
        deadline = time.monotonic() + timeout
        pending = set(requests)
        while pending:
            for root in tuple(pending):
                answer = state.read_json(root / "maintenance-response.json")
                if not answer or not requests[root].items() <= answer.items():
                    continue
                if answer.get("status") == "failed":
                    reason = str(answer.get("error", ""))
                    category = next((word for word in ("日志", "采样", "统计", "网关") if word in reason), "在途任务")
                    raise RuntimeError(f"{category}排空失败，未停止服务。请检查运行日志后重试")
                if answer.get("status") == "ready":
                    pending.remove(root)
            if pending:
                if time.monotonic() >= deadline:
                    raise RuntimeError("等待在途任务完成超时，未停止服务。请稍候重试")
                time.sleep(0.1)
        yield {request["runId"]: transaction for request in requests.values()}
    finally:
        for root, request in requests.items():
            for name in ("maintenance-request.json", "maintenance-response.json"):
                path = root / name
                current = state.read_json(path)
                if current and request.items() <= current.items():
                    path.unlink(missing_ok=True)
