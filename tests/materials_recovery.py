"""Linux-only fault probe for one disposable, positively identified embedding child."""
from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import signal
import time

import psutil

from tests.materials_latency import _events
from vastarmorai_service_manager import processes, state


def _stall(home: Path, runtime: dict) -> int | None:
    """Stop only an accepted connection in this runner's own temporary profile."""
    workspace = home.parents[1]
    marker = state.read_json(workspace / ".vastarmorai-test")
    service = runtime["processes"]["embedding"]
    pid, port = service["pid"], service["port"]
    supervisor = runtime["supervisor"]
    if (not marker or marker["path"] != str(workspace.resolve())
            or marker["process"]["pid"] != os.getpid() or not processes.is_alive(marker["process"])
            or Path(runtime["configPath"]) != home / "config/vastarmorai.json"
            or service["name"] != "embedding" or not service.get("ownershipToken")):
        raise ValueError("Refusing to stop an unowned process")
    fd = os.pidfd_open(pid)
    try:
        owner = psutil.Process(pid)
        if (not processes.is_alive(supervisor) or not processes.is_alive(service)
                or owner.ppid() != supervisor["pid"]
                or owner.environ().get("VASTARMORAI_PROCESS_TOKEN") != service["ownershipToken"]
                or processes.listener_ownership("127.0.0.1", port, service, expected_pid=pid) != "owned"):
            raise ValueError("Embedding process identity changed")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(c.laddr.port == port and c.status == psutil.CONN_ESTABLISHED
                   for c in owner.net_connections("tcp4")):
                started = time.monotonic_ns()
                try:
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                    time.sleep(2.2)
                finally:
                    with suppress(ProcessLookupError):
                        signal.pidfd_send_signal(fd, signal.SIGCONT)
                return started
        return None
    finally:
        os.close(fd)


def _verify(events: list[tuple[int, str, int | str]], pid: int, stopped: int) -> int | None:
    """A new inference after interruption requires a different, ready child."""
    interrupt = next((t for t, kind, _ in events if kind == "interrupted" and t >= stopped), None)
    if interrupt is None:
        print("NOT VERIFIED: no timeout observed in the controlled stall", flush=True)
        return None
    dispatched = max(t for t, kind, _ in events if kind == "dispatch" and t < interrupt)
    following = [(t, kind, child) for t, kind, child in events if t > interrupt
                 and kind in ("retired", "loading", "loaded", "dispatch")]
    assert [kind for _, kind, _ in following[:4]] == ["retired", "loading", "loaded", "dispatch"], following[:4]
    assert following[0][2] == pid and following[1][2] == following[2][2] != pid
    replacement = following[2][2]
    assert type(replacement) is int and replacement > 0
    elapsed = (interrupt - dispatched) / 1_000_000
    print(f"Embedding client interrupted after {elapsed:.3f} ms, retirement and restart (ns) {following[:4]}",
          flush=True)
    # A refused peer can fail immediately if the connection is still queued.
    # A timeout must interrupt the call before the 2.2 second stall ends.
    if not (dispatched <= stopped and stopped < interrupt < stopped + 2_200_000_000 and 1950 <= elapsed <= 2000):
        print("NOT VERIFIED: interrupted outside the in-flight timeout scenario", flush=True)
        return None
    return replacement


def probe_timeout(home: Path, runtime: dict) -> int | None:
    """Return only the PID verified by the retirement, loading and new dispatch sequence."""
    service = runtime["processes"]["embedding"]
    logs = home / "state/logs"
    stopped = _stall(home, runtime)
    if stopped is None:
        print("NOT VERIFIED: no live embedding request detected", flush=True)
        return None
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        events = _events(logs, run_id=runtime["runId"])
        if any(kind == "dispatch" and t > stopped + 2_200_000_000 for t, kind, _ in events):
            replacement = _verify(events, service["pid"], stopped)
            if not replacement:
                return None
            assert processes.identity_state(service) == "dead"
            assert processes.is_alive(runtime["processes"]["llama"]) and processes.is_alive(runtime["supervisor"])
            return replacement
        time.sleep(0.25)
    raise TimeoutError("No inference after the isolated embedding fault")
