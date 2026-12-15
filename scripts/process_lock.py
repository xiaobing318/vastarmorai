"""Keep the bootstrap writer lock alive while native build children can still write."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time


def writer_options() -> dict:
    # The Linux wrapper locks this fixed descriptor before invoking any project code.
    # Never inherit an unrelated descriptor when a test invokes a helper directly.
    if os.name != "posix":
        return {}
    path = Path(__file__).resolve().parents[1] / ".build-tools/locks/build.lock"
    try:
        if os.path.samestat(os.fstat(9), path.stat()):
            return {"pass_fds": (9,)}
    except OSError:
        pass
    return {}


def stop_build_group(child: subprocess.Popen, *, grace: float = 15) -> None:
    """Reap only the private build group. The Windows worker owns an enclosing Job."""
    if os.name == "nt":
        child.terminate()
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
        return

    deadline = time.monotonic() + grace
    try:
        os.killpg(child.pid, signal.SIGINT)
        while time.monotonic() < deadline:
            child.poll()
            os.killpg(child.pid, 0)
            time.sleep(0.05)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)
