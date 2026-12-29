"""Run a browser driver against isolated, real admin and chat servers with a gated test model.

Use the project Python after building both UIs. Pass the browser command after --.
The four QA_* values are passed to it as environment variables. The model's
/__qa/state and /__qa/emit routes let that driver release individual SSE frames.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chrome import chrome_workspace
from scripts.temporary_workspace import temporary_workspace
from tests.frozen_smoke import (
    PROJECT, build_fake_llama, cleanup_stack, deployment_ports, isolated_launcher, profile_environment,
    profile_config, remember_runtime, write_json,
)
from vastarmorai_service_manager import processes, state


def configure(config: Path) -> dict[str, str]:
    root = config.parent
    build_fake_llama(root, Path(__file__).with_name("fake-live-session-model.py"))
    (root / "models").mkdir()
    (root / "models.ini").write_text("[live-qa]\nctx-size = 8192\n", encoding="utf-8")
    chat, admin, model = deployment_ports(3)
    raw = json.loads(config.read_text(encoding="utf-8"))
    raw["publicUrl"] = f"http://127.0.0.1:{chat}/"
    raw["mcpServers"] = [service for service in raw["mcpServers"] if service["type"] == "materials"]
    (root / "materials" / "Products").mkdir(parents=True)
    raw["mcpServers"][0]["enabled"] = False
    raw["mcpServers"][0]["settings"]["root"] = "./materials"
    raw["gateway"]["port"] = chat
    raw["admin"]["port"] = admin
    raw["llamaServer"].update(installDirectory="./llama.cpp-bin", modelsRoot="./models",
                              modelsPreset="./models.ini", preferredPort=model, arguments=[])
    raw["startup"].update(llamaPortSearchLimit=1, pollIntervalMilliseconds=50)
    write_json(config, raw)
    return {
        "QA_CHAT_URL": f"http://127.0.0.1:{chat}", "QA_ADMIN_URL": f"http://127.0.0.1:{admin}",
        "QA_MODEL_URL": f"http://127.0.0.1:{model}",
        "QA_ARCHIVE_DB": str(state.data_dir(config, base=root.parent / "data") / "sessions.sqlite3"),
    }


def run_driver(command: list[str], environment: dict[str, str], timeout: float) -> int:
    """Own the driver tree so a timeout cannot leave a detached browser running."""
    job = processes.WindowsJob()
    try:
        driver = processes.spawn_owned(
            command, name="live-test-driver", cwd=Path.cwd(), job=job, env=environment,
            on_created=lambda _: None, on_output=lambda stream, line: print(line, flush=True),
        )
        try:
            return driver.process.wait(timeout=timeout)
        finally:
            try:
                if os.name == "nt":
                    job.terminate()
                if not processes.terminate_owned(driver.record):
                    raise RuntimeError("Failed to stop the test driver and its children")
            finally:
                driver.join_output()
    finally:
        job.close()


def run(root: Path, browser: list[str], ready: Path | None, until: Path | None, timeout: float,
        executable: Path | None) -> int:
    environment = dict(os.environ, **profile_environment(root / "user"))
    environment.pop("_VASTARMORAI_HOME_HANDOFF", None)
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", VASTARMORAI_HOME=str(root / "home"),
                       UV_CACHE_DIR=str(root / "uv-cache"), TEMP=str(root), TMP=str(root), TMPDIR=str(root))
    quiet = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    if executable:
        executable = executable.resolve(strict=True)
        if executable.name != ("vastarmorai-cli.exe" if os.name == "nt" else "vastarmorai-cli"):
            raise ValueError("Expected the native vastarmorai-cli executable")
        prefix = [str(isolated_launcher(executable.parent, root))]
    else:
        prefix = [sys.executable, "-B", "-m", "vastarmorai_service_manager"]

    def launcher(*args: str) -> str:
        result = subprocess.run([*prefix, *args], cwd=root, env=environment,
                                text=True, encoding="utf-8",
                                capture_output=True, timeout=180, creationflags=quiet)
        if result.returncode:
            raise RuntimeError(f"{args[0]} failed: {result.stdout}{result.stderr}")
        return result.stdout

    launcher("--Initialize")
    config = profile_config(environment)
    urls = configure(config)
    tracked = {}
    ready_stat = None
    try:
        launcher("--Start", "--Detach")
        current = json.loads(launcher("--Status", "--Json"))
        if current["status"] != "running":
            raise RuntimeError("Isolated live test stack did not become ready")
        remember_runtime(current, tracked)
        if ready:
            with ready.open("x", encoding="utf-8") as stream:
                ready_stat = os.fstat(stream.fileno())
                json.dump({**urls, "runId": current["runId"]}, stream)
        if browser:
            # The deployment tree can exceed Chrome's socket path limit. Keep the private
            # HOME and let the parent reap the driver before releasing its short directory.
            with chrome_workspace() as work:
                for name in ("TMPDIR", "TEMP", "TMP", "VASTARMORAI_BROWSER_TMPDIR"):
                    environment[name] = work[name]
                return run_driver(browser, {**environment, **urls}, timeout)
        assert until is not None
        deadline = time.monotonic() + timeout
        while not until.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("End-of-test signal did not arrive")
            time.sleep(.1)
        return 0
    finally:
        try:
            cleanup_stack(config, tracked, lambda run_id: launcher("--Stop", "--RunId", run_id))
        finally:
            if ready and ready_stat is not None and ready.exists() and os.path.samestat(ready.lstat(), ready_stat):
                ready.unlink()
        for url in (urls["QA_CHAT_URL"], urls["QA_ADMIN_URL"], urls["QA_MODEL_URL"]):
            with socket.socket() as probe:
                probe.settimeout(.5)
                if probe.connect_ex(("127.0.0.1", int(url.rsplit(":", 1)[1]))) == 0:
                    raise RuntimeError(f"Port is still accepting connections after stop: {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Parent directory for the private throwaway deployment")
    parser.add_argument("--ready", type=Path, help="Write temporary server URLs to this file when ready")
    parser.add_argument("--until", type=Path, help="With no browser command, wait for this file before stopping")
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--launcher", type=Path, help="Test a frozen launcher instead of the source checkout")
    parser.add_argument("browser", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.browser[1:] if args.browser[:1] == ["--"] else args.browser
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if not command and not (args.ready and args.until):
        parser.error("provide a browser command after --, or both --ready and --until")
    if args.work and not args.work.is_dir():
        parser.error("--work must point to an existing directory")
    with temporary_workspace(args.work or PROJECT / "build", "live-session-") as temporary:
        return run(Path(temporary), command, args.ready, args.until, args.timeout, args.launcher)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
