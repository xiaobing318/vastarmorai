"""Run native regression tests with isolated, automatically removed artifacts."""
from __future__ import annotations

from collections import Counter
import os
import signal
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def run_worker(command: list[str], env: dict[str, str]) -> int:
    """Keep pytest and its descendants under the same owner as their scratch directory."""
    from vastarmorai_service_manager import processes

    if env.get("GITHUB_ACTIONS") == "true":
        from scripts.converter_bundle import stage_converters

        # The earlier native probe has already populated the verified cache.
        # Its private directory is gone, so stage a fresh copy under this run's lease.
        tools = stage_converters(Path(env["TMPDIR"]) / "converters", offline=True)
        env["VASTARMORAI_TEST_CONVERTERS"] = str(tools)

    job = processes.WindowsJob()
    try:
        worker = processes.spawn_owned(
            command, name="pytest", cwd=ROOT, job=job, env=env,
            on_created=lambda _: None,
            on_output=lambda source, line: print(line, file=sys.stderr if source == "stderr" else sys.stdout, flush=True),
        )
        try:
            return worker.process.wait()
        except (KeyboardInterrupt, SystemExit):
            # Let pytest run fixture finalizers first, including detached service cleanup.
            processes.refresh_owned(worker.record)
            if os.name != "nt" and worker.process.poll() is None:
                worker.process.send_signal(signal.SIGINT)
                try:
                    worker.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
            raise
        finally:
            try:
                if os.name == "nt":
                    job.terminate()
                if not processes.terminate_owned(worker.record):
                    raise RuntimeError("Failed to stop a test process")
            finally:
                worker.join_output()
    finally:
        job.close()


def _workers(environment: dict[str, str], *, full: bool) -> int:
    """Parallelize full local Linux runs. Never recursively fan out nested test launchers."""
    value = environment.pop("VASTARMORAI_TEST_WORKERS", "auto" if sys.platform == "linux" else "1")
    if not full or any(environment.get(key, "").lower() in {"1", "true"} for key in ("CI", "GITHUB_ACTIONS")):
        return 1
    available = os.process_cpu_count() or 1
    if value == "auto":
        return min(8, max(1, available // 2))
    if len(value) != 1 or value not in "12345678":
        raise ValueError("VASTARMORAI_TEST_WORKERS must be auto or an integer from 1 to 8")
    return min(available, int(value))


def main(arguments: list[str] | None = None, *, full: bool = False) -> int:
    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("Run vastarmorai-dev --Setup with dev and build dependency groups first.", file=sys.stderr)
        return 1
    from scripts.temporary_workspace import prepare_test_profile, temporary_workspace

    environment = os.environ.copy()
    workers = _workers(environment, full=full)
    pool = ["--local-workers", str(workers)] if workers > 1 else []
    # Allow a fast, executable scratch volume without changing the project or nested test runs.
    alternate = environment.pop("VASTARMORAI_TEST_ROOT", "")
    build_root = Path(alternate) if alternate else ROOT / "build"
    if alternate and (not build_root.is_absolute() or not build_root.is_dir()):
        raise ValueError("VASTARMORAI_TEST_ROOT must be an existing absolute directory")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUTF8"] = "1"
    print(f"Tests use simulated services and temporary directories under {build_root}.", flush=True)
    with temporary_workspace(build_root, "verification-") as temporary:
        isolated = Path(temporary)
        for name in ("TEMP", "TMP", "TMPDIR"):
            environment[name] = temporary
        environment.pop("_VASTARMORAI_HOME_HANDOFF", None)
        environment.update(prepare_test_profile(isolated / "user"))
        environment["PYINSTALLER_CONFIG_DIR"] = str(isolated / "pyinstaller-cache")
        environment["UV_CACHE_DIR"] = str(isolated / "uv-cache")
        environment["UV_PROJECT_ENVIRONMENT"] = str(ROOT / ".venv")
        environment["UV_PYTHON_DOWNLOADS"] = "never"
        for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_XDIST_WORKER",
                    "PYTEST_XDIST_WORKER_COUNT", "PYTEST_XDIST_TESTRUNUID"):
            environment.pop(key, None)
        environment.pop("PYTHONPATH", None)
        result = run_worker(
            [str(python), "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--run-suite",
             *pool, *(sys.argv[1:] if arguments is None else arguments), "--basetemp", str(isolated / "pytest")],
            env=environment,
        )
    return 130 if result in (-2, 130) else int(bool(result))


class ParallelTests:
    """Verify the controller received each collected test once, including setup skips."""

    def __init__(self, workers: int):
        self.workers = workers
        self.collections = 0
        self.ids = ()
        self.match = True
        self.setup = Counter()
        self.outcome = Counter()
        self.teardown = Counter()

    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collections += 1
        if self.collections == 1:
            self.ids = tuple(ids)
        elif self.ids != tuple(ids):
            self.match = False

    def pytest_runtest_logreport(self, report):
        if report.when == "setup":
            self.setup[report.nodeid] += 1
            if report.skipped:
                self.outcome[report.nodeid] += 1
        elif report.when == "call":
            self.outcome[report.nodeid] += 1
        elif report.when == "teardown":
            self.teardown[report.nodeid] += 1

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus or session.exitstatus:
            return  # Preserve collection failures, worker crashes and interruption status.
        expected = Counter(self.ids)
        if not expected or not self.match or self.collections != self.workers or len(expected) != len(self.ids):
            print("Parallel workers did not collect the same unique test ids", file=sys.stderr)
            session.exitstatus = 1
        for phase, received in (("setup", self.setup), ("outcome", self.outcome), ("teardown", self.teardown)):
            if received != expected:
                print(f"Parallel {phase} mismatch. Missing {list(expected - received)[:5]}, "
                      f"unexpected or repeated {list(received - expected)[:5]}", file=sys.stderr)
                session.exitstatus = 1
        if not session.exitstatus:
            print(f"\nVerified {len(expected)} unique tests across {self.workers} workers.", flush=True)


def expected_skip(nodeid: str, reason: str, *, windows: bool) -> bool:
    if not windows:
        return reason.startswith((
            "Requires native Windows PowerShell", "Tests Windows ", "Win32 extended-length",
            "Windows shared-file", "Tests the non-Linux platform guard",
        ))
    if reason == "Linux procfs per-process connections":
        return nodeid == ("tests/test_analytics_sampler.py::"
                          "test_owned_root_socket_checks_both_endpoints_without_walking_other_processes")
    # File links and case-sensitive paths depend on the Windows runner's privileges.
    if reason.startswith((
        "Requires native Linux", "Requires POSIX", "Requires native POSIX", "Exercises the POSIX",
        "POSIX rejects", "Native Linux release", "Release job runs on Ubuntu", "Creating Windows file symlinks",
        "Creating symlinks is", "Symlink creation", "Windows symlink creation", "Requires a case-sensitive",
    )):
        return True
    # Only these suites exercise the Linux package, process or device interfaces.
    # Keep an unexpected skip elsewhere visible, even with the same reason.
    return reason in {
        "tests/test_isolated_settings.py": ("Directory links unavailable",),
        "tests/test_knowledge_live.py": ("Linux calibration workspace",),
        "tests/test_materials_installed_isolation.py": ("Requires SIGKILL", "No directory symlink support"),
        "tests/test_materials_rebuild.py": ("Linux DEB acceptance",),
        "tests/test_materials_resources.py": ("Linux package workload",),
        "tests/test_preview_upgrade.py": ("Linux DEB rehearsal",),
        "tests/test_reset_test_materials.py": ("DEB-only maintenance",),
        "tests/test_upgrade_download.py": ("Native Linux Zstandard rehearsal",),
        "tests/test_upgrade_recovery.py": ("Linux DEB rehearsal",),
        "tests/test_vision_calibrate.py": ("POSIX permissions only",),
        "tests/test_vision_calibration.py": (
            "Linux-only isolation and calibration", "Linux-only file ownership checks", "Linux-only DEB calibration",
        ),
        "tests/test_vision_resources.py": ("The isolated HIP probe is Linux only",),
    }.get(nodeid.partition("::")[0], ())


class RequiredTests:
    """In Actions, fail on a missing prerequisite or a new unexplained skip."""

    def __init__(self):
        self.skipped = []
        self.required = {
            "tests/test_customer_stack.py::test_customer_tool_loop",
            "tests/test_conversion_sandbox.py::test_real_process_can_only_read_staged_data_and_cannot_connect[False]",
            "tests/test_conversion_sandbox.py::test_real_startup_refuses_an_incomplete_sandbox",
            "tests/test_conversion_sandbox.py::test_real_limits_cancellation_and_cleanup",
            "tests/test_conversion_sandbox.py::test_packaged_ffprobe_and_ffmpeg",
            "tests/test_conversion_sandbox.py::test_packaged_impress_renders_bilingual_pptx_and_picture",
            "tests/test_conversion_sandbox.py::test_packaged_impress_omits_hidden_slides_and_notes",
            "tests/test_conversion_sandbox.py::test_packaged_media_inputs_match_their_visible_sources",
            "tests/test_gateway_model.py::test_default_limits_and_opt_in_relay",
            "tests/test_lifecycle.py::test_upgrade_requires_password_rotation_and_gateway_settings_wait_for_restart",
            "tests/test_session_large_record.py::test_large_saved_and_original_attachments_and_export[97-MiB]",
            "tests/test_lifecycle.py::test_detached_lifecycle_keeps_argv_and_logs",
            "tests/test_dev_commands.py::test_native_service_arguments_and_callers_directory",
            "tests/test_package_validation.py::test_verification_uses_private_snapshot_and_cleans_up",
            "tests/test_build_config_powershell.py::test_powershell_help_needs_no_configuration_or_python"
            if os.name == "nt" else "tests/test_build_config_shell.py::test_help_is_readonly_from_another_directory",
        }
        if os.name == "nt":
            self.required.add(
                "tests/test_conversion_sandbox.py::test_real_process_can_only_read_staged_data_and_cannot_connect[True]"
            )
        self.suites = {"tests", "src/vastarmorai-mcp-materials/tests", "src/vastarmorai-mcp-websearch/tests"}

    def pytest_collection_finish(self, session):
        import pytest

        # pytest exports the active node id through PYTEST_CURRENT_TEST.
        # Catch oversized parametrizations before Windows setup or error rendering.
        for item in session.items:
            size = len((item.nodeid + " (teardown)").encode("utf-16-le", "surrogatepass")) // 2
            if size >= 32767:
                case = item.nodeid.partition("[")[0][:160]
                raise pytest.UsageError(f"Use a short pytest id for {case} ({size} UTF-16 units)")
        collected = {item.nodeid for item in session.items}
        missing = self.required - collected
        for suite in self.suites:
            if not any(node.startswith(suite + "/") for node in collected):
                missing.add(suite)
        if missing:
            raise pytest.UsageError("Missing required CI tests: " + ", ".join(sorted(missing)))

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.required.discard(report.nodeid)
            for suite in self.suites.copy():
                if report.nodeid.startswith(suite + "/"):
                    self.suites.remove(suite)
        if not report.skipped:
            return
        reason = str(report.longrepr[2]).removeprefix("Skipped: ")
        if not expected_skip(report.nodeid, reason, windows=os.name == "nt"):
            self.skipped.append(f"{report.nodeid} ({reason})")

    def pytest_sessionfinish(self, session, exitstatus):
        if self.required or self.suites:
            print("Required tests did not pass", *sorted(self.required | self.suites), sep="\n", file=sys.stderr)
            session.exitstatus = 1
        if self.skipped:
            print("Required tests skipped", *self.skipped, sep="\n", file=sys.stderr)
            session.exitstatus = 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--run-suite"]:
        import pytest

        plugins = [RequiredTests()] if os.environ.get("GITHUB_ACTIONS") == "true" else []
        options = ["--tb=short", "--durations=20"] if plugins else []
        args = sys.argv[2:]
        if args[:1] == ["--local-workers"]:
            import importlib.util

            if not all(importlib.util.find_spec(name) for name in ("xdist", "execnet")):
                sys.exit("Run vastarmorai-dev --Setup to install pytest-xdist and execnet "
                         "or set VASTARMORAI_TEST_WORKERS=1.")
            # On Windows the lifecycle fixture builds a frozen executable once per worker.
            strategy = "loadfile" if os.name == "nt" else "worksteal"
            plugins.append(ParallelTests(int(args[1])))
            options += ["-n", args[1], "--dist", strategy, "--max-worker-restart=0"]
            args = args[2:]
        raise SystemExit(pytest.main([*options, *args], plugins=plugins))
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    raise SystemExit(main())
