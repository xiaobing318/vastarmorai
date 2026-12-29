"""Never let a direct pytest invocation access the operator's runtime profile."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading

import pytest

from scripts.temporary_workspace import prepare_test_profile, temporary_workspace


def pytest_configure(config: pytest.Config) -> None:
    """Give concurrent direct runs separate roots, including failed tests."""
    project = Path(__file__).resolve().parent
    root, prefix = project / "build", "verification-"
    if config.option.basetemp is not None:
        # pytest may remove and recreate its base on first use. Keep the profile outside.
        base = Path(config.option.basetemp).resolve()
        if (sys.argv[1:2] == ["--run-suite"] and Path(sys.argv[0]).resolve() == project / "scripts/run-python-tests.py"
                and base == Path(os.environ.get("TMPDIR", "")) / "pytest"
                and os.environ.get("VASTARMORAI_HOME") == str(base.parent / "user")):
            return  # The native runner owns the profile and its cleanup.
        if (hasattr(config, "workerinput") and base.parent == Path(os.environ.get("TMPDIR", "")) / "pytest"
                and os.environ.get("VASTARMORAI_HOME") == str(base.parent.parent / "user")):
            # xdist assigns each worker its own basetemp. Keep its profile and
            # temporary caches beside the pytest tree under the controller's lease.
            root, prefix = base.parent.parent, "worker-"
        elif root.resolve().is_relative_to(base):
            root = base.parent
        elif base.is_relative_to(root.resolve()):
            # Never consider a caller's verification-* directory for recovery.
            if "verification-" in base.relative_to(root.resolve()).parts[0]:
                prefix = "collection-"
    if os.name == "posix":
        # The spawn resource tracker lives until interpreter exit, after pytest
        # cleanup. Start it before installing this session's temporary paths so
        # real test descendants remain the only users of that workspace.
        from multiprocessing.resource_tracker import ensure_running

        ensure_running()
    stack = ExitStack()
    config.add_cleanup(stack.close)
    workspace = stack.enter_context(temporary_workspace(root, prefix))
    if config.option.basetemp is None:
        config.option.basetemp = str(Path(workspace) / "pytest")
    patch = stack.enter_context(pytest.MonkeyPatch.context())
    # pytest can already have cached the system temporary directory before collection.
    patch.setattr(tempfile, "tempdir", workspace)
    for name in ("TEMP", "TMP", "TMPDIR"):
        patch.setenv(name, workspace)
    for name, value in prepare_test_profile(Path(workspace) / "user").items():
        patch.setenv(name, value)
    patch.setenv("UV_CACHE_DIR", str(Path(workspace) / "uv-cache"))
    patch.setenv("PYINSTALLER_CONFIG_DIR", str(Path(workspace) / "pyinstaller-cache"))
    patch.delenv("_VASTARMORAI_HOME_HANDOFF", raising=False)
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        stack.callback(signal.signal, signal.SIGTERM, previous)


@pytest.fixture(autouse=True)
def isolated_application_home():
    with tempfile.TemporaryDirectory(prefix="vai-") as root, pytest.MonkeyPatch.context() as monkeypatch:
        for name, value in prepare_test_profile(Path(root)).items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("_VASTARMORAI_HOME_HANDOFF", raising=False)
        yield
