"""Fail closed if distributed collection or worker results lose or repeat a test."""
import importlib.util
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


_PATH = Path(__file__).resolve().parents[1] / "scripts/run-python-tests.py"
_RUNNER = runpy.run_path(str(_PATH))


@pytest.mark.parametrize(("requested", "cpus", "expected"), [
    ("1", 48, 1), ("8", 4, 4), ("auto", 48, 8), ("auto", 6, 3), ("auto", None, 1),
])
def test_parallelism_is_bounded_and_consumed_once(monkeypatch, requested, cpus, expected):
    monkeypatch.setattr("os.process_cpu_count", lambda: cpus)
    env = {"VASTARMORAI_TEST_WORKERS": requested}
    assert _RUNNER["_workers"](env, full=True) == expected
    assert not env


@pytest.mark.parametrize(("platform", "expected"), [("linux", 6), ("win32", 1), ("darwin", 1)])
def test_only_local_linux_full_runs_parallelize_by_default(monkeypatch, platform, expected):
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setattr("os.process_cpu_count", lambda: 12)
    assert _RUNNER["_workers"]({}, full=True) == expected
    assert _RUNNER["_workers"]({}, full=False) == 1
    assert _RUNNER["_workers"]({"CI": "true"}, full=True) == 1


@pytest.mark.parametrize("missing", ["xdist", "execnet"])
def test_missing_parallel_dependency_explains_setup_and_serial_fallback(monkeypatch, missing):
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == missing else original(name))
    monkeypatch.setattr(sys, "argv", [str(_PATH), "--run-suite", "--local-workers", "2"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit, match="--Setup.*pytest-xdist.*execnet.*VASTARMORAI_TEST_WORKERS=1"):
        runpy.run_path(str(_PATH), run_name="__main__")


@pytest.mark.parametrize("value", ["", "0", "9", "12", "-1", "1.5", "all"])
def test_parallelism_rejects_invalid_settings(value):
    with pytest.raises(ValueError, match="VASTARMORAI_TEST_WORKERS"):
        _RUNNER["_workers"]({"VASTARMORAI_TEST_WORKERS": value}, full=True)


@pytest.mark.parametrize("label", [None, "CI", "GITHUB_ACTIONS"])
def test_ci_and_targeted_commands_are_serial(label):
    env = {"VASTARMORAI_TEST_WORKERS": "8"}
    if label:
        env[label] = "true"
    assert _RUNNER["_workers"](env, full=bool(label)) == 1
    assert "VASTARMORAI_TEST_WORKERS" not in env


@pytest.mark.parametrize("problem", [
    "missing worker", "duplicate id", "collection order", "incomplete result", "repeated", "unexpected",
    "empty", "missing call", "earlier failure", "interrupted",
])
def test_parallel_check_requires_one_complete_set_and_preserves_errors(problem):
    check = _RUNNER["ParallelTests"](2)
    items = [] if problem == "empty" else ["one", "two"]
    if problem == "duplicate id":
        items.append("two")
    check.pytest_xdist_node_collection_finished(None, items)
    if problem != "missing worker":
        check.pytest_xdist_node_collection_finished(None, list(reversed(items)) if problem == "collection order" else items)
    for nodeid in items:
        for phase in ("setup", "call", "teardown"):
            if nodeid == "one" and phase == {"incomplete result": "teardown", "missing call": "call"}.get(problem):
                continue
            check.pytest_runtest_logreport(SimpleNamespace(when=phase, nodeid=nodeid, skipped=False))
    if problem in {"repeated", "unexpected"}:
        name = "one" if problem == "repeated" else "uncollected"
        check.pytest_runtest_logreport(SimpleNamespace(when="setup", nodeid=name, skipped=False))
    code = {"earlier failure": 3, "interrupted": 2}.get(problem, 0)
    session = SimpleNamespace(exitstatus=code)
    check.pytest_sessionfinish(session, code)
    assert session.exitstatus == (code or 1)
