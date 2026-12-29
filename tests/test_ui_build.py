"""Exercise the two-app publisher against isolated simulated builds."""

import json
import os
import shutil
import signal
import time
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import ui_build
from scripts.chrome import Chrome
from vastarmorai_service_manager.ui_assets import ui_read_lock, ui_write_lock


def compile_stub(root, stage, name, inputs, skip_browser):
    output = stage / name
    output.mkdir()
    (output / "index.html").write_text(inputs, encoding="ascii")
    if name == "chat":
        (output / "llama.cpp-LICENSE.txt").write_text("license", encoding="ascii")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "临时 checkout"
    for app in ("admin", "chat"):
        folder = root / "ui" / app
        folder.mkdir(parents=True)
        (folder / "test.ts").write_bytes(b"test")
    (root / "ui/admin/tests").mkdir()
    (root / "ui/admin/tests/browser-path.ts").write_bytes(b"browser")
    (root / "scripts").mkdir()
    (root / "scripts/build-chat-ui.py").touch()
    shutil.copyfile(Path(ui_build.__file__).with_name("chrome.py"), root / "scripts/chrome.py")
    monkeypatch.setattr(ui_build, "find_chrome", lambda: Chrome(root / "chrome", "Google Chrome 159.0.0.0"))
    for key in ("CI", "GITHUB_ACTIONS", "CHROME_BIN"):
        monkeypatch.delenv(key, raising=False)
    calls = []

    def compile_ui(*args):
        calls.append(args[2])
        compile_stub(*args)

    monkeypatch.setattr(ui_build, "_compile", compile_ui)
    monkeypatch.setattr(ui_build.shutil, "which", lambda name: name)
    monkeypatch.setattr(ui_build, "_run_ui", lambda cmd, **kwargs: b"v24")
    ui_build.build_frontends(root, skip_browser=True)
    assert calls == ["admin", "chat"]
    calls.clear()
    yield root, calls
    store = root / ".build-tools/ui"
    assert not (store / "pending.json").exists()
    assert not list(store.glob("stage-*"))


def test_cached_build_validates_each_side_and_test_mode(checkout, monkeypatch):
    root, calls = checkout
    ui_build.validate_frontends(root)
    with ui_read_lock(root):
        ui_build.build_frontends(root, True)
    assert not calls
    (root / "ui/chat/test.ts").write_bytes(b"new tests")
    with pytest.raises(ValueError, match="Stale chat"):
        ui_build.validate_frontends(root)
    ui_build.build_frontends(root, True)
    assert calls == ["chat"]
    (root / "ui/admin/dist/index.html").write_bytes(b"corrupt")
    ui_build.build_frontends(root, True)
    assert calls == ["chat", "admin"]
    (root / "ui/chat/dist/llama.cpp-LICENSE.txt").unlink()
    ui_build.build_frontends(root, True)
    assert calls == ["chat", "admin", "chat"]
    calls.clear()
    monkeypatch.setenv("CI", "true")
    with pytest.raises(ValueError, match="CI"):
        ui_build.validate_frontends(root)
    with pytest.raises(ValueError, match="CI"):
        ui_build.build_frontends(root, True)
    ui_build.build_frontends(root, False)
    assert calls == ["admin", "chat"]
    ui_build.validate_frontends(root)


@pytest.mark.parametrize("skip", [True, False])
def test_shared_browser_helper_invalidates_both_apps(checkout, skip):
    root, calls = checkout
    ui_build.build_frontends(root, skip)
    calls.clear()
    before = ui_build._inputs(root, skip)
    (root / "ui/admin/tests/browser-path.ts").write_bytes(b"updated browser")
    after = ui_build._inputs(root, skip)
    assert all(before[name] != after[name] for name in ("admin", "chat"))
    ui_build.build_frontends(root, skip)
    assert calls == ["admin", "chat"]
    calls.clear()
    ui_build.build_frontends(root, skip)
    assert not calls
    (root / "ui/admin/test.ts").write_bytes(b"admin only")
    ui_build.build_frontends(root, skip)
    assert calls == ["admin"]


def test_browser_version_and_resolver_invalidate_cached_tests(checkout, monkeypatch):
    root, calls = checkout
    ui_build.build_frontends(root, False)
    calls.clear()
    monkeypatch.setattr(ui_build, "find_chrome", lambda: Chrome(root / "chrome", "Google Chrome 160.0.0.0"))
    with pytest.raises(ValueError, match="Stale"):
        ui_build.validate_frontends(root)
    ui_build.build_frontends(root, False)
    assert calls == ["admin", "chat"]
    calls.clear()
    (root / "scripts/chrome.py").write_text("updated browser validation")
    ui_build.build_frontends(root, False)
    assert calls == ["admin", "chat"]


@pytest.mark.parametrize("bad_metadata", [b"truncated", b"[]", b'{"batch":false}'])
def test_corrupt_stamp_invalidates_both_sides(checkout, bad_metadata):
    root, calls = checkout
    (root / ".build-tools/ui/batch.json").write_bytes(bad_metadata)
    ui_build.build_frontends(root, True)
    assert calls == ["admin", "chat"]
    ui_build.validate_frontends(root)


def test_occupied_resources_cannot_switch(checkout):
    root, _ = checkout
    index = root / "ui/chat/dist/index.html"
    original = index.read_bytes()
    with ui_read_lock(root) as old:
        (root / "ui/chat/test.ts").write_bytes(b"new chat")
        with pytest.raises(ValueError):
            ui_build.build_frontends(root, True)
        assert index.read_bytes() == original
        with ui_read_lock(root) as live:
            assert live == old
    ui_build.build_frontends(root, True)
    assert index.read_bytes() != original
    ui_build.validate_frontends(root)


@pytest.mark.parametrize("failure", ["compilation", "second", "marker"])
def test_partial_publication_rolls_back_both_apps(checkout, monkeypatch, failure):
    root, _ = checkout
    with ui_read_lock(root) as before:
        pass
    replace = os.replace

    def failing_replace(source, destination):
        if ((failure == "second" and source.name == "chat" and destination.name == "dist")
                or (failure == "marker" and destination.name == "batch.json")):
            raise OSError("injected")
        replace(source, destination)

    def failing_compile(*args):
        if args[2] == "chat":
            raise OSError("injected")
        compile_stub(*args)

    if failure == "compilation":
        monkeypatch.setattr(ui_build, "_compile", failing_compile)
    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="injected"):
        ui_build.build_frontends(root)
    with ui_read_lock(root) as after:
        assert after == before


def test_unexpected_termination_before_commit_recovers_previous_pair(checkout):
    root, calls = checkout
    # Hard-exit after the second directory has switched, before the completion marker.
    program = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts import ui_build
from tests.test_ui_build import compile_stub
ui_build._inputs = lambda root, skip: {'admin': 'a'*64, 'chat': 'b'*64}
ui_build._compile = compile_stub
write = ui_build._write
def crash(path, value, stage):
    if path.name == 'batch.json':
        os._exit(77)
    write(path, value, stage)
ui_build._write = crash
ui_build.build_frontends(Path(sys.argv[2]))
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", program, str(Path(__file__).resolve().parents[1]),
                             str(root)], timeout=25)
    assert result.returncode == 77
    with pytest.raises(ValueError):
        with ui_read_lock(root):
            pytest.fail("Incomplete batch was readable")

    store = root / ".build-tools/ui"
    journal = json.loads((store / "pending.json").read_text(encoding="utf-8"))
    backup = store / f"stage-{journal['batch']}" / "old-chat/index.html"
    original = backup.read_bytes()
    backup.write_bytes(b"damaged backup")
    with pytest.raises(ValueError, match="Cannot safely restore"):
        ui_build.build_frontends(root, True)
    assert backup.read_bytes() == b"damaged backup"
    backup.write_bytes(original)
    ui_build.build_frontends(root, True)
    assert not calls
    ui_build.validate_frontends(root)


def test_recovery_rejects_unowned_or_traversing_stage(checkout):
    root, _ = checkout
    store = root / ".build-tools/ui"
    journal = store / "pending.json"
    journal.write_text('{"batch":"../../anything"}', encoding="ascii")
    try:
        with pytest.raises(ValueError, match="transaction identifier"):
            ui_build.build_frontends(root, True)
        assert journal.is_file()
    finally:
        journal.unlink()


def test_switching_blocks_readers(checkout):
    root, _ = checkout
    with ui_write_lock(root), pytest.raises(ValueError):
        ui_build.validate_frontends(root)


def test_missing_lock_is_only_recreated_by_build(checkout):
    root, calls = checkout
    lock = root / ".build-tools/locks/ui.lock"
    lock.unlink()
    with pytest.raises(ValueError, match="--BuildUi"):
        ui_build.validate_frontends(root)
    assert not lock.exists()
    ui_build.build_frontends(root, True)
    assert not calls and lock.is_file()
    ui_build.validate_frontends(root)


def test_terminal_batch_is_reused_after_interruption_at_journal_cleanup(checkout, monkeypatch):
    root, calls = checkout
    pending = root / ".build-tools/ui/pending.json"
    unlink = Path.unlink

    def refuse_cleanup(path, *args, **kwargs):
        if path == pending:
            raise PermissionError("injected")
        unlink(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", refuse_cleanup)
        with pytest.raises(PermissionError, match="injected"):
            ui_build.build_frontends(root)
    assert pending.exists()
    ui_build.validate_frontends(root)
    calls.clear()
    ui_build.build_frontends(root)
    assert not calls and not pending.exists()


def test_orphaned_staging_directory_is_only_removed_with_valid_ownership(checkout):
    root, _ = checkout
    store = root / ".build-tools/ui"
    stale = store / ("stage-" + "1" * 32)
    stale.mkdir()
    (stale / ".owner").write_text("1" * 32, encoding="ascii")
    other = store / ("stage-" + "2" * 32)
    other.mkdir()
    try:
        ui_build.build_frontends(root, True)
        assert not stale.exists() and other.is_dir()
    finally:
        other.rmdir()


def test_verified_stamp_can_be_used_under_existing_read_lease(checkout, monkeypatch):
    root, _ = checkout
    with ui_read_lock(root) as stamp:
        monkeypatch.setattr(ui_build, "ui_read_lock", lambda _: pytest.fail("unexpected second UI lease"))
        ui_build.validate_frontends(root, stamp)
        (root / "ui/admin/test.ts").write_bytes(b"unverified changes")
        with pytest.raises(ValueError, match="Stale admin"):
            ui_build.validate_frontends(root, stamp)


@pytest.mark.parametrize("skip", [True, False])
def test_dispatch_browser_mode_to_each_ui(tmp_path, monkeypatch, skip):
    commands = []
    workspaces = []

    def simulate_build(command, **kwargs):
        commands.append(command)
        if (env := kwargs.get("env")) and "VASTARMORAI_BROWSER_TMPDIR" in env and not skip:
            work = Path(env["VASTARMORAI_BROWSER_TMPDIR"])
            assert work.is_dir() and work == Path(env["TMPDIR"])
            workspaces.append(work)
        if command[1:] == ["run", "build"]:
            (kwargs["cwd"] / "dist").mkdir()

    source = tmp_path / "ui/admin"
    source.mkdir(parents=True)
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(ui_build, "_run_ui", simulate_build)
    monkeypatch.setattr(ui_build.shutil, "which", lambda name: name)
    ui_build._compile(tmp_path, stage, "chat", "a" * 64, skip)
    assert ("--SkipBrowser" in commands[0]) == skip
    ui_build._compile(tmp_path, stage, "admin", "b" * 64, skip)
    assert ["run", "test:unit" if skip else "test"] in [command[1:] for command in commands]
    assert len(set(workspaces)) == (0 if skip else 2)
    assert all(not work.exists() for work in workspaces)


def test_browser_profiles_cleaned_on_interrupt(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_BROWSER_TMPDIR", str(tmp_path))
    sentinel = tmp_path / "keep"
    sentinel.touch()

    def interrupt(command, *, env, cwd):
        work = Path(env["VASTARMORAI_BROWSER_TMPDIR"])
        assert work.parent == tmp_path and work != tmp_path
        (work / "unfinished-profile").mkdir()
        raise KeyboardInterrupt

    monkeypatch.setattr(ui_build, "_run_ui", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ui_build._run_with_browser(["node"])
    assert list(tmp_path.iterdir()) == [sentinel]
    assert os.environ["VASTARMORAI_BROWSER_TMPDIR"] == str(tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="Requires native POSIX signals")
@pytest.mark.parametrize("operation,side,interrupt", [
    ("--Dev", "admin", signal.SIGINT), ("--Dev", "chat", signal.SIGTERM),
    ("--BuildUi", "admin", signal.SIGTERM), ("--BuildUi", "chat", signal.SIGINT),
    ("--Build", "chat", signal.SIGINT), ("--Build", "admin", signal.SIGTERM),
])
def test_interrupt_ui_entry_stops_npm_tree_before_cleanup(checkout, operation, side, interrupt):
    import fcntl

    import psutil

    root, _ = checkout
    project = Path(__file__).resolve().parents[1]
    for name in ("vastarmorai-dev.sh", "scripts/__init__.py", "scripts/dev-commands.py",
                 "scripts/process_lock.py", "scripts/dev-options.txt", "scripts/ui_build.py"):
        shutil.copyfile(project / name, root / name)
    scripts = root / "scripts"
    args = [operation, "--SkipBrowser"]
    if operation == "--Build":
        # Reach the nested prepared builder with a minimal deployment template and no sync.
        args.append("--SkipSync")
        for path in ("pyproject.toml", "scripts/build-installer.py", "scripts/private_files.py", "vastarmorai.schema.json",
                     "configure/SmartXH.ini", "configure/embeddinggemma-2.ini", "configure/websearch-references.json",
                     "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.schema.json",
                     "src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.schema.json"):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(project / path, root / path)
        config = json.loads((project / "vastarmorai.json").read_bytes())
        config["mcpServers"] = [server for server in config["mcpServers"] if server["type"] == "websearch"]
        (root / "vastarmorai.json").write_text(json.dumps(config))
    (scripts / "setup-dev-environment.sh").write_text('[[ "$1" == "--check" ]]\n')
    if side == "admin":
        (root / "ui/admin/test.ts").write_text("force rebuild")
    else:
        (scripts / "build-chat-ui.py").write_text(
            "import subprocess\nsubprocess.run(['npm', 'ci'], pass_fds=(9,), check=True)\n")
    tools = root / "tools"
    tools.mkdir()
    for name in ("node", "npm"):
        executable = tools / name
        executable.write_text(
            '#!/bin/sh\nif [ "$1" = "--version" ]; then echo v24; exit 0; fi\n'
            'exec "$TEST_PYTHON" -I -B "$TEST_ROOT/npm.py"\n')
        executable.chmod(0o755)
    (root / "npm.py").write_text(
        "import os, subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-I', '-B', os.environ['TEST_ROOT'] + '/writer.py'], pass_fds=(9,))\n"
        "time.sleep(90)\n")
    (root / "writer.py").write_text(
        "import os, pathlib, signal, time\n"
        "root = pathlib.Path(os.environ['TEST_ROOT'])\n"
        "assert os.path.samestat(os.fstat(9), (root / '.build-tools/locks/build.lock').stat())\n"
        "if os.environ.get('IGNORE_STOP'): signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "(root / 'pid').write_text(f'{os.getppid()} {os.getpid()} {os.getpgrp()}')\n"
        "time.sleep(90)\n")
    env = dict(os.environ, TEST_ROOT=str(root), TEST_PYTHON=sys.executable,
               PATH=str(tools) + os.pathsep + os.environ["PATH"],
               IGNORE_STOP="1" if operation == "--Dev" and side == "chat" else "")
    with ui_read_lock(root) as old:
        pass
    (root / ".venv").symlink_to(sys.prefix, target_is_directory=True)
    workers = []
    outer = subprocess.Popen(["bash", str(root / "vastarmorai-dev.sh"), *args],
                             env=env, cwd=root.parent)
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and outer.poll() is None:
            marker = root / "pid"
            if marker.is_file() and len(data := marker.read_text().split()) == 3:
                workers = [psutil.Process(pid) for pid in set(map(int, data))]
                break
            time.sleep(0.05)
        assert len(workers) == (3 if side == "chat" else 2)
        with (root / ".build-tools/locks/build.lock").open("rb") as handle:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            outer.send_signal(interrupt)
            assert outer.wait(timeout=15) == 128 + interrupt
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert all(not p.is_running() or p.status() == psutil.STATUS_ZOMBIE for p in workers)
        assert not list((root / "build").glob("build-session-*"))
        with ui_read_lock(root) as actual:
            assert actual == old
    finally:
        if outer.poll() is None:
            outer.terminate()
            outer.wait(timeout=15)
        for worker in workers:
            try:
                if worker.is_running() and worker.status() != psutil.STATUS_ZOMBIE:
                    worker.kill()
                    worker.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
        (root / ".venv").unlink()


@pytest.mark.skipif(os.name != "posix", reason="Requires native POSIX signals")
def test_failed_ui_tool_does_not_leave_background_process(tmp_path):
    import psutil

    program = (
        "import pathlib, subprocess, sys\n"
        "helper = subprocess.Popen([sys.executable, '-IB', '-c', 'import time; time.sleep(60)'])\n"
        "pathlib.Path('helper').write_text(str(helper.pid))\n"
        "sys.exit(19)\n"
    )
    marker = tmp_path / "helper"
    try:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            ui_build._run_ui([sys.executable, "-IB", "-c", program], cwd=tmp_path)
        assert caught.value.returncode == 19
        pid = int(marker.read_text())
        try:
            helper = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return
        assert helper.status() == psutil.STATUS_ZOMBIE
    finally:
        if marker.exists():
            try:
                helper = psutil.Process(int(marker.read_text()))
                if helper.status() != psutil.STATUS_ZOMBIE and helper.cmdline()[-1] == "import time; time.sleep(60)":
                    helper.kill()
                    helper.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
