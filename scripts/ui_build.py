"""Check, build and transactionally publish the two independent UI applications."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from scripts.process_lock import stop_build_group, writer_options
from vastarmorai_service_manager.ui_assets import directory_digest, ui_read_lock, ui_write_lock

APPS = ("admin", "chat")
GENERATED = {"dist", "node_modules", ".svelte-check", ".vite"}
DIGEST = re.compile("[0-9a-f]{64}")


def _plain(path: Path) -> Path:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Unexpected link in managed UI path: {path}")
    return path


def _raise_io_error(error: OSError) -> None:
    raise error


def _run_ui(command: list[str], *, cwd: Path | None = None, capture: bool = False,
            env: dict[str, str] | None = None) -> bytes:
    """Keep npm, the chat worker and their children in a private process group."""
    child = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE if capture else None,
        start_new_session=os.name == "posix", **writer_options(),
    )
    try:
        output, _ = child.communicate()
    except BaseException:
        # Finish cleanup before the enclosing package builder escalates its own stop.
        stop_build_group(child, grace=2)
        raise
    finally:
        if child.stdout is not None:
            child.stdout.close()
    if child.returncode:
        if os.name == "posix":
            # A failing tool may leave helpers writing into the staging tree.
            stop_build_group(child, grace=2)
        raise subprocess.CalledProcessError(child.returncode, command, output)
    return output or b""


def _run_with_browser(command: list[str], *, cwd: Path | None = None) -> None:
    # Node's test teardown may not run on interruption. Reap the group before releasing its profiles.
    parent = os.environ.get("VASTARMORAI_BROWSER_TMPDIR")
    if not parent and sys.platform == "linux":
        # The private directory adds 11 bytes to Chromium's 44-byte temporary root budget.
        roots = (tempfile.gettempdir(), os.environ.get("XDG_RUNTIME_DIR"), "/tmp")
        parent = next((p for p in roots if p and len(os.fsencode(os.path.abspath(p))) <= 33
                       and os.path.isdir(p) and os.access(p, os.W_OK | os.X_OK)), None)
    with tempfile.TemporaryDirectory(prefix="v-", dir=parent or None) as work:
        env = dict(os.environ, VASTARMORAI_BROWSER_TMPDIR=work, TMPDIR=work, TMP=work, TEMP=work)
        _run_ui(command, cwd=cwd, env=env)


def _inputs(root: Path, skip_browser: bool) -> dict[str, str]:
    ci = os.environ.get("GITHUB_ACTIONS") == "true"
    if skip_browser and (ci or os.environ.get("CI", "").lower() in {"1", "true"}):
        raise ValueError("CI must run the browser tests.")
    shared = hashlib.sha256(Path(__file__).read_bytes())
    shared.update(f"{sys.platform}/{platform.machine()}/{skip_browser}".encode())
    for name in ("node", "npm.cmd" if os.name == "nt" else "npm"):
        program = shutil.which(name)
        if not program:
            raise FileNotFoundError(f"Missing UI build prerequisite: {name}")
        shared.update(_run_ui([program, "--version"], capture=True).strip() + b"\0")
    if ci:
        # Never reuse an earlier workflow run's test results.
        shared.update(f"CI/{os.getenv('GITHUB_RUN_ID')}/{os.getenv('GITHUB_RUN_ATTEMPT')}".encode())

    def file_input(path: Path) -> bytes:
        relative = path.relative_to(root).as_posix().encode()
        return relative + b"\0" + hashlib.sha256(_plain(path).read_bytes()).digest()

    results = {}
    for name in APPS:
        digest = shared.copy()
        source = _plain(_plain(root / "ui") / name)
        if not source.is_dir():
            raise FileNotFoundError(source)
        for base, folders, files in source.walk(on_error=_raise_io_error):
            folders[:] = sorted(set(folders) - GENERATED)
            for filename in sorted(files):
                digest.update(file_input(base / filename))
        if name == "chat":
            digest.update(file_input(root / "ui/admin/tests/browser-path.ts"))
            digest.update((root / "scripts/build-chat-ui.py").read_bytes())
            if ci:
                for relative in ("scripts/check-doc-diagrams.mjs", "README.md", "docs/development.md",
                                 "docs/materials-sync.md"):
                    digest.update(hashlib.sha256((root / relative).read_bytes()).digest())
        results[name] = digest.hexdigest()
    return results


def _compile(root: Path, stage: Path, name: str, inputs: str, skip_browser: bool) -> None:
    destination = stage / name
    if name == "chat":
        run = _run_ui if skip_browser else _run_with_browser
        run([sys.executable, "-I", "-B", str(root / "scripts/build-chat-ui.py"),
             "--Stage", str(destination), "--Inputs", inputs, *(["--SkipBrowser"] if skip_browser else [])])
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise FileNotFoundError("npm is required to build the management UI.")
    # npm ci replaces node_modules. Keep it isolated from any developer's checkout.
    with tempfile.TemporaryDirectory(dir=stage, prefix="admin-") as temporary:
        checkout = Path(temporary) / "app"
        shutil.copytree(root / "ui/admin", checkout, ignore=shutil.ignore_patterns(*GENERATED))
        _run_ui([npm, "ci", "--prefer-offline", "--no-audit", "--no-fund"], cwd=checkout)
        _run_ui([npm, "run", "check"], cwd=checkout)
        if skip_browser:
            _run_ui([npm, "run", "test:unit"], cwd=checkout)
        else:
            _run_with_browser([npm, "run", "test"], cwd=checkout)
        _run_ui([npm, "run", "build"], cwd=checkout)
        os.replace(checkout / "dist", destination)


def _output(root: Path, name: str) -> Path:
    return _plain(_plain(_plain(root / "ui") / name) / "dist")


def _complete(path: Path, name: str) -> bool:
    return (path / "index.html").is_file() and (name != "chat" or (path / "llama.cpp-LICENSE.txt").is_file())


def _read(path: Path) -> dict:
    value = json.loads(_plain(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Invalid UI record: {path}")
    return value


def _completion(store: Path) -> dict:
    path = _plain(store / "batch.json")
    try:
        stamp = _read(path)
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(stamp.get("batch"), str) or not re.fullmatch("[0-9a-f]{32}", stamp["batch"]):
        return {}
    return stamp


def _write(path: Path, value: dict, stage: Path) -> None:
    staged = stage / path.name
    staged.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staged, _plain(path))


def _owned_stage(store: Path, batch: str) -> Path:
    if not isinstance(batch, str) or not re.fullmatch("[0-9a-f]{32}", batch):
        raise ValueError("Invalid UI transaction identifier")
    stage = _plain(store / f"stage-{batch}")
    if _plain(stage / ".owner").read_text(encoding="ascii") != batch:
        raise ValueError("Unrecognized UI staging directory")
    return stage


def _recover(root: Path, store: Path) -> None:
    """Under exclusive UI lock, roll back a partial switch, or finish a committed one."""
    journal = store / "pending.json"
    pending = _read(journal)
    batch = pending.get("batch")
    stage = _owned_stage(store, batch)
    previous, outputs = pending.get("previous"), pending.get("outputs")
    if (not isinstance(previous, dict) or not isinstance(outputs, dict)
            or not outputs or outputs.keys() != previous.keys() or not outputs.keys() <= set(APPS)):
        raise ValueError("Invalid UI transaction members")
    current = _completion(store)
    committed = current.get("batch") == batch
    # Inspect every backup before making any changes. Never take paths from the journal.
    restore = []
    for name, digest in outputs.items():
        old = previous[name]
        if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
                or old is not None and (not isinstance(old, str) or not DIGEST.fullmatch(old))):
            raise ValueError("Invalid UI transaction digest")
        dest = _output(root, name)
        backup = _plain(stage / f"old-{name}")
        actual = directory_digest(dest) if dest.is_dir() else None
        if committed:
            entry = current.get(name)
            if not isinstance(entry, dict) or actual != digest or entry.get("output") != digest:
                raise ValueError(f"Inconsistent committed {name} assets")
            continue
        if old is not None and not backup.exists() and actual == old:
            continue  # This member has not moved, or rollback already restored it.
        if ((old is None and backup.exists()) or
                (old is not None and (not backup.is_dir() or directory_digest(backup) != old))
                or actual not in {None, digest}):
            raise ValueError(f"Cannot safely restore {name} assets. Inspect {stage}")
        restore.append((dest, backup, stage / f"discard-{name}"))
    for dest, backup, discard in restore:
        if dest.is_dir():
            os.replace(dest, _plain(discard))
        if backup.is_dir():
            os.replace(backup, dest)
    journal.unlink()


def _publish(root: Path, store: Path, stage: Path, stamp: dict, changed: list[str]) -> None:
    with ui_write_lock(root):
        # A cached side might have been changed manually during its peer's long build.
        for name in APPS:
            path = stage / name if name in changed else _output(root, name)
            if not _complete(path, name) or directory_digest(path) != stamp[name]["output"]:
                raise ValueError(f"{name} UI changed during the build. Run --BuildUi again.")
        previous = {}
        for name in changed:
            dest = _output(root, name)
            if dest.exists() and not dest.is_dir():
                raise ValueError(f"Invalid UI output: {dest}")
            previous[name] = directory_digest(dest) if dest.exists() else None
        journal = store / "pending.json"
        _write(journal, {"batch": stamp["batch"], "previous": previous,
                         "outputs": {name: stamp[name]["output"] for name in changed}}, stage)
        try:
            for name in changed:
                dest = _output(root, name)
                if previous[name] is not None:
                    os.replace(dest, stage / f"old-{name}")
                os.replace(stage / name, dest)
            # The completion record is the single commit point for both apps.
            _write(store / "batch.json", stamp, stage)
            journal.unlink()
        except BaseException:
            if journal.exists():
                _recover(root, store)
            raise


def build_frontends(root: Path, skip_browser: bool = False) -> None:
    """The calling developer entrypoint holds the build lock through all child writes."""
    inputs = _inputs(root, skip_browser)
    store = _plain(_plain(root / ".build-tools") / "ui")
    store.mkdir(parents=True, exist_ok=True)
    journal = _plain(store / "pending.json")
    if journal.exists():
        with ui_write_lock(root):
            _recover(root, store)
    # A terminated build may have left a private checkout, with no switch begun.
    for path in store.glob("stage-*"):
        if re.fullmatch("stage-[0-9a-f]{32}", path.name) and (path / ".owner").is_file():
            shutil.rmtree(_owned_stage(store, path.name[6:]))
    cached = _completion(store)

    changed = []
    batch = uuid.uuid4().hex
    stamp = {"batch": batch, "skipBrowser": skip_browser}
    for name in APPS:
        dest = _output(root, name)
        prior = cached.get(name)
        if (cached.get("skipBrowser") is skip_browser and isinstance(prior, dict)
                and prior.get("inputs") == inputs[name] and _complete(dest, name)
                and prior.get("output") == directory_digest(dest)):
            stamp[name] = prior
            print(f"Reusing verified {name} UI.", flush=True)
        else:
            changed.append(name)
    if not changed:
        # Only a writer may recreate a missing lock. Do not interrupt live readers on a cache hit.
        if not (root / ".build-tools/locks/ui.lock").exists():
            with ui_write_lock(root):
                pass
        with ui_read_lock(root):
            return

    stage = store / f"stage-{batch}"
    stage.mkdir()
    (stage / ".owner").write_text(batch, encoding="ascii")
    try:
        for name in changed:
            print(f"Building and testing {name} UI.", flush=True)
            _compile(root, stage, name, inputs[name], skip_browser)
            built = _plain(stage / name)
            if not _complete(built, name):
                raise ValueError(f"Incomplete {name} UI build")
            stamp[name] = {"inputs": inputs[name], "output": directory_digest(built)}
        if inputs != _inputs(root, skip_browser):
            raise ValueError("UI sources changed during the build. Run --BuildUi again.")
        _publish(root, store, stage, stamp, changed)
    finally:
        # Keep backups if recovery itself failed. A later build retries under lock.
        if not journal.exists():
            shutil.rmtree(stage)


def validate_frontends(root: Path, stamp: dict | None = None) -> None:
    """Validate the current sources, reusing a batch only while the caller holds its lease."""
    with (ui_read_lock(root) if stamp is None else nullcontext(stamp)) as verified:
        for name, inputs in _inputs(root, verified["skipBrowser"]).items():
            if verified[name]["inputs"] != inputs or not _complete(_output(root, name), name):
                raise ValueError(f"Stale {name} UI. Run --BuildUi before --Test.")
