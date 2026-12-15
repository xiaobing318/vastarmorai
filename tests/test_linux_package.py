"""Exercise real DEB archives and sandboxed maintainer scripts without installing them."""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts import linux_package as deb

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Native Linux release packaging")
VERSION = "0.12.0"


@pytest.fixture
def bundle(tmp_path):
    bundle = tmp_path / "程序 0.12.0"
    for name in deb.PROGRAMS:
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '#!/bin/sh\n'
            'state=./var/lib/vastarmorai\n'
            '[ -d "$state" ] || state=./.vastarmorai-test-gate\n'
            '[ /proc/self/fd/8 -ef "$state/generation" ] || exit 76\n'
            '[ /proc/self/fd/9 -ef "$state/runtime.lock" ] || exit 77\n'
            'if /usr/bin/flock -xn "$state/runtime.lock" /bin/true; then exit 75; fi\n'
            'printf "%s\\n" "$0" "$@"\n'
        )
        path.chmod(0o755)
    for name in (*deb.MANUALS, "configure/example.ini", "src/vastarmorai-mcp-materials/guide.md"):
        path = bundle / "defaults" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (bundle / "VERSION.txt").write_text(VERSION + "\n")
    (bundle / "manifest.json").write_text(json.dumps({
        "product": "vastarmorai", "platform": "linux", "architecture": "x86_64",
        "version": VERSION, "bundleFormat": "installer",
    }))
    (bundle / "_internal/library.so").symlink_to("PySide6/Qt/libexec/QtWebEngineProcess")
    return bundle


@pytest.fixture
def package(tmp_path, bundle):
    package = tmp_path / f"vastarmorai-{VERSION}-linux-x86_64.deb"
    deb.build_package(bundle, package, VERSION)
    subprocess.run(["/usr/bin/dpkg-deb", "--raw-extract", package, tmp_path / "tree"], check=True)
    return package


def test_deb_layout_and_reproducibility(package, tmp_path, bundle):
    from scripts.package_validation import _deb_payload

    validated = _deb_payload(package, tmp_path / "validate", VERSION)
    assert validated == tmp_path / "validate/payload/usr/lib/vastarmorai" / VERSION
    root = tmp_path / "tree"
    control = (root / "DEBIAN/control").read_text().splitlines()
    for field in ["Package: vastarmorai", "Version: " + VERSION, "Architecture: amd64"]:
        assert field in control
    for dependency in ("libc6 (>= 2.43)", "libwayland-server0", "pkexec", "apparmor"):
        assert dependency in "\n".join(control)
    assert not (root / "usr/bin/vastarmorai").exists()
    assert (root / "usr/lib/vastarmorai" / VERSION / "_internal/library.so").is_symlink()
    assert (root / "usr/lib/vastarmorai/maintain").stat().st_mode & 0o777 == 0o755
    for document in (bundle / "defaults").rglob("*"):
        if document.is_file():
            copy = root / "usr/share/doc/vastarmorai" / document.relative_to(bundle / "defaults")
            assert copy.read_bytes() == document.read_bytes()
    for size in (16, 20, 24, 32, 40, 48, 64, 256):
        icon = root / f"usr/share/icons/hicolor/{size}x{size}/apps/vastarmorai.png"
        assert icon.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    desktop = root / "usr/share/applications/vastarmorai.desktop"
    assert "Exec=/usr/bin/vastarmorai-gui\n" in desktop.read_text()
    if shutil.which("desktop-file-validate"):
        subprocess.run(["desktop-file-validate", desktop], check=True)
    profile = root / "etc/apparmor.d/vastarmorai"
    assert f"/usr/lib/vastarmorai/{VERSION}/" in profile.read_text()
    assert "userns," in profile.read_text() and deb.WEB_ENGINE in profile.read_text()
    assert '"-r", "-T", "-W"' in (root / "DEBIAN/postinst").read_text()
    if Path("/usr/sbin/apparmor_parser").exists():
        # Compile only. Never load a kernel policy or write the system cache.
        subprocess.run(["/usr/sbin/apparmor_parser", "-Q", "-K", profile], check=True)
    archive = subprocess.check_output(["/usr/bin/dpkg-deb", "--fsys-tarfile", package])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for member in files:
            assert member.uid == member.gid == 0
            assert member.issym() or member.mode in (0o755, 0o644)
    repeated = tmp_path / "second.deb"
    deb.build_package(bundle, repeated, VERSION)
    assert repeated.read_bytes() == package.read_bytes()
    assert not list(tmp_path.glob("deb-*"))


def test_reject_bad_inputs_and_clean_workspace(tmp_path, bundle):
    output = tmp_path / "failed.deb"
    with pytest.raises(ValueError, match="version mismatch"):
        deb.build_package(bundle, output, "0.13.0")
    external = tmp_path / "private"
    external.write_text("secret")
    (bundle / "_internal/external").symlink_to(external)
    with pytest.raises(ValueError, match="Unsafe package link"):
        deb.build_package(bundle, output, VERSION)
    assert not output.exists() and not list(tmp_path.glob("deb-*"))


@pytest.fixture
def sandbox(package, tmp_path):
    root = tmp_path / "tree"
    proc = root / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self/exe").touch()
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text("a" * 36)
    parent = proc / str(os.getpid())
    parent.mkdir()
    (parent / "stat").write_text("1 (dpkg)" + " 42" * 20)
    database = root / "registration"
    database.write_text(f"vastarmorai amd64 {VERSION} half-installed")
    query = root / "query"
    query.write_text("#!/bin/sh\nexec /bin/cat ./registration\n")
    query.chmod(0o755)
    notifier = root / "notify-test"
    notifier.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> ./notifications\n')
    notifier.chmod(0o755)
    for script in (root / "usr/bin").iterdir():
        text = script.read_text().replace("/usr/bin/notify-send", "./notify-test")
        assert "notify-send" not in text
        for name in ("/var/lib/vastarmorai", "/usr/lib/vastarmorai"):
            text = text.replace(name, "." + name)
        assert "state=./var/lib/vastarmorai" in text
        script.write_text(text)
        subprocess.run(["/bin/sh", "-n", script], check=True)
    for name in ("preinst", "prerm", "postinst", "postrm"):
        script = root / "DEBIAN" / name
        text = script.read_text().replace('ROOT = Path("/")', 'ROOT = Path(".")')
        text = text.replace("os.geteuid() == 0", "True").replace("/usr/bin/dpkg-query", "./query")
        text = text.replace("/usr/bin/aa-enabled", "/bin/false").replace("/usr/sbin/apparmor_parser", "/bin/false")
        assert 'ROOT = Path(".")' in text and "apparmor_parser" not in text
        script.write_text(text)

    def invoke(script, *args, success=True, status=None):
        if status:
            database.write_text(f"vastarmorai amd64 {VERSION} {status}")
        directory = "usr/bin" if script.startswith("vastarmorai-") else "DEBIAN"
        env = {"PATH": "", "DPKG_MAINTSCRIPT_PACKAGE": "vastarmorai",
               "DPKG_MAINTSCRIPT_NAME": script, "DPKG_MAINTSCRIPT_ARCH": "amd64"}
        result = subprocess.run([root / directory / script, *args], env=env, cwd=root,
                                text=True, capture_output=True, timeout=10)
        assert (result.returncode == 0) == success, result
        return result.stdout

    return root / "var/lib/vastarmorai", invoke


def test_fenced_lifecycle_empty_path_and_rollback(sandbox, tmp_path):
    import fcntl

    state, invoke = sandbox
    invoke("preinst", "install")
    invoke("vastarmorai-gui", success=False)
    invoke("postinst", "configure", status="half-configured")
    lock = state / "runtime.lock"
    original = lock.stat().st_ino
    for name in ("vastarmorai-gui", "vastarmorai-cli"):
        lines = invoke(name, "中文 目录", "--Version").splitlines()
        assert lines == [f"./usr/lib/vastarmorai/{VERSION}/{name}", "中文 目录", "--Version"]
    with lock.open() as active:
        fcntl.flock(active, fcntl.LOCK_SH)
        invoke("prerm", "remove", success=False, status="installed")
        invoke("postinst", "abort-remove")
        invoke("prerm", "upgrade", "0.12.1", success=False)
        invoke("prerm", "failed-upgrade", VERSION, "0.12.1", success=False)
        invoke("postinst", "abort-upgrade", "0.12.1")
        assert not (state / "maintenance").exists()
    invoke("prerm", "upgrade", "0.11.0", success=False)
    invoke("preinst", "upgrade", "0.12.1", VERSION, success=False)
    invoke("prerm", "upgrade", "0.12.1")
    invoke("vastarmorai-cli", success=False)
    invoke("postrm", "upgrade", "0.12.1")
    invoke("vastarmorai-gui", success=False)
    invoke("postinst", "abort-upgrade", "0.12.1")
    invoke("vastarmorai-gui")
    invoke("prerm", "remove")
    invoke("postrm", "remove", status="half-installed", success=False)
    shutil.rmtree(tmp_path / "tree/usr/lib/vastarmorai" / VERSION)
    invoke("postrm", "remove")
    invoke("postrm", "purge")
    assert not (state / "version").exists() and not (state / "generation").exists()
    assert lock.stat().st_ino == original
    invoke("vastarmorai-cli", success=False)
    with lock.open() as cleanup:
        fcntl.flock(cleanup, fcntl.LOCK_EX)
        invoke("preinst", "install", success=False)
        assert not (state / "maintenance").exists()
    invoke("preinst", "install")
    invoke("postrm", "abort-install")


def test_only_gui_reports_missing_generation_lock_and_maintenance(sandbox, tmp_path):
    import fcntl

    state, invoke = sandbox
    notifications = tmp_path / "tree/notifications"
    invoke("preinst", "install")
    invoke("vastarmorai-cli", success=False)
    assert not notifications.exists()
    invoke("vastarmorai-gui", success=False)
    invoke("postinst", "configure", status="half-configured")
    lock = state / "runtime.lock"
    with lock.open() as active:
        fcntl.flock(active, fcntl.LOCK_EX)
        invoke("vastarmorai-gui", success=False)
    (state / "maintenance").touch()
    invoke("vastarmorai-gui", success=False)
    lock.unlink()
    invoke("vastarmorai-gui", success=False)
    assert notifications.read_text().count("重新安装当前版本") == 4


@pytest.mark.parametrize("damage", ["missing", "permission", "link"])
def test_gui_notifies_if_the_installed_program_is_unavailable(sandbox, tmp_path, damage):
    _, invoke = sandbox
    root = tmp_path / "tree"
    invoke("preinst", "install")
    invoke("postinst", "configure", status="half-configured")
    program = root / "usr/lib/vastarmorai" / VERSION / "vastarmorai-gui"
    if damage == "permission":
        program.chmod(0o644)
    else:
        program.unlink()
        if damage == "link":
            program.symlink_to("vastarmorai-cli")
    invoke("vastarmorai-gui", success=False)
    assert (root / "notifications").read_text().count("重新安装当前版本") == 1


def test_gui_bootstrap_notification_is_bounded_and_escaped(monkeypatch):
    from vastarmorai_service_manager import lifecycle_gate

    def fail():
        raise RuntimeError("<b>损坏</b> $(false)")

    calls = []

    def notify(command, **options):
        calls.append((command, options))
        raise subprocess.TimeoutExpired(command, 2)

    monkeypatch.setattr(lifecycle_gate, "bootstrap", fail)
    monkeypatch.setattr(lifecycle_gate, "_staged", lambda: None)
    monkeypatch.setattr(subprocess, "run", notify)
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(deb.ROOT / "scripts/desktop-entry.py"), run_name="__main__")
    assert failure.value.code == 1
    (command, options), = calls
    assert command[:-1] == ["/usr/bin/notify-send", "--urgency=critical", "--", "vastarmorai"]
    assert "&lt;b&gt;" in command[-1] and "重新安装当前版本" in command[-1]
    assert options["timeout"] == 2 and not options.get("shell")


def test_orphan_and_interrupted_configuration(sandbox, tmp_path):
    state, invoke = sandbox
    root = tmp_path / "tree"
    pid = root / "proc/12345"
    pid.mkdir()
    (pid / "comm").write_text("QtWebEngineProc\n")
    (pid / "exe").symlink_to(f"./usr/lib/vastarmorai/{VERSION}/{deb.WEB_ENGINE}")
    invoke("preinst", "install", success=False)
    (pid / "exe").unlink()
    (pid / "status").write_text("State: S\n")
    invoke("preinst", "install", success=False)
    shutil.rmtree(pid)
    invoke("preinst", "install")
    version = root / "usr/lib/vastarmorai" / VERSION / "VERSION.txt"
    version.write_text("0.11.0\n")
    invoke("postinst", "configure", success=False, status="half-configured")
    marker = state / "maintenance"
    assert marker.exists()
    invoke("vastarmorai-gui", success=False)
    version.write_text(VERSION + "\n")
    transaction = json.loads(marker.read_text())
    # Simulate apt handing off from dpkg --unpack to a new dpkg --configure process.
    transaction["owner"] = "12345:42:" + "a" * 36
    marker.write_text(json.dumps(transaction))
    pid.mkdir()
    (pid / "stat").write_text("12345 (dpkg)" + " 42" * 20)
    invoke("postinst", "configure", success=False)
    shutil.rmtree(pid)
    invoke("postinst", "configure", status="half-installed", success=False)
    invoke("postinst", "configure", status="half-configured")
    assert (state / "generation").read_text().strip() == transaction["id"]
    invoke("vastarmorai-gui")


def test_stale_callbacks_partial_commit_and_same_version_repair(sandbox, tmp_path):
    state, invoke = sandbox
    invoke("preinst", "install")
    invoke("postinst", "configure", status="half-configured")
    generation = state / "generation"
    previous = generation.read_text()
    invoke("prerm", "upgrade", VERSION, status="installed")
    marker = state / "maintenance"
    prepared = marker.read_text()
    invoke("prerm", "upgrade", "0.13.0", success=False)
    invoke("prerm", "remove", success=False)
    invoke("postinst", "abort-upgrade", "0.13.0", success=False)
    invoke("postinst", "configure", status="half-configured", success=False)
    assert marker.read_text() == prepared
    invoke("preinst", "upgrade", VERSION, VERSION, status="half-installed")
    invoke("vastarmorai-cli", success=False)
    tx = json.loads(marker.read_text())
    assert tx["id"] == json.loads(prepared)["id"]
    generation.write_text("f" * 32 + "\n")
    invoke("postinst", "configure", status="half-configured", success=False)
    generation.write_text(previous)
    tx["phase"] = "activate"
    marker.write_text(json.dumps(tx))
    generation.write_text(tx["id"] + "\n")
    invoke("postinst", "configure")
    assert generation.read_text() != previous and not marker.exists()
    # A launcher that opened the old generation just before flock must not cross a reinstall.
    launcher = tmp_path / "tree/usr/bin/vastarmorai-cli"
    launcher.write_text(launcher.read_text().replace(
        "if ! /usr/bin/flock", '/bin/cp "$state/generation" "$state/next"\n'
        '/bin/mv "$state/next" "$state/generation"\nif ! /usr/bin/flock'))
    invoke("vastarmorai-cli", success=False)


def test_recheck_assistant_generation_and_reconfigure(sandbox):
    import fcntl

    state, invoke = sandbox
    invoke("preinst", "install")
    invoke("postinst", "configure", status="half-configured")
    invoke("postinst", "configure")  # Retry after dpkg did not persist the final status.
    generation = (state / "generation").read_text().strip()
    request = state / "assistant.lock"
    with request.open("w") as helper:
        fcntl.flock(helper, fcntl.LOCK_EX)
        helper.write(f"{os.getpid()} {VERSION} {'0' * 32} -\n")
        helper.flush()
        invoke("prerm", "remove", status="installed", success=False)
        assert not (state / "maintenance").exists()
        request.write_text(f"{os.getpid()} {VERSION} {generation} -\n")
        invoke("prerm", "remove")
        invoke("postinst", "abort-remove")
    invoke("prerm", "deconfigure")
    invoke("postinst", "configure", status="half-configured")
    assert (state / "generation").read_text().strip() != generation


def test_relocated_public_launchers_are_isolated(bundle):
    state = deb.stage_test_launchers(bundle, VERSION)
    assert state == bundle / ".vastarmorai-test-gate"
    assert len((state / "generation").read_text().strip()) == 32
    for name in ("vastarmorai-cli", "vastarmorai-gui"):
        launcher = bundle / "bin" / name
        result = subprocess.run([launcher, "中文 参数"], env={"PATH": ""}, cwd=bundle,
                                capture_output=True, text=True, timeout=10)
        assert result.stdout.splitlines() == [str(bundle / name), "中文 参数"]
        assert result.returncode == 0
    (state / "maintenance").touch()
    assert subprocess.run([launcher], env={"PATH": ""}, cwd=bundle).returncode != 0


def test_authorized_helper_checks_private_copy_without_real_install(package, tmp_path, monkeypatch):
    helper = tmp_path / "tree/usr/lib/vastarmorai/maintain"
    loader = importlib.machinery.SourceFileLoader("linux_maintain_test", str(helper))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    module.VERSION = "0.11.9"
    module.STATE = tmp_path / "state"
    module.STATE.mkdir()
    commands = []
    checked = []
    monkeypatch.setattr(module, "run", lambda *args: commands.append(args))
    monkeypatch.setattr(module, "check_installed", lambda *args: checked.append(args))
    payload = package.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    generation = "a" * 32
    args = ["upgrade", module.VERSION, generation, VERSION, digest]
    with pytest.raises(ValueError, match="integrity"):
        module.maintain(args, io.BytesIO(payload[:-1]))
    with pytest.raises(ValueError, match="wrong package"):
        module.maintain([*args[:3], "0.13.0", digest], io.BytesIO(payload))
    with pytest.raises(ValueError, match="invalid maintenance"):
        module.maintain(["remove", "0.13.0"], io.BytesIO())
    assert not checked and not list(module.STATE.iterdir())
    assert all(command[1] == "--compare-versions" for command in commands)
    module.maintain(args, io.BytesIO(payload))
    assert checked == [(module.VERSION, generation), (VERSION,)]
    assert commands[-1][0] == "/usr/bin/apt-get" and "--no-remove" in commands[-1]
    assert commands[-1][-1].is_relative_to(module.STATE)
    assert list(module.STATE.iterdir()) == [module.STATE / "assistant.lock"]
    module.maintain(["remove", module.VERSION, generation], io.BytesIO())
    assert commands[-1] == ("/usr/bin/dpkg", "--remove", "vastarmorai")
