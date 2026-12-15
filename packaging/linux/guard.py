"""Embedded in each dpkg callback so preinst and postrm need no installed app."""
import fcntl
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path("/")
STATE = ROOT / "var/lib/vastarmorai"
PROGRAMS = ROOT / "usr/lib/vastarmorai"
PROFILE = ROOT / "etc/apparmor.d/vastarmorai"
MARKER = STATE / "maintenance"
PROC = ROOT / "proc"
VERSION = "@version@"
ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"}
ACTION, *ARGS = sys.argv[1:]
GENERATION = re.compile("[0-9a-f]{32}")
RELEASE = re.compile(r"(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){2}")
MANAGED = {"installed", "triggers-pending", "triggers-awaited", "half-installed", "half-configured", "unpacked"}


def require(condition, message):
    if not condition:
        raise SystemExit("vastarmorai: " + message)


def locked(script):
    require(os.geteuid() == 0 and os.environ.get("DPKG_MAINTSCRIPT_PACKAGE") == "vastarmorai"
            and os.environ.get("DPKG_MAINTSCRIPT_ARCH") == "amd64"
            and os.environ.get("DPKG_MAINTSCRIPT_NAME") == script, "expected dpkg callback")
    os.umask(0o022)
    STATE.mkdir(parents=True, exist_ok=True)
    lease = (STATE / "runtime.lock").open("ab")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("vastarmorai: stop all users' windows and services before maintenance")
    return lease


def publish(path, data):
    staging = path.with_suffix(".new")
    with staging.open("w", encoding="ascii") as stream:
        stream.write(data + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)
    sync_directory()


def sync_directory():
    fd = os.open(STATE, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def registration():
    result = subprocess.run(
        ["/usr/bin/dpkg-query", "--show", "--showformat=${Package} ${Architecture} ${Version} ${db:Status-Status}",
         "vastarmorai"], env=ENV, text=True, capture_output=True, timeout=20,
    )
    if result.returncode == 1 and "no packages found matching vastarmorai" in result.stderr:
        return "", "not-installed"
    fields = result.stdout.split()
    require(result.returncode == 0 and len(fields) == 4 and fields[:2] == ["vastarmorai", "amd64"]
            and RELEASE.fullmatch(fields[2]), "cannot verify dpkg package identity")
    return fields[2], fields[3]


def idle():
    # This also catches detached Qt helpers and bootloaders outside the wrappers.
    require((PROC / "self/exe").exists(), "cannot inspect running programs")
    for pid in PROC.glob("[0-9]*"):
        try:
            exe = (pid / "exe").readlink()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            try:
                if (pid / "comm").read_text(errors="ignore").strip().startswith(
                        ("vastarmorai", "QtWebEngineProc", "zstd")):
                    require(re.search(r"^State:\s*Z", (pid / "status").read_text(), re.M),
                            f"cannot verify process {pid.name}")
            except (FileNotFoundError, ProcessLookupError):
                pass
        else:
            require(not exe.is_relative_to(PROGRAMS), f"still running: {exe}")


def identity(pid):
    try:
        started = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None
    return f"{pid}:{started}:" + (PROC / "sys/kernel/random/boot_id").read_text().strip()


def active():
    return tuple((STATE / name).read_text().strip() if (STATE / name).exists() else ""
                 for name in ("version", "generation"))


def read_transaction():
    tx = json.loads(MARKER.read_text())
    require(set(tx) == {"id", "owner", "old", "generation", "new", "phase"}
            and GENERATION.fullmatch(tx["id"]) and re.fullmatch(r"[0-9]+:[0-9]+:[0-9a-f-]{36}", tx["owner"])
            and (not tx["old"] or RELEASE.fullmatch(tx["old"]))
            and (not tx["generation"] or GENERATION.fullmatch(tx["generation"]))
            and (not tx["new"] or RELEASE.fullmatch(tx["new"]))
            and tx["phase"] in {"prepare", "unpack", "activate", "remove", "deconfigure", "retire"},
            "invalid maintenance record")
    prior = tx["old"], tx["generation"]
    allowed = {prior} if tx["generation"] else {("", "")}
    # A crash between two atomic file replacements must be recoverable.
    if tx["phase"] == "activate":
        allowed.update({(tx["new"], tx["generation"]), (tx["new"], tx["id"])})
    if tx["phase"] == "retire":
        allowed.update({("", tx["generation"]), ("", "")})
    require(active() in allowed, "maintenance record belongs to a different installation")
    return tx


def own(tx, resume=False):
    pid = int(tx["owner"].split(":", 1)[0])
    # apt may invoke dpkg separately for unpack and configure. Never take over a live owner.
    require(tx["owner"] == identity(os.getppid()) or (resume and tx["owner"] != identity(pid)),
            "another dpkg transaction owns the package")


def advance(tx, phase):
    tx.update(owner=identity(os.getppid()), phase=phase)
    require(tx["owner"], "cannot identify dpkg")
    publish(MARKER, json.dumps(tx, sort_keys=True))


def verify_request(old, new):
    # A native apt/dpkg transaction needs no assistant. If the assistant is active,
    # recheck its authorized generation under the package lock, not just before exec.
    with (STATE / "assistant.lock").open("a+") as request:
        try:
            fcntl.flock(request, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            request.seek(0)
            caller, source, generation, target = request.read().split()
        parent = os.getppid()
        while parent > 1 and str(parent) != caller:
            parent = int((PROC / str(parent) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        require(parent > 1 and (old, new or "-") == (source, target) and active() == (source, generation),
                "different installation or authorization owner")


def begin(old, new, phase):
    require(not new or RELEASE.fullmatch(new), "invalid target version")
    require(not old or RELEASE.fullmatch(old), "invalid prior version")
    if old and new:
        require(tuple(map(int, old.split("."))) <= tuple(map(int, new.split("."))), "downgrade refused")
    registered, status = registration()
    if old:
        require(status in MANAGED and registered in {old, new}, "unexpected installed version")
    else:
        require(status in {"not-installed", "config-files", "half-installed"}, "unexpected existing installation")
    verify_request(old, new)
    idle()
    if MARKER.exists():
        tx = read_transaction()
        own(tx, resume=True)
        require(tx["old"] in {old, ""} or tx["new"] == old, "prior version changed")
        require(tx["new"] == new and (tx["phase"] in {"prepare", "unpack", "activate", "deconfigure"}
                if new else tx["phase"] == phase), "repair the interrupted transaction first")
        if tx["phase"] == "activate":
            return  # Preserve the partially committed generation on an exact repair.
    else:
        version, generation = active()
        require((version == old and GENERATION.fullmatch(generation)) or
                (not version and not generation and (not old or status in {"half-installed", "unpacked"})),
                "invalid prior installation generation")
        tx = dict(id=secrets.token_hex(16), old=old, new=new, generation=generation)
    advance(tx, phase)


def verify_payload():
    program = PROGRAMS / VERSION
    manifest = json.loads((program / "manifest.json").read_text())
    expected = {"product": "vastarmorai", "platform": "linux", "architecture": "x86_64",
                "version": VERSION, "bundleFormat": "installer"}
    require((program / "VERSION.txt").read_text().strip() == VERSION
            and all(manifest.get(k) == v for k, v in expected.items()), "installed version mismatch")
    for path in (program / "vastarmorai-gui", program / "vastarmorai-cli", program / "vastarmorai-maintenance",
                 program / "tools/zstd", program / "_internal/PySide6/Qt/libexec/QtWebEngineProcess",
                 PROGRAMS / "maintain", ROOT / "usr/bin/vastarmorai-cli", ROOT / "usr/bin/vastarmorai-gui"):
        require(path.is_file() and not path.is_symlink() and path.stat().st_size and os.access(path, os.X_OK),
                f"missing program {path}")
    for name in ("vastarmorai-cli", "vastarmorai-gui"):
        require(f"/usr/lib/vastarmorai/{VERSION}/{name}" in (ROOT / "usr/bin" / name).read_text(),
                "launcher and package disagree")


def profile(remove=False):
    if subprocess.run(["/usr/bin/aa-enabled", "--quiet"], env=ENV).returncode == 0:
        if remove:
            profiles = (ROOT / "sys/kernel/security/apparmor/profiles").read_text()
            if re.search("^vastarmorai ", profiles, re.M):
                subprocess.run(["/usr/sbin/apparmor_parser", "-R", "-K", PROFILE], env=ENV, check=True)
        else:
            # Rebuild the cache despite reproducible profile mtimes.
            subprocess.run(["/usr/sbin/apparmor_parser", "-r", "-T", "-W", PROFILE], env=ENV, check=True)


def finish(tx):
    require(read_transaction() == tx, "transaction changed before completion")
    MARKER.unlink()
    sync_directory()
