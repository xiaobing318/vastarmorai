"""Ubuntu amd64 converter launch. The host's bubblewrap is subject to its AppArmor profile."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import errno
import fcntl
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import time

from vastarmorai_mcp_runtime.paths import checked_path

from .conversion_sandbox import CPU_SECONDS, MEMORY, SCRATCH, ConversionError, Job

_LIBS = Path("/usr/lib/x86_64-linux-gnu")
_GLIBC = ("libc.so.6", "libm.so.6")
# Headless Impress and its transitive dependencies on Ubuntu 26.04 amd64.
# Keep /usr, /etc, font caches and unrelated system or user data outside.
_IMPRESS = """
libX11-xcb.so.1 libX11.so.6 libXau.so.6 libXdmcp.so.6 libXext.so.6 libXrender.so.1
libatomic.so.1 libavahi-client.so.3 libavahi-common.so.3 libblkid.so.1 libbrotlicommon.so.1
libbrotlidec.so.1 libbz2.so.1.0 libcairo.so.2 libcom_err.so.2 libcups.so.2 libdbus-1.so.3
libexpat.so.1 libffi.so.8 libfontconfig.so.1 libfreeblpriv3.so libfreetype.so.6 libgcc_s.so.1
libgio-2.0.so.0 libglib-2.0.so.0 libgmodule-2.0.so.0 libgmp.so.10 libgnutls.so.30 libgobject-2.0.so.0
libgraphite2.so.3 libgssapi_krb5.so.2 libharfbuzz.so.0 libhogweed.so.6 libidn2.so.0 libk5crypto.so.3
libkeyutils.so.1 libkrb5.so.3 libkrb5support.so.0 libmount.so.1 libnettle.so.8 libnspr4.so
libnss3.so libnssutil3.so libp11-kit.so.0 libpcre2-8.so.0 libpixman-1.so.0 libplc4.so libplds4.so
libpng16.so.16 libresolv.so.2 libselinux.so.1 libsmime3.so libsoftokn3.so libsqlite3.so.0 libssl3.so
libstdc++.so.6 libsystemd.so.0 libtasn1.so.6 libunistring.so.5 libxcb-render.so.0 libxcb-shm.so.0
libxcb.so.1 libz.so.1
""".split()


@contextmanager
def lease(job: Job):
    # Lock the immutable bundle directory itself, including across worker processes.
    fd = os.open(job.tools, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        while True:
            job.check()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


def _filter(fd: int):
    """Allow threads and local IPC. A single process makes RLIMIT_AS/CPU job-wide."""
    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]

    lib = ctypes.CDLL(str(_LIBS / "libseccomp.so.2"))
    lib.seccomp_init.argtypes = (ctypes.c_uint,)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = (ctypes.c_void_p,)
    lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    lib.seccomp_rule_add_array.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                                           ctypes.c_uint, ctypes.POINTER(Comparison))
    lib.seccomp_export_bpf.argtypes = (ctypes.c_void_p, ctypes.c_int)
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise ConversionError("unavailable")
    try:
        def deny(name: bytes, comparison=None, error=errno.EPERM):
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add_array(
                ctx, 0x50000 | error, number, int(comparison is not None), comparison
            ):
                raise ConversionError("unavailable")

        for call in (b"fork", b"vfork", b"setns", b"unshare", b"sched_setaffinity", b"io_uring_setup"):
            deny(call)
        # Let glibc fall back to clone with inspectable flags.
        deny(b"clone3", error=errno.ENOSYS)
        deny(b"clone", Comparison(0, 7, 0x10000, 0))  # MASKED_EQ without CLONE_THREAD
        for call in (b"socket", b"socketpair"):
            deny(call, Comparison(0, 1, 1, 0))  # NE AF_UNIX
        if lib.seccomp_export_bpf(ctx, fd):
            raise ConversionError("unavailable")
        os.lseek(fd, 0, os.SEEK_SET)
    finally:
        lib.seccomp_release(ctx)


def _command(job: Job, root: Path, seccomp: int, status: int) -> list[str]:
    home, tools = Path("/tmp/home"), Path("/tools")
    source = Path("/in") / ("input" + job.suffix)
    cpu = ",".join(map(str, sorted(os.sched_getaffinity(0))[:2]))
    # Apply hard limits before the first converter instruction without preexec_fn
    # (the gateway may already be multithreaded).
    command = [
        "/usr/bin/prlimit", f"--as={MEMORY}", f"--cpu={CPU_SECONDS}", "--core=0",
        f"--fsize={max(job.max_output, 1 << 20)}", "--nofile=256", "--",
        "/usr/bin/taskset", "-c", cpu,
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
        "--assert-userns-disabled", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--json-status-fd", str(status), "--seccomp", str(seccomp), "--clearenv",
        "--proc", "/proc", "--remount-ro", "/proc", "--dev", "/dev", "--remount-ro", "/dev",
        "--size", str(SCRATCH), "--tmpfs", "/tmp", "--dir", str(home),
        "--ro-bind", str(root / source.name), str(source),
        "--ro-bind", str(_LIBS / "ld-linux-x86-64.so.2"), "/lib64/ld-linux-x86-64.so.2",
    ]
    if job.tool == "soffice":
        command += [
            "--ro-bind", str(job.tools / "libreoffice"), "/tools/libreoffice",
            "--ro-bind", str(checked_path(job.tools / "fonts.conf")), "/tools/fonts.conf",
            "--bind", str(root / "profile"), str(home / "profile"),
            "--bind", str(root / "out"), "/out",
        ]
        for name in _IMPRESS:
            command += ["--ro-bind", str(_LIBS / name), "/lib/x86_64-linux-gnu/" + name]
    else:
        command += ["--ro-bind", str(job.tools / job.executable), str(tools / job.executable)]
    for name in _GLIBC:
        command += ["--ro-bind", str(_LIBS / name), "/lib/x86_64-linux-gnu/" + name]
    env = {
        "LANG": "C.UTF-8", "HOME": str(home), "TMPDIR": "/tmp", "XDG_CACHE_HOME": "/tmp/cache",
        "LD_LIBRARY_PATH": "/tools/libreoffice/program",
        "FONTCONFIG_FILE": "/tools/fonts.conf", "SAL_USE_VCLPLUGIN": "svp",
        "SAL_DISABLE_OPENCL": "1", "SAL_DISABLESKIA": "1",
    }
    for name, value in env.items():
        command += ["--setenv", name, value]
    command += ["--chdir", str(home), "--remount-ro", "/", "--", str(tools / job.executable)]
    return [*command, *job.arguments(source, Path("/out"), home)]


@contextmanager
def prepare(job: Job, root: Path, data: bytes):
    (root / ("input" + job.suffix)).write_bytes(data)
    (root / "out").mkdir()
    (root / "profile").mkdir()
    yield lambda stdout: _launch(job, root, stdout)


def _profile_budget(profile: Path):
    # The fresh profile survives the one possible restart. Walk by directory fd
    # and never follow a link created by the still-running converter.
    count = size = 0
    for directory, dirs, files, fd in os.fwalk(profile, follow_symlinks=False):
        count += len(dirs) + len(files)
        if count > 2048 or len(Path(directory).relative_to(profile).parts) > 16:
            raise ConversionError("limit")
        for name in files:
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ConversionError("failed")
            size += info.st_size
            if size > SCRATCH:
                raise ConversionError("limit")


@contextmanager
def _launch(job: Job, root: Path, stdout: int):
    with tempfile.TemporaryFile(dir=root) as seccomp, tempfile.TemporaryFile(dir=root) as status:
        _filter(seccomp.fileno())
        descriptors = (seccomp.fileno(), status.fileno())
        command = _command(job, root, *descriptors)
        job.check()
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.DEVNULL,
                              pass_fds=descriptors, env={"LANG": "C.UTF-8"}, cwd=root,
                              start_new_session=True) as process:
            def poll():
                code = process.poll()
                if job.tool == "soffice":
                    _profile_budget(root / "profile")
                return code

            try:
                yield poll
            finally:
                if process.poll() is None:
                    # --die-with-parent tears down the new PID namespace, including its reaper.
                    process.kill()
                process.wait()
            status.seek(0)
            if b'"exit-code"' not in status.read(4096):
                raise ConversionError("unavailable")
