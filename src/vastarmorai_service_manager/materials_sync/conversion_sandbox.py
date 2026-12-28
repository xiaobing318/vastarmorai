"""Run one packaged converter in a disposable, offline OS sandbox."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import threading
import time

from vastarmorai_mcp_runtime.paths import checked_path

_MAX_INPUT = 32 << 20
_MAX_OUTPUT = 128 << 20
MEMORY = 2 << 30
SCRATCH = 256 << 20
CPU_SECONDS = 60


class ConversionError(ValueError):
    """A stable reason without paths, document contents or converter diagnostics."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__({
            "unavailable": "离线转换工具或进程隔离不可用",
            "invalid": "转换参数或输入文件无效",
            "timeout": "离线转换超时",
            "limit": "离线转换超出资源限制",
            "failed": "离线转换失败",
        }[reason])


@dataclass(frozen=True)
class Job:
    tool: str
    tools: Path
    args: tuple[str, ...]
    suffix: str
    output: str | None
    max_output: int
    deadline: float
    cancelled: Callable[[], bool] | None

    def check(self):
        if self.cancelled and self.cancelled():
            raise CancelledError
        if time.monotonic() >= self.deadline:
            raise ConversionError("timeout")

    @property
    def executable(self) -> Path:
        if self.tool == "soffice":
            return Path("libreoffice/program", "vai-impress.exe" if os.name == "nt" else "soffice.bin")
        return Path("bin", self.tool + (".exe" if os.name == "nt" else ""))

    def arguments(self, source: Path, out: Path, home: Path) -> list[str]:
        if self.tool == "soffice":
            flags = [
                "-env:UserInstallation=" + (home / "profile").as_uri(),
                "--headless", "--nologo", "--nodefault", "--nolockcheck",
                "--norestore", "--nofirststartwizard",
            ]
        else:
            flags = ["-protocol_whitelist", "file,pipe", "-max_pixels", "40000000", "-threads", "1"]
        paths = {"{input}": str(source), "{outdir}": str(out), "{output}": str(out / (self.output or ""))}
        return [*flags, *(paths.get(arg, arg) for arg in self.args)]


def _read(path: Path, maximum: int) -> bytes:
    """Reject redirects, special files and hard links before opening any returned file."""
    before = checked_path(path.absolute()).lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ConversionError("invalid")
    if before.st_size > maximum:
        raise ConversionError("limit")
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ConversionError("invalid")
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ConversionError("limit")
    return data


def _check_output(directory: Path, maximum: int):
    total = 0
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:  # LibreOffice renames its temporary file on completion.
                continue
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ConversionError("failed")
            total += info.st_size
            if index >= 16 or total > maximum:
                raise ConversionError("limit")


def _execute(platform, job: Job, root: Path, data: bytes) -> bytes:
    # A pipe supplies backpressure. Never let communicate() buffer arbitrary output,
    # and never pass an inherited host file or a console to the converter.
    received = bytearray()
    failed = threading.Event()
    read, write = os.pipe()
    with os.fdopen(read, "rb", buffering=0) as source, os.fdopen(write, "wb", buffering=0) as sink:
        def drain():
            try:
                while chunk := source.read(64 << 10):
                    if len(received) + len(chunk) > job.max_output:
                        failed.set()
                        return
                    received.extend(chunk)
            except OSError:
                failed.set()

        # Reap the job and close the last writer before joining the reader.
        with ExitStack() as threads, platform.prepare(job, root, data) as launch:
            reader = threading.Thread(target=drain, name="conversion-stdout", daemon=True)
            reader.start()
            threads.callback(reader.join, timeout=2)
            threads.callback(sink.close)
            for attempt in range(2):
                job.check()
                with launch(sink.fileno()) as poll:
                    while (code := poll()) is None:
                        job.check()
                        if failed.is_set():
                            raise ConversionError("limit")
                        if job.output:
                            _check_output(root / "out", job.max_output)
                        time.sleep(0.02)
                # A blank LibreOffice profile can request exactly one restart.
                # Reuse only this conversion's profile, lease and deadline.
                if attempt or code != 81 or job.tool != "soffice":
                    break
        job.check()
        if failed.is_set():
            raise ConversionError("limit")
        if code or reader.is_alive():
            error = ConversionError("failed")
            error.add_note(f"{job.tool} exit {code}")
            raise error
    if not job.output:
        return bytes(received)
    out = root / "out"
    _check_output(out, job.max_output)
    path = out / job.output
    if list(out.iterdir()) != [path]:
        raise ConversionError("failed")
    return _read(path, job.max_output)


def run_converter(tool: str, args: Sequence[str], *, source: Path | bytes, suffix: str,
                  tools: Path, output: str | None = None, max_output: int = 64 << 20,
                  timeout: float = 60, cancelled: Callable[[], bool] | None = None) -> bytes:
    """Arguments are application constants. Substitute only whole {input}, {outdir} and {output} tokens."""
    if (tool not in ("soffice", "ffmpeg", "ffprobe") or not isinstance(tools, Path)
            or not isinstance(suffix, str) or not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix)
            or output != ("input.pdf" if tool == "soffice" else None)
            or type(timeout) not in (int, float) or not 0 < timeout <= 120
            or type(max_output) is not int or not 0 < max_output <= _MAX_OUTPUT
            or not isinstance(source, (Path, bytes)) or not isinstance(args, Sequence) or isinstance(args, str)
            or any(not isinstance(arg, str) or "\0" in arg for arg in args)):
        raise ConversionError("invalid")
    job = Job(tool, tools.absolute(), tuple(args), suffix, output, max_output,
              time.monotonic() + timeout, cancelled)
    job.check()
    if sys.platform == "linux":
        from . import conversion_sandbox_linux as platform
    elif sys.platform == "win32":
        from . import conversion_sandbox_windows as platform
    else:
        raise ConversionError("unavailable")
    try:
        if not checked_path(job.tools / job.executable).is_file():
            raise ConversionError("unavailable")
        with platform.lease(job), tempfile.TemporaryDirectory(prefix="vai-convert-") as temporary:
            job.check()
            data = source if isinstance(source, bytes) else _read(source, _MAX_INPUT)
            if len(data) > _MAX_INPUT:
                raise ConversionError("limit")
            return _execute(platform, job, checked_path(Path(temporary)), data)
    except ConversionError:
        raise
    except (OSError, ValueError) as exc:
        error = ConversionError("unavailable")
        if isinstance(exc, OSError):
            error.add_note(f"OS error {getattr(exc, 'winerror', exc.errno)}")
        raise error from None
