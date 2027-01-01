"""Process ownership, Windows jobs and POSIX process-group cleanup."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, IO

import psutil


def identity(pid: int, name: str = "") -> dict[str, Any]:
    process = psutil.Process(pid)
    executable = process.exe()
    if not executable:
        # Linux can clear /proc/<pid>/exe before the status becomes zombie.
        # An empty path must never turn into the caller's current directory.
        raise psutil.AccessDenied(pid)
    return {
        "name": name,
        "pid": pid,
        "createTime": process.create_time(),
        "executablePath": os.path.normcase(str(Path(executable).resolve())),
    }


def _has_exited(process: psutil.Process) -> bool:
    """Resolve exit races without treating unreadable live processes as dead."""
    try:
        return process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
    except (psutil.NoSuchProcess, ProcessLookupError):
        return True
    except (psutil.Error, OSError):
        return False


def identity_state(record: dict[str, Any] | None) -> str:
    if not record:
        return "dead"
    process = None
    try:
        process = psutil.Process(int(record["pid"]))
        if process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD} or (
            not abs(process.create_time() - float(record["createTime"])) < 0.001
        ):
            return "dead"
        executable = process.exe()
        if not executable:
            return "dead" if _has_exited(process) else "unknown"
        matched = os.path.normcase(str(Path(executable).resolve())) == os.path.normcase(
            str(Path(record["executablePath"]).resolve())
        )
        return "alive" if matched else "dead"
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "dead"
    except (psutil.Error, OSError, KeyError, ValueError, TypeError):
        if process is not None and _has_exited(process):
            return "dead"
        return "unknown"


def windows_programs_idle(programs: Path) -> bool:
    """Catch bootloaders and orphaned Qt processes that cannot hold a Python lease."""
    candidates = {
        "vastarmorai-gui.exe", "vastarmorai-cli.exe", "vastarmorai-maintenance.exe",
        "qtwebengineprocess.exe", "zstd.exe",
    }
    programs = programs.resolve()
    for process in psutil.process_iter(["name"]):
        if (process.info["name"] or "").lower() not in candidates:
            continue
        try:
            executable = process.exe()
            if not executable or Path(executable).resolve().is_relative_to(programs):
                return False
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except (psutil.Error, OSError):
            return False
    return True


def is_alive(record: dict[str, Any] | None) -> bool:
    return identity_state(record) == "alive"


def refresh_owned(record: dict[str, Any]) -> None:
    existing = {
        (item["pid"], item["createTime"]): item
        for item in record.get("ownedProcesses", [])
    }
    if is_alive(record):
        try:
            for process in psutil.Process(record["pid"]).children(recursive=True):
                try:
                    item = identity(process.pid, record.get("name", "") + "-child")
                    existing[(item["pid"], item["createTime"])] = item
                except (psutil.Error, OSError):
                    continue
        except psutil.Error:
            pass
    if os.name != "nt" and record.get("processGroup") and record.get("ownershipToken"):
        uncertain = []
        for candidate in psutil.process_iter():
            try:
                if os.getpgid(candidate.pid) != record["processGroup"]:
                    continue
                item = identity(candidate.pid, record.get("name", "") + "-group-child")
                key = (item["pid"], item["createTime"])
                # Use the identity already read. A second liveness check can race
                # with exit and misclassify our own leader as an unknown process.
                known_leader = (
                    key == (record["pid"], record.get("createTime"))
                    and item["executablePath"] == record.get("executablePath")
                )
                if key in existing or known_leader or (
                    candidate.environ().get("VASTARMORAI_PROCESS_TOKEN") == record["ownershipToken"]
                ):
                    if candidate.pid != record["pid"]:
                        existing[key] = item
                elif not _has_exited(candidate):
                    uncertain.append(candidate.pid)
            except (psutil.NoSuchProcess, ProcessLookupError):
                continue
            except (psutil.AccessDenied, PermissionError):
                # Only a confirmed member of this group can make cleanup uncertain.
                try:
                    if os.getpgid(candidate.pid) == record["processGroup"] and not _has_exited(candidate):
                        uncertain.append(candidate.pid)
                except ProcessLookupError:
                    pass
            except OSError:
                continue
        record["unverifiedGroupPids"] = uncertain
    record["ownedProcesses"] = list(existing.values())


def all_alive(record: dict[str, Any]) -> list[dict[str, Any]]:
    refresh_owned(record)
    members = [record, *record.get("ownedProcesses", [])]
    checked = [(item, identity_state(item)) for item in members]
    record["identityUncertain"] = any(status == "unknown" for _, status in checked)
    return [item for item, status in checked if status == "alive"]


def listener_ownership(
    host: str, port: int, record: dict[str, Any], *, expected_pid: int | None = None,
) -> str:
    # Linux may start listening between psutil's fd and TCP snapshots.
    # Recheck only an unidentified listener, never trust it without a PID.
    for attempt in range(3):
        owned = {item["pid"] for item in all_alive(record)}
        try:
            listeners = {
                item.pid
                for item in psutil.net_connections(kind="tcp")
                if item.status == psutil.CONN_LISTEN
                and item.laddr.port == port
                and item.laddr.ip in (host, "0.0.0.0", "::")
            }
        except (psutil.Error, OSError) as exc:
            raise RuntimeError(f"无法验证端口 {port} 的进程归属：{exc}") from exc
        if listeners != {None} or attempt == 2:
            break
        time.sleep(0.02)
    if not listeners:
        return "none"
    if expected_pid is not None and listeners != {expected_pid}:
        return "foreign"
    return "owned" if listeners <= owned else "foreign"


class WindowsJob:
    """Only suspended children created by this supervisor enter this job."""

    def __init__(self) -> None:
        self.handle = None
        if os.name != "nt":
            return
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self.kernel.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.TerminateJobObject.restype = wintypes.BOOL
        self.kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p,
        ]
        self.kernel.QueryInformationJobObject.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(
            self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def attach_and_resume(self, process: subprocess.Popen[bytes]) -> None:
        if self.handle is None:
            return
        handle = int(process._handle)
        if not self.kernel.AssignProcessToJobObject(self.handle, handle):
            raise ctypes.WinError(ctypes.get_last_error())
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(handle)
        if status != 0:
            raise OSError(f"NtResumeProcess failed: {status:#x}")

    def pids(self) -> list[int]:
        if self.handle is None:
            return []
        count = 32
        while count <= 65536:
            buffer = ctypes.create_string_buffer(8 + count * ctypes.sizeof(ctypes.c_size_t))
            if self.kernel.QueryInformationJobObject(self.handle, 3, buffer, len(buffer), None):
                actual = ctypes.c_uint32.from_buffer(buffer, 4).value
                return list((ctypes.c_size_t * actual).from_buffer(buffer, 8))
            error = ctypes.get_last_error()
            if error != 234:  # ERROR_MORE_DATA
                raise ctypes.WinError(error)
            count *= 2
        raise RuntimeError("Windows Job contains too many processes")

    def terminate(self) -> None:
        if self.handle is not None and not self.kernel.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class ManagedProcess:
    def __init__(self, process: subprocess.Popen[bytes], record: dict[str, Any]):
        self.process = process
        self.record = record
        self.threads: list[threading.Thread] = []

    def drain(self, callback: Callable[[str, str], None]) -> None:
        def copy(stream: IO[bytes], label: str) -> None:
            try:
                for line in iter(stream.readline, b""):
                    callback(label, line.decode("utf-8", errors="replace").rstrip("\r\n"))
            finally:
                stream.close()

        for stream, label in ((self.process.stdout, "stdout"), (self.process.stderr, "stderr")):
            assert stream is not None
            thread = threading.Thread(target=copy, args=(stream, label), daemon=True)
            thread.start()
            self.threads.append(thread)

    def join_output(self) -> None:
        for thread in self.threads:
            thread.join(timeout=5)
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


@contextmanager
def startup_handoff(options: dict[str, Any]) -> Iterator[None]:
    """Keep the boot lease alive if a parent dies before its frozen child imports Python."""
    from .lifecycle_gate import boot_handle

    handle = boot_handle()
    if handle is None:
        yield
    elif os.name != "nt":
        options["pass_fds"] = (handle,)
        yield
    else:
        import _winapi

        owner = _winapi.GetCurrentProcess()
        inherited = _winapi.DuplicateHandle(owner, handle, owner, 0, True, _winapi.DUPLICATE_SAME_ACCESS)
        try:
            options["startupinfo"] = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [inherited]})
            yield
        finally:
            _winapi.CloseHandle(inherited)


class AffinityUnavailable(OSError):
    """The Linux launcher could not apply the intended CPU set before exec."""


def _start_child(argv, cpus, **options):
    if not cpus:
        return subprocess.Popen(argv, **options)

    # Linux inherits the creating thread's mask. Use a disposable thread so the
    # supervisor, pipe readers and subsequent launches retain their original mask.
    from concurrent.futures import ThreadPoolExecutor

    def start():
        try:
            if not set(cpus) <= os.sched_getaffinity(0):
                raise OSError("启动线程的可用 CPU 已变化")
            os.sched_setaffinity(0, cpus)
            if os.sched_getaffinity(0) != set(cpus):
                raise OSError("未获得完整的模型 CPU 分配")
        except OSError as exc:
            raise AffinityUnavailable(str(exc)) from exc
        return subprocess.Popen(argv, **options)

    with ThreadPoolExecutor(1, thread_name_prefix="model-launch") as launcher:
        return launcher.submit(start).result()


def spawn_owned(
    argv: list[str],
    *,
    name: str,
    cwd: Path,
    job: WindowsJob,
    on_created: Callable[[dict[str, Any]], None],
    on_output: Callable[[str, str], None],
    env: dict[str, str] | None = None,
    cpus: tuple[int, ...] = (),
) -> ManagedProcess:
    options: dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | 0x00000004
    else:
        options["start_new_session"] = True
    child_environment = dict(os.environ if env is None else env)
    ownership_token = uuid.uuid4().hex
    child_environment["VASTARMORAI_PROCESS_TOKEN"] = ownership_token
    with startup_handoff(options) if name not in {"llama", "embedding"} else nullcontext():
        child = _start_child(
            argv, cpus, cwd=cwd, env=child_environment, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, **options,
        )
    # Retain group ownership even if the leader exits before identity is read.
    record: dict[str, Any] = {
        "name": name,
        "pid": child.pid,
        "ownedProcesses": [],
        "ownershipToken": ownership_token,
    }
    if os.name != "nt":
        record["processGroup"] = child.pid
    registration_attempted = False
    try:
        record.update(identity(child.pid, name))
        registration_attempted = True
        on_created(record)
        managed = ManagedProcess(child, record)
        managed.drain(on_output)
        job.attach_and_resume(child)
        return managed
    except BaseException as exc:
        if os.name == "nt":
            child.kill()
            child.wait(timeout=5)
        else:
            # Stop the known Popen child first so an unreadable leader identity
            # cannot prevent token-based discovery of its surviving descendants.
            errors: list[str] = []
            try:
                child.kill()
            except ProcessLookupError:
                pass
            except BaseException as cleanup_error:
                errors.append(f"停止启动进程失败：{cleanup_error}")
            try:
                child.wait(timeout=5)
            except BaseException as cleanup_error:
                errors.append(f"等待启动进程退出失败：{cleanup_error}")
            try:
                cleaned = terminate_owned(record)
            except BaseException as cleanup_error:
                cleaned = False
                errors.append(f"回收启动进程组失败：{cleanup_error}")
            if not cleaned:
                # The caller can retain this record even if persistence itself
                # fails. Never manufacture a creation time or executable path.
                exc.cleanup_record = record
                if not registration_attempted:
                    try:
                        on_created(record)
                    except BaseException as cleanup_error:
                        errors.append(f"保留启动失败进程记录失败：{cleanup_error}")
                errors.append(f"启动失败后的进程清理未完成，保留 PID {child.pid} 的归属记录")
            for error in errors:
                exc.add_note(error)
        for pipe in (child.stdout, child.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except BaseException as cleanup_error:
                    exc.add_note(f"关闭启动进程输出管道失败：{cleanup_error}")
        raise


def _wait_for_verified_members(record: dict[str, Any], deadline: float) -> list[dict[str, Any]] | None:
    """Wait through transient /proc exit states without signalling uncertain PIDs."""
    while True:
        members = all_alive(record)
        if not record.get("unverifiedGroupPids") and not record.get("identityUncertain"):
            return members
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.05, remaining))


def terminate_owned(record: dict[str, Any], timeout: float = 5.0) -> bool:
    """Recheck every identity before signalling and retain survivors for retry."""
    deadline = time.monotonic() + timeout
    members = _wait_for_verified_members(record, deadline)
    if members is None:
        return False
    if os.name != "nt" and any(
        _in_group(item, record.get("processGroup")) for item in members
    ):
        try:
            os.killpg(record["processGroup"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            return False
    for item in reversed(members):
        if is_alive(item):
            try:
                psutil.Process(item["pid"]).terminate()
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                return False
    while time.monotonic() < deadline:
        members = _wait_for_verified_members(record, deadline)
        if members is None:
            return False
        if not members:
            return True
        time.sleep(0.05)
    deadline = time.monotonic() + 3
    members = _wait_for_verified_members(record, deadline)
    if members is None:
        return False
    if os.name != "nt" and any(
        is_alive(item) and _in_group(item, record.get("processGroup")) for item in members
    ):
        try:
            os.killpg(record["processGroup"], signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            return False
    for item in reversed(members):
        if is_alive(item):
            try:
                psutil.Process(item["pid"]).kill()
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                return False
    while time.monotonic() < deadline:
        members = _wait_for_verified_members(record, deadline)
        if members is None:
            return False
        if not members:
            return True
        time.sleep(0.05)
    return (not all_alive(record) and not record.get("unverifiedGroupPids")
            and not record.get("identityUncertain"))


def _in_group(record: dict[str, Any], group: int | None) -> bool:
    if group is None or not is_alive(record):
        return False
    try:
        return os.getpgid(record["pid"]) == group
    except (ProcessLookupError, PermissionError):
        return False
