"""Windows x64. Zero-capability AppContainer and a bounded Job for each converter."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes as C
from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR, LPWSTR, WORD
import json
import msvcrt
import os
from pathlib import Path
import stat
import subprocess
import time
import uuid

from vastarmorai_mcp_runtime.paths import checked_path

from ..processes import WindowsJob
from .conversion_sandbox import CPU_SECONDS, MEMORY, SCRATCH, ConversionError, Job

_PTR = C.c_void_p
_SIZE = C.c_size_t
_KERNEL = C.WinDLL("kernel32", use_last_error=True)
_SECURITY = C.WinDLL("advapi32", use_last_error=True)
_USERENV = C.WinDLL("userenv", use_last_error=True)


def _api(library, name, result, *args):
    fn = getattr(library, name)
    fn.argtypes, fn.restype = args, result
    return fn


def _require(success, operation=""):
    if not success:
        error = C.WinError(C.get_last_error())
        if operation:
            error.add_note(operation)
        raise error


def _profile_result(result, operation):
    if result < 0:
        error = ConversionError("unavailable")
        error.add_note(f"{operation} HRESULT 0x{result & 0xffffffff:08x}")
        raise error


def _profile_root(name, sid) -> Path:
    # Ask Windows about the SID we just created. Never construct a host path
    # from the caller's LOCALAPPDATA or trust a converter-provided path.
    folder = LPWSTR()
    get = _api(_USERENV, "GetAppContainerFolderPath", C.c_long, LPCWSTR, _PTR)
    _profile_result(get(_sid_text(sid), C.byref(folder)), "GetAppContainerFolderPath")
    try:
        root = checked_path(Path(folder.value))
    finally:
        _api(C.WinDLL("ole32"), "CoTaskMemFree", None, _PTR)(folder)
    if root.name.casefold() == "ac":
        root = root.parent
    if root.name.casefold() != name.casefold() or not root.is_dir():
        error = ConversionError("unavailable")
        error.add_note("Unexpected AppContainer profile directory")
        raise error
    return root


def _remove_profile(name, root=None):
    delete = _api(_USERENV, "DeleteAppContainerProfile", C.c_long, LPCWSTR)
    for attempt in range(6):
        result = delete(name)
        if result >= 0:
            break
        if attempt < 5:
            time.sleep(0.05 * (attempt + 1))
    _profile_result(result, "DeleteAppContainerProfile")
    if root is not None:
        for attempt in range(6):
            try:
                root.lstat()
            except FileNotFoundError:
                return
            time.sleep(0.05 * (attempt + 1))
        error = ConversionError("unavailable")
        error.add_note("AppContainer profile still present after deletion")
        raise error


_close = _api(_KERNEL, "CloseHandle", BOOL, HANDLE)
_free = _api(_KERNEL, "LocalFree", _PTR, _PTR)
_wait = _api(_KERNEL, "WaitForSingleObject", DWORD, HANDLE, DWORD)


class _Startup(C.Structure):
    # STARTUPINFOEXW contains STARTUPINFOW followed by lpAttributeList.
    _fields_ = [
        ("cb", DWORD), ("reserved", LPWSTR), ("desktop", LPWSTR), ("title", LPWSTR),
        ("geometry", DWORD * 7), ("flags", DWORD), ("show", WORD), ("reserved_size", WORD),
        ("reserved_data", _PTR), ("stdin", HANDLE), ("stdout", HANDLE), ("stderr", HANDLE),
        ("attributes", _PTR),
    ]


class _Process(C.Structure):
    _fields_ = [("process", HANDLE), ("thread", HANDLE), ("pid", DWORD), ("tid", DWORD)]


class _Capabilities(C.Structure):
    _fields_ = [("sid", _PTR), ("capabilities", _PTR), ("count", DWORD), ("reserved", DWORD)]


class _BasicLimits(C.Structure):
    _fields_ = [
        ("process_time", C.c_int64), ("job_time", C.c_int64), ("flags", DWORD),
        ("min_working_set", _SIZE), ("max_working_set", _SIZE), ("processes", DWORD),
        ("affinity", _SIZE), ("priority", DWORD), ("scheduling", DWORD),
    ]


class _Limits(C.Structure):
    _fields_ = [
        ("basic", _BasicLimits), ("io", C.c_uint64 * 6), ("process_memory", _SIZE),
        ("job_memory", _SIZE), ("peak_process", _SIZE), ("peak_job", _SIZE),
    ]


@contextmanager
def lease(job: Job):
    mutex = _api(_KERNEL, "CreateMutexW", HANDLE, _PTR, BOOL, LPCWSTR)(
        None, False, r"Local\VastarmorAI.Conversion"
    )
    _require(mutex)
    try:
        while True:
            job.check()
            status = _wait(mutex, 20)
            if status in (0, 0x80):  # WAIT_OBJECT_0, WAIT_ABANDONED
                break
            _require(status == 0x102)
        try:
            yield
        finally:
            _require(_api(_KERNEL, "ReleaseMutex", BOOL, HANDLE)(mutex))
    finally:
        _close(mutex)


def _job(stack: ExitStack) -> WindowsJob:
    job = WindowsJob()
    stack.callback(job.close)
    limits = _Limits()
    # JOB_TIME | ACTIVE_PROCESS | JOB_MEMORY | KILL_ON_JOB_CLOSE.
    limits.basic.flags = 0x4 | 0x8 | 0x200 | 0x2000
    limits.basic.job_time = CPU_SECONDS * 10_000_000
    limits.basic.processes = 1  # LibreOfficeKit runs in the one-shot bridge.
    limits.job_memory = MEMORY
    _require(job.kernel.SetInformationJobObject(job.handle, 9, C.byref(limits), C.sizeof(limits)))
    return job


def _poll(job: WindowsJob, process):
    # JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION is 48 bytes of accounting
    # followed by IO_COUNTERS. Count all writes, including scratch and pipes.
    accounting = (C.c_uint64 * 12)()
    _require(job.kernel.QueryInformationJobObject(job.handle, 8, accounting, C.sizeof(accounting), None))
    if accounting[6 + 4] > SCRATCH:
        raise ConversionError("limit")
    status = _wait(process, 0)
    if status == 0x102:  # WAIT_TIMEOUT
        return None
    _require(status == 0)
    code = DWORD()
    _require(_api(_KERNEL, "GetExitCodeProcess", BOOL, HANDLE, _PTR)(process, C.byref(code)))
    return code.value


def _token_info(process, kind):
    token = HANDLE()
    _require(_api(_SECURITY, "OpenProcessToken", BOOL, HANDLE, DWORD, _PTR)(
        process, 8, C.byref(token)  # TOKEN_QUERY
    ))
    try:
        buffer = C.create_string_buffer(4096)
        _require(_api(_SECURITY, "GetTokenInformation", BOOL, HANDLE, DWORD, _PTR, DWORD, _PTR)(
            token, kind, buffer, len(buffer), C.byref(DWORD())
        ), f"GetTokenInformation({kind})")
        return buffer
    finally:
        _close(token)


def _read_grant(token, package: str) -> bool:
    # Both DACLs grant FILE_READ_DATA to Everyone for the ordinary user check.
    # Only the package SID differs in the second, restricted-token access check.
    sddl = f"O:SYG:SYD:P(A;;0x1;;;WD)(A;;0x1;;;{package})"
    descriptor = _PTR()
    _require(_api(_SECURITY, "ConvertStringSecurityDescriptorToSecurityDescriptorW",
                  BOOL, LPCWSTR, DWORD, _PTR, _PTR)(sddl, 1, C.byref(descriptor), None))
    try:
        mapping = (DWORD * 4)(0x120089, 0x120116, 0x1200a0, 0x1f01ff)  # File GENERIC_MAPPING
        privileges = C.create_string_buffer(4096)
        size, granted, allowed = DWORD(len(privileges)), DWORD(), BOOL()
        check = _api(_SECURITY, "AccessCheck", BOOL, _PTR, HANDLE, DWORD, _PTR, _PTR, _PTR, _PTR, _PTR)
        _require(check(descriptor, token, 1, mapping, privileges, C.byref(size),
                       C.byref(granted), C.byref(allowed)), "AccessCheck")
        return bool(allowed.value)
    finally:
        _free(descriptor)


def _package_access(process, sid) -> tuple[bool, bool]:
    # TokenIsLessPrivilegedAppContainer (46) can return ERROR_INVALID_PARAMETER.
    # Check the effective policy of the suspended token without impersonating it.
    with ExitStack() as stack:
        primary, token = HANDLE(), HANDLE()
        _require(_api(_SECURITY, "OpenProcessToken", BOOL, HANDLE, DWORD, _PTR)(
            process, 0x0a, C.byref(primary)  # TOKEN_QUERY | TOKEN_DUPLICATE
        ), "OpenProcessToken")
        stack.callback(_close, primary)
        _require(_api(_SECURITY, "DuplicateToken", BOOL, HANDLE, DWORD, _PTR)(
            primary, 1, C.byref(token)  # SecurityIdentification
        ), "DuplicateToken")
        stack.callback(_close, token)
        return _read_grant(token, _sid_text(sid)), _read_grant(token, "S-1-15-2-1")


def _verify(process, sid, job: WindowsJob, *, office: bool):
    member = BOOL()
    _require(_api(_KERNEL, "IsProcessInJob", BOOL, HANDLE, HANDLE, _PTR)(
        process, job.handle, C.byref(member)
    ))
    # TokenIsAppContainer, TokenCapabilities, TokenAppContainerSid.
    groups = _token_info(process, 30)
    flags = [DWORD.from_buffer(_token_info(process, 29)).value, DWORD.from_buffer(groups).value]
    package = _token_info(process, 31)
    equal = _api(_SECURITY, "EqualSid", BOOL, _PTR, _PTR)
    _require(equal(_PTR.from_buffer(package), sid), "EqualSid")
    access = _package_access(process, sid)
    if not member.value or flags != [1, 0] or access != (True, office):
        error = ConversionError("unavailable")
        error.add_note(f"Job {member.value}, AppContainer/capabilities {flags}, package/all packages read {access}")
        raise error


def _sid_text(sid) -> str:
    text = LPWSTR()
    _require(_api(_SECURITY, "ConvertSidToStringSidW", BOOL, _PTR, _PTR)(sid, C.byref(text)))
    try:
        return text.value
    finally:
        _free(text)


def _access(path: Path, owner: str, package: str, *, write=False):
    # Only new disposable directories get these ACLs. Restrict inheritance to
    # the user, SYSTEM and the unique package SID. Only scratch gets a low label.
    mask = "0x1301bf" if write else "FRFX"
    sddl = f"D:P(A;OICI;FA;;;{owner})(A;OICI;FA;;;SY)(A;OICI;{mask};;;{package})"
    flags = 0x80000004  # PROTECTED_DACL_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    if write:
        sddl += "S:(ML;OICI;NW;;;LW)"
        flags |= 0x10  # LABEL_SECURITY_INFORMATION
    descriptor = _PTR()
    _require(_api(_SECURITY, "ConvertStringSecurityDescriptorToSecurityDescriptorW",
                  BOOL, LPCWSTR, DWORD, _PTR, _PTR)(sddl, 1, C.byref(descriptor), None))
    try:
        _require(_api(_SECURITY, "SetFileSecurityW", BOOL, LPCWSTR, DWORD, _PTR)(
            str(path), flags, descriptor
        ))
    finally:
        _free(descriptor)


_OFFICE_SECURITY = b"""<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
 <item oor:path="/org.openoffice.Office.Common/Misc">
  <prop oor:name="UseDocumentOOoLockFile" oor:op="fuse"><value>false</value></prop>
  <prop oor:name="TempFileNextToLocalFile" oor:op="fuse"><value>false</value></prop>
  <prop oor:name="UseSystemFileDialog" oor:op="fuse"><value>false</value></prop>
 </item>
 <item oor:path="/org.openoffice.Office.Common/Security/Scripting">
  <prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop>
  <prop oor:name="DisableActiveContent" oor:op="fuse"><value>true</value></prop>
  <prop oor:name="DisablePythonRuntime" oor:op="fuse"><value>true</value></prop>
  <prop oor:name="DisableOLEAutomation" oor:op="fuse"><value>true</value></prop>
  <prop oor:name="BlockUntrustedRefererLinks" oor:op="fuse"><value>true</value></prop>
  <prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>
 </item>
</oor:items>"""


def _validate_impress(job: Job):
    # The public converter request is shared with Linux. Never forward filter
    # strings, source paths, arbitrary CLI options or UNO commands to the kit.
    args = job.args
    if (job.suffix != ".pptx" or job.output != "input.pdf" or len(args) != 5 or args[0] != "--convert-to"
            or args[2:] != ("--outdir", "{outdir}", "{input}")):
        raise ConversionError("invalid")
    if args[1] == "pdf:impress_pdf_Export":
        return
    prefix = "pdf:impress_pdf_Export:"
    expected = {key: {"type": "boolean", "value": "false"}
                for key in ("ExportHiddenSlides", "ExportNotesPages")}
    if not args[1].startswith(prefix) or json.loads(args[1][len(prefix):]) != expected:
        raise ConversionError("invalid")


def _stage(job: Job, root: Path, data: bytes, sid, profile: Path) -> tuple[Path, list[str], dict[str, str]]:
    if job.tool == "soffice":
        _validate_impress(job)
    owner = _token_info(HANDLE(-1), 1)  # Current process, TokenUser
    access = _sid_text(_PTR.from_buffer(owner)), _sid_text(sid)
    _access(root, *access)
    home, out = root / "home", root / "out"
    temporary = home / "Temp"
    for directory in (home, out, temporary):
        directory.mkdir()
        _access(directory, *access, write=True)
    # Windows can rewrite TEMP and TMP during AppContainer initialization.
    # Prepare the per-SID location before launch, within this disposable profile.
    package_temp = checked_path(profile / "AC" / "Temp")
    package_temp.mkdir(parents=True, exist_ok=True)
    _access(checked_path(package_temp), *access, write=True)
    # An AppContainer can expand its AC\Temp relative to the process's
    # LOCALAPPDATA. Keep that layout entirely under this job's private HOME.
    local, roaming = home / "AppData" / "Local", home / "AppData" / "Roaming"
    local_temp = local / "Packages" / profile.name / "AC" / "Temp"
    local_temp.mkdir(parents=True)
    roaming.mkdir()
    source = root / ("input" + job.suffix)
    source.write_bytes(data)
    tools = root / "tools"
    executable = tools / job.executable

    def copy(item: Path):
        # Create files under the inherited package ACL. CopyFile2 can copy security
        # metadata from the installed files, which do not grant this random SID.
        with item.open("rb") as src, (tools / item.relative_to(job.tools)).open("xb") as dst:
            while chunk := src.read(1 << 20):
                job.check()
                dst.write(chunk)

    # Never add a package ACE to the installed tree or hard-link a user file.
    # The FFmpeg builds are self-contained. Impress loads its adjacent runtime.
    if job.tool == "soffice":
        pending = [job.tools / "libreoffice"]
        while pending:
            directory = pending.pop()
            (tools / directory.relative_to(job.tools)).mkdir(parents=True)
            for item in directory.iterdir():
                job.check()
                info = item.lstat()
                if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise ConversionError("unavailable")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(item)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    copy(item)
                else:
                    raise ConversionError("unavailable")
    else:
        executable.parent.mkdir(parents=True)
        copy(job.tools / job.executable)
    windows = C.create_unicode_buffer(32768)
    size = _api(_KERNEL, "GetWindowsDirectoryW", DWORD, LPWSTR, DWORD)(windows, len(windows))
    _require(0 < size < len(windows))
    env = {"HOME": str(home), "USERPROFILE": str(home), "APPDATA": str(roaming),
           "LOCALAPPDATA": str(local), "TEMP": str(local_temp), "TMP": str(local_temp),
           "TMPDIR": str(temporary)}
    env.update({"SystemRoot": windows.value, "WINDIR": windows.value,
                "PATH": str(executable.parent) + ";" + str(Path(windows.value) / "System32")})
    if job.tool == "soffice":
        # In addition to the read-only package DACL, advertise the staged
        # copy's read-only status to Windows clients before opening it.
        source.chmod(stat.S_IREAD)
        user = home / "profile" / "user"
        user.mkdir(parents=True)
        (user / "registrymodifications.xcu").write_bytes(_OFFICE_SECURITY)
        # Kit parses a colon-separated list of native paths and skips empty
        # entries. A separator survives Windows CRT startup and allows no files.
        env["LOK_ALLOWED_EXTREF_PATHS"] = ":"
        env["SAL_LOK_OPTIONS"] = "unipoll"  # The bridge owns the native event loop.
        env.update(dict.fromkeys(("SAL_DISABLE_OPENCL", "SAL_DISABLESKIA", "SAL_DISABLEGL",
                                  "SAL_DISABLE_PRINTERLIST", "SAL_DISABLE_DEFAULTPRINTER",
                                  "SAL_DISABLE_USERMIGRATION", "SAL_NOLOCK_PROFILE",
                                  "OOO_DISABLE_RECOVERY"), "1"))
        return executable, [], env
    return executable, job.arguments(source, out, home), env


def _attributes(stack: ExitStack, items):
    initialize = _api(_KERNEL, "InitializeProcThreadAttributeList", BOOL, _PTR, DWORD, DWORD, _PTR)
    size = _SIZE()
    initialize(None, len(items), 0, C.byref(size))
    _require(size.value)
    attributes = C.create_string_buffer(size.value)
    _require(initialize(attributes, len(items), 0, C.byref(size)))
    stack.callback(_api(_KERNEL, "DeleteProcThreadAttributeList", None, _PTR), attributes)
    update = _api(_KERNEL, "UpdateProcThreadAttribute", BOOL, _PTR, DWORD, _SIZE, _PTR, _SIZE, _PTR, _PTR)
    for key, value in items:
        _require(update(attributes, 0, key, C.byref(value), C.sizeof(value), None, None),
                 f"UpdateProcThreadAttribute(0x{key:x})")
    return C.addressof(attributes)


def _start(executable, args, env, stdout: int, sid, job: WindowsJob, *, office: bool) -> _Process:
    with ExitStack() as startup:
        null = startup.enter_context(open(os.devnull, "r+b", buffering=0))
        handles = (HANDLE * 2)(msvcrt.get_osfhandle(null.fileno()), msvcrt.get_osfhandle(stdout))
        for handle in handles:
            os.set_handle_inheritable(handle, True)
            startup.callback(os.set_handle_inheritable, handle, False)
        info = _Startup()
        info.cb, info.flags = C.sizeof(info), 0x101  # STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW (SW_HIDE)
        info.stdin = info.stderr = handles[0]
        info.stdout = handles[1]
        items = [
            (0x20002, handles),                          # HANDLE_LIST
            (0x20009, _Capabilities(sid, None, 0, 0)),   # SECURITY_CAPABILITIES
            (0x2000D, HANDLE(job.handle)),               # JOB_LIST
        ]
        # Impress uses Windows side-by-side activation and MPR at startup.
        # They require the normal AppContainer system runtime grants. Both
        # policies have zero capabilities and are verified before resume.
        if not office:
            items.append((0x2000F, DWORD(1)))             # ALL_APPLICATION_PACKAGES_OPT_OUT
        info.attributes = _attributes(startup, items)
        command = C.create_unicode_buffer(subprocess.list2cmdline([str(executable), *args]))
        # CreateProcessW needs a UTF-16 environment block with embedded NULs
        # and a final empty string. Preserve every entry and surrogate pair.
        entries = "".join(f"{key}={env[key]}\0" for key in sorted(env, key=str.upper))
        block = C.create_string_buffer((entries + "\0").encode("utf-16-le"))
        process = _Process()
        create = _api(_KERNEL, "CreateProcessW", BOOL, LPCWSTR, LPWSTR, _PTR, _PTR, BOOL,
                      DWORD, _PTR, LPCWSTR, _PTR, _PTR)
        flags = 0x08000000 | 0x80000 | 0x400 | 4  # NO_WINDOW, EXTENDED_STARTUPINFO, UNICODE, SUSPENDED
        if not executable.is_file() or not executable.parent.is_dir():
            raise FileNotFoundError("Missing staged executable")
        _require(create(str(executable), command, None, None, True, flags, block,
                        str(executable.parent), C.byref(info), C.byref(process)), "CreateProcessW")
        return process


@contextmanager
def prepare(job: Job, root: Path, data: bytes):
    with ExitStack() as stack:
        # A SID alone does not initialize the AppContainer's per-user object namespace.
        # Create it without capabilities, never reuse an existing profile, and remove
        # only our successful creation after the Job and process handles are closed.
        name = "VastarmorAI.Conversion." + uuid.uuid4().hex
        sid = _PTR()
        create = _api(_USERENV, "CreateAppContainerProfile", C.c_long,
                      LPCWSTR, LPCWSTR, LPCWSTR, _PTR, DWORD, _PTR)
        _profile_result(create(name, name, name, None, 0, C.byref(sid)), "CreateAppContainerProfile")
        profile = None
        stack.callback(lambda: _remove_profile(name, profile))
        stack.callback(_api(_SECURITY, "FreeSid", _PTR, _PTR), sid)
        profile = _profile_root(name, sid)
        executable, args, env = _stage(job, root, data, sid, profile)
        limits = _job(stack)
        yield lambda stdout: _launch(executable, args, env, stdout, sid, limits, office=job.tool == "soffice")


@contextmanager
def _launch(executable, args, env, stdout, sid, limits, *, office: bool):
    with ExitStack() as stack:
        process = _start(executable, args, env, stdout, sid, limits, office=office)
        stack.callback(_close, process.process)
        stack.callback(_close, process.thread)
        try:
            _require(process.pid and _api(_KERNEL, "GetProcessId", DWORD, HANDLE)(process.process)
                     == process.pid, "GetProcessId")
            _verify(process.process, sid, limits, office=office)
            _require(_api(_KERNEL, "ResumeThread", DWORD, HANDLE)(process.thread) == 1)
            yield lambda: _poll(limits, process.process)
        finally:
            if _wait(process.process, 0) != 0:
                limits.terminate()
            _require(_wait(process.process, 5000) == 0)
