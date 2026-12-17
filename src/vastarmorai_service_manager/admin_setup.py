"""Private, run-scoped files for initial administrator setup."""
from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

from vastarmorai_mcp_runtime.paths import checked_path

CODE_NAME = "admin-setup.code"
STAGING_NAME = ".admin-setup.code.tmp"


def _windows_private_file(path: Path) -> int:
    """Give only the process account access, including during file creation."""
    import ctypes as ct
    import msvcrt
    from ctypes import wintypes as wt

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    security = ct.WinDLL("advapi32", use_last_error=True)

    class Attributes(ct.Structure):
        _fields_ = [("length", wt.DWORD), ("descriptor", wt.LPVOID), ("inherit", wt.BOOL)]

    class AclSize(ct.Structure):
        _fields_ = [("ace_count", wt.DWORD), ("bytes_used", wt.DWORD), ("bytes_free", wt.DWORD)]

    def check(ok):
        if not ok:
            raise ct.WinError(ct.get_last_error())

    # TOKEN_USER begins with the SID pointer. A Windows SID is at most 68 bytes.
    token_user = ct.create_string_buffer(128)
    size = wt.DWORD()
    process_token = wt.HANDLE(-4)  # GetCurrentProcessToken pseudo-handle
    check(security.GetTokenInformation(process_token, 1, token_user, len(token_user), ct.byref(size)))
    sid = wt.LPVOID.from_buffer(token_user)
    acl = ct.create_string_buffer(128)
    check(security.InitializeAcl(acl, len(acl), 2))
    check(security.AddAccessAllowedAce(acl, 2, 0x1F01FF, sid))  # FILE_ALL_ACCESS
    descriptor = ct.create_string_buffer(64)
    check(security.InitializeSecurityDescriptor(descriptor, 1))
    check(security.SetSecurityDescriptorDacl(descriptor, True, acl, False))
    check(security.SetSecurityDescriptorControl(descriptor, 0x1000, 0x1000))  # SE_DACL_PROTECTED
    attributes = Attributes(ct.sizeof(Attributes), ct.addressof(descriptor), False)

    kernel.CreateFileW.restype = wt.HANDLE
    handle = wt.HANDLE(kernel.CreateFileW(
        str(path), 0x40020000, 0, ct.byref(attributes), 1, 0x80, None,  # GENERIC_WRITE | READ_CONTROL, CREATE_NEW
    ))
    check(handle.value != wt.HANDLE(-1).value)
    try:
        # Some filesystems ignore ACLs. Check the single allowed ACE on the
        # actual handle before writing a byte, instead of trusting creation.
        actual, info = wt.LPVOID(), wt.LPVOID()
        error = security.GetSecurityInfo(handle, 1, 4, None, None, ct.byref(actual), None, ct.byref(info))
        if error:
            raise ct.WinError(error)
        try:
            control, revision = wt.WORD(), wt.DWORD()
            check(security.GetSecurityDescriptorControl(info, ct.byref(control), ct.byref(revision)))
            if not control.value & 0x1000 or not actual.value:
                raise PermissionError("设置码文件没有独立的访问控制列表")
            expected, observed = AclSize(), AclSize()
            check(security.GetAclInformation(acl, ct.byref(expected), ct.sizeof(expected), 2))
            check(security.GetAclInformation(actual, ct.byref(observed), ct.sizeof(observed), 2))
            # Ignore the ACL header's allocation size. Compare all used ACE bytes.
            if (observed.ace_count != 1 or observed.bytes_used != expected.bytes_used
                    or ct.string_at(actual, observed.bytes_used)[8:] != acl.raw[8:expected.bytes_used]):
                raise PermissionError("无法验证设置码文件的私有权限")
        finally:
            kernel.LocalFree(info)
        return msvcrt.open_osfhandle(handle.value, os.O_WRONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        checked_path(path).unlink(missing_ok=True)
        raise


def _check_directory(directory: Path) -> None:
    info = checked_path(directory).lstat()
    if os.name != "nt" and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700):
        raise PermissionError("设置码运行目录必须私有且归当前账户所有")


def _check_file(info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise PermissionError("设置码必须使用独立的普通文件")
    if os.name != "nt" and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600):
        raise PermissionError("设置码文件必须私有且归当前账户所有")


def publish(path: Path, code: str) -> os.stat_result:
    """Install a complete new code atomically. Never write through a preexisting file."""
    checked_path(path.parent).mkdir(parents=True, exist_ok=True, mode=0o700)
    _check_directory(path.parent)
    staged = checked_path(path.with_name(STAGING_NAME))
    if os.name == "nt":
        fd = _windows_private_file(staged)
    else:
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    info = None
    try:
        with os.fdopen(fd, "wb") as stream:
            info = os.fstat(fd)
            _check_file(info)
            stream.write((code + "\n").encode("ascii"))
            stream.flush()
            os.fsync(fd)
        check_identity(staged, info)
        os.replace(staged, checked_path(path))
        return info
    except BaseException:
        if info is not None:
            discard(staged, info)
        raise


def check_identity(path: Path, expected: os.stat_result) -> None:
    _check_directory(path.parent)
    current = checked_path(path).lstat()
    _check_file(current)
    if not os.path.samestat(expected, current):
        raise PermissionError("设置码文件已被替换")


def discard(path: Path, expected: os.stat_result) -> None:
    try:
        if os.path.samestat(expected, checked_path(path).lstat()):
            path.unlink()
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        # A spent code stays invalid. The supervisor retries during run cleanup.
        logging.getLogger(__name__).warning("设置码已作废，退出时重试清理文件")
