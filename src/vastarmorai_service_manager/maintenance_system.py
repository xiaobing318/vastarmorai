"""Native registration checks and the two privileged package manager boundaries."""

from __future__ import annotations

import ctypes
import os
import re
import stat
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from . import __version__, lifecycle_gate
from .update_package import Package, inspect_package, version_key

WINDOWS = os.name == "nt"
GUID = re.compile(r"\{[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}\}")
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


class RebootRequired(RuntimeError):
    """The native installer did not commit a runnable generation yet."""


@dataclass(frozen=True)
class Installation:
    version: str
    product_code: str = ""
    generation: str = ""

    @property
    def directory(self) -> Path:
        version_key(self.version)
        if WINDOWS:
            from .lifecycle_gate import local_app_data

            return local_app_data() / "Programs" / "vastarmorai" / self.version
        return Path("/usr/lib/vastarmorai") / self.version

    def command(self, role: str) -> Path:
        name = f"vastarmorai-{role}"
        if WINDOWS:
            return self.directory / (name + ".exe")
        return Path("/usr/bin") / name


def child_environment(*, preserve_auth: bool = False) -> dict[str, str]:
    """Do not leak the temporary onefile runtime's libraries into another installation."""
    env = os.environ.copy()
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if not preserve_auth:
        env.pop("LLAMA_API_KEY", None)
        env.pop("LLAMA_ARG_API_KEY_FILE", None)
    if override := env.get("VASTARMORAI_STATE_DIR"):
        env["VASTARMORAI_STATE_DIR"] = str(Path(override).expanduser().resolve())
    if not WINDOWS:
        env.pop("LD_LIBRARY_PATH", None)
        if original := env.pop("LD_LIBRARY_PATH_ORIG", None):
            env["LD_LIBRARY_PATH"] = original
    return env


def _windows_installation() -> Installation | None:
    import winreg

    try:
        registry = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\vastarmorai", 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        )
    except FileNotFoundError:
        return None
    with registry:
        try:
            code = winreg.QueryValueEx(registry, "ProductCode")[0]
        except FileNotFoundError:
            return None
        version = winreg.QueryValueEx(registry, "Version")[0]
        directory = Path(winreg.QueryValueEx(registry, "InstallDir")[0])
    registered = Installation(version, code, lifecycle_gate.generation())
    if not GUID.fullmatch(code) or registered.directory != directory:
        raise RuntimeError("Windows 安装登记与预期位置不一致")
    msi = ctypes.WinDLL("msi.dll")
    value = ctypes.create_unicode_buffer(64)
    length = ctypes.c_uint(len(value))
    if (msi.MsiQueryProductStateW(code) != 5
            or msi.MsiGetProductInfoW(code, "VersionString", value, ctypes.byref(length))
            or value.value != version):
        raise RuntimeError("无法核对 Windows Installer 产品登记")
    return registered


def _debian_installation() -> Installation | None:
    query = subprocess.run(
        ["/usr/bin/dpkg-query", "--show", "--showformat=${db:Status-Status}\t${Version}\t${Architecture}",
         "vastarmorai"],
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=15,
    )
    if query.returncode == 1 and "no packages found matching vastarmorai" in query.stderr:
        return None
    if query.returncode:
        raise RuntimeError("无法查询 dpkg 安装状态")
    status, version, architecture = query.stdout.split("\t")
    if status in {"config-files", "not-installed"}:
        return None
    if (status != "installed" or architecture != "amd64"
            or Path("/var/lib/vastarmorai/version").read_text(encoding="ascii").strip() != version):
        raise RuntimeError("DEB 安装未完成或版本登记不一致")
    return Installation(version, generation=lifecycle_gate.generation())


def registration() -> Installation | None:
    return _windows_installation() if WINDOWS else _debian_installation()


def verify_installation(expected: str) -> Installation:
    registered = registration()
    if registered is None or registered.version != expected:
        raise RuntimeError(f"安装登记与预期版本 {expected} 不一致")
    if not all(registered.command(role).is_file() for role in ("cli", "gui")):
        raise RuntimeError("缺少已安装的 GUI 或 CLI")
    result = subprocess.run(
        [registered.command("cli"), "--Version"], env=child_environment(), capture_output=True,
        text=True, encoding="utf-8", creationflags=NO_WINDOW, timeout=30,
    )
    if result.returncode or result.stdout.strip() != f"vastarmorai-cli {expected}":
        raise RuntimeError("程序版本与安装登记不一致")
    return registered


def verify_removed(previous: Installation) -> None:
    if registration() is not None or any(previous.command(role).exists() for role in ("cli", "gui")):
        raise RuntimeError("无法确认卸载完成，保留用户数据")
    # INSTALLSTATE_ABSENT can also mean installed for a different Windows user.
    if WINDOWS and ctypes.WinDLL("msi.dll").MsiQueryProductStateW(previous.product_code) not in {-1, 2}:
        raise RuntimeError("Windows Installer 仍存在产品登记，保留用户数据")


def verify_package(package: Package) -> None:
    if version_key(package.version) <= version_key(__version__):
        raise RuntimeError("仅支持安装比当前版本更高的更新")
    if inspect_package(package.path) != package:
        raise RuntimeError("安装包的版本、大小或 SHA-256 与确认时不同")


@contextmanager
def _locked_msi(package: Package) -> Iterator[None]:
    """Deny writes and replacements between the final hash check and msiexec exit."""
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
        wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(package.path), 0x80000000, 1, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        verify_package(package)
        yield
    finally:
        kernel.CloseHandle(handle)


def _msiexec(installation: Installation, package: Package | None) -> int:
    executable = Path(os.environ["SystemRoot"]) / "System32" / "msiexec.exe"
    arguments = ["/i", package.path] if package else ["/x", installation.product_code]
    if installation.generation:
        arguments.append(f"VASTARMORAIOLDGENERATION={installation.generation}")
    return subprocess.run(
        [executable, *arguments, "/passive", "/norestart"], env=child_environment(),
        stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
    ).returncode


def _pkexec(installation: Installation, package: Package | None) -> int:
    command = ["/usr/bin/pkexec", "--disable-internal-agent", "/usr/lib/vastarmorai/maintain"]
    if package is None:
        return subprocess.run(
            [*command, "remove", installation.version, installation.generation], env=child_environment(), stdin=subprocess.DEVNULL,
        ).returncode
    # The root-owned receiver independently verifies the bytes, identity and both versions.
    def open_package(path, flags):
        return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(package.path, "rb", opener=open_package) as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != package.size:
            raise RuntimeError("安装包在维护期间发生了变化")
        return subprocess.run(
            [*command, "upgrade", installation.version, installation.generation, package.version, package.sha256],
            env=child_environment(), stdin=stream,
        ).returncode


def apply(previous: Installation, package: Package | None) -> None:
    if verify_installation(previous.version) != previous:
        raise RuntimeError("准备维护期间安装登记已变化")
    if WINDOWS and package is not None:
        with _locked_msi(package):
            result = _msiexec(previous, package)
    else:
        result = _msiexec(previous, package) if WINDOWS else _pkexec(previous, package)
    if WINDOWS and result in {1641, 3010}:
        lifecycle_gate.require_reboot(package.version if package else None)
        raise RebootRequired("系统要求重新启动，请重启后检查安装状态。已保留用户数据")
    if result:
        raise RuntimeError(f"系统未完成维护，退出码 {result}。请检查授权和软件包状态")



def notify(message: str) -> None:
    """Report a failure even when an uninstalled GUI is no longer available."""
    if WINDOWS:
        ctypes.windll.user32.MessageBoxW(None, message, "vastarmorai", 0x30)
    else:
        subprocess.run(
            ["/usr/bin/notify-send", "--urgency=critical", "vastarmorai", message],
            env=child_environment(), timeout=10, stdin=subprocess.DEVNULL,
        )
