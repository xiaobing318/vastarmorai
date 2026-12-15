"""Dispatch the operation and options validated by the native developer entry point."""
from __future__ import annotations

import importlib.metadata
import os
import runpy
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def path(value: str) -> Path:
    # Keep lexical path components for archive link checks.
    return Path(value).expanduser().absolute()


def invoke_build(arguments: list[str]) -> int:
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "scripts/build-portable-package.py"), *arguments]
    if os.name == "posix":
        # Keep the public PID and the inherited build lock until all writers finish.
        os.chdir(ROOT)
        os.execv(sys.executable, command)
    code = subprocess.run(command, cwd=ROOT).returncode
    if code in (-2, 130, -1073741510, 3221225786):
        return 130
    return 1 if code else 0


def main(operation: str, arguments: list[str]) -> int:
    if operation in {"--Version", "--Start", "--Restart", "--Stop", "--Status", "--Logs", "--Doctor"}:
        from vastarmorai_service_manager import cli

        return cli.main([operation, *arguments])

    if operation in {"--Dev", "--BuildUi", "--Test", "--Build"}:
        # An optional checkout-local Node installation keeps other projects' PATH untouched.
        local = ROOT / ".build-tools/ui/node"
        node = local / ("node.exe" if os.name == "nt" else "node")
        if node.is_file() and not any(p.is_symlink() or p.is_junction()
                                      for p in (local.parent.parent, local.parent, local, node)):
            os.environ["PATH"] = str(local) + os.pathsep + os.environ.get("PATH", "")

    if operation in {"--Dev", "--BuildUi"}:
        from scripts.ui_build import build_frontends

        build_frontends(ROOT, skip_browser="--SkipBrowser" in arguments)
        return 0

    if operation == "--Test":
        from scripts.ui_build import validate_frontends
        from vastarmorai_service_manager.ui_assets import ui_read_lock

        for dependency in ("pytest", "pytest-asyncio", "pyinstaller"):
            try:
                importlib.metadata.version(dependency)
            except importlib.metadata.PackageNotFoundError:
                print("Run --Setup with both dev and build dependency groups.", file=sys.stderr)
                return 1
        with ui_read_lock(ROOT) as stamp:
            validate_frontends(ROOT, stamp)
            runner = runpy.run_path(str(ROOT / "scripts/run-python-tests.py"))
            return runner["main"](["-q", "-rs"])

    if operation == "--Build":
        options = []
        for flag, internal in (("--BuildConfig", "--build-config"), ("--RuntimeConfig", "--config")):
            if flag in arguments:
                options.extend([internal, str(path(arguments[arguments.index(flag) + 1]))])
        for flag, internal in (("--SkipSync", "--skip-sync"), ("--Replace", "--replace"),
                               ("--SkipBrowser", "--skip-browser")):
            if flag in arguments:
                options.append(internal)
        return invoke_build(options)

    if operation in {"--VerifyArchive", "--Deploy"}:
        from scripts import archive_validation

        values = dict(zip(arguments[::2], arguments[1::2], strict=True))
        digest = values["--Sha256"]
        tag = values.get("--Tag")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest) or (
            tag is not None and not re.fullmatch(r"vastarmorai-v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag)
        ):
            print("Invalid --Sha256 or --Tag.", file=sys.stderr)
            return 2
        archive = path(values["--Archive"])
        if operation == "--VerifyArchive":
            archive_validation.verify_archive(archive, digest.lower(), tag)
        else:
            archive_validation.deploy(archive, digest.lower(), path(values["--Destination"]))
        return 0

    return 2


if __name__ == "__main__":
    if sys.argv[1:2] in (["--Dev"], ["--BuildUi"]):
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if sys.argv[1:2] in (["--VerifyArchive"], ["--Deploy"], ["--Test"], ["--Dev"], ["--BuildUi"]):
        signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    try:
        raise SystemExit(main(sys.argv[1], sys.argv[2:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError,
            tarfile.TarError, zipfile.BadZipFile, EOFError) as error:
        print(f"{sys.argv[1]} failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
