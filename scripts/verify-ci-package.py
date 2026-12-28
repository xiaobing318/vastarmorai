"""Run the same native verification entry point that developers use."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

from vastarmorai_service_manager.update_package import MAX_SIZE

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def main() -> None:
    tag = os.environ["RELEASE_TAG"]
    commit = os.environ["SOURCE_COMMIT"]
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if tag and tag != f"vastarmorai-v{version}":
        raise SystemExit("Release tag and project version differ")
    platform = "windows" if WINDOWS else "linux"
    suffix = "msi" if WINDOWS else "deb"
    package = ROOT / "dist" / f"vastarmorai-{version}-{platform}-x86_64.{suffix}"
    # Trust the digest emitted by the build step before the file was moved into dist.
    digest = os.environ.get("BUILT_PACKAGE_SHA256", "")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit("Missing or invalid package digest from the build step")
    if package.is_symlink() or not package.is_file():
        raise SystemExit("Expected the native package produced by the build step")
    size = package.stat().st_size
    if not 0 < size <= MAX_SIZE:
        raise SystemExit("Invalid release package size")
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise SystemExit("Package changed between build and verification")
    print(f"Native package {package.name} {size} bytes SHA-256 {digest}", flush=True)
    command = (["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "./vastarmorai-dev.ps1"]
               if WINDOWS else ["bash", "./vastarmorai-dev.sh"])
    subprocess.run([*command, "--VerifyPackage", "--Package", str(package), "--Sha256", digest,
                    *(["--Tag", tag] if tag else [])], cwd=ROOT, check=True)
    # The packaged CLI and both UIs must also work on an untagged pull request.
    sys.path.insert(0, str(ROOT))
    from scripts.package_validation import verified_bundle

    with verified_bundle(package, digest, tag or None) as bundle:
        launcher = bundle / ("vastarmorai-cli.exe" if WINDOWS else "vastarmorai-cli")
        subprocess.run([
            sys.executable, "-I", "-B", "-m", "pytest", "-q", "tests/test_conversion_sandbox.py",
        ], cwd=ROOT, check=True, env={**os.environ, "VASTARMORAI_TEST_CONVERTERS": str(bundle / "converters")})
        subprocess.run([
            sys.executable, "-I", "-B", "tests/run-live-session-stack.py", "--launcher", str(launcher),
            "--", sys.executable, "-I", "-B",
            "tests/check-live-session-browser.py",
        ], cwd=ROOT, check=True)
    if not tag:
        return
    subprocess.run([sys.executable, "-I", "-B", "scripts/release-packages.py", "record",
                    str(package), tag, commit, digest], cwd=ROOT, check=True)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
        print(f"package={package.name}", file=out)


if __name__ == "__main__":
    main()
