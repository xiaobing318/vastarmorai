"""Run the same native verification entry point that developers use."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def main() -> None:
    tag = os.environ["RELEASE_TAG"]
    commit = os.environ["SOURCE_COMMIT"]
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if tag and tag != f"vastarmorai-v{version}":
        raise SystemExit("Release tag and project version differ")
    platform = "windows" if WINDOWS else "linux"
    bundle = ROOT / "dist" / f"vastarmorai-{version}-{platform}-x86_64"
    archive = Path(str(bundle) + (".zip" if WINDOWS else ".tar.gz"))
    # Trust the digest emitted by the build step before the file was moved into dist.
    digest = os.environ.get("BUILT_ARCHIVE_SHA256", "")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit("Missing or invalid archive digest from the build step")
    if archive.is_symlink() or not archive.is_file():
        raise SystemExit("Expected the native archive produced by the build step")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise SystemExit("Archive changed between build and verification")
    command = (["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "./vastarmorai-dev.ps1"]
               if WINDOWS else ["bash", "./vastarmorai-dev.sh"])
    subprocess.run([*command, "--VerifyArchive", "--Archive", str(archive), "--Sha256", digest,
                    *(["--Tag", tag] if tag else [])], cwd=ROOT, check=True)
    if not tag:
        return

    # Isolate the live browser driver from the project's dependency groups.
    sys.path.insert(0, str(ROOT))
    from scripts.toolchain import UV_VERSION

    uv = ROOT / ".build-tools/uv" / UV_VERSION / ("uv.exe" if WINDOWS else "uv")
    launcher = bundle / ("vastarmorai-cli.exe" if WINDOWS else "vastarmorai-cli")
    subprocess.run([
        sys.executable, "-B", "tests/run-live-session-stack.py", "--launcher", str(launcher),
        "--", str(uv), "run", "--no-project", "--no-cache", "--python", sys.executable,
        "tests/check-live-session-browser.py",
    ], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-I", "-B", "scripts/release-packages.py", "record",
                    str(archive), tag, commit, digest], cwd=ROOT, check=True)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
        print(f"archive={archive.name}", file=out)


if __name__ == "__main__":
    main()
