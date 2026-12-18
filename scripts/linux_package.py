"""Turn a frozen x86_64 onedir into a single binary Debian package without root."""
from __future__ import annotations

import os
import re
import secrets
import shlex
import shutil
import stat
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINUX = ROOT / "packaging/linux"
WEB_ENGINE = "_internal/PySide6/Qt/libexec/QtWebEngineProcess"
PROGRAMS = ("vastarmorai-cli", "vastarmorai-gui", "vastarmorai-maintenance", "tools/zstd", WEB_ENGINE)
MANUALS = (
    "README.md", "docs/environment.md", "docs/development.md", "configure/README.md",
    "docs/materials-sync.md", "docs/materials-retrieval.md",
)


def stage_test_launchers(bundle: Path, version: str) -> Path:
    """Exercise the packaged launchers in a private second copy of a validated onedir."""
    root = bundle.resolve(strict=True)
    if (root == Path("/") or root.is_relative_to("/usr/lib/vastarmorai") or bundle.is_symlink()
            or (root / "VERSION.txt").read_text().strip() != version
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}", version)):
        raise ValueError("Expected an isolated onedir matching the test version")
    state = root / ".vastarmorai-test-gate"
    state.mkdir(mode=0o700)
    (state / "runtime.lock").touch()
    (state / "version").write_text(version + "\n", encoding="ascii")
    (state / "generation").write_text(secrets.token_hex(16) + "\n", encoding="ascii")
    (root / "bin").mkdir()
    template = (LINUX / "launcher").read_text(encoding="utf-8")
    template = template.replace("/usr/bin/notify-send", "/bin/true")
    template = template.replace("/var/lib/vastarmorai", shlex.quote(str(state)))
    template = template.replace("/usr/lib/vastarmorai/@version@", shlex.quote(str(root)))
    for name in ("vastarmorai-gui", "vastarmorai-cli"):
        output = root / "bin" / name
        output.write_text(template.replace("@version@", version).replace("@program@", name),
                          encoding="utf-8", newline="\n")
        output.chmod(0o755)
    return state


def _copy_bundle(bundle: Path, program: Path) -> None:
    """Preserve only internal file symlinks used by PyInstaller to find shared libraries."""
    if bundle.is_symlink():
        raise ValueError("Invalid linked bundle")
    root = bundle.resolve(strict=True)
    for source in root.rglob("*"):
        output = program / source.relative_to(root)
        mode = source.lstat().st_mode
        if stat.S_ISLNK(mode):
            link = source.readlink()
            target = source.resolve(strict=True)
            if (link.is_absolute() or not target.is_relative_to(root) or not target.is_file()
                    or source.relative_to(root).parts[0] != "_internal"):
                raise ValueError(f"Unsafe package link: {source}")
            output.symlink_to(link)
        elif stat.S_ISDIR(mode):
            output.mkdir(exist_ok=True)
        elif stat.S_ISREG(mode):
            shutil.copyfile(source, output)
            output.chmod(0o755 if mode & 0o111 else 0o644)
        else:
            raise ValueError(f"Unsafe package member: {source}")


def _icons(tree: Path) -> None:
    data = (ROOT / "assets/vastarmorai.ico").read_bytes()
    _, kind, count = struct.unpack_from("<HHH", data)
    if kind != 1 or not count:
        raise ValueError("Expected an application icon")
    for index in range(count):
        width, height, size, offset = struct.unpack_from("<BB6xII", data, 6 + index * 16)
        dimension = width or 256
        image = data[offset:offset + size]
        if (width != height or len(image) != size or not image.startswith(b"\x89PNG\r\n\x1a\n")
                or struct.unpack_from(">II", image, 16) != (dimension, dimension)):
            raise ValueError("Expected square PNG icons")
        path = tree / f"{dimension}x{dimension}/apps/vastarmorai.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image)
    scalable = tree / "scalable/apps/vastarmorai.svg"
    scalable.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "ui/admin/assets/vastarmorai-monogram.svg", scalable)


def _stage(bundle: Path, tree: Path, version: str) -> None:
    def render(template: str, path: str, executable: bool = False, **values: str) -> None:
        text = (LINUX / template).read_text(encoding="utf-8")
        for name, value in values.items():
            placeholder = "# @guard@" if name == "guard" else f"@{name}@"
            text = text.replace(placeholder, value)
        output = tree / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text.replace("@version@", version), encoding="utf-8", newline="\n")
        output.chmod(0o755 if executable else 0o644)

    program = tree / "usr/lib/vastarmorai" / version
    program.mkdir(parents=True)
    _copy_bundle(bundle, program)
    if (program / "VERSION.txt").read_text(encoding="utf-8").strip() != version:
        raise ValueError("Bundle version mismatch")
    for name in PROGRAMS:
        path = program / name
        if not path.is_file() or not os.access(path, os.X_OK) or path.is_symlink():
            raise ValueError(f"Missing executable {name}")
    for name in ("manifest.json", *("defaults/" + file for file in MANUALS)):
        if not (program / name).is_file():
            raise ValueError(f"Missing package file {name}")

    render("launcher", "usr/bin/vastarmorai-gui", True, program="vastarmorai-gui")
    render("launcher", "usr/bin/vastarmorai-cli", True, program="vastarmorai-cli")
    render("maintain", "usr/lib/vastarmorai/maintain", True)
    render("apparmor", "etc/apparmor.d/vastarmorai")
    render("vastarmorai.desktop", "usr/share/applications/vastarmorai.desktop")
    _icons(tree / "usr/share/icons/hicolor")

    # Mirror the original relative links between manuals, presets and templates.
    defaults = program / "defaults"
    for pattern in ("README.md", "*.json", "configure/*", "docs/*", "src/vastarmorai-mcp-*/*.md"):
        for source in defaults.glob(pattern):
            if source.is_file():
                dest = tree / "usr/share/doc/vastarmorai" / source.relative_to(defaults)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)

    size = sum((item.lstat().st_size + 1023) // 1024 if item.is_file() else 1
               for item in tree.rglob("*"))
    render("control", "DEBIAN/control", size=str(size))
    guard = (LINUX / "guard.py").read_text(encoding="utf-8").rstrip()
    for script in ("preinst", "prerm", "postinst", "postrm"):
        render(script, f"DEBIAN/{script}", True, guard="\n" + guard)
    for item in (tree, *tree.rglob("*")):
        if not item.is_symlink():
            item.chmod(0o755 if item.is_dir() or item.stat().st_mode & 0o111 else 0o644)


def build_package(bundle: Path, output: Path, version: str) -> None:
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version):
        raise ValueError("Expected X.Y.Z")
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("DEB output must be outside the input directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="deb-") as workspace:
        tree = Path(workspace) / "root"
        archive = Path(workspace) / "vastarmorai.deb"
        _stage(bundle, tree, version)
        # A constant timestamp and compression layout keep release deltas reproducible.
        subprocess.run(
            ["/usr/bin/dpkg-deb", "--root-owner-group", "--threads-max=1", "-Zzstd", "-z10",
             "--build", tree, archive],
            check=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "SOURCE_DATE_EPOCH": "0"},
        )
        archive.chmod(0o644)
        archive.replace(output)
