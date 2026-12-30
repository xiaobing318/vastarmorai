"""Validate MSI or DEB metadata and smoke-test only a trusted, private copy of its payload."""
from __future__ import annotations

import ctypes
import hashlib
import json
import ntpath
import os
import platform
import re
import shutil
import struct
import subprocess
import tarfile
import tomllib
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path
from typing import BinaryIO, Iterator

from scripts.private_files import PRIVATE_DIRECTORIES, PRIVATE_FILENAMES, PRIVATE_SUFFIX, PUBLIC_MANUALS
from scripts.temporary_workspace import temporary_workspace
from vastarmorai_service_manager import update_package
from vastarmorai_service_manager.state import io_directory

PROJECT = Path(__file__).resolve().parents[1]
MATERIALS = Path("src/vastarmorai-materials")
PRIVATE_NAMES = PRIVATE_DIRECTORIES | PRIVATE_FILENAMES | {".git", "node_modules"}


class _Members:
    """Track implicit directories too, including names that alias each other on Windows."""

    def __init__(self, bundle_name: str):
        self.bundle_name = bundle_name
        self.entries: dict[str, tuple[str, bool]] = {}
        self.explicit: set[str] = set()

    def check(self, name: str, directory: bool) -> None:
        parts = name.split("/")
        if (parts[0] != self.bundle_name or len(parts) == 1 and not directory
                or "\\" in name or ":" in name
                or any(part in {"", ".", ".."} or ntpath.isreserved(part) for part in parts)):
            raise ValueError(f"Invalid release member: {name!r}")
        if name in self.explicit:
            raise ValueError(f"Duplicate release member: {name!r}")
        self.explicit.add(name)
        for index in range(1, len(parts) + 1):
            path = "/".join(parts[:index])
            entry = (path, directory or index < len(parts))
            if self.entries.setdefault(path.casefold(), entry) != entry:
                raise ValueError(f"Conflicting release member: {name!r}")


def _verify_admin_icons(bundle: Path) -> None:
    assets = bundle / "_internal/admin-ui/assets"
    for stem in ("vastarmorai-monogram", "vastarmorai-wordmark"):
        source = PROJECT / "ui/admin/assets" / f"{stem}.svg"
        packaged = list(assets.glob(f"{stem}-*.svg"))
        if len(packaged) != 1 or packaged[0].read_bytes() != source.read_bytes():
            raise ValueError(f"Expected one packaged {stem} SVG matching the source artwork")


def verify_materials_seed(bundle: Path) -> None:
    from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES

    # The portable database is seeded offline. Validate all seed inputs, including
    # manually preserved artwork and evidence not catalogued in the first manifest.
    seed = PROJECT / MATERIALS
    for name in ("manual-downloads", "source-conflicts", "parameter-source-differences"):
        path = MATERIALS / "_maintenance" / f"{name}.json"
        if (bundle / path).read_bytes() != (PROJECT / path).read_bytes():
            raise ValueError(f"Packaged materials evidence differs from this checkout: {name}")
    extensions = {".md", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif", ".xlsx"}
    ignored = {".git", ".codex", "__pycache__", "node_modules", "AGENTS.md"}
    for category in CATEGORY_DIRECTORIES.values():
        for source in (seed / category).rglob("*"):
            if ignored.intersection(source.relative_to(seed).parts):
                continue
            if source.suffix.lower() in extensions and source.is_file():
                path = source.relative_to(PROJECT)
                if (bundle / path).read_bytes() != source.read_bytes():
                    raise ValueError(f"Packaged materials input differs from this checkout: {path}")
    manifest = MATERIALS / "_maintenance/source-manifest.json"
    expected = json.loads((PROJECT / manifest).read_text(encoding="utf-8"))
    if json.loads((bundle / manifest).read_text(encoding="utf-8")) != expected:
        raise ValueError("Packaged materials manifest differs from this checkout")
    root = (bundle / MATERIALS).resolve()
    for group in ("parameter_attachments", "image_evidence"):
        for item in expected[group]["items"]:
            relative = item.get("document_path")
            if not relative:  # Some large images have only a remote source.
                continue
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Invalid packaged attachment: {relative}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Packaged attachment SHA-256 differs: {relative}")


def _verify_bundle(bundle: Path, system: str, version: str) -> None:
    from scripts.converter_bundle import verify_converters
    from tests.frozen_smoke import verify_bundle_resources, verify_default_models, verify_default_references
    from vastarmorai_service_manager.preset import portable_preset

    suffix = ".exe" if system == "windows" else ""
    launchers = [f"vastarmorai-{name}{suffix}" for name in ("cli", "gui", "maintenance")]
    allowed = {*launchers, "_internal", "defaults", "tools", "converters", "VERSION.txt", "manifest.json"}
    if {item.name for item in bundle.iterdir()} != allowed:
        raise ValueError("Unexpected top-level files or missing components in the release")
    defaults = bundle / "defaults"
    for path in bundle.rglob("*"):
        if path == defaults / "vastarmorai-secrets.json":
            continue
        if (path.name.casefold() in PRIVATE_NAMES or PRIVATE_SUFFIX.search(path.name.casefold())
                or path.parent == defaults and path.name.casefold() in {"config", "data", "state", "cache"}):
            raise ValueError(f"Unexpected runtime or development data in package: {path.relative_to(bundle)}")
    if json.loads((defaults / "vastarmorai-secrets.json").read_text(encoding="utf-8")) != {"keys": {}}:
        raise ValueError("Expected an empty web search credentials template")
    if (bundle / "VERSION.txt").read_bytes() != f"{version}\n".encode("utf-8"):
        raise ValueError(f"Expected VERSION.txt to contain {version!r} followed by a single LF")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in {
        "product": "vastarmorai", "version": version, "platform": system, "architecture": "x86_64",
        "bundleFormat": "installer", "configuration": "default",
    }.items():
        if not isinstance(manifest, dict) or manifest.get(key) != expected:
            raise ValueError(f"Expected packaged {key} to be {expected!r}")
    if system == "linux":
        from scripts.installer_tools import LINUX_SHA256

        if update_package.digest(bundle / "tools/zstd") not in LINUX_SHA256:
            raise ValueError("Packaged Zstandard differs from the approved Linux binaries")
    verify_converters(bundle / "converters", system)
    icon = PROJECT / "assets/vastarmorai.ico"
    source_files = [
        (icon, bundle / "_internal/assets/vastarmorai.ico"),
        (PROJECT / "scripts/update.schema.json", bundle / "_internal/update.schema.json"),
        (PROJECT / "vastarmorai.schema.json", bundle / "_internal/vastarmorai.schema.json"),
        (PROJECT / "vastarmorai.schema.json", defaults / "vastarmorai.schema.json"),
        (PROJECT / "configure/embedding.schema.json", bundle / "_internal/embedding.schema.json"),
        (PROJECT / "configure/embedding.schema.json", defaults / "configure/embedding.schema.json"),
        *((PROJECT / "configure" / name, defaults / "configure" / name)
          for name in ("Qwen3-VL-Embedding-8B.embedding.json", "embeddinggemma-2.embedding.json")),
        *((PROJECT / name, defaults / name) for name in PUBLIC_MANUALS),
    ]
    for license_file in (PROJECT / "packaging/licenses").glob("*.txt"):
        source_files.append((license_file, bundle / "tools/licenses" / license_file.name))
    for source, target in source_files:
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Installer asset differs from this checkout: {target.relative_to(bundle)}")
    qt = bundle / "_internal/PySide6"
    if suffix:
        from tests.windows_icon import verify_windows_icon

        verify_windows_icon(bundle / launchers[0], icon, console=True)
        verify_windows_icon(bundle / launchers[1], icon, console=False)
    else:
        qt /= "Qt"
    helper = qt / ("QtWebEngineProcess.exe" if suffix else "libexec/QtWebEngineProcess")
    for path in [*(bundle / name for name in launchers), bundle / f"tools/zstd{suffix}", helper]:
        with path.open("rb") as stream:
            header = stream.read(20)
        if suffix:
            import pefile

            with pefile.PE(str(path), fast_load=True) as pe:
                if pe.FILE_HEADER.Machine != pefile.MACHINE_TYPE["IMAGE_FILE_MACHINE_AMD64"]:
                    raise ValueError(f"Expected an x86_64 Windows executable: {path.name}")
        elif (header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00" or not os.access(path, os.X_OK)):
            raise ValueError(f"Expected an executable x86_64 Linux launcher: {path.name}")
    for relative in ("resources/icudtl.dat", "resources/qtwebengine_resources.pak",
                     "translations/qtwebengine_locales/zh-CN.pak"):
        if not (qt / relative).is_file():
            raise ValueError(f"Missing Qt WebEngine resource: {relative}")
    raw = verify_bundle_resources(defaults)
    services = raw["mcpServers"]
    if [(item["id"], item["type"]) for item in services] != [
        ("vastarmorai-mcp-materials", "materials"), ("vastarmorai-mcp-websearch", "websearch"),
    ]:
        raise ValueError("The default release must register both bundled MCP services")
    llama = raw["llamaServer"]
    ports = [raw["gateway"]["port"], raw["admin"]["port"], llama["preferredPort"],
             *(service["preferredPort"] for service in services)]
    if ports != [31810, 31811, 31812, 31813, 31814]:
        raise ValueError(f"Unexpected default release ports: {ports}")
    verify_default_models(defaults, raw)
    sync = {
        "enabled": False, "dailyAt": "03:00", "requestsPerSecond": 4,
        "maxInFlight": 8, "parserThreads": "auto", "networkRetries": 3,
        "maxRoundMinutes": 120, "maxRequests": 6000,
        "maxVersions": 3, "hybrid": True, "idleSeconds": 30,
        "validityEffort": "auto", "reasoningEffort": "auto", "reviewEffort": "auto",
        "previewEffort": "auto", "reasoningModel": "",
    }
    template = json.loads((defaults / "vastarmorai.json").read_text(encoding="utf-8-sig"))
    if raw["materialsSync"] != sync or template.get("materialsSync") != sync:
        raise ValueError("Unexpected default materials schedule, retention, retrieval or reasoning settings")
    if services[0]["settings"]["root"] != "./src/vastarmorai-materials" or "directory" in raw["logging"]:
        raise ValueError("Expected the standard materials path and HOME-managed logging")
    verify_default_references(defaults, services[1]["settings"].get("referencesFile", ""))
    for source in (PROJECT / "configure").glob("*.ini"):
        if source.name.casefold() == "websearch-references.ini":
            continue
        preset = defaults / "configure" / source.name
        if preset.read_text(encoding="utf-8") != portable_preset(source).replace("\r\n", "\n"):
            raise ValueError(f"Packaged preset differs from the standard template: {source.name}")
    for path in ("admin-ui/index.html", "chat-ui/index.html", "chat-ui/llama.cpp-LICENSE.txt",
                 "tzdata/zoneinfo/Asia/Singapore", "tzdata/zoneinfo/Asia/Shanghai"):
        if not (bundle / "_internal" / path).is_file():
            raise ValueError(f"Missing runtime asset in package: {path}")
    package = Path("vastarmorai_mcp_websearch/licenses")
    for source in (PROJECT / "src/vastarmorai-mcp-websearch/src" / package).glob("*.txt"):
        if (bundle / "_internal" / package / source.name).read_text(encoding="utf-8") != source.read_text(encoding="utf-8"):
            raise ValueError(f"Packaged license differs from source: {source.name}")
    _verify_admin_icons(bundle)
    verify_materials_seed(defaults)


def rename_no_replace(source: Path, target: Path) -> None:
    """Move one file or directory atomically without overwriting concurrent creations."""
    if os.name == "nt":
        source.rename(target)  # Windows fails if target exists.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError("Linux renameat2 is required for a no-overwrite move")
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD, RENAME_NOREPLACE. Never fall back to a replacement-capable rename.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def _read_tar(stream: BinaryIO, tree: Path, program: Path | None) -> None:
    """Parse dpkg-deb's tar streams without extracting absolute paths or writing through links."""
    members = _Members(tree.name)
    links = {}
    with tarfile.open(fileobj=stream, mode="r|") as reader:
        for item in reader:
            name = item.name.removeprefix("./")
            modes = {0o755} if item.isdir() else {0o777} if item.issym() else {0o644, 0o755}
            if item.uid or item.gid or item.mode not in modes:
                raise ValueError(f"Unexpected DEB ownership or permissions: {name}")
            if name == "." and item.isdir():
                continue
            members.check(f"{tree.name}/{name}", item.isdir())
            path = tree / name
            if item.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif item.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with reader.extractfile(item) as source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
                path.chmod(item.mode)
            elif item.issym() and program and path.is_relative_to(program / "_internal"):
                target = Path(item.linkname)
                if target.is_absolute() or not (path.parent / target).resolve().is_relative_to(program):
                    raise ValueError(f"Invalid DEB link target: {name}")
                links[path] = target
            else:
                raise ValueError(f"Unexpected special DEB member: {name}")
    for path, target in links.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)
    for path in links:
        target = path.resolve(strict=True)
        if not target.is_relative_to(program) or not target.is_file():
            raise ValueError(f"Invalid DEB link: {path}")


def _deb_payload(snapshot: Path, stage: Path, version: str) -> Path:
    root = stage / "payload"
    program = root / "usr/lib/vastarmorai" / version
    control = stage / "control"
    for option, tree in (("--ctrl-tarfile", control), ("--fsys-tarfile", root)):
        with subprocess.Popen(
            ["/usr/bin/dpkg-deb", option, snapshot], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
            env={"LC_ALL": "C.UTF-8", "PATH": "/usr/bin:/bin"},
        ) as process:
            try:
                _read_tar(process.stdout, tree, program if tree == root else None)
                while process.stdout.read(65536):
                    pass  # Consume tar padding before waiting on the writer.
                if process.wait(timeout=60):
                    raise ValueError(f"Could not read DEB {option}")
            except BaseException:
                process.kill()
                raise

    source = PROJECT / "packaging/linux"
    scripts = {"preinst", "prerm", "postinst", "postrm"}
    if {item.name for item in control.iterdir()} != {"control", *scripts}:
        raise ValueError("Unexpected DEB control members")
    guard = (source / "guard.py").read_text(encoding="utf-8").rstrip()
    for name in scripts:
        expected = (source / name).read_text(encoding="utf-8").replace("# @guard@", "\n" + guard)
        path = control / name
        if not os.access(path, os.X_OK) or path.read_bytes() != expected.replace("@version@", version).encode("utf-8"):
            raise ValueError(f"Missing or altered DEB maintainer script: {name}")
    metadata = (control / "control").read_text(encoding="utf-8")
    template = (source / "control").read_text(encoding="utf-8").replace("@version@", version)
    if re.sub(r"(?m)^Installed-Size: [1-9][0-9]*$", "Installed-Size: @size@", metadata) != template:
        raise ValueError("DEB control fields or system dependencies differ from the package template")
    expected_files = set()
    for target, template, executable in (
        ("usr/bin/vastarmorai-cli", "launcher", True),
        ("usr/bin/vastarmorai-gui", "launcher", True),
        ("usr/lib/vastarmorai/maintain", "maintain", True),
        ("etc/apparmor.d/vastarmorai", "apparmor", False),
        ("usr/share/applications/vastarmorai.desktop", "vastarmorai.desktop", False),
    ):
        path = root / target
        expected_files.add(path)
        text = (source / template).read_text(encoding="utf-8")
        expected = text.replace("@version@", version).replace("@program@", path.name)
        if path.read_bytes() != expected.encode("utf-8") or os.access(path, os.X_OK) != executable:
            raise ValueError(f"Invalid DEB launcher or integration file: {target}")
    manuals = root / "usr/share/doc/vastarmorai"
    for name in PUBLIC_MANUALS:
        if not (manuals / name).is_file():
            raise ValueError(f"Missing DEB manual: {name}")
    for path in manuals.rglob("*"):
        if path.is_file():
            original = program / "defaults" / path.relative_to(manuals)
            if path.read_bytes() != original.read_bytes():
                raise ValueError(f"DEB documentation differs from its template: {path.name}")
            expected_files.add(path)
    icons = root / "usr/share/icons/hicolor"
    svg = icons / "scalable/apps/vastarmorai.svg"
    if svg.read_bytes() != (PROJECT / "ui/admin/assets/vastarmorai-monogram.svg").read_bytes():
        raise ValueError("Unexpected DEB scalable icon")
    expected_files.add(svg)
    artwork = (PROJECT / "assets/vastarmorai.ico").read_bytes()
    for size in (16, 20, 24, 32, 40, 48, 64, 256):
        icon = icons / f"{size}x{size}/apps/vastarmorai.png"
        data = icon.read_bytes()
        if (not data.startswith(b"\x89PNG\r\n\x1a\n") or data[16:24] != size.to_bytes(4, "big") * 2
                or data not in artwork):
            raise ValueError(f"Unexpected {size}px DEB icon")
        expected_files.add(icon)
    for path in root.rglob("*"):
        if not path.is_relative_to(program) and path.is_file() and path not in expected_files:
            raise ValueError(f"Unexpected DEB file outside the program directory: {path.relative_to(root)}")
    return program


def _msi_files(database, version: str) -> dict[str, tuple[Path, int]]:
    """Resolve MSI target names from the database. Cabinet members have opaque File IDs."""
    def long_name(name: str) -> str:
        target = name.partition(":")[0].split("|")[-1]
        if not target or target in {".", ".."} or "/" in target or "\\" in target or ntpath.isreserved(target):
            raise ValueError(f"Invalid MSI target name: {name!r}")
        return target

    directories = {key: (parent, name) for key, parent, name in database.rows(
        "SELECT `Directory`, `Directory_Parent`, `DefaultDir` FROM `Directory`", 3,
    )}
    for key, parent, name in (
        ("dInstall", "dProduct", version), ("dProduct", "dPrograms", "vastarmorai"),
        ("dPrograms", "LocalAppDataFolder", "Programs"),
    ):
        actual, target = directories.get(key, ("", ""))
        if actual != parent or long_name(target) != name:
            raise ValueError("Unexpected MSI per-user installation directory")
    registration = list(database.rows(
        "SELECT `Root`, `Key`, `Value` FROM `Registry` WHERE `Name`='InstallDir'", 3,
    ))
    if registration != [("1", r"Software\vastarmorai", "[dInstall]")]:
        raise ValueError("Unexpected MSI registered installation directory")
    components = dict(database.rows("SELECT `Component`, `Directory_` FROM `Component`", 2))
    files = {}
    members = _Members("program")
    for key, component, name, size in database.rows(
        "SELECT `File`, `Component_`, `FileName`, `FileSize` FROM `File`", 4,
    ):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,71}", key) or key in files or int(size) < 0:
            raise ValueError(f"Invalid MSI file ID or size: {key!r}")
        parts = [long_name(name)]
        directory = components.get(component)
        seen = set()
        while directory != "dInstall":
            if directory in seen or directory not in directories or not re.search("[a-z]", directory):
                raise ValueError(f"Invalid MSI directory chain: {name!r}")
            seen.add(directory)
            directory, folder = directories[directory]
            parts.append(long_name(folder))
        relative = Path(*reversed(parts))
        members.check(f"program/{relative.as_posix()}", False)
        files[key] = relative, int(size)
    if "DesktopExecutable" not in files or files["DesktopExecutable"][0] != Path("vastarmorai-gui.exe"):
        raise ValueError("MSI desktop shortcut must point to vastarmorai-gui.exe")
    return files


def _validate_cabinet(cabinet: Path, files: dict[str, tuple[Path, int]]) -> None:
    # Check every embedded filename before invoking expand.exe. Only flat MSI File IDs are valid.
    with cabinet.open("rb") as stream:
        header = stream.read(36)
        if (len(header) != 36 or header[:4] != b"MSCF" or struct.unpack_from("<H", header, 30)[0] & 3
                or struct.unpack_from("<H", header, 28)[0] != len(files)):
            raise ValueError("Expected one embedded MSI cabinet")
        stream.seek(struct.unpack_from("<I", header, 16)[0])
        seen = set()
        for _ in files:
            record = stream.read(16)
            name = bytearray()
            while len(name) <= 72:
                char = stream.read(1)
                if not char or char == b"\0":
                    break
                name += char
            key = name.decode("ascii")
            if (len(record) != 16 or char != b"\0" or key in seen or key not in files
                    or struct.unpack_from("<I", record)[0] != files[key][1]):
                raise ValueError(f"Invalid or duplicate embedded CAB member: {key!r}")
            seen.add(key)


def _verify_msi_transaction(db) -> None:
    """Inspect the compiled MSI, including deferred, rollback and exit actions."""
    controls = set(db.rows("SELECT `Type`, `Property` FROM `Control` WHERE `Dialog_`='Maintain'", 2))
    actions = {action: (condition, int(sequence)) for action, condition, sequence in db.rows(
        "SELECT `Action`, `Condition`, `Sequence` FROM `InstallExecuteSequence`", 3,
    )}
    order = [
        "InstallInitialize", "SetTransactionMode", "MaintenanceBegin", "RemoveExistingProducts",
        "MaintenanceRollback", "InstallFiles", "InstallExecute", "SetRebootState",
        "MaintenanceCommit", "MaintenancePurge", "InstallFinalize",
    ]
    sequence = [actions[name][1] for name in order if name in actions]
    if (len(sequence) != len(order) or sequence != sorted(set(sequence))
            or actions["SetTransactionMode"][0] != 'Installed AND REMOVE ~= "ALL"'
            or actions["SetRebootState"][0] != "ReplacedInUseFiles"
            or actions.get("MaintenanceError") != ("GateEntered", -3)
            or actions.get("MaintenanceCancel") != ("GateEntered", -2)):
        raise ValueError("Invalid MSI upgrade or rollback sequence")
    purge_terms = {"NOT UPGRADINGPRODUCTCODE", "Installed", 'REMOVE ~= "ALL"', "UILevel = 5", 'DELETECONFIRMED = "1"'}
    if (("CheckBox", "DeleteUserData") not in controls
            or set(actions["MaintenancePurge"][0].split(" AND ")) != purge_terms):
        raise ValueError("Missing MSI uninstall confirmation or unsafe data deletion conditions")
    commands = dict(db.rows("SELECT `Action`, `Target` FROM `CustomAction` WHERE `Source`='Maintenance'", 2))
    arguments = '[ProductCode] [ProductVersion] "[CLIENTPROCESSID]" [TransactionMode]'
    expected = {
        "MaintenanceBegin": f"--msi-begin {arguments} [VASTARMORAIOLDGENERATION]",
        "MaintenanceCommit": f"--msi-end {arguments} [RebootState]",
        "MaintenancePurge": f"--msi-end {arguments} --purge-after-uninstall [RebootState]",
        **{f"Maintenance{exit_action}": f"--msi-abort {arguments}" for exit_action in ("Rollback", "Error", "Cancel")},
    }
    if commands != expected:
        raise ValueError("Invalid MSI maintenance command or transaction identity")


def _msi_payload(snapshot: Path, stage: Path, version: str) -> Path:
    cabinet = stage / "payload.cab"
    with update_package.msi_database(snapshot) as db:
        if list(db.rows("SELECT `Cabinet` FROM `Media`", 1)) != [("#vastarmorai.cab",)]:
            raise ValueError("MSI must contain one embedded cabinet")
        shortcuts = {
            (folder, name.split("|")[-1], target, icon, working) for folder, name, target, icon, working in db.rows(
                "SELECT `Directory_`, `Name`, `Target`, `Icon_`, `WkDir` FROM `Shortcut`", 5,
            )
        }
        if shortcuts != {(folder, "vastarmorai", "[#DesktopExecutable]", "AppIcon", "dInstall")
                         for folder in ("DesktopFolder", "ProgramMenuFolder")}:
            raise ValueError("Expected desktop and Start menu shortcuts to the installed GUI")
        with (stage / "app.ico").open("xb") as icon:
            db.stream("SELECT `Data` FROM `Icon` WHERE `Name`='AppIcon'", icon)
        if (stage / "app.ico").read_bytes() != (PROJECT / "assets/vastarmorai.ico").read_bytes():
            raise ValueError("Unexpected MSI application icon")
        _verify_msi_transaction(db)
        helper = stage / "maintenance.bin"
        with helper.open("xb") as output:
            db.stream("SELECT `Data` FROM `Binary` WHERE `Name`='Maintenance'", output)
        files = _msi_files(db, version)
        with cabinet.open("xb") as output:
            db.stream("SELECT `Data` FROM `_Streams` WHERE `Name`='vastarmorai.cab'", output)

    _validate_cabinet(cabinet, files)
    expanded = stage / "cab"
    expanded.mkdir()
    subprocess.run(
        [Path(os.environ["SystemRoot"]) / "System32/expand.exe", "-F:*", cabinet.name, expanded.name],
        check=True, cwd=stage, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=300,
    )
    program = stage / "program"
    for key, (relative, size) in files.items():
        path = expanded / key
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or truncated cabinet member: {key!r}")
        destination = io_directory(program / relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
    if update_package.digest(helper) != update_package.digest(program / "vastarmorai-maintenance.exe"):
        raise ValueError("MSI transaction helper and installed helper differ")
    return program


def _release(package: Path, sha256: str, tag: str | None) -> tuple[str, str]:
    system = update_package.native_platform()
    with (PROJECT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    try:
        expected = update_package.filename(version, system)
    except update_package.UpdateError as exc:
        raise ValueError("Expected an MSI-compatible X.Y.Z project version") from exc
    if tag is not None and tag != f"vastarmorai-v{version}":
        raise ValueError(f"Release tag must match the project's stable version {version!r}")
    if (package.name != expected or package.is_symlink() or not package.is_file()
            or not 0 < package.stat().st_size <= update_package.MAX_SIZE):
        raise ValueError(f"Expected native asset {expected} as a regular file")
    if not re.fullmatch("[0-9a-fA-F]{64}", sha256):
        raise ValueError("Expected a trusted SHA-256 digest of 64 hexadecimal digits")
    try:
        for dependency in ("pyinstaller", "PySide6", "playwright", *(["pefile"] if system == "windows" else [])):
            installed_version(dependency)
    except PackageNotFoundError as error:
        raise ValueError("Prepare the build dependency group with --Setup before verifying") from error
    return system, version


@contextmanager
def verified_bundle(package: Path, sha256: str, tag: str | None = None, *,
                    work_root: Path | None = None) -> Iterator[Path]:
    """Authenticate a private snapshot before inspecting metadata, extracting or starting the CLI."""
    system, version = _release(package, sha256, tag)
    build_root = PROJECT / "build" if work_root is None else work_root
    with temporary_workspace(io_directory(build_root), "package-check-", strict=work_root is not None) as directory:
        stage = build_root / Path(directory).name
        snapshot = stage / package.name
        shutil.copyfile(package, snapshot)
        identity = update_package.inspect_package(snapshot, expected_sha256=sha256.lower())
        if identity.version != version:
            raise ValueError("Package metadata differs from the expected release")
        extract = _msi_payload if system == "windows" else _deb_payload
        try:
            bundle = extract(snapshot, stage, version)
        except (tarfile.TarError, EOFError, subprocess.SubprocessError) as error:
            raise ValueError("Invalid or unreadable package payload") from error
        _verify_bundle(io_directory(bundle), system, version)
        yield bundle


def verify_package(package: Path, sha256: str, tag: str | None = None) -> None:
    from tests.frozen_smoke import smoke_bundle

    with verified_bundle(package, sha256, tag) as bundle:
        expected = (bundle / "VERSION.txt").read_text(encoding="utf-8").strip()
        reported = smoke_bundle(bundle, packaged_materials=True, approved_references=True)
        if reported != f"vastarmorai-cli {expected}":
            raise ValueError("Extracted launcher version does not match the release")
    print(f"Verified {package.name} on {platform.platform()} ({platform.machine()})", flush=True)
