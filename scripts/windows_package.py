"""Assemble a per-user x64 MSI from a private frozen application directory."""
from __future__ import annotations

import hashlib
import ntpath
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTHORING = ROOT / "packaging" / "windows"
WIX_VERSION = "7.0.1"
NAMESPACE = uuid.UUID("9027b0eb-41d9-4727-8d75-f94c873e134f")
GUI = "vastarmorai-gui.exe"
HELPER = "vastarmorai-maintenance.exe"


def _guid(version: str, name: str) -> str:
    # Each release installs into a different directory. Repair must reuse the same identities.
    return "{" + str(uuid.uuid5(NAMESPACE, f"{version}/{name}")).upper() + "}"


def _identifier(path: Path) -> str:
    key = path.as_posix().casefold().encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:32]


def _payload(bundle: Path, destination: Path, version: str) -> None:
    """Keep user-profile components registered in HKCU, one per payload directory."""
    root = ET.Element("Wix", xmlns="http://wixtoolset.org/schemas/v4/wxs")
    fragment = ET.SubElement(root, "Fragment")
    install = ET.SubElement(fragment, "DirectoryRef", Id="dInstall")
    group = ET.SubElement(fragment, "ComponentGroup", Id="Payload")
    directories = {Path("."): install}
    for folder, names, files in bundle.walk(on_error=_raise_error):
        entries = [*names, *files]
        if len({entry.casefold() for entry in entries}) != len(entries):
            raise ValueError(f"Windows payload has case-insensitive name collisions in {folder}")
        for name in entries:
            path = folder / name
            if (ntpath.isreserved(name) or len(name.encode("utf-16le")) > 510
                    or any(mark in name for mark in ("$(", "!(", "\\"))):
                raise ValueError(f"Invalid Windows payload name: {name}")
            if path.is_symlink() or path.is_junction() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"Expected ordinary Windows payload entry: {path}")
        relative = folder.relative_to(bundle)
        directory = directories[relative]
        names.sort()
        for name in names:
            subpath = relative / name
            directories[subpath] = ET.SubElement(directory, "Directory", Id="d" + _identifier(subpath), Name=name)
        key = _identifier(relative)
        component = ET.SubElement(
            directory, "Component", Id="c" + key, Guid=_guid(version, "directory/" + key), Bitness="always64",
        )
        ET.SubElement(
            component, "RegistryValue", Root="HKCU", Key=rf"Software\vastarmorai\Components\{version}",
            Name=key, Type="integer", Value="1", KeyPath="yes",
        )
        ET.SubElement(component, "RemoveFolder", Id="r" + key, On="uninstall")
        if not files and not names:
            ET.SubElement(component, "CreateFolder")
        for name in sorted(files):
            path = relative / name
            file_id = "DesktopExecutable" if path == Path(GUI) else "f" + _identifier(path)
            ET.SubElement(component, "File", Id=file_id, Source=str(path), Name=name)
        ET.SubElement(group, "ComponentRef", Id="c" + key)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)


def _raise_error(exc: OSError) -> None:
    raise exc


def _wix() -> str:
    executable = shutil.which("wix.exe")
    if not executable:
        raise RuntimeError(f"Install WiX Toolset {WIX_VERSION} and add wix.exe to PATH.")
    version = subprocess.check_output(
        [executable, "--version", "-acceptEula", "wix7"], encoding="utf-8", errors="replace",
    ).strip().split("+", 1)[0]
    if version != WIX_VERSION:
        raise RuntimeError(f"Expected WiX Toolset {WIX_VERSION}, found {version}")
    return executable


def build_package(bundle: Path, output: Path, version: str) -> None:
    if os.name != "nt":
        raise RuntimeError("Building an MSI requires Windows.")
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,4})", version):
        raise ValueError(f"Invalid MSI version: {version}")
    if any(value > limit for value, limit in zip(map(int, version.split(".")), (255, 255, 65535))):
        raise ValueError(f"Invalid MSI version: {version}")
    if bundle.is_symlink() or bundle.is_junction() or not bundle.is_dir():
        raise ValueError(f"Expected ordinary Windows payload directory: {bundle}")
    bundle = bundle.resolve()
    if output.suffix.lower() != ".msi" or output.resolve().is_relative_to(bundle):
        raise ValueError("Expected an MSI output outside the source tree.")
    for name in (GUI, "vastarmorai-cli.exe", HELPER, "VERSION.txt", "manifest.json",
                 "tools/zstd.exe", "defaults/docs/environment.md"):
        if not (bundle / name).is_file():
            raise ValueError(f"Missing required MSI file: {name}")
    if (bundle / "VERSION.txt").read_text(encoding="utf-8").strip() != version:
        raise ValueError("MSI version differs from the application version.")
    wix = _wix()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="msi-", dir=output.parent.resolve()) as scratch:
        stage = Path(scratch)
        payload = stage / "Payload.wxs"
        _payload(bundle, payload, version)
        package = stage / "vastarmorai.msi"
        subprocess.run(
            [wix, "build", "-acceptEula", "wix7", "-arch", "x64", "-pdbtype", "none",
             "-intermediatefolder", str(stage / "obj"), "-bindpath", str(bundle),
             "-d", "AppVersion=" + version, "-d", "AppCode=" + _guid(version, "product"),
             "-d", "RegistrationCode=" + _guid(version, "registration"),
             "-d", f"Icon={ROOT / 'assets/vastarmorai.ico'}", "-d", f"Helper={bundle / HELPER}",
             str(AUTHORING / "Product.wxs"), str(AUTHORING / "Components.wxs"), str(payload),
             "-out", str(package)],
            cwd=stage, check=True,
        )
        # Windows rename refuses to replace a previous build.
        package.rename(output)
