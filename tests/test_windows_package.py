"""Exercise WiX authoring and inspect a native test MSI without installing it."""
from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import windows_package as windows
from vastarmorai_service_manager import update_package

WIX = "{http://wixtoolset.org/schemas/v4/wxs}"


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    folder = tmp_path / "构建 with spaces"
    for name in (windows.GUI, "vastarmorai-cli.exe", windows.HELPER, "tools/zstd.exe",
                 "defaults/docs/environment.md", "manifest.json", "VERSION.txt",
                 "_internal/runtime.dll", "defaults/资料/模型 & notes.md"):
        file = folder / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(b"0.12.0\n")
    return folder


def test_payload_identity_and_unicode(bundle: Path, tmp_path: Path) -> None:
    output = tmp_path / "Payload.wxs"
    windows._payload(bundle, output, "0.12.0")
    original = output.read_bytes()
    xml = ET.parse(output)
    assert xml.find(".//" + WIX + "DirectoryRef").get("Id") == "dInstall"
    assert all(node.get("Id") != node.get("Id").upper() for node in xml.iter(WIX + "Directory"))
    components = list(xml.iter(WIX + "Component"))
    assert {c.get("Id") for c in components} == {c.get("Id") for c in xml.iter(WIX + "ComponentRef")}
    assert all(c.find(WIX + "RegistryValue").get("KeyPath") == "yes" for c in components)
    assert all(c.find(WIX + "RemoveFolder").get("On") == "uninstall" for c in components)
    files = {f.get("Id"): f.get("Source") for f in xml.iter(WIX + "File")}
    assert files["DesktopExecutable"] == windows.GUI
    assert set(files.values()) == {str(f.relative_to(bundle)) for f in bundle.rglob("*") if f.is_file()}
    windows._payload(bundle, output, "0.12.0")
    assert output.read_bytes() == original
    windows._payload(bundle, output, "0.12.1")
    assert {c.get("Guid") for c in components}.isdisjoint(
        c.get("Guid") for c in ET.parse(output).iter(WIX + "Component")
    )


def test_shortcuts_full_ui_uninstall_and_upgrade_guards() -> None:
    package = ET.parse(windows.AUTHORING / "Product.wxs").find(WIX + "Package")
    assert package.get("Name") == "vastarmorai"
    assert package.get("UpgradeCode") == update_package.UPGRADE_CODE
    assert package.get("Scope") == "perUser"
    assert package.find(WIX + "MajorUpgrade").get("DowngradeErrorMessage")
    actions = {e.get("Action"): e for e in package.find(WIX + "InstallExecuteSequence")}
    assert actions["MaintenanceBegin"].get("Before") == "RemoveExistingProducts"
    condition = actions["MaintenancePurge"].get("Condition")
    assert all(term in condition for term in (
        "NOT UPGRADINGPRODUCTCODE", "Installed", 'REMOVE ~= "ALL"', "UILevel = 5", 'DELETECONFIRMED = "1"',
    ))
    purge = package.find(WIX + "CustomAction[@Id='MaintenancePurge']")
    assert purge.get("Execute") == "commit" and "--purge-after-uninstall" in purge.get("ExeCommand")
    controls = {control.get("Id"): control for control in package.iter(WIX + "Control")}
    assert controls["Cleanup"].get("Property") == "DeleteUserData"
    assert r"%LOCALAPPDATA%\vastarmorai" in controls["Cleanup"].get("Text")
    assert "Custom data directories" in controls["External"].get("Text")
    assert controls["Cancel"].get("Default") == "yes"
    events = {event.get("Condition"): event.get("Value") for event in controls["Uninstall"]
              if event.get("Property") == "DELETECONFIRMED"}
    assert events == {"DeleteUserData": "1", "NOT DeleteUserData": "0"}
    registered = ET.parse(windows.AUTHORING / "Components.wxs")
    assert all(node.get("Id") != node.get("Id").upper() for node in registered.iter(WIX + "Directory"))
    assert registered.find(".//" + WIX + "RegistryValue[@Name='InstallDir']").get("Value") == "[dInstall]"
    assert all(link.get("WorkingDirectory") == "dInstall" for link in registered.iter(WIX + "Shortcut"))
    assert {(link.get("Directory"), link.get("Target")) for link in registered.iter(WIX + "Shortcut")} == {
        ("DesktopFolder", "[#DesktopExecutable]"), ("ProgramMenuFolder", "[#DesktopExecutable]"),
    }


def test_msi_transactions_bind_installer_owner_generation_and_restart() -> None:
    package = ET.parse(windows.AUTHORING / "Product.wxs").find(WIX + "Package")
    assert package.find(WIX + "Property[@Id='VASTARMORAIOLDGENERATION']").get("Secure") == "yes"
    assert package.find(WIX + "Property[@Id='TransactionMode']").get("Value") == "--install"
    mode = package.find(WIX + "SetProperty[@Id='TransactionMode']")
    assert mode.get("Before") == "MaintenanceBegin"
    assert mode.get("Value") == "--remove" and mode.get("Condition") == 'Installed AND REMOVE ~= "ALL"'
    state = package.find(WIX + "SetProperty[@Id='RebootState']")
    assert state.get("After") == "InstallExecute" and state.get("Condition") == "ReplacedInUseFiles"
    assert state.get("Value") == "--pending-reboot"
    actions = {action.get("Id"): action for action in package.findall(WIX + "CustomAction")}
    for key, command in (
        ("MaintenanceBegin", "--msi-begin"), ("MaintenanceRollback", "--msi-abort"),
        ("MaintenanceError", "--msi-abort"), ("MaintenanceCancel", "--msi-abort"),
        ("MaintenanceCommit", "--msi-end"), ("MaintenancePurge", "--msi-end"),
    ):
        args = actions[key].get("ExeCommand")
        assert args.startswith(f'{command} [ProductCode] [ProductVersion] "[CLIENTPROCESSID]" [TransactionMode]')
        assert ("[VASTARMORAIOLDGENERATION]" in args) == (command == "--msi-begin")
        assert args.endswith("[RebootState]") == (command == "--msi-end")
        assert ("--purge-after-uninstall" in args) == (key == "MaintenancePurge")
    assert actions["MaintenancePurge"].get("Return") == "ignore"


def test_reject_ambiguous_payload_names(bundle: Path, tmp_path: Path) -> None:
    (bundle / "$(var.AppCode)").touch()
    with pytest.raises(ValueError, match="Invalid Windows payload name"):
        windows._payload(bundle, tmp_path / "files.wxs", "0.12.0")


def test_reject_build_links(bundle: Path, tmp_path: Path) -> None:
    try:
        (bundle / "outside").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation is unavailable")
    with pytest.raises(ValueError, match="ordinary Windows payload"):
        windows._payload(bundle, tmp_path / "files.wxs", "0.12.0")


@pytest.mark.parametrize("version", ["0.012.0", "256.0.0", "1.255.65536", "0.12.0-beta"])
def test_reject_versions_before_build(version: str, monkeypatch, bundle: Path, tmp_path: Path) -> None:
    monkeypatch.setattr(windows, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="Invalid MSI version"):
        windows.build_package(bundle, tmp_path / "app.msi", version)


def test_bad_wix_version_and_failed_build_leave_no_msi(monkeypatch, bundle: Path, tmp_path: Path) -> None:
    monkeypatch.setattr(windows, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(shutil, "which", lambda _: "wix.exe")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "7.0.0")
    with pytest.raises(RuntimeError, match="7.0.1"):
        windows.build_package(bundle, tmp_path / "app.msi", "0.12.0")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "7.0.1+build\n")

    def fail(command, cwd, check):
        assert check and "-arch" in command and "x64" in command
        (cwd / "vastarmorai.msi").write_bytes(b"incomplete")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        windows.build_package(bundle, tmp_path / "app.msi", "0.12.0")
    assert list(tmp_path.iterdir()) == [bundle]


@pytest.mark.skipif(os.name != "nt" or not shutil.which("wix.exe"), reason="Tests Windows x64 WiX tooling")
def test_native_msi_sequence_and_targets(bundle: Path, tmp_path: Path) -> None:
    from scripts.package_validation import _msi_payload

    package = tmp_path / "vastarmorai-0.12.0-windows-x86_64.msi"
    windows.build_package(bundle, package, "0.12.0")
    assert update_package.inspect_package(package).version == "0.12.0"
    with update_package.msi_database(package) as db:
        sequence = dict(db.rows("SELECT `Action`, `Sequence` FROM `InstallExecuteSequence`", 2))
        expected = [int(sequence[action]) for action in (
            "InstallInitialize", "SetTransactionMode", "MaintenanceBegin", "RemoveExistingProducts",
            "MaintenanceRollback", "InstallFiles", "InstallExecute", "SetRebootState",
            "MaintenanceCommit", "MaintenancePurge", "InstallFinalize",
        )]
        assert expected == sorted(set(expected))
        assert int(sequence["MaintenanceError"]) == -3
        assert int(sequence["MaintenanceCancel"]) == -2
    extracted = _msi_payload(package, tmp_path, "0.12.0")
    for file in bundle.rglob("*"):
        if file.is_file():
            assert (extracted / file.relative_to(bundle)).read_bytes() == file.read_bytes()
