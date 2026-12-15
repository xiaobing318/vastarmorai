from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/setup-dev-environment.ps1"
WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="Requires native Windows PowerShell 5.1")


def windows_powershell() -> Path:
    return Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"


def configuration() -> dict:
    return {
        "configurationVersion": 1,
        "python": {
            "version": "3.14.6",
            "installDirectory": "./.build-tools/python",
        },
        "dependencyGroups": ["dev", "build"],
    }


def write_configuration(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def tree_snapshot(root: Path) -> dict[str, tuple]:
    """Do not traverse junctions when checking that read-only commands wrote nothing."""
    result = {}
    pending = [root]
    while pending:
        current = pending.pop()
        for path in current.iterdir():
            relative = path.relative_to(root).as_posix()
            stat = path.lstat()
            if path.is_symlink() or path.is_junction():
                result[relative] = ("link", os.readlink(path), stat.st_mtime_ns)
            elif path.is_dir():
                result[relative] = ("directory", stat.st_mtime_ns)
                pending.append(path)
            else:
                result[relative] = ("file", path.read_bytes(), stat.st_mtime_ns)
    return result


@pytest.fixture
def isolated_project(tmp_path: Path) -> Path:
    project = tmp_path / "中文 project"
    (project / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, project / "scripts" / SCRIPT.name)
    write_configuration(project / "scripts/build-config.json", configuration())
    (project / "pyproject.toml").write_text(
        '[project]\nname = "bootstrap-check"\nversion = "0.0.0"\nrequires-python = ">=3.14,<3.15"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    return project


def run_read_only(project: Path, cwd: Path, *arguments: str) -> subprocess.CompletedProcess:
    powershell = windows_powershell()
    assert powershell.is_file(), "Windows PowerShell 5.1 is required for the Windows bootstrap contract"
    environment = os.environ.copy()
    environment["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    before = tree_snapshot(project.parent)
    result = subprocess.run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
         str(project / "scripts" / SCRIPT.name), *arguments],
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert tree_snapshot(project.parent) == before, result.stdout
    return result


def test_powershell_bootstrap_encoding_and_line_endings() -> None:
    content = SCRIPT.read_bytes()
    assert content.startswith(b"\xef\xbb\xbf")
    assert b"\n" in content
    if b"\r" in content:
        assert b"\n" not in content.replace(b"\r\n", b"")
        assert b"\r" not in content.replace(b"\r\n", b"")
    content.decode("utf-8-sig")


@WINDOWS_ONLY
def test_powershell_help_needs_no_configuration_or_python(isolated_project: Path, tmp_path: Path) -> None:
    (isolated_project / "scripts/build-config.json").unlink()
    result = run_read_only(isolated_project, tmp_path, "-Help")
    assert result.returncode == 0, result.stdout
    assert "Check" in result.stdout
    assert "Config" in result.stdout


@WINDOWS_ONLY
def test_powershell_check_cannot_recreate_existing_environment(isolated_project: Path, tmp_path: Path) -> None:
    environment = isolated_project / ".venv"
    environment.mkdir()
    (environment / "sentinel").write_text("keep existing environment", encoding="utf-8")
    result = run_read_only(isolated_project, tmp_path, "-Check", "-RecreateVenv")
    assert result.returncode != 0, result.stdout
    assert "RecreateVenv" in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("schema", [None, "./build-config.schema.json", "./buildConfig.schema.json", "./buildconfig.schema.json"])
def test_powershell_check_reports_missing_uv_without_writes(
    isolated_project: Path, tmp_path: Path, schema: str | None,
) -> None:
    raw = configuration()
    if schema is not None:
        raw["$schema"] = schema
    write_configuration(tmp_path / "custom.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check", "-Config", "custom.json")
    assert result.returncode != 0, result.stdout
    assert "uv" in result.stdout.lower(), result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("groups", [[], ["dev"], ["build"], ["build", "dev"]])
def test_powershell_accepts_selected_locked_dependency_groups(
    isolated_project: Path, tmp_path: Path, groups: list[str],
) -> None:
    raw = configuration()
    raw["dependencyGroups"] = groups
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert "uv" in result.stdout.lower(), result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("absolute", [False, True])
def test_powershell_config_argument_is_resolved_from_callers_directory(
    isolated_project: Path, tmp_path: Path, absolute: bool,
) -> None:
    alternate = tmp_path / "其他配置.json"
    raw = configuration()
    raw["dependencyGroups"] = ["invalid-marker"]
    write_configuration(alternate, raw)
    argument = str(alternate) if absolute else alternate.name
    result = run_read_only(isolated_project, tmp_path, "-Check", "-Config", argument)
    assert result.returncode != 0, result.stdout
    assert "dependencyGroups" in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("unknown", True, "unknown"),
        ("configurationVersion", 2, "configurationVersion"),
        ("configurationVersion", "1", "configurationVersion"),
        ("configurationVersion", True, "configurationVersion"),
        ("python", [], "python"),
        ("python", None, "python"),
        ("dependencyGroups", "dev", "dependencyGroups"),
        ("dependencyGroups", ["dev", "dev"], "dependencyGroups"),
        ("dependencyGroups", ["runtime"], "dependencyGroups"),
        ("dependencyGroups", [1], "dependencyGroups"),
        ("$schema", "other.schema.json", "$schema"),
        ("$schema", "./buildConfig.schema.json", "$schema"),
        ("$schema", "./buildconfig.schema.json", "$schema"),
        ("$schema", "./BuildConfig.schema.json", "$schema"),
        ("$schema", None, "$schema"),
    ],
)
def test_powershell_rejects_invalid_top_level_configuration(
    isolated_project: Path, tmp_path: Path, field: str, value: object, expected: str,
) -> None:
    raw = configuration()
    raw[field] = value
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert expected in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("field", ["configurationVersion", "python", "dependencyGroups"])
def test_powershell_rejects_missing_required_fields(
    isolated_project: Path, tmp_path: Path, field: str,
) -> None:
    raw = configuration()
    del raw[field]
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert field in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("version", ["3.14.6\n", "3.14", "3.14.*", "3.14.6rc1", "3.14.6+local", "3.13.9", "3.15.0", 3.14])
def test_powershell_requires_an_exact_stable_python_314_version(
    isolated_project: Path, tmp_path: Path, version: object,
) -> None:
    raw = configuration()
    raw["python"]["version"] = version
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert "version" in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "directory",
    [
        "C:/external/python", "C:relative/python", "/external/python", "../python",
        "./.build-tools/../python", "./.build-tools", "./.build-tools/",
        "./.build-tools/uv", "./.build-tools/uv/python", "./.build-tools/jq/python",
        "./.build-tools/tmp/python", "./.build-tools/UV/python", "./.build-tools/TMP/python",
        "./.build-tools/locks", "./.build-tools/LOCKS/child", "./.build-tools/chat-ui/python", "./.build-tools/ui",
        "./.build-tools/setup.lock", "./.build-tools/setup.lock/python",
        "./.build-tools/SETUP.LOCK", "./.build-tools/Setup.Lock/python",
        ".build-tools\\python", "./.build-tools//python", "./.build-tools/./python",
        "./.build-tools/<python", "./.build-tools/python>", './.build-tools/py"thon',
        "./.build-tools/py|thon", "./.build-tools/py?thon", "./.build-tools/py*thon",
        "./.build-tools/python.", "./.build-tools/python ", "./.build-tools/CON",
        "./.build-tools/prn", "./.build-tools/AUX.python", "./.build-tools/NUL",
        "./.build-tools/COM¹", "./.build-tools/lpt².log", "./.build-tools/COM³.txt",
        "./.build-tools/NUL .txt", "./.build-tools/conin$", "./.build-tools/ConOut$.log",
        "./.build-tools/COM1", "./.build-tools/com9.extension", "./.build-tools/LPT1", "./.build-tools/lpt9.txt",
        "./.build-tools/python\n", "", 12,
    ],
)
def test_powershell_rejects_unsafe_python_installation_directories(
    isolated_project: Path, tmp_path: Path, directory: object,
) -> None:
    raw = configuration()
    raw["python"]["installDirectory"] = directory
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert "installDirectory" in result.stdout, result.stdout


@WINDOWS_ONLY
def test_powershell_rejects_unknown_python_fields(isolated_project: Path, tmp_path: Path) -> None:
    raw = configuration()
    raw["python"]["unexpectedField"] = True
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert "unexpectedField" in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("field", ["version", "installDirectory"])
def test_powershell_rejects_missing_python_fields(
    isolated_project: Path, tmp_path: Path, field: str,
) -> None:
    raw = configuration()
    del raw["python"][field]
    write_configuration(isolated_project / "scripts/build-config.json", raw)
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout
    assert field in result.stdout, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("content", ["{broken", "[]", "null", '"configuration"'])
def test_powershell_rejects_malformed_or_non_object_json(
    isolated_project: Path, tmp_path: Path, content: str,
) -> None:
    (isolated_project / "scripts/build-config.json").write_text(content, encoding="utf-8")
    result = run_read_only(isolated_project, tmp_path, "-Check")
    assert result.returncode != 0, result.stdout


@WINDOWS_ONLY
@pytest.mark.parametrize("ancestor", [".build-tools", ".build-tools/python"])
def test_powershell_rejects_junction_installation_ancestors_without_touching_target(
    isolated_project: Path, tmp_path: Path, ancestor: str,
) -> None:
    external = tmp_path / "outside target"
    external.mkdir()
    (external / "sentinel.txt").write_text("must remain unchanged", encoding="utf-8")
    link = isolated_project / ancestor
    link.parent.mkdir(parents=True, exist_ok=True)
    junction_command = (
        "$ErrorActionPreference = 'Stop'\n"
        "New-Item -ItemType Junction -Path $env:BOOTSTRAP_TEST_LINK "
        "-Target $env:BOOTSTRAP_TEST_TARGET | Out-Null"
    )
    environment = os.environ.copy()
    environment.update(BOOTSTRAP_TEST_LINK=str(link), BOOTSTRAP_TEST_TARGET=str(external))
    created = subprocess.run(
        [str(windows_powershell()), "-NoProfile", "-NonInteractive", "-Command", junction_command],
        env=environment, capture_output=True, text=True, timeout=30,
    )
    assert created.returncode == 0, created.stderr
    try:
        result = run_read_only(isolated_project, tmp_path, "-Check")
        assert result.returncode != 0, result.stdout
        assert any(word in result.stdout.lower() for word in ("junction", "reparse", "symbolic", "symlink", "linked")), result.stdout
        assert (external / "sentinel.txt").read_text(encoding="utf-8") == "must remain unchanged"
    finally:
        # Remove only the test-owned junction, never recurse into its target.
        link.rmdir()
