from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/setup-dev-environment.sh"


@pytest.fixture(scope="module")
def bash() -> str:
    candidates = [shutil.which("bash")]
    git = shutil.which("git")
    if os.name == "nt" and git:
        candidates.append(str(Path(git).resolve().parents[1] / "bin/bash.exe"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and "GNU bash" in result.stdout:
            return candidate
    pytest.skip("A native Bash or Git Bash executable is unavailable")


def invoke(bash: str, script: Path, *arguments: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [bash, str(script).replace("\\", "/"), *arguments], cwd=cwd,
        capture_output=True, text=True, encoding="utf-8", timeout=20,
    )


def make_project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "项目 with spaces"
    (project / "scripts").mkdir(parents=True)
    script = project / "scripts/setup-dev-environment.sh"
    shutil.copy2(SCRIPT, script)
    (project / "scripts/build-config.json").write_text(json.dumps({
        "$schema": "./build-config.schema.json",
        "configurationVersion": 1,
        "python": {"version": "3.14.6", "installDirectory": "./.build-tools/python"},
        "dependencyGroups": ["dev", "build"],
    }), encoding="utf-8")
    return project, script


def snapshot(path: Path) -> dict[str, tuple[int, int]]:
    return {
        item.relative_to(path).as_posix(): (item.stat().st_size, item.stat().st_mtime_ns)
        for item in path.rglob("*") if item.is_file()
    }


def test_shell_syntax_and_encoding(bash: str) -> None:
    content = SCRIPT.read_bytes()
    assert content.startswith(b"#!/usr/bin/env bash\n")
    assert b"\r" not in content
    result = subprocess.run([bash, "-n", SCRIPT.as_posix()], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux bootstrap")
def test_repository_default_configuration_is_found_from_another_directory(bash: str, tmp_path: Path) -> None:
    result = invoke(bash, SCRIPT, "--check", cwd=tmp_path)
    assert "Configuration file does not exist" not in result.stderr
    assert "Configuration validation failed" not in result.stderr
    assert result.returncode == 0 or "Environment is not prepared" in result.stderr, result.stderr


def test_help_is_readonly_from_another_directory(bash: str, tmp_path: Path) -> None:
    project, script = make_project(tmp_path)
    before = snapshot(project)
    result = invoke(bash, script, "--help", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "--BuildConfig" in result.stdout
    assert "--Check" in result.stdout
    assert "--RecreateVenv" in result.stdout
    assert snapshot(project) == before
    assert not (project / "build").exists()
    assert not (project / ".build-tools").exists()


@pytest.mark.parametrize("arguments,expected", [
    (("--config",), "requires a file path"),
    (("--config", "--check"), "requires a file path"),
    (("--config", "one.json", "--config", "two.json"), "only be supplied once"),
    (("--check", "--recreate-venv"), "cannot be combined"),
    (("--unknown",), "Unknown argument"),
])
def test_bad_arguments_fail_before_writes(
    bash: str, tmp_path: Path, arguments: tuple[str, ...], expected: str,
) -> None:
    project, script = make_project(tmp_path)
    before = snapshot(project)
    result = invoke(bash, script, *arguments, cwd=tmp_path)
    assert result.returncode != 0
    assert expected in result.stderr
    assert snapshot(project) == before
    assert not (project / "build").exists()


@pytest.mark.skipif(sys.platform == "linux", reason="Tests the non-Linux platform guard")
def test_non_linux_execution_is_rejected_without_writes(bash: str, tmp_path: Path) -> None:
    project, script = make_project(tmp_path)
    before = snapshot(project)
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "Only native Linux x86_64" in result.stderr
    assert snapshot(project) == before


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux process and filesystem semantics")
def test_check_without_bootstrap_tools_never_downloads(bash: str, tmp_path: Path) -> None:
    project, script = make_project(tmp_path)
    before = snapshot(project)
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "Environment is not prepared" in result.stderr
    assert snapshot(project) == before
    assert not (project / "build").exists()
    assert not (project / ".build-tools").exists()


@pytest.fixture
def linux_project(tmp_path: Path) -> tuple[Path, Path]:
    if sys.platform != "linux":
        pytest.skip("Requires native Linux process and filesystem semantics")
    pinned = SCRIPT.parents[1] / ".build-tools/jq/1.8.1/jq"
    jq = str(pinned) if pinned.is_file() else shutil.which("jq")
    assert jq, "Run vastarmorai-dev.sh --Setup to prepare the project-local jq parser"
    project, script = make_project(tmp_path)
    jq_path = project / ".build-tools/jq/1.8.1/jq"
    jq_path.parent.mkdir(parents=True)
    # Use the available parser while emulating the pinned identity offline.
    jq_path.write_text(
        "#!/usr/bin/env bash\nif [[ $1 == --version ]]; then echo jq-1.8.1; exit; fi\n"
        f"exec {shlex_quote(jq)} \"$@\"\n", encoding="utf-8",
    )
    jq_path.chmod(0o755)
    python = project / ".build-tools/python/cpython-test/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/usr/bin/env bash\nprintf 'HELPER:%s\\n' \"$@\"\n"
        "printf 'ENV:%s|%s|%s\\n' \"$UV_OFFLINE\" \"$UV_PYTHON_DOWNLOADS\" \"$UV_PROJECT_ENVIRONMENT\"\n"
        "printf 'OVERRIDE:%s|%s\\n' \"${UV_PYTHON_INSTALL_MIRROR-unset}\" \"${PYTHONPATH-unset}\"\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    launcher = project / ".venv/bin/python"
    launcher.parent.mkdir(parents=True)
    launcher.symlink_to(python)
    uv = project / ".build-tools/uv/0.13.7/uv"
    uv.parent.mkdir(parents=True)
    uv.write_text(
        "#!/usr/bin/env bash\nif [[ $1 == --version ]]; then echo 'uv 0.13.7'; exit; fi\n"
        "[[ $1 == python && $2 == find ]] || exit 91\n"
        "printf 'FIND:%s\\n' \"$@\" >&2\n"
        f"printf '%s\\n' {shlex_quote(str(python))}\n", encoding="utf-8",
    )
    uv.chmod(0o755)
    return project, script


def test_check_with_cold_cache_never_invokes_uv_discovery(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path],
) -> None:
    project, script = linux_project
    (project / ".venv/bin/python").unlink()
    before = snapshot(project)
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "Environment is not prepared" in result.stderr
    assert "FIND:" not in result.stderr
    assert snapshot(project) == before
    assert not (project / "build").exists()


def shlex_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)


@pytest.mark.parametrize("schema", [None, "./build-config.schema.json", "./buildConfig.schema.json", "./buildconfig.schema.json"])
def test_linux_accepts_current_legacy_and_omitted_schema_without_writes(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path], schema: str | None,
) -> None:
    project, script = linux_project
    config = project / "scripts/build-config.json"
    raw = json.loads(config.read_text(encoding="utf-8"))
    if schema is None:
        raw.pop("$schema")
    else:
        raw["$schema"] = schema
    config = tmp_path / "custom.json"
    config.write_text(json.dumps(raw), encoding="utf-8")
    before = snapshot(tmp_path)
    result = invoke(bash, script, "--check", "--config", config.name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "HELPER:--check" in result.stdout
    assert snapshot(tmp_path) == before


def test_linux_check_resolves_explicit_config_from_cwd_and_is_readonly(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, script = linux_project
    config = tmp_path / "配置 external.json"
    config.write_bytes(b"\xef\xbb\xbf" + (project / "scripts/build-config.json").read_bytes())
    monkeypatch.setenv("UV_PYTHON_INSTALL_MIRROR", "https://invalid.example/unused")
    monkeypatch.setenv("PYTHONPATH", "unrelated-global-modules")
    before = snapshot(tmp_path)
    result = invoke(bash, script, "--check", "--config", config.name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"HELPER:{config}" in result.stdout
    assert f"HELPER:{project / 'scripts/build-config.py'}" in result.stdout
    assert "HELPER:--check" in result.stdout
    assert "HELPER:-I" in result.stdout
    assert "HELPER:-B" in result.stdout
    assert "HELPER:-X" in result.stdout
    assert "HELPER:utf8" in result.stdout
    assert "ENV:1|never|" in result.stdout
    assert "OVERRIDE:unset|unset" in result.stdout
    assert "FIND:" not in result.stderr
    assert snapshot(tmp_path) == before
    assert not (project / "build").exists()


@pytest.mark.parametrize("install_directory", [
    "/outside", "../outside", "./.build-tools", "./.build-tools/UV/child",
    ".build-tools/jq", ".build-tools/tmp/child", ".build-tools/python/../escape",
    ".build-tools/python//nested", ".build-tools/python\\nested", ".build-tools/python\n",
    ".build-tools/python/CON.txt", ".build-tools/python/end.", ".build-tools/python/end ",
    ".build-tools/python/has*wildcard",
    ".build-tools/COM¹", ".build-tools/lpt².log", ".build-tools/COM³.txt",
    ".build-tools/NUL .txt", ".build-tools/conin$", ".build-tools/ConOut$.log",
    ".build-tools/locks", "./.build-tools/LOCKS/child", ".build-tools/chat-ui/python", ".build-tools/UI",
    ".build-tools/setup.lock", "./.build-tools/SETUP.LOCK/python",
])
def test_linux_invalid_paths_fail_before_python_discovery(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path], install_directory: str,
) -> None:
    project, script = linux_project
    config = project / "scripts/build-config.json"
    content = json.loads(config.read_text(encoding="utf-8"))
    content["python"]["installDirectory"] = install_directory
    config.write_text(json.dumps(content), encoding="utf-8")
    before = snapshot(project)
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "FIND:" not in result.stderr
    assert snapshot(project) == before


@pytest.mark.parametrize("updates", [
    {"configurationVersion": True}, {"configurationVersion": 2},
    {"dependencyGroups": ["dev", "dev"]}, {"dependencyGroups": ["unknown"]},
    {"unrecognized": True}, {"$schema": "https://invalid.example/schema.json"},
    {"$schema": "./BuildConfig.schema.json"}, {"$schema": None}, {"$schema": []},
    {"$schema": "./buildconfig.schema.json"}, {"$schema": "./buildConfig.schema.json"},
    {"python": {"version": "3.14.6\n", "installDirectory": "./.build-tools/python"}},
    {"python": {"version": "3.14", "installDirectory": "./.build-tools/python"}},
    {"python": {"version": "3.15.0", "installDirectory": "./.build-tools/python"}},
])
def test_linux_invalid_configuration_fails_before_python_discovery(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path], updates: dict,
) -> None:
    project, script = linux_project
    config = project / "scripts/build-config.json"
    content = json.loads(config.read_text(encoding="utf-8"))
    content.update(updates)
    config.write_text(json.dumps(content), encoding="utf-8")
    before = snapshot(project)
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "Configuration validation failed" in result.stderr
    assert "FIND:" not in result.stderr
    assert snapshot(project) == before


def test_linux_rejects_managed_path_symlink_without_touching_target(
    bash: str, tmp_path: Path, linux_project: tuple[Path, Path],
) -> None:
    project, script = linux_project
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / ".build-tools/linked").symlink_to(outside, target_is_directory=True)
    config = project / "scripts/build-config.json"
    content = json.loads(config.read_text(encoding="utf-8"))
    content["python"]["installDirectory"] = ".build-tools/linked/python"
    config.write_text(json.dumps(content), encoding="utf-8")
    result = invoke(bash, script, "--check", cwd=tmp_path)
    assert result.returncode != 0
    assert "Symbolic links are not allowed" in result.stderr
    assert not list(outside.iterdir())
