"""Keep the environment reference synchronized without inspecting anyone's environment."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/environment.md").read_text(encoding="utf-8")
MANAGER = ROOT / "src/vastarmorai_service_manager"


def source_files():
    yield from ROOT.glob("vastarmorai-dev.*")
    for folder in (".github/workflows", "packaging", "scripts", "src", "tests", "ui"):
        for root, directories, files in (ROOT / folder).walk():
            directories[:] = [name for name in directories if name not in {
                "node_modules", "dist", "build", "__pycache__", "vastarmorai-materials",
            }]
            for name in files:
                path = root / name
                if path != Path(__file__) and (path.suffix in {
                    ".py", ".spec", ".ps1", ".sh", ".ts", ".js", ".mjs", ".patch", ".yml",
                } or name == "maintain"):
                    yield path


def test_environment_reference_matches_source():
    # Track project variables and integrations that directly affect the application.
    # Shell bootstrap internals and the runner's standard environment are outside this guide.
    names = set()
    project_keys = re.compile(
        r"\b(?:(?:VASTARMORAI_|VASTARMOR_WEBUI_|QA_|QTWEBENGINE_)[A-Z][A-Z0-9_]*|"
        r"DPKG_MAINTSCRIPT_[A-Z_]+|SOURCE_DATE_EPOCH|DEBIAN_FRONTEND|"
        r"LLAMA_BUILD_NUMBER|LLAMA_UI_OUT_DIR|LOCALAPPDATA|CHROME_BIN|RUN_LARGE_ARCHIVE_TEST|"
        r"XDG_RUNTIME_DIR|PROJECT_PYTHON|INPUT_TAG|RELEASE_TAG|TAG_OBJECT|SOURCE_COMMIT|RELEASE_SHA256|BUILT_PACKAGE_SHA256)\b"
    )
    for path in source_files():
        source = path.read_text(encoding="utf-8-sig")
        names.update(project_keys.findall(source))
        if path.name in {"supervisor.py", "analytics_sampler.py"}:
            names.update(re.findall(r'"(LLAMA_[A-Z_]+)"', source))
    paths = ROOT / "src/vastarmorai-mcp-materials/src/vastarmorai_mcp_runtime/paths.py"
    names.update(f"XDG_{key}_HOME" for key in re.findall(r'xdg\("(\w+)"', paths.read_text(encoding="utf-8")))
    documented = {name for line in GUIDE.splitlines() if line.startswith("| `")
                  for name in re.findall(r"`([\w()]+)`", line.split("|")[1])}
    assert documented == names


def test_llama_filter_and_credentials_have_separate_guidance():
    supervisor = (MANAGER / "supervisor.py").read_text(encoding="utf-8")
    filtered = set(re.findall(r'"(LLAMA_ARG_[A-Z_]+)"', supervisor))
    section = GUIDE.split("### 监管器清除的 llama-server 参数")[1].split("\n### ")[0]
    assert len(filtered) == 12
    assert '"--ui", "--metrics"' in (MANAGER / "config.py").read_text(encoding="utf-8")
    assert all("--ui" in row for row in section.splitlines() if "LLAMA_ARG_UI" in row or "LLAMA_ARG_NO_UI" in row)
    assert set(re.findall(r"^\| `(LLAMA_ARG_[A-Z_]+)` \|", section, re.MULTILINE)) == filtered
    sampling = (MANAGER / "analytics_sampler.py").read_text(encoding="utf-8")
    assert set(re.findall(r'"(LLAMA_[A-Z_]+)"', sampling)) == {"LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE"}


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_temporary_examples(shell, tmp_path):
    # Execute only the reviewed variable commands. Do not launch the installed GUI.
    snippet = re.search(rf"```{shell}\n(.*?)\n```", GUIDE, re.DOTALL)
    assert snippet
    commands = snippet.group(1).splitlines()
    if shell == "powershell":
        assert commands == [
            r'$env:VASTARMORAI_STATE_DIR = "D:\vastarmorai\state"',
            "$env:VASTARMORAI_STATE_DIR",
            r'& "$env:LOCALAPPDATA\Programs\vastarmorai\0.12.0\vastarmorai-gui.exe"',
            "Remove-Item Env:VASTARMORAI_STATE_DIR -ErrorAction SilentlyContinue",
        ]
        if os.name != "nt":
            return
        commands[2] = r'if ($env:VASTARMORAI_STATE_DIR -ne "D:\vastarmorai\state") { exit 1 }'
        commands.append("if (Test-Path Env:VASTARMORAI_STATE_DIR) { exit 1 }")
        executable = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        args = [str(executable), "-NoProfile", "-NonInteractive", "-Command"]
    else:
        assert commands == [
            'export VASTARMORAI_STATE_DIR="$HOME/vastarmorai/state"',
            "printenv VASTARMORAI_STATE_DIR",
            "vastarmorai-gui",
            "unset VASTARMORAI_STATE_DIR",
        ]
        if os.name == "nt":
            return
        commands[2] = '[[ $VASTARMORAI_STATE_DIR == "$HOME/vastarmorai/state" ]]'
        commands.append("[[ ! -v VASTARMORAI_STATE_DIR ]]")
        args = ["/bin/bash", "-eu", "-c"]
    subprocess.run([*args, "\n".join(commands)], env={**os.environ, "HOME": str(tmp_path)},
                   cwd=tmp_path, capture_output=True, timeout=20, check=True)
