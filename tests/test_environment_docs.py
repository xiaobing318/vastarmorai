"""Check the public HOME guide and child process environment handling."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/environment.md").read_text(encoding="utf-8")


def test_only_public_runtime_variable_is_documented():
    assert set(re.findall(r"\bVASTARMORAI_[A-Z0-9_]+\b", GUIDE)) == {"VASTARMORAI_HOME"}
    assert not re.search(
        r"\b(?:(?:LLAMA_|VASTARMOR_WEBUI_|QA_|QTWEBENGINE_|DPKG_MAINTSCRIPT_)[A-Z0-9_]+|"
        r"SOURCE_DATE_EPOCH|DEBIAN_FRONTEND|CHROME_BIN|RUN_LARGE_ARCHIVE_TEST|"
        r"XDG_RUNTIME_DIR|PROJECT_PYTHON|INPUT_TAG|RELEASE_TAG|TAG_OBJECT|SOURCE_COMMIT|"
        r"RELEASE_SHA256|BUILT_PACKAGE_SHA256)\b", GUIDE,
    )


def test_default_locations_and_layout():
    for path in (r"%LOCALAPPDATA%\vastarmorai", "$XDG_DATA_HOME/vastarmorai", "~/.local/share/vastarmorai"):
        assert path in GUIDE
    assert set(re.findall(r"^[├└]── (\w+)/$", GUIDE, re.MULTILINE)) == {"config", "data", "state", "cache"}
    assert "state/logs/<运行 ID>/" in GUIDE


def test_llama_environment_filters_managed_options_and_keeps_credentials(monkeypatch, tmp_path):
    from vastarmorai_service_manager import analytics_sampler, supervisor
    from vastarmorai_service_manager.config import LauncherConfig

    filtered = {
        "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_DOCKER_REPO",
        "LLAMA_ARG_HOST", "LLAMA_ARG_PORT", "LLAMA_ARG_MODELS_DIR", "LLAMA_ARG_MODELS_PRESET",
        "LLAMA_ARG_API_PREFIX", "LLAMA_ARG_STATIC_PATH", "LLAMA_ARG_UI", "LLAMA_ARG_NO_UI",
    }
    for name in filtered:
        monkeypatch.setenv(name, "ignored")
    monkeypatch.setenv("LLAMA_API_KEY", "example-key")
    monkeypatch.setenv("LLAMA_ARG_API_KEY_FILE", "example-file")
    spawn = Mock()
    monkeypatch.setattr(supervisor.processes, "WindowsJob", Mock())
    monkeypatch.setattr(supervisor.processes, "spawn_owned", spawn)
    manager = Mock(jobs={}, children=[])
    manager.config.raw = {"logging": {"level": "INFO"}, "llamaServer": {"arguments": []}}
    manager.config.executable = tmp_path / "llama-server"
    manager.config.models_dir = tmp_path / "models"
    argv = LauncherConfig.llama_argv(manager.config, 31812, tmp_path / "models.ini")
    assert "--ui" in argv and "--metrics" in argv
    supervisor.Supervisor.spawn(manager, "llama", argv, tmp_path)
    child = spawn.call_args.kwargs["env"]
    assert filtered.isdisjoint(child)
    assert child["LLAMA_API_KEY"] == "example-key"
    assert child["LLAMA_ARG_API_KEY_FILE"] == "example-file"
    assert analytics_sampler._auth_sources([]) == [
        ("--api-key", "example-key"), ("--api-key-file", "example-file"),
    ]


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_temporary_examples(shell, tmp_path):
    # Execute only the reviewed variable commands. Do not launch the installed GUI.
    snippet = re.search(rf"```{shell}\n(.*?)\n```", GUIDE, re.DOTALL)
    assert snippet
    commands = snippet.group(1).splitlines()
    if shell == "powershell":
        assert commands == [
            r'$env:VASTARMORAI_HOME = "D:\AI\vastarmorai"',
            "$env:VASTARMORAI_HOME",
            r'& "$env:LOCALAPPDATA\Programs\vastarmorai\0.12.0\vastarmorai-gui.exe"',
            "Remove-Item Env:VASTARMORAI_HOME -ErrorAction SilentlyContinue",
        ]
        if os.name != "nt":
            return
        commands[2] = r'if ($env:VASTARMORAI_HOME -ne "D:\AI\vastarmorai") { exit 1 }'
        commands.append("if (Test-Path Env:VASTARMORAI_HOME) { exit 1 }")
        executable = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        args = [str(executable), "-NoProfile", "-NonInteractive", "-Command"]
    else:
        assert commands == [
            'export VASTARMORAI_HOME="$HOME/vastarmorai"',
            "printenv VASTARMORAI_HOME",
            "vastarmorai-gui",
            "unset VASTARMORAI_HOME",
        ]
        if os.name == "nt":
            return
        commands[2] = '[[ $VASTARMORAI_HOME == "$HOME/vastarmorai" ]]'
        commands.append("[[ ! -v VASTARMORAI_HOME ]]")
        args = ["/bin/bash", "-eu", "-c"]
    subprocess.run([*args, "\n".join(commands)], env={**os.environ, "HOME": str(tmp_path)},
                   cwd=tmp_path, capture_output=True, timeout=20, check=True)
