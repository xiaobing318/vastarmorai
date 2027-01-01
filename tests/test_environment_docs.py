"""Check deployment guide examples and child process environment handling."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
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
        "LLAMA_ARG_UI_MCP_PROXY", "LLAMA_ARG_NO_UI_MCP_PROXY", "LLAMA_ARG_AGENT", "LLAMA_ARG_NO_AGENT",
    }
    for name in filtered:
        monkeypatch.setenv(name, "ignored")
    monkeypatch.setenv("LLAMA_API_KEY", "example-key")
    monkeypatch.setenv("LLAMA_ARG_API_KEY_FILE", "example-file")
    personal = tmp_path / "personal"
    monkeypatch.setenv("LLAMA_CACHE", str(personal))
    spawn = Mock()
    monkeypatch.setattr(supervisor.processes, "WindowsJob", Mock())
    monkeypatch.setattr(supervisor.processes, "spawn_owned", spawn)
    manager = Mock(jobs={}, children=[])
    manager.config.raw = {"logging": {"level": "INFO"}, "llamaServer": {"arguments": []}}
    manager.config.executable = tmp_path / "llama-server"
    manager.directory = tmp_path / ("a" * 32)
    manager.directory.mkdir()
    argv = LauncherConfig.llama_argv(manager.config, 31812, tmp_path / "models.ini")
    assert "--ui" in argv and "--metrics" in argv
    supervisor.Supervisor.spawn(manager, "llama", argv, tmp_path)
    child = spawn.call_args.kwargs["env"]
    assert filtered.isdisjoint(child)
    cache = Path(child["LLAMA_CACHE"])
    assert cache == manager.directory / "llama-cache"
    assert not list(cache.iterdir())
    assert os.environ["LLAMA_CACHE"] == str(personal)
    supervisor.cleanup_runtime_files(tmp_path, {"runId": manager.directory.name})
    assert not manager.directory.exists()
    assert child["LLAMA_API_KEY"] == "example-key"
    assert child["LLAMA_ARG_API_KEY_FILE"] == "example-file"
    assert analytics_sampler._auth_sources([]) == [
        ("--api-key", "example-key"), ("--api-key-file", "example-file"),
    ]


def test_cleanup_preserves_nonempty_chat_cache(tmp_path):
    from vastarmorai_service_manager.supervisor import cleanup_runtime_files

    run_id = "b" * 32
    cache = tmp_path / run_id / "llama-cache"
    cache.mkdir(parents=True)
    (cache / "unknown").write_text("keep", encoding="utf-8")
    cleanup_runtime_files(tmp_path, {"runId": run_id})
    assert (cache / "unknown").read_text(encoding="utf-8") == "keep"


def guide_example(heading, language="bash", guide=GUIDE):
    section = guide.split(f" {heading}\n", 1)[1].split("\n##", 1)[0]
    snippet, = re.findall(rf"^```{language}\n(.*?)\n```$", section, re.DOTALL | re.MULTILINE)
    return snippet


def test_gateway_guide_matches_template_admission_and_body_capacity():
    guide = (ROOT / "README.md").read_text(encoding="utf-8").split("### 网关与模型容量\n", 1)[1].split("\n### ", 1)[0]
    template = json.loads((ROOT / "vastarmorai.json").read_bytes())["gateway"]
    fields = json.loads((ROOT / "vastarmorai.schema.json").read_bytes())["properties"]["gateway"]["properties"]
    for key, title, unit in (("maxModelRequestMiB", "单次模型请求", "MiB"),
                             ("maxConcurrentModelRequests", "并发模型请求", "路")):
        rule = fields[key]
        assert template[key] == rule["default"]
        assert f"| {title} | {template[key]} {unit}，可选 {rule['minimum']}～{rule['maximum']} {unit} |" in guide
    count = template["maxConcurrentModelRequests"]
    assert f"第 {count + 1} 个普通模型请求返回 HTTP 429" in guide
    gib = count * template["maxModelRequestMiB"] / 1024
    assert f"正文总量上限为 {gib:g} GiB" in guide


def test_materials_guide_matches_template_and_omitted_settings():
    from vastarmorai_service_manager.config import validate_configuration_data
    from vastarmorai_service_manager.materials_sync.limits import crawl_options

    guide = (ROOT / "docs/materials-sync.md").read_text(encoding="utf-8")
    example = json.loads(guide_example("定时与检索", "json", guide))
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    template = raw.pop("materialsSync")
    assert example == {"materialsSync": template}
    presets = crawl_options()["presets"]
    assert validate_configuration_data(raw)["materialsSync"] == template | presets["conservative"]
    assert "materialsSync" not in raw


def test_materials_guide_ranges_and_presets_match_admin_options():
    from vastarmorai_service_manager.materials_sync.limits import crawl_options

    guide = (ROOT / "docs/materials-sync.md").read_text(encoding="utf-8")
    options = crawl_options()
    for name, bounds in options["ranges"].items():
        row, = (line for line in guide.splitlines() if f"| `{name}` |" in line)
        _, _, limits, *values = row.strip("|").split("|")
        assert list(map(int, re.findall(r"\d+", limits))) == [bounds["minimum"], bounds["maximum"]]
        assert [json.loads(value.strip().strip("`")) for value in values] == [
            options["presets"][preset][name] for preset in ("conservative", "balanced", "performance")
        ]


def test_main_model_guide_matches_shipped_presets():
    guide = (ROOT / "configure/README.md").read_text(encoding="utf-8")
    defaults = guide.split("**主模型显存预留**", 1)[1].split("**", 1)[0]
    for preset in (ROOT / "configure").glob("*.ini"):
        if preset.with_suffix(".embedding.json").exists():
            continue
        ini = preset.read_text(encoding="utf-8")
        row, = (line for line in guide.splitlines() if line.startswith(f"| [{preset.name}]("))
        assert f"ctx-size = {row.split('|')[3].strip()}" in ini.splitlines()
        for option in ("n-gpu-layers", "fit", "split-mode", "fit-target"):
            assignment, = (line for line in ini.splitlines() if line.startswith(option + " = "))
            assert f"`{assignment}`" in defaults


@pytest.mark.parametrize("guide", ["configure/README.md", "docs/materials-retrieval.md"])
def test_embedding_profiles_match_published_tables(guide):
    rows = (ROOT / guide).read_text(encoding="utf-8").splitlines()
    for name in ("Qwen3-VL-Embedding-8B", "embeddinggemma-2"):
        profile = json.loads((ROOT / f"configure/{name}.embedding.json").read_bytes())
        row, = (line for line in rows if line.startswith(f"| [{name}]("))
        text, image, timeout = [field.strip() for field in row.strip("|").split("|")[-3:]]
        assert float(text) == profile["minSimilarity"]
        assert float(image) == profile["imageMinSimilarity"]
        assert timeout == f"{profile['backgroundTimeoutSeconds']} 秒"


def test_text_embedding_example_uses_shared_model_root_without_projection(tmp_path):
    from vastarmorai_service_manager.config import load_config
    from vastarmorai_service_manager.materials_sync.embedding_model import read_preset

    guide = (ROOT / "configure/README.md").read_text(encoding="utf-8")
    heading = "3.2 更换资料库的嵌入模型"
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw.update(json.loads(guide_example(heading, "json", guide)))
    raw["llamaServer"]["modelsRoot"] = "../TransformerModels"
    path = tmp_path / "config/vastarmorai.json"
    preset = path.parent / "configure/local-encoder.ini"
    weights = tmp_path / "TransformerModels/local-encoder/encoder.gguf"
    preset.parent.mkdir(parents=True)
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"GGUFexample")
    preset.write_text(guide_example(heading, "ini", guide), encoding="utf-8")
    profile = guide_example("配套检索配置", "json", guide)
    preset.with_suffix(".embedding.json").write_text(profile, encoding="utf-8")
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path, validate_files=False)
    parsed = read_preset(config)
    assert parsed.model == weights and parsed.mmproj is None
    assert parsed.profile == json.loads(profile) | {"imageMinSimilarity": 0.7}
    assert config.raw["embeddingServer"]["device"] == "cpu"


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_temporary_examples(shell, tmp_path):
    # Execute only the reviewed variable commands. Do not launch the installed GUI.
    heading = "4. Windows 设置方法" if shell == "powershell" else "仅在当前终端临时设置"
    commands = guide_example(heading, shell).splitlines()
    if shell == "powershell":
        version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        assert commands == [
            r'$env:VASTARMORAI_HOME = "D:\AI\vastarmorai"',
            "$env:VASTARMORAI_HOME",
            rf'& "$env:LOCALAPPDATA\Programs\vastarmorai\{version}\vastarmorai-gui.exe"',
            "Remove-Item Env:VASTARMORAI_HOME -ErrorAction SilentlyContinue",
        ]
        if os.name != "nt":
            return
        commands[2] = r'if ($env:VASTARMORAI_HOME -ne "D:\AI\vastarmorai") { exit 1 }'
        commands.append("if (Test-Path Env:VASTARMORAI_HOME) { exit 1 }")
        executable = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        args = [str(executable), "-NoProfile", "-NonInteractive", "-Command"]
        env = {**os.environ, "HOME": str(tmp_path)}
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
        env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    subprocess.run([*args, "\n".join(commands)], env=env,
                   cwd=tmp_path, capture_output=True, timeout=20, check=True)


@pytest.fixture
def linux_home(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Requires native Linux Bash and GNU coreutils")
    home = tmp_path / "用户 home=1"
    home.mkdir()
    return home


def run_example(home, heading, expected, *, check=True):
    command = guide_example(heading)
    assert command == expected
    return subprocess.run(
        ["/bin/bash", "-c", command], env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        cwd=home.parent, capture_output=True, timeout=20, check=check,
    )


def set_home(home, *, check=True):
    return run_example(home, "桌面和终端共用一个目录", r"""(
  set -eu
  umask 077
  dir="$HOME/.config/vastarmorai"
  data="$HOME/Data/VASTARMORAI_HOME"

  for path in "$HOME" "$HOME/.config" "$dir" "$dir/vastarmorai.conf" "$HOME/Data" "$data"
  do
    if [[ -L "$path" ]]
    then
      echo "请改用非链接路径 $path" >&2
      exit 1
    fi
  done

  mkdir -p -- "$dir" "$data"
  tmp=$(mktemp "$dir/.vastarmorai.XXXXXX")
  trap 'rm -f -- "$tmp"' EXIT
  printf 'VASTARMORAI_HOME=%s\n' "$data" > "$tmp"
  mv -fT -- "$tmp" "$dir/vastarmorai.conf"
)""", check=check)


def test_linux_persistent_examples(linux_home, monkeypatch, capsys):
    from vastarmorai_service_manager import cli

    config = linux_home / ".config/vastarmorai/vastarmorai.conf"
    data = linux_home / "Data/VASTARMORAI_HOME"
    expected = f"VASTARMORAI_HOME={data}\n".encode()
    set_home(linux_home)
    assert data.is_dir() and config.read_bytes() == expected
    assert config.stat().st_mode & 0o777 == 0o600
    # A reader with the old file open must still see the original content.
    config.write_bytes(b"old")
    with config.open("rb") as old:
        set_home(linux_home)
        assert old.read() == b"old"
    assert list(config.parent.iterdir()) == [config]
    output = run_example(linux_home, "查看 Linux 持久设置", 'cat "$HOME/.config/vastarmorai/vastarmorai.conf"')
    assert output.stdout == expected
    status = guide_example("核对程序实际使用的目录").split()
    assert status == ["vastarmorai-cli", "--Status", "--Json"]
    monkeypatch.setenv("HOME", str(linux_home))
    monkeypatch.setenv("VASTARMORAI_HOME", str(linux_home / "temporary"))
    assert cli.main(status[1:]) == 0
    assert json.loads(capsys.readouterr().out)["configPath"] == str(data / "config/vastarmorai.json")
    assert not list(data.iterdir())
    run_example(linux_home, "取消 Linux 持久设置", r'''mv "$HOME/.config/vastarmorai/vastarmorai.conf" \
   "$HOME/.config/vastarmorai/vastarmorai.conf.bak"''')
    assert not config.exists() and config.with_suffix(".conf.bak").read_bytes() == expected
    assert data.is_dir()
    assert cli.main(status[1:]) == 0
    assert json.loads(capsys.readouterr().out)["configPath"] == str(linux_home / "temporary/config/vastarmorai.json")
    assert not (linux_home / "temporary").exists()


def test_linux_failed_publish_removes_temporary_file(linux_home):
    config = linux_home / ".config/vastarmorai/vastarmorai.conf"
    config.mkdir(parents=True)
    assert set_home(linux_home, check=False).returncode != 0
    assert list(config.parent.iterdir()) == [config] and not list(config.iterdir())


@pytest.mark.parametrize("relative", [
    ".", ".config", ".config/vastarmorai", ".config/vastarmorai/vastarmorai.conf",
    "Data", "Data/VASTARMORAI_HOME",
])
def test_linux_example_rejects_links(linux_home, relative):
    link = linux_home / relative
    if link == linux_home:
        linux_home.rmdir()
    link.parent.mkdir(parents=True, exist_ok=True)
    target = linux_home.parent / "target"
    target.mkdir()
    link.symlink_to(target)
    result = set_home(linux_home, check=False)
    assert result.returncode != 0 and "请改用非链接路径".encode() in result.stderr
    assert link.is_symlink() and not list(target.iterdir())
