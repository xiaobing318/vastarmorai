from __future__ import annotations

import json
from pathlib import Path
import sys

import jsonschema
import pytest

from scripts.toolchain import ConfigError, check_dependencies, load_config


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SCHEMA = json.loads((SCRIPTS / "build-config.schema.json").read_text(encoding="utf-8"))


def test_default_bootstrap_configuration_matches_schema() -> None:
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    config = load_config(SCRIPTS / "build-config.json")
    jsonschema.validate(config.raw, SCHEMA)
    assert config.raw["$schema"] == "./build-config.schema.json"
    # Compare directory entries so this catches incorrect casing on Windows too.
    actual_names = {path.name for path in SCRIPTS.iterdir()}
    assert {
        "build-config.py", "build-config.json", "build-config.schema.json", "setup-dev-environment.sh",
        "setup-dev-environment.ps1", "toolchain.py", "process_lock.py", "__init__.py",
    } <= actual_names
    assert (SCRIPTS / config.raw["$schema"]).name in actual_names


@pytest.mark.parametrize("schema,valid", [
    (None, True), ("./build-config.schema.json", True),
    ("./buildConfig.schema.json", True), ("./buildconfig.schema.json", True),
    ("./BuildConfig.schema.json", False), ("buildConfig.schema.json", False),
    ("https://invalid.example/schema.json", False), (False, False), ([], False),
])
def test_schema_reference_compatibility_matches_runtime(tmp_path: Path, schema: object, valid: bool) -> None:
    config = json.loads((SCRIPTS / "build-config.json").read_text(encoding="utf-8"))
    if schema is None:
        config.pop("$schema")
    else:
        config["$schema"] = schema
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert jsonschema.Draft202012Validator(SCHEMA).is_valid(config) == valid
    if valid:
        assert load_config(path, root=tmp_path).raw == config
    else:
        with pytest.raises(ConfigError, match=r"\$schema"):
            load_config(path, root=tmp_path)


@pytest.mark.parametrize("path,valid", [
    ("./.build-tools/python", True),
    (".build-tools/Python 解释器/版本", True),
    ("./.build-tools/uv-python", True),
    ("./.build-tools/setup.lock-other", True),
    ("./.build-tools/locks-v2", True),
    ("./.build-tools/ui-python", True),
    ("./.build-tools/chat-ui-tools", True),
    ("./.build-tools/LOCKS", False),
    (".build-tools/Locks/child", False),
    ("./.build-tools/chat-ui", False),
    ("./.build-tools/Chat-UI/child", False),
    ("./.build-tools/UI/python", False),
    ("./.build-tools/ui", False),
    ("./.build-tools/../outside", False),
    ("./.build-tools/uv/python", False),
    ("./.build-tools/JQ", False),
    ("./.build-tools/tmp/python", False),
    ("./.build-tools/SETUP.LOCK/python", False),
    ("./.build-tools/python.", False),
    ("./.build-tools/python /version", False),
    ("./.build-tools/ /python", False),
    ("./.build-tools/CON", False),
    ("./.build-tools/con.txt/python", False),
    ("./.build-tools/COM9.log", False),
    ("./.build-tools/COM¹/python", False),
    ("./.build-tools/lpt².log", False),
    ("./.build-tools/COM³.txt", False),
    ("./.build-tools/NUL .txt", False),
    ("./.build-tools/conin$", False),
    ("./.build-tools/ConOut$.log", False),
    ("./.build-tools/LPT0", True),
    ("./.build-tools/com10.txt", True),
    ("./.build-tools/Console", True),
    ("./.build-tools/myCONIN$", True),
    ("./.build-tools/python//version", False),
    ("./.build-tools/python/./version", False),
    ("./.build-tools/python\\version", False),
    ("./.build-tools/python\x7f", False),
    ("C:python", False),
    (".build-tools/C:uv", False),
    (".build-tools/sub/C:python", False),
    ("/opt/python", False),
])
def test_editor_schema_and_runtime_agree_on_portable_install_paths(
    tmp_path: Path, path: str, valid: bool,
) -> None:
    config = json.loads((SCRIPTS / "build-config.json").read_text(encoding="utf-8"))
    config["python"]["installDirectory"] = path
    file = tmp_path / "build-config.json"
    file.write_text(json.dumps(config), encoding="utf-8")
    assert jsonschema.Draft202012Validator(SCHEMA).is_valid(config) == valid
    if valid:
        load_config(file, root=tmp_path)
    else:
        with pytest.raises(ConfigError):
            load_config(file, root=tmp_path)


@pytest.mark.parametrize("schema", ["./buildConfig.schema.json", "./buildconfig.schema.json"])
def test_repository_template_disallows_legacy_schema(tmp_path: Path, schema: str) -> None:
    config = json.loads((SCRIPTS / "build-config.json").read_text(encoding="utf-8"))
    config["$schema"] = schema
    path = tmp_path / "scripts/build-config.json"
    path.parent.mkdir()
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\$schema"):
        load_config(path, root=tmp_path)


def test_schema_rejects_trailing_newline_in_python_version() -> None:
    config = json.loads((SCRIPTS / "build-config.json").read_text(encoding="utf-8"))
    config["python"]["version"] += "\n"
    assert not jsonschema.Draft202012Validator(SCHEMA).is_valid(config)


@pytest.mark.parametrize("schema", ["./buildConfig.schema.json", "./buildconfig.schema.json"])
def test_legacy_external_file_passes_the_dependency_check(tmp_path: Path, schema: str, monkeypatch) -> None:
    # A relocated checkout can use the test runner's isolated environment.
    monkeypatch.setattr("scripts.toolchain.venv_python", lambda _: Path(sys.executable))
    config = json.loads((SCRIPTS / "build-config.json").read_text(encoding="utf-8"))
    config["$schema"] = schema
    path = tmp_path / "外部构建 配置.json"
    path.write_text(json.dumps(config), encoding="utf-8-sig")
    check_dependencies(load_config(path))
