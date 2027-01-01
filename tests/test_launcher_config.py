from __future__ import annotations

import configparser
import copy
import json
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for

from tests.fixtures.access import deployment
from vastarmorai_service_manager import cli, installation, providers, state
from vastarmorai_service_manager.config import (
    gateway_capacity, gateway_configuration, has_legacy_proxy_flags, load_config, validate_configuration_data,
)
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION
from vastarmorai_service_manager.materials_sync.embedding_profile import read_profile, validate_profile
from vastarmorai_service_manager.materials_sync.limits import CrawlLimits, crawl_options
from vastarmorai_service_manager.preset import portable_preset


ROOT = Path(__file__).resolve().parents[1]
SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"


def source_schemas(root: Path) -> list[Path]:
    # Prune generated trees before descending, including installed package copies.
    excluded = {".git", ".build-tools", ".venv", ".run", ".runtime", ".pytest_cache",
                "__pycache__", "build", "dist", "node_modules", "logs"}
    paths = []
    for folder, directories, files in root.walk():
        directories[:] = [name for name in directories
                          if name not in excluded and not (folder / name).is_junction()]
        paths.extend(folder / name for name in files if name.endswith(".schema.json"))
    return sorted(paths)


SCHEMAS = source_schemas(ROOT)


def test_schema_inventory_includes_build_runtime_and_tool_contracts():
    contracts = "src/vastarmorai-mcp-websearch/src/vastarmorai_mcp_websearch/contracts"
    expected = {
        "configure/embedding.schema.json",
        "scripts/build-config.schema.json",
        "scripts/update.schema.json",
        "vastarmorai.schema.json",
        "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.schema.json",
        "src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.schema.json",
        *(f"{contracts}/{name}.schema.json" for name in ("web_find", "web_open", "web_search", "web_search_status")),
    }
    assert expected <= {path.relative_to(ROOT).as_posix() for path in SCHEMAS}


@pytest.mark.parametrize("schema_path", SCHEMAS, ids=lambda path: path.name)
def test_schema_descriptions_explain_purpose_choices_and_effects(schema_path: Path):
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    dialect = validator_for(schema, default=None)
    assert dialect is not None, schema_path
    dialect.check_schema(schema)
    validator = dialect(schema)
    pending = [(schema_path.name, schema, True)]
    while pending:
        path, node, describe = pending.pop()
        if isinstance(node, bool):
            continue
        if describe or "description" in node:
            parts = re.fullmatch(r"作用：(.+?)候选值：(.+?)影响：(.+)", node.get("description", ""))
            assert parts and all(part.strip() for part in parts.groups()), path
            choices = parts.group(2)
            values = list(node.get("enum", []))
            values.extend(node[key] for key in ("const", "minimum", "maximum", "maxLength", "maxItems") if key in node)
            if node.get("type") == "boolean":
                values.extend(("true", "false"))
            for value in values:
                assert str(value) in choices, (path, value)
        if "default" in node:
            assert validator.evolve(schema=node).is_valid(node["default"]), path
        for group in ("properties", "patternProperties", "$defs", "definitions"):
            pending.extend((f"{path}/{group}/{name}", field, group in ("properties", "patternProperties"))
                           for name, field in node.get(group, {}).items())
        for branch in ("items", "if", "then", "else", "not", "allOf", "anyOf", "oneOf", "prefixItems"):
            if branch in node:
                # Pure constraints such as oneOf: [{required: ...}] are not fields.
                children = node[branch] if isinstance(node[branch], list) else [node[branch]]
                pending.extend((f"{path}/{branch}/{i}", child, branch in ("items", "prefixItems", "if", "then", "else"))
                               for i, child in enumerate(children))


def test_auto_engine_descriptions_match_release_catalog_and_order():
    from vastarmorai_mcp_websearch import engines

    main = json.loads((ROOT / "vastarmorai.schema.json").read_text(encoding="utf-8"))
    web_path = ROOT / "src/vastarmorai-mcp-websearch/vastarmorai-mcp-websearch.schema.json"
    web = json.loads(web_path.read_text(encoding="utf-8"))
    servers = main["properties"]["mcpServers"]["items"]
    managed = servers["else"]["then"]["properties"]["settings"]["properties"]["autoEngineOrder"]
    standalone = web["properties"]["websearch"]["properties"]["autoEngineOrder"]
    assert managed == standalone
    assert "enum" not in managed["items"]
    for field in (managed, managed["items"]):
        choices, effects = field["description"].split("候选值：")[1].split("影响：")
        assert set(re.findall(r"[a-z][a-z0-9-]*", choices)) == engines.ENGINE_CATALOG.keys()
        assert " → ".join(engines.DEFAULT_AUTO_ORDER) in effects
        assert all(host in effects for host in ("www.bing.com", "cn.bing.com", "search.naver.com"))
        assert "不应用时间范围" in effects and "不应用语言或时间偏好" in effects


def test_source_default_copies_template_and_keeps_sibling_model_paths(tmp_path, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "用户 数据"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    template = ROOT / "vastarmorai.json"
    original = template.read_bytes()
    expected = home / "config" / "vastarmorai.json"
    assert state.default_config_path() == expected
    assert state.canonical_config() == expected.resolve()
    assert cli.build_parser().parse_args(["--Doctor"]).config is None
    assert not home.exists()
    assert installation.initialize() == expected
    assert template.read_bytes() == original
    assert (expected.parent / "vastarmorai.schema.json").is_file()
    config = load_config(expected, validate_files=False)
    assert json.loads(original)["llamaServer"]["installDirectory"] == "../llama.cpp-bin"
    assert json.loads(original)["llamaServer"]["modelsRoot"] == "../ModelsData/TransformerModels"
    assert config.executable == (ROOT.parent / "llama.cpp-bin").resolve() / "bin" / SERVER_NAME
    assert config.models_root == (ROOT.parent / "ModelsData/TransformerModels").resolve()
    for section in ("llamaServer", "embeddingServer"):
        assert "modelsDirectory" not in config.raw[section]
    assert config.raw["llamaServer"]["modelsPreset"] == "./configure/SmartXH.ini"
    assert config.preset == expected.parent / "configure/SmartXH.ini"
    assert config.preset.is_file()
    assert config.embedding_preset == expected.parent / "configure/Qwen3-VL-Embedding-8B.ini"
    assert config.raw["embeddingServer"] == {"device": "gpu", "modelsPreset": "./configure/Qwen3-VL-Embedding-8B.ini"}
    assert config.embedding_preset.is_file()
    assert config.log_dir == home / "state/logs"
    assert config.gateway_config()["gateway"]["port"] == 31810
    assert config.raw["admin"] == {"host": "127.0.0.1", "port": 31811}
    assert config.raw["llamaServer"]["preferredPort"] == 31812
    assert config.origins[-2:] == ("http://127.0.0.1:31810", "http://localhost:31810")
    assert {
        service["type"]: config.mcp_config(service)["server"]["preferredPort"]
        for service in config.raw["mcpServers"]
    } == {"materials": 31813, "websearch": 31814}


def test_shipped_model_presets_and_default_files(tmp_path):
    presets = ROOT / "configure"
    for name in ("SmartXH", "Qwen3.8-27B", "Qwen4-35B-A3B", "Laguna-S-2.1", "Muse-Glimmer-30B",
                 "Muse-Glimmer-1.5-30B", "Ornith-1.5-122B", "Ornith-1.5-35B-A3B",
                 "gemma-4-31B-it"):
        lines = portable_preset(presets / f"{name}.ini").splitlines()
        assert {f"[{name}]", "n-gpu-layers = auto", "split-mode = layer", "fit = on", "fit-target = 2048"} <= set(lines)
        if name == "Qwen3.8-27B":
            assert "ctx-size = 262144" in lines

    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["llamaServer"]["modelsRoot"] = "模型 with spaces"
    raw["llamaServer"]["modelsPreset"] = str(presets / "SmartXH.ini")
    path = tmp_path / "vastarmorai.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path, validate_files=False)
    model_dir = config.models_root / "SmartXH"
    model_dir.mkdir(parents=True)
    from tests.customer_stack import SMARTXH_FILES

    for name in SMARTXH_FILES:
        (model_dir / Path(name).name).touch()
    template = portable_preset(presets / "Qwen4-35B-A3B.ini").replace("Qwen4-35B-A3B", "SmartXH")
    alias = portable_preset(presets / "SmartXH.ini")
    assert [s for s in template.splitlines() if not s.startswith("#")] == [
        s for s in alias.splitlines() if not s.startswith("#")
    ]
    rendered = config.render_preset().splitlines()
    assert f"model = {model_dir.as_posix()}/SmartXH-UD-Q6_K_XL-00001-of-00002.gguf" in rendered
    assert f"mmproj = {model_dir.as_posix()}/mmproj-F32.gguf" in rendered


@pytest.mark.parametrize("missing", [None, "model", "mmproj", "spec-draft-model"])
def test_muse_glimmer_1_5_preset(tmp_path: Path, missing: str | None) -> None:
    name = "Muse-Glimmer-1.5-30B"
    weights = {
        "model": f"{name}/{name}-BF16.gguf",
        "mmproj": f"{name}/mmproj-{name}-BF16.gguf",
        "spec-draft-model": f"{name}/dflash-{name}-BF16.gguf",
    }
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["llamaServer"]["modelsPreset"] = str(ROOT / "configure" / f"{name}.ini")
    path.write_text(json.dumps(raw), encoding="utf-8")
    root = (tmp_path / raw["llamaServer"]["modelsRoot"]).resolve()
    (root / name).mkdir()
    for key, relative in weights.items():
        if key != missing:
            (root / relative).touch()
    if missing is not None:
        with pytest.raises(ValueError, match="Missing preset file") as error:
            load_config(path)
        assert str(error.value).endswith(f": {root / weights[missing]}")
        return

    config = load_config(path)
    source = config.preset.read_text(encoding="utf-8-sig")
    resolved = {key: (root / relative).as_posix() for key, relative in weights.items()}
    for text, paths in ((source, weights), (config.render_preset(), resolved)):
        preset = configparser.ConfigParser(allow_unnamed_section=True, interpolation=None)
        preset.optionxform = str
        preset.read_string(text)
        assert preset.sections() == [configparser.UNNAMED_SECTION, name]
        assert dict(preset[configparser.UNNAMED_SECTION]) == {"version": "1"}
        expected = {
            **paths,
            "spec-type": "draft-dflash2", "spec-draft-n-max": "7", "spec-draft-ngl": "all",
            "n-gpu-layers": "auto", "split-mode": "layer", "fit": "on", "fit-target": "2048",
            "parallel": "8", "kv-unified": "true", "ctx-size": "131072", "jinja": "true",
        }
        assert {key: preset[name][key] for key in expected} == expected


def test_managed_defaults_match_mcp_contracts_from_arbitrary_run_directory(tmp_path):
    from vastarmorai_mcp_materials.config import load_server_config
    from vastarmorai_mcp_websearch.config import load_config as load_websearch

    launcher = load_config(ROOT / "vastarmorai.json", validate_files=False)
    instances = {service["type"]: service for service in launcher.raw["mcpServers"]}
    for kind in ("materials", "websearch"):
        child = tmp_path / f"{kind}.json"
        child.write_text(json.dumps(launcher.mcp_config(instances[kind], validate_files=True)), encoding="utf-8")
        if kind == "materials":
            assert load_server_config(child).materials.root == (ROOT / "src/vastarmorai-materials").resolve()
        else:
            web = load_websearch(child)
            assert web.provider == "auto"
            assert web.fallback_to_free is True
            assert web.references_file == (ROOT / "configure/websearch-references.json").resolve()
            assert web.references_file.is_file()


@pytest.mark.parametrize("enabled", [None, True, False])
def test_websearch_fallback_round_trip_and_strict_type(tmp_path, enabled):
    from vastarmorai_mcp_websearch.config import load_config as load_websearch

    launcher = load_config(ROOT / "vastarmorai.json", validate_files=False)
    service = next(item for item in launcher.raw["mcpServers"] if item["type"] == "websearch")
    service["settings"] = {"provider": "deepseek"}
    if enabled is not None:
        service["settings"]["fallbackToFree"] = enabled
    validate_configuration_data(launcher.raw)
    child = launcher.mcp_config(service)
    assert child["websearch"] == service["settings"]
    path = tmp_path / "websearch.json"
    path.write_text(json.dumps(child), encoding="utf-8")
    assert load_websearch(path).fallback_to_free is (enabled is not False)

    service["settings"]["fallbackToFree"] = child["websearch"]["fallbackToFree"] = str(enabled).lower()
    with pytest.raises(ValueError, match="fallbackToFree"):
        validate_configuration_data(launcher.raw)
    path.write_text(json.dumps(child), encoding="utf-8")
    with pytest.raises(ValueError, match="fallbackToFree"):
        load_websearch(path)


def test_custom_logging_directory_is_rejected(tmp_path):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    assert "directory" not in raw["logging"]
    raw["logging"]["directory"] = str(tmp_path / "external")
    with pytest.raises(ValueError, match="logging"):
        validate_configuration_data(raw)
    assert not (tmp_path / "external").exists()


def test_configuration_keeps_custom_ports_origins_and_defaults(tmp_path: Path) -> None:
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw.pop("admin")
    raw["gateway"]["port"] = 8282
    raw["llamaServer"]["preferredPort"] = 8283
    previous_ports = {"materials": 8383, "websearch": 8483}
    for service in raw["mcpServers"]:
        del service["enabled"]
        service["preferredPort"] = previous_ports[service["type"]]
        service["settings"].pop("referencesFile", None)
    path = tmp_path / "existing.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    config = load_config(path, validate_files=False)
    assert config.raw["admin"] == {"host": "127.0.0.1", "port": 31811}
    assert config.gateway_config()["gateway"]["port"] == 8282
    assert config.raw["llamaServer"]["preferredPort"] == 8283
    assert config.origins[-2:] == ("http://127.0.0.1:8282", "http://localhost:8282")
    for service in config.raw["mcpServers"]:
        assert service["enabled"] is True
        child = config.mcp_config(service)["server"]
        assert child["preferredPort"] == previous_ports[service["type"]]
        assert child["allowedOrigins"] == list(config.origins)


    raw["gateway"]["port"] = 31811
    with pytest.raises(ValueError, match="gateway.port and admin.port conflict on fixed port 31811"):
        validate_configuration_data(raw)


@pytest.mark.parametrize("version_fields", [
    pytest.param({}, id="missing"),
    *[pytest.param({"configurationVersion": value}, id=repr(value)) for value in
      (1, 2, 3, 4, 5, 6, CONFIGURATION_VERSION + 1, 6.5, str(CONFIGURATION_VERSION), None, True)],
])
def test_schema_and_loader_reject_unsupported_versions_without_writing(tmp_path, version_fields):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    del raw["configurationVersion"]
    raw.update(version_fields)
    schema = json.loads((ROOT / "vastarmorai.schema.json").read_text(encoding="utf-8"))
    assert not Draft202012Validator(schema).is_valid(raw)
    path = tmp_path / "unsupported.json"
    original = json.dumps(raw).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError, match=rf"Unsupported configurationVersion \(expected {CONFIGURATION_VERSION}\).*空目录"):
        load_config(path, validate_files=False)
    assert path.read_bytes() == original


def test_managed_metrics_are_enabled_once_and_disabled_mcp_can_have_missing_files(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["llamaServer"]["arguments"].extend(["--metrics", "--metrics"])
    raw["mcpServers"][0]["settings"]["root"] = "./offline"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path, validate_mcp_files=False)
    assert config.llama_argv(31812, config.preset).count("--metrics") == 1
    raw["mcpServers"][0]["enabled"] = False
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_config(path).gateway_config()["managedMcpServers"][0]["enabled"] is False


@pytest.mark.parametrize("enabled", [None, False, True])
def test_gateway_proxy_uses_only_gateway_setting_even_on_upgrade(tmp_path, enabled):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    original = raw["llamaServer"]["arguments"].copy()
    assert not has_legacy_proxy_flags(original)
    raw["llamaServer"]["arguments"].extend([
        "--ui-mcp-proxy", "--no-ui-mcp-proxy", "--webui-mcp-proxy", "--no-webui-mcp-proxy",
        "--ui_mcp_proxy", "--no_ui_mcp_proxy", "--webui_mcp_proxy", "--no_webui_mcp_proxy",
        "--ui-mcp-proxy=false", "--no-webui_mcp-proxy=true", "--webui_mcp_proxy=1", "--ui-mcp-proxy",
    ])
    if enabled is None:
        del raw["gateway"]["enableCorsProxy"]
    else:
        raw["gateway"]["enableCorsProxy"] = enabled
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert has_legacy_proxy_flags(config.raw["llamaServer"]["arguments"])
    argv = config.llama_argv(31812, config.preset)
    assert argv[argv.index("--metrics") + 1:] == original + (["--ui-mcp-proxy"] if enabled else [])
    generated = gateway_configuration(path)
    assert generated == config.gateway_config()
    assert "uiProxyEnabled" not in generated
    assert generated["gateway"]["enableCorsProxy"] is bool(enabled)
    assert json.loads(path.read_text(encoding="utf-8")) == raw


@pytest.mark.parametrize("flag", ["--agent", "--no-agent", "-ag", "-no-ag", "--no_agent", "--agent=true"])
def test_combined_tools_and_proxy_flags_conflict_with_gateway_setting(tmp_path, flag):
    raw = json.loads(configuration(tmp_path).read_text(encoding="utf-8"))
    raw["llamaServer"]["arguments"] = ["--ui-agent"]
    validate_configuration_data(raw)
    raw["llamaServer"]["arguments"].append(flag)
    with pytest.raises(ValueError, match="gateway.enableCorsProxy"):
        validate_configuration_data(raw)


@pytest.mark.parametrize("partition", [None, True, False])
def test_cpu_partition_is_optional_and_preserved_by_admin_edits(deployment, partition):
    schema = json.loads((ROOT / "vastarmorai.schema.json").read_bytes())["properties"]["llamaServer"]
    assert schema["properties"]["partitionCpu"]["default"] is True
    document, _ = deployment.launch_snapshot()
    llama = document["llamaServer"]
    assert "partitionCpu" not in llama
    if partition is not None:
        llama["partitionCpu"] = partition
        state.write_json(deployment.path, document)
    assert validate_configuration_data(document)["llamaServer"] == llama
    _, revision = deployment.launch_snapshot()
    deployment.save_paths(revision, {"modelsRoot": "../other-models"}, embedding={"device": "cpu"})
    gateway = deployment.gateway_snapshot(document["gateway"])
    deployment.save_gateway(document["gateway"], gateway["revision"], {**gateway["saved"], "maxModelRequestMiB": 128})
    saved, _ = deployment.launch_snapshot()
    assert saved["llamaServer"] == {**llama, "modelsRoot": "../other-models"}


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_rejects_non_boolean_cpu_partition(value):
    raw = json.loads((ROOT / "vastarmorai.json").read_bytes())
    raw["llamaServer"]["partitionCpu"] = value
    with pytest.raises(ValueError, match=r"llamaServer\.partitionCpu"):
        validate_configuration_data(raw)


def test_requires_embedding_settings_even_when_hybrid_is_off():
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["materialsSync"]["hybrid"] = False
    embedding = raw.pop("embeddingServer")
    with pytest.raises(ValueError, match="required"):
        validate_configuration_data(raw)
    for name in embedding:
        raw["embeddingServer"] = {key: value for key, value in embedding.items() if key != name}
        with pytest.raises(ValueError, match="embeddingServer"):
            validate_configuration_data(raw)


@pytest.mark.parametrize("settings", [
    {"device": "auto"}, {"device": True}, {"modelsPreset": " "}, {"port": 31815},
    {"queryTemplate": "{query}"}, {"documentTemplate": "{text}"}, {"minSimilarity": 0.7}, {"inputBytes": 2000},
])
def test_rejects_invalid_embedding_options(settings):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["embeddingServer"].update(settings)
    with pytest.raises(ValueError, match="embeddingServer"):
        validate_configuration_data(raw)


@pytest.mark.parametrize("settings", [
    {"model": "another"}, {"device": "cpu"},
    {"queryTemplate": "{text}"}, {"queryTemplate": "{query}{query}"}, {"queryTemplate": "{query}\x00"},
    {"documentTemplate": "{title}"}, {"documentTemplate": "{title}{title}{text}"},
    {"documentTemplate": "{text}{other}"}, {"documentTemplate": "X" * 507 + "{text}"},
    {"inputBytes": 128, "queryTemplate": "中" * 42 + "{query}"},
    {"imageTemplate": "{query}"}, {"imageTemplate": "{image}{image}"}, {"imageTemplate": "{image}{title}"},
    {"imageTemplate": "{image}\x00"}, {"inputBytes": 128, "imageTemplate": "中" * 43 + "{image}"},
    *({"minSimilarity": value} for value in (True, -0.1, 1.1, float("nan"), "0.7")),
    *({"imageMinSimilarity": value} for value in (None, True, -0.1, 1.1, float("nan"), "0.7")),
    *({"inputBytes": value} for value in (True, 127, 8193, 500.1, "2000")),
    *({"backgroundTimeoutSeconds": value} for value in (True, 0, 61, 1.1, "5")),
])
def test_rejects_invalid_embedding_profile(settings):
    raw = json.loads((ROOT / "configure/embeddinggemma-2.embedding.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        validate_profile(raw | settings, "embeddinggemma-2")


@pytest.mark.parametrize(("name", "pooling", "context", "timeout"), [
    ("Qwen3-VL-Embedding-8B", "last", 32768, 8), ("embeddinggemma-2", "mean", 16384, 2),
])
def test_embedding_profiles_follow_ini_and_ignore_editor_schema(tmp_path, name, pooling, context, timeout):
    ini = ROOT / "configure" / f"{name}.ini"
    lines = portable_preset(ini).splitlines()
    assert {f"[{name}]", f"pooling = {pooling}", f"ctx-size = {context}", "embd-normalize = 2"} <= set(lines)
    profile = read_profile(ini, name)
    assert profile["inputBytes"] == 2000 and profile["backgroundTimeoutSeconds"] == timeout
    assert profile["imageMinSimilarity"] == 0.70 and profile["imageTemplate"] == "{image}"
    if name == "Qwen3-VL-Embedding-8B":
        assert profile["minSimilarity"] == 0.73
        assert profile["queryTemplate"] == "{query}" and profile["documentTemplate"] == "{title}\n{text}"
    else:
        assert profile["minSimilarity"] == 0.70
        assert profile["queryTemplate"] == "task: search result | query: {query}"
        assert profile["documentTemplate"] == "title: {title} | text: {text}"
    custom = tmp_path / "custom.ini"
    path = custom.with_suffix(".embedding.json")
    (tmp_path / "embedding.schema.json").write_text("false", encoding="utf-8")
    with pytest.raises(ValueError, match=path.name):
        read_profile(custom, name)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=path.name):
        read_profile(custom, name)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少必填字段.*imageTemplate"):
        read_profile(custom, name)
    profile.pop("imageMinSimilarity")
    profile["$schema"] = "./embedding.schema.json"
    for threshold, budget in ((0, 128), (1, 8192)):
        profile.update(minSimilarity=threshold, inputBytes=budget)
        path.write_text(json.dumps(profile), encoding="utf-8")
        effective = read_profile(custom, name)
        assert effective["imageMinSimilarity"] == threshold and "$schema" not in effective
    assert validate_profile(profile | {"imageMinSimilarity": 0}, name)["imageMinSimilarity"] == 0


def test_embedding_paths_and_options_do_not_require_model_files(tmp_path, monkeypatch):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.chdir(ROOT.parent)
    config = load_config(path)
    assert config.embedding_preset == tmp_path / "configure/Qwen3-VL-Embedding-8B.ini"
    assert not config.embedding_preset.exists()
    for device in ("cpu", "gpu"):
        raw["embeddingServer"].update(device=device, modelsPreset=str(tmp_path / "自定义.ini"))
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_config(path)
        assert config.embedding_preset == tmp_path / "自定义.ini"
        assert config.raw["embeddingServer"] == raw["embeddingServer"]


def test_materials_sync_defaults_and_overrides(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    schedule = {"enabled": False, "dailyAt": "03:00", "maxVersions": 3, "hybrid": True, "idleSeconds": 30,
                "validityEffort": "auto", "reasoningEffort": "auto", "reviewEffort": "auto",
                "previewEffort": "auto", "reasoningModel": ""}
    conservative = {
        "requestsPerSecond": 2, "maxInFlight": 4, "parserThreads": 2,
        "networkRetries": 2, "maxRoundMinutes": 45, "maxRequests": 2000,
    }
    balanced = {
        "requestsPerSecond": 4, "maxInFlight": 8, "parserThreads": "auto",
        "networkRetries": 3, "maxRoundMinutes": 120, "maxRequests": 6000,
    }
    assert raw.pop("materialsSync") == schedule | balanced == load_config(path).raw["materialsSync"]
    assert crawl_options()["presets"] == {
        "conservative": conservative, "balanced": balanced,
        "performance": {**balanced, "requestsPerSecond": 8, "maxInFlight": 24},
    }
    defaults = schedule | conservative
    assert CrawlLimits().as_dict() == conservative
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_config(path).raw["materialsSync"] == defaults
    assert json.loads(path.read_text(encoding="utf-8")) == raw
    for partial in ({}, {"enabled": True}, {"dailyAt": "00:00"}, {"dailyAt": "23:59"}, {"hybrid": True},
                    {"enabled": False, "dailyAt": "21:00", "hybrid": False, "requestsPerSecond": 1},
                    {"maxVersions": 1, "idleSeconds": 5}, {"maxVersions": 10, "idleSeconds": 3600},
                    {"networkRetries": 0, "maxRequests": 100}, {"parserThreads": "auto"},
                    {"reasoningEffort": "novel-model_level4", "reasoningModel": "f" * 64},
                    {"validityEffort": "low", "reviewEffort": "medium", "reasoningModel": "e" * 64},
                    {"previewEffort": "custom", "reasoningModel": "d" * 64}):
        effective = validate_configuration_data({**raw, "materialsSync": partial})["materialsSync"]
        assert effective == defaults | partial
        assert CrawlLimits.from_settings(partial) == CrawlLimits.from_settings(effective)


@pytest.mark.parametrize("field, minimum, maximum", [
    ("requestsPerSecond", 1, 8), ("maxInFlight", 1, 24), ("parserThreads", 1, 32),
    ("networkRetries", 0, 5), ("maxRoundMinutes", 5, 180), ("maxRequests", 100, 10000),
])
def test_materials_crawl_bounds_for_schema_editor_and_runtime(field, minimum, maximum):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    assert crawl_options()["ranges"][field] == {"minimum": minimum, "maximum": maximum}
    for value in (minimum, maximum):
        settings = {field: value}
        assert validate_configuration_data({**raw, "materialsSync": settings})["materialsSync"][field] == value
        assert CrawlLimits.from_settings(settings).as_dict()[field] == value
    for value in (minimum - 1, maximum + 1, None, True, False, "1", "AUTO", 1.5, [], {}):
        with pytest.raises(ValueError, match=field):
            validate_configuration_data({**raw, "materialsSync": {field: value}})
        with pytest.raises(ValueError, match=field):
            CrawlLimits.from_settings({field: value})
    with pytest.raises(ValueError, match=field):
        CrawlLimits.from_settings({field: float(minimum)})


@pytest.mark.parametrize("cpus, expected", [(None, 1), (1, 1), (5, 2), (64, 32), (128, 32)])
def test_auto_parser_threads_and_immutable_snapshot(monkeypatch, cpus, expected):
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    settings = {"parserThreads": "auto"}
    limits = CrawlLimits.from_settings(settings)
    settings["parserThreads"] = 3
    assert limits.effective_threads == crawl_options()["autoThreads"] == expected
    assert limits.as_dict()["parserThreads"] == "auto"
    assert CrawlLimits.from_settings(settings).effective_threads == 3
    with pytest.raises(FrozenInstanceError):
        limits.parser_threads = 1


@pytest.mark.parametrize("settings", [
    False, None, [], {"enabled": 1}, {"enabled": "false"}, {"timezone": "UTC"}, {"hybrid": 1}, {"hybrid": "true"},
    *({"parserThreads": value} for value in (" auto", "auto ", "2", "")),
    *({"maxVersions": value} for value in (None, True, 0, 11, 1.5, "3")),
    *({"idleSeconds": value} for value in (None, True, 4, 3601, 10.5, "30")),
    {"reasoningModel": "f" * 64},
    *({field: "high"} for field in ("validityEffort", "reasoningEffort", "reviewEffort", "previewEffort")),
    *({field: value, "reasoningModel": "f" * 64}
      for field in ("validityEffort", "reasoningEffort", "reviewEffort", "previewEffort") for value in (
        None, True, "auto", "none", "off", "disabled", "default", "", " High", "high\n", "a" * 33)),
    *({"reasoningEffort": "high", "reasoningModel": value} for value in (
        "", None, "z" * 64, "f" * 63, "f" * 64 + "\n")),
    *({"dailyAt": value} for value in (None, 300, "3:00", "24:00", "23:60", "１２:００", "00:00\n")),
])
def test_materials_sync_rejects_invalid_fields_and_noncanonical_times(settings):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="materialsSync"):
        validate_configuration_data({**raw, "materialsSync": settings})


def test_gateway_capacity_defaults_apply_to_template_and_partial_settings(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    defaults = {
        "maxModelRequestMiB": 256, "maxConcurrentModelRequests": 16,
        "modelRequestBodyTimeoutSeconds": 120, "enableCorsProxy": False,
    }
    for key, value in defaults.items():
        assert raw["gateway"].pop(key) == value
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert gateway_capacity({}) == defaults
    assert gateway_capacity(load_config(path).raw["gateway"]) == defaults
    assert gateway_configuration(path)["gateway"] == {
        **raw["gateway"], **defaults, "allowedOrigins": list(load_config(path).origins),
    }
    assert json.loads(path.read_text(encoding="utf-8")) == raw


@pytest.mark.parametrize("field, maximum", [
    ("maxModelRequestMiB", 1024),
    ("maxConcurrentModelRequests", 64),
    ("modelRequestBodyTimeoutSeconds", 600),
])
def test_model_capacity_bounds_for_launcher_and_standalone_gateway(field, maximum):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    for value in (1, maximum):
        raw["gateway"][field] = value
        assert validate_configuration_data(raw)["gateway"][field] == value
        assert gateway_capacity(raw["gateway"])[field] == value
    for value in (0, -1, maximum + 1, "1", True, 1.5, None, float("nan"), float("inf")):
        raw["gateway"][field] = value
        with pytest.raises(ValueError, match=field):
            validate_configuration_data(raw)
        with pytest.raises(ValueError, match=field):
            gateway_capacity(raw["gateway"])


def test_proxy_switch_is_strictly_boolean():
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    for value in (0, 1, "true", None, [], {}):
        raw["gateway"]["enableCorsProxy"] = value
        with pytest.raises(ValueError, match="enableCorsProxy"):
            validate_configuration_data(raw)
        with pytest.raises(ValueError, match="enableCorsProxy"):
            gateway_capacity(raw["gateway"])


def test_default_websearch_and_custom_instances_share_the_managed_gateway():
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    assert [service["type"] for service in raw["mcpServers"]] == ["materials", "websearch"]
    configured = raw["mcpServers"][1]
    for settings, expected in [({}, "auto"), ({"provider": "deepseek"}, "deepseek")]:
        configured["settings"] = settings
        validate_configuration_data(raw)
        provider = providers.get_provider("websearch")
        assert provider.child_settings(settings, Path, True) == {"websearch": {"provider": expected}}
        assert set(provider.tools()) == {"web_search", "web_open", "web_find", "web_search_status"}
    configured["settings"] = {"provider": "searxng"}
    with pytest.raises(ValueError, match="settings"):
        validate_configuration_data(raw)


def test_frozen_default_uses_per_user_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    executable = "vastarmorai-cli.exe" if os.name == "nt" else "vastarmorai-cli"
    monkeypatch.setattr(sys, "executable", str(tmp_path / executable))
    monkeypatch.delenv("VASTARMORAI_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "unused"))
    directory = tmp_path / "user" / "vastarmorai"
    expected = directory / "config" / "vastarmorai.json"
    assert state.default_config_path() == expected
    assert state.canonical_config() == expected.resolve()
    assert cli.build_parser().parse_args(["--Status"]).config is None
    assert Path(cli.build_parser().parse_args(["--Stop", "--RuntimeConfig", str(expected)]).config) == expected
    with pytest.raises(ValueError):
        state.require_managed_config(tmp_path / "custom.json")
    assert not directory.exists()


def configuration(tmp_path: Path) -> Path:
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["llamaServer"].update(
        installDirectory="安装 with spaces",
        modelsRoot="模型",
        modelsPreset="configure/models.ini",
    )
    raw["mcpServers"] = [service for service in raw["mcpServers"] if service["type"] == "materials"]
    raw["mcpServers"][0]["settings"]["root"] = "资料"
    for item in ["安装 with spaces/bin", "模型", "资料", "configure"]:
        (tmp_path / item).mkdir(parents=True)
    executable = tmp_path / raw["llamaServer"]["installDirectory"] / "bin" / SERVER_NAME
    executable.write_bytes(b"test")
    if os.name != "nt":
        executable.chmod(0o755)
    (tmp_path / "模型/projection.gguf").write_bytes(b"fake")
    (tmp_path / "configure/models.ini").write_text(
        "; keep comment\n[Model-X]\nmmproj = projection.gguf\nparallel = 8\n"
        "spec-draft-device = ROCm0\nctx-size = 0\n",
        encoding="utf-8",
    )
    path = tmp_path / "配置.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return path


def test_paths_are_independent_of_cwd_and_preset_tuning_is_unchanged(tmp_path, monkeypatch):
    path = configuration(tmp_path)
    monkeypatch.chdir(ROOT.parent)
    config = load_config(path)
    source = config.preset.read_bytes().decode("utf-8")
    rendered = config.render_preset()
    assert rendered == source.replace("projection.gguf", (tmp_path / "模型/projection.gguf").as_posix())
    assert config.preset.read_bytes().decode("utf-8") == source
    assert config.executable == tmp_path / "安装 with spaces/bin" / SERVER_NAME
    argv = config.llama_argv(31812, config.preset)
    assert "--models-dir" not in argv
    assert argv[argv.index("--models-preset") + 1] == str(config.preset)


def test_preset_only_still_checks_root_and_files(tmp_path):
    path = configuration(tmp_path)
    config = load_config(path)
    (config.models_root / "projection.gguf").unlink()
    with pytest.raises(ValueError, match="projection.gguf"):
        load_config(path)
    config.models_root.rmdir()
    with pytest.raises(ValueError, match="modelsRoot"):
        load_config(path)


def test_single_public_url_controls_both_origins(tmp_path):
    config = load_config(configuration(tmp_path))
    assert "https://chat.vastarmorai.com" in config.origins
    mcp = config.mcp_config(config.raw["mcpServers"][0])
    assert config.gateway_config()["gateway"]["allowedOrigins"] == mcp["server"]["allowedOrigins"]
    assert Path(mcp["materials"]["root"]).is_absolute()


def test_mcp_resource_limits_reach_generated_configs(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["mcpServers"][0]["sessionIdleTimeoutSeconds"] = 45
    raw["gateway"].update(maxConcurrentMcpStreams=2, requestBodyTimeoutSeconds=0.5)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert config.mcp_config(config.raw["mcpServers"][0])["server"]["sessionIdleTimeoutSeconds"] == 45
    assert config.gateway_config()["gateway"]["maxConcurrentMcpStreams"] == 2
    assert gateway_configuration(path)["gateway"]["requestBodyTimeoutSeconds"] == 0.5


@pytest.mark.parametrize("group,field", [
    ("mcpServers", "sessionIdleTimeoutSeconds"),
    ("gateway", "requestBodyTimeoutSeconds"),
    ("gateway", "upstreamTimeoutSeconds"),
    ("startup", "mcpReadyTimeoutSeconds"),
    ("startup", "llamaReadyTimeoutSeconds"),
    ("startup", "gatewayReadyTimeoutSeconds"),
])
@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan"), pytest.param(10**400, id="overflow")])
def test_resource_timeouts_reject_invalid_values(group, field, value):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    target = raw[group][0] if group == "mcpServers" else raw[group]
    target[field] = value
    with pytest.raises(ValueError):
        validate_configuration_data(raw)


@pytest.mark.parametrize("group,field,value", [
    ("gateway", "upstreamTimeoutSeconds", 10**400),
    # Individually representable, but the startup budget includes two attempts.
    ("startup", "mcpReadyTimeoutSeconds", 10**308),
    ("startup", "gatewayReadyTimeoutSeconds", 2_147_484),
], ids=["upstream", "mcp-budget", "gateway-socket"])
def test_restart_rejects_timeout_overflow_before_stop(tmp_path, monkeypatch, group, field, value):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "home"))
    path = installation.initialize()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw[group][field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("vastarmorai_service_manager.ui_assets.ui_read_lock", nullcontext)
    monkeypatch.setattr(cli, "stop", lambda *_: pytest.fail("invalid restart stopped the previous instance"))
    with pytest.raises(ValueError, match="finite|gatewayReadyTimeoutSeconds .*maximum"):
        cli.start(path, detach=True, restart=True)


def test_gateway_readiness_timeout_fits_portable_socket_limit():
    import socket

    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["startup"]["gatewayReadyTimeoutSeconds"] = 2_147_483
    validated = validate_configuration_data(raw)
    with socket.socket() as probe:
        probe.settimeout(validated["startup"]["gatewayReadyTimeoutSeconds"])
        assert probe.gettimeout() == 2_147_483


@pytest.mark.parametrize("argument", [
    "--host", "--port=1234", "--models-dir", "--models-preset", "--no-webui", "-m",
    "--no_ui", "--models_dir=x", "--api_prefix=/x", "-hfr",
    "-dr", "--docker_repo=example", "--ui", "--webui",
])
def test_managed_or_incompatible_arguments_fail_before_spawn(tmp_path, argument):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["llamaServer"]["arguments"] += [argument]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="managed/incompatible"):
        load_config(path)


def test_extra_arguments_preserve_spaces_empty_values_and_order(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    extra = ["--future-option", "with spaces", "", 'literal"quote', "trailing\\"]
    raw["llamaServer"]["arguments"] = extra
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert config.llama_argv(8284, tmp_path / "runtime.ini").count("--ui") == 1
    assert config.llama_argv(8284, tmp_path / "runtime.ini")[-len(extra):] == extra


@pytest.mark.parametrize("url", ["https://host.example/subpath", "https://user:secret@host.example", "https://host.example/?x=1"])
def test_public_url_must_be_an_origin(tmp_path, url):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["publicUrl"] = url
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="publicUrl"):
        load_config(path)


def test_validation_reports_field_without_echoing_invalid_secret(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["logging"]["level"] = "secret-invalid-value"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError) as captured:
        load_config(path)
    assert "logging.level" in str(captured.value)
    assert "secret-invalid-value" not in str(captured.value)


def test_missing_model_file_is_actionable(tmp_path):
    path = configuration(tmp_path)
    (tmp_path / "模型/projection.gguf").unlink()
    with pytest.raises(ValueError, match="Missing preset file"):
        load_config(path)


@pytest.mark.parametrize(("url", "expected"), [
    ("HTTPS://CHAT.Example.COM:443/", "https://chat.example.com"),
    ("http://CHAT.Example.COM:80", "http://chat.example.com"),
    ("https://CHAT.Example.COM:8443/", "https://chat.example.com:8443"),
    ("https://[2001:DB8::1]:443/", "https://[2001:db8::1]"),
    ("https://[2001:0DB8:0000:0000:0000:0000:0000:0001]:443/", "https://[2001:db8::1]"),
    ("https://[::ffff:192.0.2.128]:443/", "https://[::ffff:c000:280]"),
    ("http://[::1]:8080/", "http://[::1]:8080"),
])
def test_public_url_matches_browser_origin_serialization(tmp_path, url, expected):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["publicUrl"] = url
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert config.raw["publicUrl"] == expected + "/"
    assert config.origins[0] == expected
    assert gateway_configuration(path)["gateway"]["allowedOrigins"][0] == expected


def test_default_gateway_port_uses_the_same_origin_serialization(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["gateway"]["port"] = 80
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert config.origins[-2:] == ("http://127.0.0.1", "http://localhost")
    assert gateway_configuration(path)["gateway"]["allowedOrigins"] == list(config.origins)


@pytest.mark.parametrize("url", ["https://host.example:65536/", "http://[::1", "http://host.example:invalid/"])
def test_invalid_public_url_is_rejected(tmp_path, url):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["publicUrl"] = url
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="publicUrl"):
        load_config(path)


def test_legacy_executable_field_is_not_accepted(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["llamaServer"]["executable"] = raw["llamaServer"].pop("installDirectory") + "/bin/" + SERVER_NAME
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="llamaServer"):
        load_config(path)


def test_install_directory_requires_bin_layout(tmp_path):
    path = configuration(tmp_path)
    executable = tmp_path / "安装 with spaces/bin" / SERVER_NAME
    executable.rename(executable.parent.parent / SERVER_NAME)
    with pytest.raises(ValueError, match="Missing llama-server file"):
        load_config(path)


def test_drive_relative_install_directory_is_rejected(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["llamaServer"]["installDirectory"] = "C:llama.cpp"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Drive-relative"):
        load_config(path, validate_files=False)


def test_template_validates_without_machine_files_and_input_is_not_mutated():
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    raw["llamaServer"]["installDirectory"] = "./llama.cpp"
    raw["llamaServer"]["modelsRoot"] = "./models"
    raw["publicUrl"] = "HTTPS://CHAT.Example.COM:443/"
    validated = validate_configuration_data(raw)
    assert raw["publicUrl"] == "HTTPS://CHAT.Example.COM:443/"
    assert validated["publicUrl"] == "https://chat.example.com/"
    assert validated["llamaServer"]["installDirectory"] == "./llama.cpp"
    assert validated["llamaServer"]["modelsRoot"] == "./models"


def test_data_validation_includes_semantic_rules():
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    settings = raw["mcpServers"][0]["settings"]
    settings["defaultLimit"] = settings["maxLimit"] + 1
    with pytest.raises(ValueError, match="defaultLimit"):
        validate_configuration_data(raw)


def test_distinct_instances_derive_routes_and_child_configuration_from_id(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    first = raw["mcpServers"][0]
    second = copy.deepcopy(first)
    second["id"] = "vastarmorai-mcp-secondary"
    second["settings"]["root"] = "other"
    raw["mcpServers"].append(second)
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=second["id"]):
        load_config(path)
    (tmp_path / "other").mkdir()
    config = load_config(path)
    managed = config.gateway_config()["managedMcpServers"]
    assert config.gateway_config() == gateway_configuration(path)
    assert [entry["id"] for entry in managed] == [first["id"], second["id"]]
    for entry, service in zip(managed, config.raw["mcpServers"], strict=True):
        child = config.mcp_config(service)
        assert child["server"]["name"] == entry["displayName"] == service["id"]
        assert entry["type"] == service["type"]
        assert entry["url"] == f"/{service['id']}/mcp"
        assert len(entry["tools"]) == 5
        assert child["materials"]["root"] == str(tmp_path / service["settings"]["root"])


@pytest.mark.parametrize("service_id", [
    "gateway", "CON", "vastarmorai-mcp-", "vastarmorai-mcp-X", "vastarmorai-mcp-foo/bar",
    "vastarmorai-mcp-foo..", "vastarmorai-mcp-a--b", "vastarmorai-mcp-x\n",
    "vastarmorai-mcp-" + "x" * 50,
])
def test_invalid_service_ids_are_rejected(tmp_path, service_id):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["mcpServers"][0]["id"] = service_id
    with pytest.raises(ValueError, match="id"):
        validate_configuration_data(raw)


def test_duplicate_ids_and_empty_list_are_rejected(tmp_path):
    raw = json.loads(configuration(tmp_path).read_text(encoding="utf-8"))
    raw["mcpServers"] *= 2
    with pytest.raises(ValueError, match="unique"):
        validate_configuration_data(raw)
    raw["mcpServers"].clear()
    with pytest.raises(ValueError, match="minItems"):
        validate_configuration_data(raw)


def test_registered_type_controls_validation_child_settings_tools_and_dispatch(tmp_path, monkeypatch):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    service = raw["mcpServers"][0]
    service.update(type="sample", settings={"value": 7})
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported MCP service type"):
        load_config(path)
    calls = []
    provider = providers.ServiceProvider(
        run=lambda args: calls.append(("run", args)),
        tools=lambda: ["sample_info"],
        validate_settings=lambda settings: calls.append(("validate", settings)),
        child_settings=lambda settings, resolve, validate_files: {"sample": settings},
    )
    monkeypatch.setitem(providers.PROVIDERS, "sample", provider)
    config = load_config(path)
    assert ("validate", {"value": 7}) in calls
    assert config.mcp_config(config.raw["mcpServers"][0])["sample"] == {"value": 7}
    assert config.gateway_config()["managedMcpServers"][0]["tools"] == ["sample_info"]
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    config_path = state.default_config_path()
    root = state.state_dir(config_path)
    run_id = "b" * 32
    state.write_state(root, {"runId": run_id, "configPath": str(config_path)})
    run_dir = root / run_id
    run_dir.mkdir()
    assert cli._private_role([
        "_mcp", "--service-id", service["id"], "--type", "sample", "--run-directory", str(run_dir),
    ]) == 0
    assert calls[-1] == ("run", [
        "--config", str(run_dir / f"{service['id']}.config.json"),
        "--runtime-file", str(run_dir / f"{service['id']}.runtime.json"),
    ])


def test_schema_integer_values_are_normalized_before_use(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["configurationVersion"] = float(CONFIGURATION_VERSION)
    service = raw["mcpServers"][0]
    service["portSearchLimit"] = 2.0
    service["settings"]["maxLimit"] = 7.0
    service["sessionIdleTimeoutSeconds"] = 2.5
    raw["gateway"]["port"] = 8282.0
    raw["llamaServer"]["preferredPort"] = 8283.0
    raw["logging"]["backupCount"] = 3.0
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_config(path)
    assert type(config.raw["configurationVersion"]) is int
    child = config.mcp_config(config.raw["mcpServers"][0])
    assert list(range(child["server"]["portSearchLimit"])) == [0, 1]
    assert type(child["materials"]["maxLimit"]) is int
    assert child["server"]["sessionIdleTimeoutSeconds"] == 2.5
    assert type(config.raw["llamaServer"]["preferredPort"]) is int
    assert type(config.raw["logging"]["backupCount"]) is int
    assert "http://127.0.0.1:8282" in config.origins
    service["portSearchLimit"] = 2.5
    with pytest.raises(ValueError, match="portSearchLimit"):
        validate_configuration_data(raw)


@pytest.mark.skipif(os.name != "nt", reason="Win32 extended-length paths")
def test_material_instances_index_long_paths_from_their_generated_configs(tmp_path):
    from vastarmorai_mcp_materials.config import load_server_config
    from vastarmorai_mcp_materials.materials import MaterialIndex

    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    second = copy.deepcopy(raw["mcpServers"][0])
    second["id"] = "vastarmorai-mcp-secondary"
    raw["mcpServers"].append(second)
    # Clean up the fixture with extended paths, including when assertions fail.
    with TemporaryDirectory(dir=state.io_directory(tmp_path)) as directory:
        base = tmp_path / Path(directory).name
        for index, service in enumerate(raw["mcpServers"]):
            root = base / service["id"]
            if index == 1:
                while len(str(root)) <= 260:
                    root /= "long-corpus-directory"
            service["settings"]["root"] = str(root)
            leaf = root / "Products"
            while len(str(leaf / "product.md")) <= 300:
                leaf /= "deep-product-category"
            file = state.io_directory(leaf / "product.md")
            file.parent.mkdir(parents=True)
            file.write_text(
                f'+++\ntitle = "Product {index}"\nsource_url = "https://example.test/{index}"\n'
                f'+++\n\n# Product {index}\n\nInstance {index} material.\n', encoding="utf-8",
            )
        path.write_text(json.dumps(raw), encoding="utf-8")
        launcher = load_config(path)
        for index, service in enumerate(launcher.raw["mcpServers"]):
            child = tmp_path / f"{service['id']}.json"
            child.write_text(json.dumps(launcher.mcp_config(service)), encoding="utf-8")
            settings = load_server_config(child).materials
            assert str(settings.root) == service["settings"]["root"]
            corpus = MaterialIndex(settings)
            assert corpus.root == settings.root
            assert corpus.diagnostic_snapshot() == (1, ())
            results = corpus.search("Products")["results"]
            assert [row["sourceUrl"] for row in results] == [f"https://example.test/{index}"]
            assert results[0]["relativePath"].startswith("Products/")


@pytest.mark.parametrize("url", [
    "https://bad host/", "https://chat.example:*", "https://*.example/", "https://chat.example:",
    "https://[::1]extra/", "https://[fe80::1%25eth0]/", "https://chat.example/?", "https://chat.example/#",
    "https://chat.exa\nmple", "https://chat.example\\", "https://127.1", "http://0x7f000001",
])
def test_public_url_rejects_ambiguous_browser_origins(url):
    raw = json.loads((ROOT / "vastarmorai.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="publicUrl"):
        validate_configuration_data({**raw, "publicUrl": url})


def test_public_url_serializes_international_host_for_gateway_and_mcp(tmp_path):
    path = configuration(tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**raw, "publicUrl": "https://例子.测试:443/"}), encoding="utf-8")
    config = load_config(path)
    origin = "https://xn--fsqu00a.xn--0zwm56d"
    assert config.raw["publicUrl"] == origin + "/"
    assert config.gateway_config()["gateway"]["allowedOrigins"][0] == origin
    assert config.mcp_config(config.raw["mcpServers"][0])["server"]["allowedOrigins"][0] == origin
