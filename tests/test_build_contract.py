from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from vastarmorai_service_manager.preset import portable_preset
from vastarmorai_service_manager.config import load_config


_SPEC = importlib.util.spec_from_file_location(
    "vastarmor_build_contract", Path(__file__).resolve().parents[1] / "scripts/build-installer.py"
)
assert _SPEC is not None and _SPEC.loader is not None
build = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = build
_SPEC.loader.exec_module(build)


@pytest.fixture
def frozen_smoke():
    spec = importlib.util.spec_from_file_location(
        "vastarmor_frozen_smoke_contract", Path(__file__).with_name("frozen_smoke.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_config() -> dict:
    result = build.read_object(Path(__file__).resolve().parents[1] / "vastarmorai.json")
    result["llamaServer"].update({
        "installDirectory": "./private-build", "modelsRoot": "./private-models",
        "modelsPreset": "./configure/models.ini",
        "preferredPort": 8283, "arguments": ["--models-max", "3"],
    })
    result["embeddingServer"]["modelsPreset"] = "./configure/embeddinggemma-2.ini"
    result["mcpServers"][0]["settings"]["root"] = "./src/vastarmorai-materials"
    return result


def test_application_and_mcp_versions_match_their_lockfiles():
    lock = tomllib.loads((build.ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {package["name"]: package["version"] for package in lock["package"]}
    assert versions["vastarmorai"] == build.project_version(build.ROOT)
    for name in build.MCP_PACKAGES:
        assert versions[name] == build.project_version(build.ROOT / "src" / name)
    admin = build.ROOT / "ui/admin"
    admin_lock = build.read_object(admin / "package-lock.json")
    assert build.read_object(admin / "package.json")["version"] == versions["vastarmorai"]
    assert admin_lock["version"] == admin_lock["packages"][""]["version"] == versions["vastarmorai"]


@pytest.mark.parametrize("version", [4, 6])
def test_selected_deployment_config_rejects_legacy_before_staging(tmp_path: Path, version: int) -> None:
    path = tmp_path / "existing.json"
    original = json.dumps({**source_config(), "configurationVersion": version}).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError, match="Unsupported configurationVersion"):
        build.deployment_sources(build.ROOT, path)
    assert path.read_bytes() == original


def test_shipped_configuration_loads_its_selected_preset_after_staging(tmp_path: Path) -> None:
    source = build.read_object(build.ROOT / "vastarmorai.json")
    bundle = tmp_path / "bundle"
    sources = build.deployment_sources(build.ROOT, None)
    build.validate_frozen_resources(build.ROOT, sources)
    build.stage_deployment(build.ROOT, bundle, "linux", None, sources=sources)
    config = build.read_object(bundle / "vastarmorai.json")
    assert config["embeddingServer"] == source["embeddingServer"]
    for server in ("llamaServer", "embeddingServer"):
        selected = build.ROOT / source[server]["modelsPreset"]
        staged = (bundle / config[server]["modelsPreset"]).resolve()
        assert staged.is_relative_to(bundle.resolve())
        assert staged.read_bytes() == portable_preset(selected).encode("utf-8")
    for preset in (build.ROOT / "configure").rglob("*.ini", case_sensitive=False):
        assert (bundle / preset.relative_to(build.ROOT)).read_bytes() == portable_preset(preset).encode("utf-8")
    assert config["llamaServer"]["installDirectory"] == "../llama.cpp-bin"
    assert config["llamaServer"]["modelsRoot"] == "../ModelsData/TransformerModels"
    assert (bundle / "vastarmorai.schema.json").is_file()
    assert (bundle / "docs/development.md").is_file()
    assert (bundle / "docs/environment.md").is_file()
    assert (bundle / "docs/materials-sync.md").is_file()
    assert (bundle / "docs/materials-retrieval.md").is_file()
    assert (bundle / "docs/conversion.md").is_file()
    assert (bundle / "configure/README.md").is_file()
    assert config["llamaServer"]["modelsPreset"] == "./configure/SmartXH.ini"
    assert config["embeddingServer"] == {"modelsPreset": "./configure/Qwen3-VL-Embedding-8B.ini", "device": "gpu"}
    for name in ("Qwen3-VL-Embedding-8B.embedding.json", "embeddinggemma-2.embedding.json", "embedding.schema.json"):
        assert (bundle / "configure" / name).read_bytes() == (build.ROOT / "configure" / name).read_bytes()
    from scripts.package_validation import verify_materials_seed

    verify_materials_seed(bundle)
    evidence = bundle / "src/vastarmorai-materials/_maintenance/source-conflicts.json"
    evidence.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="source-conflicts"):
        verify_materials_seed(bundle)
    assert not (bundle / "scripts").exists()
    assert not (bundle / "tests").exists()
    assert not list(bundle.glob("vastarmorai-dev.*"))


@pytest.mark.parametrize("system,machine,expected", [("Windows", "AMD64", "windows"), ("Linux", "x86_64", "linux")])
def test_native_platform_accepts_supported_targets(system: str, machine: str, expected: str) -> None:
    assert build.native_platform(system, machine) == expected


@pytest.mark.parametrize("system,machine", [("Darwin", "x86_64"), ("Linux", "aarch64"), ("Windows", "x86")])
def test_native_platform_rejects_unsupported_targets(system: str, machine: str) -> None:
    with pytest.raises(ValueError):
        build.native_platform(system, machine)


@pytest.mark.parametrize("platform_name", ["windows", "linux"])
def test_portable_config_removes_local_paths_but_preserves_tuning(platform_name: str) -> None:
    original = source_config()
    original["llamaServer"].update(installDirectory="C:/private-build", modelsRoot="E:/private-models")
    result = build.deployment_config(original, platform_name)
    assert result["llamaServer"]["installDirectory"] == "../llama.cpp-bin"
    assert result["llamaServer"]["modelsRoot"] == "../ModelsData/TransformerModels"
    assert result["llamaServer"]["arguments"] == original["llamaServer"]["arguments"]
    assert result["llamaServer"]["modelsPreset"] == original["llamaServer"]["modelsPreset"]
    assert result["embeddingServer"] == original["embeddingServer"]
    assert result["mcpServers"][0]["settings"]["root"] == "./src/vastarmorai-materials"
    assert result["logging"] == original["logging"]
    assert "directory" not in result["logging"]
    assert "private-" not in json.dumps(result)
    assert original["llamaServer"]["modelsRoot"] == "E:/private-models"


def test_selected_config_resolves_relative_model_and_installation_paths(tmp_path: Path) -> None:
    original = source_config()
    original["llamaServer"]["installDirectory"] = "../installation"
    original["llamaServer"]["modelsRoot"] = "../models"
    result = build.deployment_config(original, "linux", tmp_path / "settings.json")
    assert Path(result["llamaServer"]["installDirectory"]) == (tmp_path.parent / "installation").resolve()
    assert Path(result["llamaServer"]["modelsRoot"]) == (tmp_path.parent / "models").resolve()


def test_selected_configuration_stages_each_instances_own_materials(
    tmp_path: Path, deployment_source: Path,
) -> None:
    config_path = tmp_path / "deployment/settings.json"
    config_path.parent.mkdir()
    raw = source_config()
    raw["llamaServer"].update(
        installDirectory="./llama", modelsRoot="./models",
        modelsPreset=str(deployment_source / "configure/models.ini"),
    )
    raw["embeddingServer"]["modelsPreset"] = str(deployment_source / "configure/embeddinggemma-2.ini")
    first = raw["mcpServers"][0]
    second = copy.deepcopy(first)
    second["id"] = "vastarmorai-mcp-" + "s" * 48
    raw["mcpServers"] = [first, second]
    for index, service in enumerate(raw["mcpServers"]):
        service["settings"]["root"] = f"corpus-{index}"
        corpus = config_path.parent / service["settings"]["root"]
        (corpus / "Products").mkdir(parents=True)
        (corpus / "Products/index.md").write_text(f"# {service['id']}\n", encoding="utf-8")
    attachment = Path("Products/_assets/parameters") / ("a" * 64 + ".xlsx")
    extra = config_path.parent / second["settings"]["root"] / attachment
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"custom attachment")
    build.write_object(config_path, raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", config_path)
    config = build.read_object(bundle / "vastarmorai.json")
    assert config["mcpServers"][0]["settings"]["root"] == "./src/data/1"
    assert not (bundle / "src/vastarmorai-materials").exists()
    secondary_root = Path(config["mcpServers"][1]["settings"]["root"])
    assert len(str(secondary_root)) <= len("src/vastarmorai-materials")
    assert (bundle / secondary_root / attachment).read_bytes() == extra.read_bytes()
    destinations = []
    for service in config["mcpServers"]:
        relative = Path(service["settings"]["root"])
        destination = (bundle / relative).resolve()
        assert not relative.is_absolute() and destination.is_relative_to(bundle)
        assert (destination / "Products/index.md").read_text(encoding="utf-8") == f"# {service['id']}\n"
        destinations.append(destination)
    assert len(set(destinations)) == 2


def test_repeated_builtin_instances_share_the_seed(tmp_path, deployment_source):
    config_path = deployment_source / "vastarmorai.json"
    raw = build.read_object(config_path)
    duplicate = copy.deepcopy(raw["mcpServers"][0])
    duplicate["id"] = "vastarmorai-mcp-another"
    raw["mcpServers"].append(duplicate)
    build.write_object(config_path, raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "linux", None)
    config = build.read_object(bundle / "vastarmorai.json")
    assert [s["settings"]["root"] for s in config["mcpServers"] if s["type"] == "materials"] == [
        "./src/vastarmorai-materials", "./src/vastarmorai-materials",
    ]
    assert (bundle / "src/vastarmorai-materials/Products/index.md").is_file()
    assert not (bundle / "src/data").exists()


@pytest.mark.parametrize("field", ["installDirectory", "modelsRoot"])
def test_selected_configuration_rejects_drive_relative_paths(tmp_path: Path, field: str) -> None:
    raw = source_config()
    raw["llamaServer"]["installDirectory"] = "./installation"
    raw["llamaServer"]["modelsRoot"] = "./models"
    raw["llamaServer"][field] = "C:relative-path"
    with pytest.raises(ValueError):
        build.deployment_config(raw, "windows", tmp_path / "settings.json")


@pytest.mark.parametrize("section,field", [
    ("llamaServer", "modelsPreset"), ("embeddingServer", "modelsPreset"), ("materials", "root"),
])
def test_deployment_resources_reject_drive_relative_paths(tmp_path: Path, section: str, field: str) -> None:
    raw = source_config()
    section_settings = raw["mcpServers"][0]["settings"] if section == "materials" else raw[section]
    section_settings[field] = "C:relative-path"
    config_file = tmp_path / "settings.json"
    build.write_object(config_file, raw)
    with pytest.raises(ValueError):
        build.deployment_sources(tmp_path, config_file)


@pytest.mark.parametrize("model_path", ["E:/private/model.gguf", "/opt/private/model.gguf"])
def test_portable_preset_rejects_absolute_paths(tmp_path: Path, model_path: str) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text(f"[model]\nmmproj = {model_path}\nparallel = 8\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build.assert_portable_preset(preset)


def test_portable_preset_preserves_performance_settings(tmp_path: Path) -> None:
    preset = tmp_path / "models.ini"
    content = "[model]\nmmproj = Model/mmproj.gguf\nparallel = 8\nctx-size = 0\n"
    preset.write_text(content, encoding="utf-8")
    build.assert_portable_preset(preset)
    assert preset.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("model_path", ["E:model.gguf", "../outside.gguf", "nested/../../outside.gguf"])
def test_portable_preset_rejects_nonportable_relative_paths(tmp_path: Path, model_path: str) -> None:
    preset = tmp_path / "models.ini"
    preset.write_text(f"[model]\nmodel = {model_path}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build.assert_portable_preset(preset)


@pytest.mark.parametrize("change", ["missing-mcp", "invalid-url", "managed-argument", "invalid-logging", "log-path"])
def test_packaging_rejects_invalid_configuration_before_resources(tmp_path: Path, change: str) -> None:
    raw = source_config()
    if change == "missing-mcp":
        del raw["mcpServers"]
    elif change == "invalid-url":
        raw["publicUrl"] = "not-a-url"
    elif change == "managed-argument":
        raw["llamaServer"]["arguments"] = ["--port", "9999"]
    elif change == "log-path":
        raw["logging"]["directory"] = "./logs"
    else:
        raw["logging"]["maxBytes"] = 0
    build.write_object(tmp_path / "vastarmorai.json", raw)
    with pytest.raises(ValueError):
        build.deployment_sources(tmp_path, None)
    assert not (tmp_path / "dist").exists()


def write_embedding_files(root: Path) -> None:
    (root / "configure").mkdir()
    for name in ("embeddinggemma-2.ini", "embeddinggemma-2.embedding.json", "embedding.schema.json"):
        (root / "configure" / name).write_bytes((build.ROOT / "configure" / name).read_bytes())


def test_packaging_rejects_empty_materials_without_model_requirements(tmp_path: Path) -> None:
    raw = source_config()
    write_embedding_files(tmp_path)
    (tmp_path / "configure/models.ini").write_text("[model]\nctx-size = 64\n", encoding="utf-8")
    (tmp_path / "src/vastarmorai-materials").mkdir(parents=True)
    build.write_object(tmp_path / "vastarmorai.json", raw)
    with pytest.raises(ValueError, match="at least one valid MCP"):
        build.deployment_sources(tmp_path, None)


def write_reference_example(path: Path, url: str) -> None:
    build.write_object(path, {"groups": [{"name": "官方资料", "references": [{"description": "示例主页", "url": url}]}]})


@pytest.fixture
def deployment_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    write_embedding_files(source)
    write_reference_example(source / build.REFERENCES_TEMPLATE, "https://example.org/")
    (source / "configure/models.ini").write_text("[model]\nmmproj = model/mmproj.gguf\nparallel = 8\n", encoding="utf-8")
    (source / "src/vastarmorai-materials/Products").mkdir(parents=True)
    (source / "src/vastarmorai-materials/Products/index.md").write_text("# 资料\n", encoding="utf-8")
    (source / "src/vastarmorai-mcp-materials").mkdir(parents=True)
    (source / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.schema.json").write_text("{}", encoding="utf-8")
    websearch = source / "src/vastarmorai-mcp-websearch"
    websearch.mkdir()
    (websearch / "vastarmorai-mcp-websearch.schema.json").write_text("{}", encoding="utf-8")
    (websearch / "vastarmorai-mcp-websearch.md").write_text("# Web search\n", encoding="utf-8")
    (source / "vastarmorai-secrets.json").write_text('{"keys":{"brave":"private-test-value"}}', encoding="utf-8")
    (source / "vastarmorai.schema.json").write_text("{}", encoding="utf-8")
    (source / "README.md").write_text(
        "[MCP 说明](src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md)\n", encoding="utf-8"
    )
    (source / "docs").mkdir()
    (source / "configure/README.md").write_text("预设\n", encoding="utf-8")
    (source / "docs/environment.md").write_text("环境变量说明\n", encoding="utf-8")
    (source / "docs/development.md").write_text("开发环境引导说明\n", encoding="utf-8")
    (source / "docs/materials-sync.md").write_text("资料库管理说明\n", encoding="utf-8")
    (source / "docs/materials-retrieval.md").write_text("资料库检索说明\n", encoding="utf-8")
    (source / "docs/conversion.md").write_text("离线转换工具\n", encoding="utf-8")
    (source / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md").write_text(
        "[主说明](../../README.md)\n", encoding="utf-8"
    )
    (source / "private.log").write_text("runtime", encoding="utf-8")
    (source / "vastarmorai.local.json").write_text('{"private": "local"}', encoding="utf-8")
    build.write_object(source / "vastarmorai.json", source_config())
    return source


def test_stage_deployment_copies_only_deployment_files(
    tmp_path: Path, deployment_source: Path, frozen_smoke,
) -> None:
    source = deployment_source
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build.stage_deployment(source, bundle, "windows", None)
    result = build.read_object(bundle / "vastarmorai.json")
    assert result["llamaServer"]["modelsRoot"] == "../ModelsData/TransformerModels"
    assert frozen_smoke.verify_bundle_resources(bundle) == result
    assert (bundle / "src/vastarmorai-materials/Products/index.md").read_text(encoding="utf-8") == "# 资料\n"
    assert (bundle / "configure/models.ini").read_text(encoding="utf-8").endswith("parallel = 8\n")
    assert (bundle / "README.md").read_text(encoding="utf-8") == (
        "[MCP 说明](src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md)\n"
    )
    assert (bundle / "docs/development.md").read_text(encoding="utf-8") == "开发环境引导说明\n"
    assert (bundle / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md").read_text(encoding="utf-8") == (
        "[主说明](../../README.md)\n"
    )
    assert not (bundle / "vastarmorai.md").exists()
    assert build.read_object(bundle / "vastarmorai-secrets.json") == {"keys": {}}
    assert (bundle / build.REFERENCES_TEMPLATE).read_bytes() == (source / build.REFERENCES_TEMPLATE).read_bytes()
    assert not (bundle / "private.log").exists()
    assert not (bundle / "vastarmorai.local.json").exists()
    assert not (bundle / "llama.cpp").exists()
    assert not (bundle / "models").exists()


@pytest.mark.parametrize("inside_presets", [False, True], ids=["external", "inside-configure"])
def test_custom_websearch_references_stay_relative_to_selected_config(tmp_path, deployment_source, inside_presets):
    raw = source_config()
    first = raw["mcpServers"][1]
    second = copy.deepcopy(first)
    second["id"] = "vastarmorai-mcp-websearch-second"
    raw["mcpServers"] = [first, second]
    cfg_dir = (deployment_source / "configure" if inside_presets else tmp_path) / "custom"
    cfg_dir.mkdir()
    raw["llamaServer"].update(installDirectory="./llama", modelsRoot="./models",
                              modelsPreset=str(deployment_source / "configure/models.ini"))
    raw["embeddingServer"]["modelsPreset"] = str(deployment_source / "configure/embeddinggemma-2.ini")
    for service, name in zip(raw["mcpServers"], ("first", "second"), strict=True):
        path = Path(name) / "sites.json"
        (cfg_dir / name).mkdir()
        write_reference_example(cfg_dir / path, f"https://{name}.example.org/")
        service["settings"]["referencesFile"] = str(path)
    selected = cfg_dir / "vastarmorai.json"
    build.write_object(selected, raw)
    original = load_config(selected, validate_files=False)
    for service, name in zip(original.raw["mcpServers"], ("first", "second"), strict=True):
        assert Path(original.mcp_config(service)["websearch"]["referencesFile"]) == cfg_dir / name / "sites.json"
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", selected)
    installed = load_config(bundle / "vastarmorai.json", validate_files=False)
    for service, name in zip(installed.raw["mcpServers"], ("first", "second"), strict=True):
        expected = cfg_dir / name / "sites.json"
        assert Path(installed.mcp_config(service)["websearch"]["referencesFile"]) == expected
        assert Path(service["settings"]["referencesFile"]) == expected
    assert not list(bundle.rglob("sites.json"))


@pytest.mark.parametrize("reference_is_directory", [False, True], ids=["private-file", "unreadable-directory"])
def test_materials_staging_excludes_only_files_used_as_search_references(tmp_path, deployment_source, reference_is_directory):
    materials = deployment_source / "src/vastarmorai-materials"
    private = materials / "Products/links.json"
    write_reference_example(private, "https://private.example.org/")
    raw = source_config()
    raw["mcpServers"][1]["settings"]["referencesFile"] = str(private.parent if reference_is_directory else private)
    raw["llamaServer"].update(installDirectory="./llama", modelsRoot="./models")
    selected = deployment_source / "custom.json"
    build.write_object(selected, raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", selected)
    assert (bundle / private.relative_to(deployment_source)).exists() == reference_is_directory
    assert (bundle / "src/vastarmorai-materials/Products/index.md").is_file()


@pytest.mark.parametrize("reference", ["configure/websearch-references.json", "configure/private-list.json"])
@pytest.mark.parametrize("server", ["llamaServer", "embeddingServer"])
def test_selected_model_preset_cannot_also_be_a_reference_list(deployment_source, reference, server):
    raw = source_config()
    write_reference_example(deployment_source / reference, "https://example.org/")
    raw[server]["modelsPreset"] = reference
    raw["mcpServers"][1]["settings"]["referencesFile"] = reference
    selected = deployment_source / "custom.json"
    build.write_object(selected, raw)
    with pytest.raises(ValueError, match="share the same path"):
        build.deployment_sources(deployment_source, selected)


def test_build_preflights_only_the_shipped_reference_template(deployment_source):
    template = deployment_source / build.REFERENCES_TEMPLATE
    template.write_text('{"groups":[]}', encoding="utf-8")
    build.deployment_sources(deployment_source, None)
    selected = deployment_source / "custom.json"
    raw = source_config()
    raw["mcpServers"][1]["settings"]["referencesFile"] = "./private.json"
    (deployment_source / "private.json").write_text("not JSON", encoding="utf-8")
    build.write_object(selected, raw)
    build.deployment_sources(deployment_source, selected)
    template.write_text('{"groups":[],"groups":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid release template"):
        build.deployment_sources(deployment_source, None)


@pytest.mark.parametrize("local", [False, True], ids=["portable", "selected-config"])
def test_stage_uses_the_validated_reference_template_bytes(tmp_path, deployment_source, local):
    template = deployment_source / build.REFERENCES_TEMPLATE
    validated = b'\xef\xbb\xbf{ "groups": [] }\r\n'
    template.write_bytes(validated)
    selected = deployment_source / "vastarmorai.json" if local else None
    sources = build.deployment_sources(deployment_source, selected)
    template.write_text("invalid change after preflight", encoding="utf-8")
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", selected, sources=sources)
    assert (bundle / build.REFERENCES_TEMPLATE).read_bytes() == validated


def test_build_excludes_private_reference_hard_links(tmp_path, deployment_source):
    private = tmp_path / "private.json"
    private.write_text("private data", encoding="utf-8")
    raw = source_config()
    raw["mcpServers"][1]["settings"]["referencesFile"] = str(private)
    selected = deployment_source / "custom.json"
    build.write_object(selected, raw)
    ini_alias = deployment_source / "configure/another.ini"
    ini_alias.hardlink_to(private)
    materials = deployment_source / "src/vastarmorai-materials/Products"
    old_alias = materials / "prior.json"
    old_alias.hardlink_to(private)

    sources = build.deployment_sources(deployment_source, selected)
    # Preserve both generations if the private configuration changes during PyInstaller.
    updated = tmp_path / "updated.json"
    updated.write_text("new private data", encoding="utf-8")
    updated.replace(private)
    new_alias = materials / "current.json"
    new_alias.hardlink_to(private)
    (materials / "ordinary.json").write_bytes(private.read_bytes())
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", selected, sources=sources)
    for alias in (ini_alias, old_alias, new_alias):
        assert not (bundle / alias.relative_to(deployment_source)).exists()
    assert (bundle / "src/vastarmorai-materials/Products/ordinary.json").read_text(encoding="utf-8") == "new private data"

    ini_alias.unlink()
    ini_alias.hardlink_to(private)
    raw["llamaServer"]["modelsPreset"] = str(ini_alias)
    build.write_object(selected, raw)
    with pytest.raises(ValueError, match="share the same path or file identity"):
        build.deployment_sources(deployment_source, selected)


@pytest.mark.parametrize("local", [False, True], ids=["portable", "selected-config"])
def test_materials_exclude_runtime_state_keys_and_their_aliases(tmp_path, deployment_source, local):
    root = deployment_source
    products = root / "src/vastarmorai-materials/Products"
    nested = products / "deployment"
    private = (
        "admin-auth.json", "vastarmorai-secrets.json", "analytics.sqlite3",
        "build-config.local.json", "buildConfig.local.json", "vastarmorai.local.json",
        "build-config.json", "build-config.schema.json", ".venv/installed.bin", ".build-tools/cache.json",
        "analytics.sqlite3-wal", "analytics.sqlite3-shm", ".runtime/session/evidence.json", "logs/old.txt",
        "sessions.sqlite3", "sessions.sqlite3-wal", "sessions.sqlite3-shm", "sessions.sqlite3-journal",
        "materials.sqlite3", "materials.sqlite3-wal", "materials.sqlite3-shm", "materials.sqlite3-journal",
        "materials.registration.json", "materials.activation.json", "materials.migration.json",
        "materials.v1-bak.sqlite3", ".materials.v2-tmp.sqlite3", "operator-export.sqlite3",
        "materials-vectors.registration.json", "materials-vectors.sqlite3", "materials-vectors.sqlite3-journal",
        "materials-vectors.sqlite3.corrupt-abc", "materials-embedding.json",
    )
    for i, name in enumerate(private):
        path = nested / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private fixture", encoding="utf-8")
        (products / f"alias-{i}.txt").hardlink_to(path)
    (products / "install-key.txt").hardlink_to(root / "vastarmorai-secrets.json")
    local_build = root / "scripts/build-config.local.json"
    local_build.parent.mkdir()
    local_build.write_text("local", encoding="utf-8")
    (products / "install-config.txt").hardlink_to(local_build)
    install_journal = root / ".runtime" / "installation" / "settings" / "pending.json"
    install_journal.parent.mkdir(parents=True)
    install_journal.write_text("pending credential change", encoding="utf-8")
    (products / "in-progress.txt").hardlink_to(install_journal)
    ordinary = products / "manual.txt"
    ordinary.write_text("public material", encoding="utf-8")
    (products / "manual-copy.txt").hardlink_to(ordinary)
    config = root / "vastarmorai.json" if local else None
    sources = build.deployment_sources(root, config)
    replacement = products / "replacement.tmp"
    replacement.write_text("rotated private fixture", encoding="utf-8")
    replacement.replace(nested / "admin-auth.json")
    (products / "rotated.txt").hardlink_to(nested / "admin-auth.json")
    bundle = tmp_path / "bundle"
    build.stage_deployment(root, bundle, "windows", config, sources=sources)
    shipped = bundle / products.relative_to(root)
    assert {path.name for path in shipped.rglob("*") if path.is_file()} == {
        "index.md", "manual.txt", "manual-copy.txt",
    }
    assert build.read_object(bundle / "vastarmorai-secrets.json") == {"keys": {}}


@pytest.mark.parametrize("custom", [False, True], ids=["default", "custom"])
def test_build_excludes_home_trees_and_renamed_links(tmp_path, deployment_source, monkeypatch, custom):
    root = deployment_source
    products = root / "src/vastarmorai-materials/Products"
    home = products / "实例 目录" / "vastarmorai"
    if custom:
        monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    else:
        monkeypatch.delenv("VASTARMORAI_HOME", raising=False)
        monkeypatch.setenv("LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME", str(home.parent))
    for i, name in enumerate((".home.lock", "data/content", "config/.settings/change", "state/run/gateway.json",
                              "cache/webengine/entry", "cache/node_modules/ignored")):
        path = home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private data", encoding="utf-8")
        (products / f"renamed-{i}.txt").hardlink_to(path)
        (root / f"configure/unselected-{i}.ini").hardlink_to(path)
    sources = build.deployment_sources(root, None)
    # Preserve both identities when an atomic write occurs during freezing.
    updated = tmp_path / "updated"
    updated.write_text("replacement", encoding="utf-8")
    updated.replace(home / "data/content")
    (products / "updated.txt").hardlink_to(home / "data/content")
    bundle = tmp_path / "bundle"
    build.stage_deployment(root, bundle, "linux", None, sources=sources)
    shipped = bundle / products.relative_to(root)
    assert {item.name for item in shipped.rglob("*") if item.is_file()} == {"index.md"}
    assert not any((bundle / home.relative_to(root) / folder).exists() for folder in ("config", "data", "state", "cache"))
    assert not list((bundle / "configure").glob("unselected-*.ini"))


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux per-user setting")
def test_staging_excludes_persistent_setting_and_shadowed_homes(tmp_path, deployment_source, monkeypatch):
    root = deployment_source
    products = root / "src/vastarmorai-materials/Products"
    profile = tmp_path / "user"
    monkeypatch.setenv("HOME", str(profile))
    configured, previous = tmp_path / "目录 = A", tmp_path / "directory B"
    monkeypatch.setenv("VASTARMORAI_HOME", str(previous))
    monkeypatch.setenv("XDG_DATA_HOME", str(profile / "data"))
    setting = profile / ".config/vastarmorai/vastarmorai.conf"
    setting.parent.mkdir(parents=True)
    setting.write_text(f"VASTARMORAI_HOME={configured}\n", encoding="utf-8")
    setting.chmod(0o600)
    backup = setting.with_suffix(".conf.bak")
    backup.write_bytes(setting.read_bytes())
    (products / setting.name).write_bytes(setting.read_bytes())
    (products / "alias.txt").symlink_to(setting)
    (products / "backup.txt").hardlink_to(backup)
    for index, home in enumerate((configured, previous, profile / "data/vastarmorai")):
        private = home / "data/entry"
        private.parent.mkdir(parents=True)
        private.write_text("private", encoding="utf-8")
        (products / f"copy-{index}.txt").hardlink_to(private)
        (root / "configure" / f"copy-{index}.ini").hardlink_to(private)
    sources = build.deployment_sources(root, None)
    bundle = tmp_path / "bundle"
    build.stage_deployment(root, bundle, "linux", None, sources=sources)
    assert {p.name for p in (bundle / products.relative_to(root)).rglob("*") if p.is_file()} == {"index.md"}
    assert {p.name for p in (bundle / "configure").rglob("*.ini")} == {"models.ini", "embeddinggemma-2.ini"}
    # A hard link added to the live setting invalidates it, even after preflight.
    (products / "renamed.txt").hardlink_to(setting)
    with pytest.raises(ValueError, match="vastarmorai.conf"):
        build.validate_frozen_resources(root, sources)


@pytest.mark.parametrize("location,marker", [
    ("materials", ".home.lock"), ("configure", "config/layout.json"),
    ("configure", "config/managed-configs.json"),
])
def test_staging_excludes_other_homes_in_inputs(tmp_path, deployment_source, monkeypatch, location, marker):
    root = deployment_source
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "current"))
    corpus = tmp_path / "external"
    (corpus / "Products").mkdir(parents=True)
    (corpus / "Products/index.md").write_text("# public\n", encoding="utf-8")
    config = root / "vastarmorai.json"
    raw = build.read_object(config)
    raw["mcpServers"][0]["settings"]["root"] = str(corpus)
    build.write_object(config, raw)
    old = (corpus if location == "materials" else root / "configure") / "previous"
    (old / marker).parent.mkdir(parents=True)
    (old / marker).touch()
    (old / "loose.ini").write_text("[private]\nparallel = 4\n", encoding="utf-8")
    (corpus / "otherwise-public.txt").hardlink_to(old / "loose.ini")
    for name in ("config", "data", "state", "cache"):
        private = old / name / "confidential.ini"
        private.parent.mkdir(exist_ok=True)
        private.write_text("[sensitive]\nparallel = 8\n", encoding="utf-8")
        (corpus / f"copy-{name}.txt").hardlink_to(private)
        (root / "configure" / f"copy-{name}.ini").hardlink_to(private)
    bundle = tmp_path / "bundle"
    build.stage_deployment(root, bundle, "linux", None)
    assert {p.name for p in (bundle / "src/data/1").rglob("*") if p.is_file()} == {"index.md"}
    assert {p.name for p in (bundle / "configure").rglob("*.ini")} == {"models.ini", "embeddinggemma-2.ini"}


@pytest.mark.parametrize("resource", ["materials", "llamaServer", "embeddingServer"])
def test_selected_resources_must_not_be_inside_another_home(tmp_path, deployment_source, monkeypatch, resource):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "current"))
    home = tmp_path / "old"
    selected = home / "data/users/old"
    selected.mkdir(parents=True)
    (home / ".home.lock").touch()
    raw = build.read_object(deployment_source / "vastarmorai.json")
    if resource == "materials":
        (selected / "Products").mkdir()
        (selected / "Products/index.md").write_text("# private\n", encoding="utf-8")
        raw["mcpServers"][0]["settings"]["root"] = str(selected)
    else:
        preset = selected / "custom.ini"
        preset.write_text("[model]\nparallel = 2\n", encoding="utf-8")
        raw[resource]["modelsPreset"] = str(preset)
    build.write_object(deployment_source / "vastarmorai.json", raw)
    with pytest.raises(ValueError, match="private"):
        build.deployment_sources(deployment_source, None)


def test_freeze_rechecks_other_homes_added_in_packaged_assets(tmp_path, deployment_source, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "active"))
    sources = build.deployment_sources(deployment_source, None)
    home = deployment_source / "packaging/licenses/old"
    (home / "state").mkdir(parents=True)
    (home / ".home.lock").touch()
    private = home / "state/data"
    private.write_text("private text", encoding="utf-8")
    alias = deployment_source / "ui/admin/dist/renamed.js"
    alias.parent.mkdir(parents=True)
    alias.hardlink_to(private)
    with pytest.raises(ValueError, match="private installer resource"):
        build.validate_frozen_resources(deployment_source, sources)


def test_home_detection_skips_unrelated_and_linked_trees(tmp_path, deployment_source, monkeypatch):
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / ".home.lock").touch()
    walk = os.walk

    def guard(folder, *args, **kwargs):
        assert not Path(folder).resolve().is_relative_to(unrelated)
        return walk(folder, *args, **kwargs)

    monkeypatch.setattr(os, "walk", guard)
    build.deployment_sources(deployment_source, None)
    link = deployment_source / "packaging/licenses"
    link.parent.mkdir()
    directory_link(link, unrelated)
    with pytest.raises(ValueError, match="Linked"):
        build.deployment_sources(deployment_source, None)


def test_unselected_presets_do_not_follow_links_to_other_homes(tmp_path, deployment_source):
    old = tmp_path / "old"
    (old / "config").mkdir(parents=True)
    (old / ".home.lock").touch()
    private = old / "config/team.ini"
    private.write_text("[private]\nparallel = 4\n", encoding="utf-8")
    directory_link(deployment_source / "configure/team", old / "config")
    if os.name != "nt":
        (deployment_source / "configure/alias.ini").symlink_to(private)
    sources = build.deployment_sources(deployment_source, None)
    assert {item.relative for item in sources.presets} == {
        Path("configure/models.ini"), Path("configure/embeddinggemma-2.ini"),
        Path("configure/embeddinggemma-2.embedding.json"), build.EMBEDDING_SCHEMA,
    }


@pytest.mark.parametrize("name", ["configure/models.ini", "configure/websearch-references.json",
                                  "configure/embeddinggemma-2.embedding.json", "configure/embedding.schema.json",
                                  "vastarmorai.json", "vastarmorai.schema.json", "docs/environment.md"])
def test_build_rejects_required_files_aliasing_home(tmp_path, deployment_source, monkeypatch, name):
    home = tmp_path / "home"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    (home / "config").mkdir(parents=True)
    (home / "config/private").hardlink_to(deployment_source / name)
    with pytest.raises(ValueError, match="private"):
        build.stage_deployment(deployment_source, tmp_path / "bundle", "linux", None)


def test_materials_root_cannot_point_into_home(tmp_path, deployment_source, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    config = deployment_source / "vastarmorai.json"
    raw = build.read_object(config)
    raw["mcpServers"][0]["settings"]["root"] = str(home / "data/src/vastarmorai-materials")
    build.write_object(config, raw)
    with pytest.raises(ValueError, match="private runtime directory"):
        build.deployment_sources(deployment_source, None)
    assert not home.exists()


@pytest.mark.parametrize("asset", [
    "scripts/update.schema.json", "ui/admin/dist/renamed.js", "packaging/licenses/extra.txt",
    "src/vastarmorai-mcp-websearch/src/vastarmorai_mcp_websearch/assets/renamed.svg",
])
def test_freeze_rechecks_assets_added_after_preflight(tmp_path, deployment_source, monkeypatch, asset):
    home = tmp_path / "home"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    sources = build.deployment_sources(deployment_source, None)
    (home / "cache").mkdir(parents=True)
    private = home / "cache/entry"
    private.write_text("private data", encoding="utf-8")
    alias = deployment_source / asset
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.hardlink_to(private)
    with pytest.raises(ValueError, match="private installer resource"):
        build.validate_frozen_resources(deployment_source, sources)


def directory_link(link: Path, target: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("kind", ["root", "directory", "file"])
def test_materials_staging_rejects_links_added_after_preflight(tmp_path, deployment_source, kind):
    source = deployment_source
    corpus = source / "src/vastarmorai-materials"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "external.txt"
    sentinel.write_text("private", encoding="utf-8")
    sources = build.deployment_sources(source, None)
    if kind == "root":
        corpus.rename(source / "prior")
        directory_link(corpus, outside)
    elif kind == "directory":
        directory_link(corpus / "Products/extra", outside)
    else:
        try:
            (corpus / "Products/alias.txt").symlink_to(sentinel)
        except OSError as exc:
            if os.name != "nt" or exc.winerror != 1314:
                raise
            pytest.skip("Creating Windows file symlinks requires privileges")
    bundle = tmp_path / "bundle"
    with pytest.raises(ValueError, match="Materials link|Linked materials"):
        build.stage_deployment(source, bundle, "windows", None, sources=sources)
    assert not list(bundle.rglob("external.txt"))
    assert not list(bundle.rglob("alias.txt"))


def test_private_reference_target_is_pinned_when_directory_link_moves(tmp_path, deployment_source):
    origin = tmp_path / "original"
    origin.mkdir()
    reference = origin / "sites.json"
    reference.write_text("private original list", encoding="utf-8")
    link = deployment_source / "current"
    directory_link(link, origin)
    products = deployment_source / "src/vastarmorai-materials/Products"
    (products / "alias.json").hardlink_to(reference)
    ordinary = products / "sites.json"
    ordinary.write_text("ordinary attachment", encoding="utf-8")
    raw = source_config()
    raw["mcpServers"][1]["settings"]["referencesFile"] = "./current/sites.json"
    selected = deployment_source / "custom.json"
    build.write_object(selected, raw)
    sources = build.deployment_sources(deployment_source, selected)

    link.rename(deployment_source / "former")
    directory_link(link, products)
    assert (link / "sites.json").samefile(ordinary)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", selected, sources=sources)
    published = build.read_object(bundle / "vastarmorai.json")
    assert Path(published["mcpServers"][1]["settings"]["referencesFile"]) == reference.resolve()
    assert not (bundle / "src/vastarmorai-materials/Products/alias.json").exists()
    assert (bundle / ordinary.relative_to(deployment_source)).read_bytes() == ordinary.read_bytes()


@pytest.mark.parametrize("filename", ["WEBSEARCH-REFERENCES.INI", "WebSearch-References.TxT"])
@pytest.mark.parametrize("local", [False, True], ids=["portable", "selected-config"])
def test_selected_model_preset_rejects_legacy_reference_names(deployment_source, filename, local):
    legacy = deployment_source / "configure" / "team" / filename
    legacy.parent.mkdir()
    legacy.write_text("[private]\nsource = https://example.org/\n", encoding="utf-8")
    config = deployment_source / "vastarmorai.json"
    raw = build.read_object(config)
    raw["llamaServer"]["modelsPreset"] = str(legacy)
    build.write_object(config, raw)
    with pytest.raises(ValueError, match="reserved for legacy web search references"):
        build.deployment_sources(deployment_source, config if local else None)


def test_portable_references_are_relocatable_and_do_not_publish_a_private_list(deployment_source):
    source_file = deployment_source / "vastarmorai.json"
    raw = build.read_object(source_file)
    settings = raw["mcpServers"][1]["settings"]
    template = deployment_source / build.REFERENCES_TEMPLATE
    settings["referencesFile"] = str(template.resolve())
    portable = build.deployment_config(raw, "windows", source_file=source_file)
    assert portable["mcpServers"][1]["settings"]["referencesFile"] == "./configure/websearch-references.json"
    settings["referencesFile"] = "./configure/team-urls.json"
    with pytest.raises(ValueError, match="after installation"):
        build.deployment_config(raw, "windows", source_file=source_file)


@pytest.mark.parametrize("local", [False, True], ids=["portable", "selected-config"])
def test_stage_preserves_all_preset_names_and_selected_nested_path(
    tmp_path: Path, deployment_source: Path, local: bool,
) -> None:
    source = deployment_source
    selected = source / "configure/nested/Chosen Model.INI"
    selected.parent.mkdir()
    selected_content = b"\xef\xbb\xbf[chosen]\r\nmmproj = .\\Missing\\..\\Models\\mmproj.gguf # keep\r\nparallel = 8\r\n"
    selected.write_bytes(selected_content)
    alternate = source / "configure/Another.ini"
    alternate_content = b"[other]\nmodel = Missing\\model.gguf\nctx-size = 2048\n"
    alternate.write_bytes(alternate_content)
    (source / "configure/not-a-preset.txt").write_text("not distributed", encoding="utf-8")
    (selected.parent / "WEBSEARCH-References.INI").write_text("[Private]\nSite = https://example.org/", encoding="utf-8")
    (source / "configure/WebSearch-References.TXT").write_text("https://example.org/", encoding="utf-8")
    old_material_list = source / "src/vastarmorai-materials/Products/prior/WEBSEARCH-References.INI"
    old_material_list.parent.mkdir()
    old_material_list.write_text("[Private]\nSite = https://example.org/", encoding="utf-8")
    raw = source_config()
    raw["llamaServer"]["modelsPreset"] = "./configure/nested/Chosen Model.INI"
    if local:
        raw["llamaServer"].update({"installDirectory": "./llama.cpp", "modelsRoot": "./models"})
    config_file = source / "vastarmorai.json"
    build.write_object(config_file, raw)

    bundle = tmp_path / "bundle"
    build.stage_deployment(source, bundle, "linux", config_file if local else None)

    config = build.read_object(bundle / "vastarmorai.json")
    assert not (bundle / old_material_list.relative_to(source)).exists()
    assert config["llamaServer"]["modelsPreset"] == "./configure/nested/Chosen Model.INI"
    assert sorted(path.relative_to(bundle / "configure").as_posix() for path in (bundle / "configure").rglob("*") if path.is_file()) == [
        "Another.ini", "README.md", "embedding.schema.json", "embeddinggemma-2.embedding.json",
        "embeddinggemma-2.ini", "models.ini", "nested/Chosen Model.INI",
        "websearch-references.json",
    ]
    expected_selected = selected_content if local else (
        b"[chosen]\r\nmmproj = Models/mmproj.gguf # keep\r\nparallel = 8\r\n"
    )
    expected_alternate = alternate_content if local else alternate_content.replace(b"Missing\\", b"Missing/")
    assert (bundle / "configure/nested/Chosen Model.INI").read_bytes() == expected_selected
    assert (bundle / "configure/Another.ini").read_bytes() == expected_alternate
    assert selected.read_bytes() == selected_content
    assert alternate.read_bytes() == alternate_content
    assert not (source / "models").exists()


@pytest.mark.parametrize("local", [False, True])
def test_distinct_external_presets_can_share_a_filename(tmp_path, deployment_source, local):
    selected = deployment_source / "vastarmorai.json"
    raw = source_config()
    for server in ("llamaServer", "embeddingServer"):
        preset = tmp_path / server / "custom.ini"
        preset.parent.mkdir()
        preset.write_bytes(f"[{server}]\nmodel = {server}/model.gguf\n".encode())
        raw[server]["modelsPreset"] = str(preset)
    profile = build.read_object(deployment_source / "configure/embeddinggemma-2.embedding.json")
    profile["model"] = "embeddingServer"
    build.write_object(Path(raw["embeddingServer"]["modelsPreset"]).with_suffix(".embedding.json"), profile)
    build.write_object(selected, raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "linux", selected if local else None)
    config = load_config(bundle / "vastarmorai.json", validate_files=False)
    assert config.preset == bundle / "configure/_external/custom.ini"
    assert config.embedding_preset == bundle / "configure/_external-2/custom.ini"
    assert config.preset.read_bytes() == Path(raw["llamaServer"]["modelsPreset"]).read_bytes()
    assert config.embedding_preset.read_bytes() == Path(raw["embeddingServer"]["modelsPreset"]).read_bytes()
    assert build.read_object(config.embedding_preset.with_suffix(".embedding.json")) == profile
    assert not config.preset.with_suffix(".embedding.json").exists()


@pytest.mark.parametrize("collisions,expected", [(False, "_external"), (True, "_external-3")])
def test_external_preset_uses_distinct_casefold_safe_destination(
    tmp_path: Path, deployment_source: Path, collisions: bool, expected: str,
) -> None:
    source = deployment_source
    external = tmp_path / "external/models.ini"
    external.parent.mkdir()
    external.write_bytes(b"[external]\r\nmodel = /local/model.gguf\r\n")
    if collisions:
        for directory in ("_EXTERNAL", "_external-2"):
            target = source / "configure" / directory / "MODELS.INI"
            target.parent.mkdir()
            target.write_bytes(b"[keep]\nmodel = /existing/model.gguf\n")
    raw = source_config()
    raw["llamaServer"].update({
        "installDirectory": "./llama.cpp", "modelsRoot": "./models", "modelsPreset": str(external),
    })
    config_file = source / "vastarmorai.json"
    build.write_object(config_file, raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(source, bundle, "linux", config_file)

    config = build.read_object(bundle / "vastarmorai.json")
    assert config["llamaServer"]["modelsPreset"] == f"./configure/{expected}/models.ini"
    assert (bundle / "configure" / expected / "models.ini").read_bytes() == external.read_bytes()
    assert (bundle / "configure/models.ini").read_bytes() == (source / "configure/models.ini").read_bytes()
    if collisions:
        for directory in ("_EXTERNAL", "_external-2"):
            assert (bundle / "configure" / directory / "MODELS.INI").read_bytes() == (
                source / "configure" / directory / "MODELS.INI"
            ).read_bytes()


@pytest.mark.parametrize("invalid_path", ["/machine/model.gguf", "../outside.gguf"])
def test_portable_preflight_rejects_nonportable_unselected_preset(
    deployment_source: Path, invalid_path: str,
) -> None:
    (deployment_source / "configure/unselected.ini").write_text(
        f"[other]\nmodel = {invalid_path}\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="relative to modelsRoot|escapes modelsRoot"):
        build.deployment_sources(deployment_source, None)
    assert not (deployment_source / "dist").exists()


@pytest.mark.parametrize("existing", ["empty-directory", "directory-with-text", "different-preset", "plain-file"])
def test_external_preset_does_not_reuse_existing_reserved_directory(
    tmp_path: Path, deployment_source: Path, existing: str,
) -> None:
    reserved = deployment_source / "configure/_EXTERNAL"
    if existing == "plain-file":
        reserved.write_text("preserve", encoding="utf-8")
    else:
        reserved.mkdir()
        if existing == "directory-with-text":
            (reserved / "unrelated.txt").write_text("preserve", encoding="utf-8")
        elif existing == "different-preset":
            (reserved / "different.ini").write_text("[other]\n", encoding="utf-8")
    external = tmp_path / "selected.ini"
    external.write_text("[selected]\n", encoding="utf-8")
    raw = source_config()
    raw["llamaServer"]["modelsPreset"] = str(external)
    build.write_object(deployment_source / "vastarmorai.json", raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "linux", None)
    assert build.read_object(bundle / "vastarmorai.json")["llamaServer"]["modelsPreset"] == (
        "./configure/_external-2/selected.ini"
    )
    assert (bundle / "configure/_external-2/selected.ini").read_bytes() == external.read_bytes()


def test_portable_external_preset_is_normalized_without_model_files(tmp_path: Path, deployment_source: Path) -> None:
    external = tmp_path / "outside.ini"
    external.write_bytes(b"[outside]\r\nmodel = .\\Missing\\model.gguf\r\n")
    raw = source_config()
    raw["llamaServer"]["modelsPreset"] = str(external)
    build.write_object(deployment_source / "vastarmorai.json", raw)
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "linux", None)
    assert build.read_object(bundle / "vastarmorai.json")["llamaServer"]["modelsPreset"] == (
        "./configure/_external/outside.ini"
    )
    assert (bundle / "configure/_external/outside.ini").read_bytes() == (
        b"[outside]\r\nmodel = Missing/model.gguf\r\n"
    )


def test_staging_reuses_preflight_preset_mapping_and_contents(tmp_path: Path, deployment_source: Path) -> None:
    sources = build.deployment_sources(deployment_source, None)
    profile = Path("configure/embeddinggemma-2.embedding.json")
    validated = (deployment_source / profile).read_bytes()
    (deployment_source / profile).write_bytes(b"invalid")
    original = (deployment_source / "configure/models.ini").read_bytes()
    (deployment_source / "configure/models.ini").unlink()
    (deployment_source / "configure/created-after-preflight.ini").write_text("[new]\n", encoding="utf-8")
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "linux", None, sources=sources)
    assert (bundle / "configure/models.ini").read_bytes() == original
    assert (bundle / profile).read_bytes() == validated
    assert not (bundle / "configure/created-after-preflight.ini").exists()


@pytest.mark.parametrize("collision", ["MODELS.INI", "WEBSEARCH-REFERENCES.JSON/nested.ini", "readme.md/nested.ini"])
def test_preflight_rejects_internal_casefold_collisions(deployment_source: Path, collision: str) -> None:
    configure = deployment_source / "configure"
    if (configure / "MODELS.INI").exists():  # The fixture already contains models.ini.
        pytest.skip("Requires a case-sensitive directory to create distinct entries")
    preset = configure / collision
    preset.parent.mkdir(exist_ok=True)
    preset.write_text("[other]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="case-insensitive"):
        build.deployment_sources(deployment_source, None)


@pytest.mark.parametrize("failure", ["missing", "malformed", "wrong-model", "private-link"])
def test_preflight_rejects_invalid_embedding_profile(deployment_source: Path, failure: str) -> None:
    path = deployment_source / "configure/embeddinggemma-2.embedding.json"
    if failure == "missing":
        path.unlink()
    elif failure == "malformed":
        path.write_bytes(b"{")
    elif failure == "wrong-model":
        build.write_object(path, {**build.read_object(path), "model": "another"})
    else:
        path.unlink()
        path.hardlink_to(deployment_source / "vastarmorai-secrets.json")
    with pytest.raises((ValueError, FileNotFoundError), match="embeddinggemma-2.embedding.json"):
        build.deployment_sources(deployment_source, None)


@pytest.mark.parametrize("failure", [
    "wrong-materials-root", "empty-materials", "missing-preset", "missing-embedding-preset",
    "missing-embedding-profile", "broken-documentation-link",
])
def test_frozen_resource_check_rejects_incomplete_deployment(
    tmp_path: Path, deployment_source: Path, frozen_smoke, failure: str,
) -> None:
    bundle = tmp_path / "bundle"
    build.stage_deployment(deployment_source, bundle, "windows", None)
    if failure == "wrong-materials-root":
        config_path = bundle / "vastarmorai.json"
        raw = build.read_object(config_path)
        raw["mcpServers"][0]["settings"]["root"] = "./missing-materials"
        build.write_object(config_path, raw)
        message = "does not locate its materials directory"
    elif failure == "empty-materials":
        (bundle / "src/vastarmorai-materials/Products/index.md").unlink()
        message = "no usable MCP documents"
    elif failure in ("missing-preset", "missing-embedding-preset"):
        name = "models.ini" if failure == "missing-preset" else "embeddinggemma-2.ini"
        (bundle / "configure" / name).unlink()
        message = "does not locate its model preset"
    elif failure == "missing-embedding-profile":
        (bundle / "configure/embeddinggemma-2.embedding.json").unlink()
        message = "Missing bundled embedding profile"
    else:
        (bundle / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.md").write_text(
            "[主说明](../README.md)\n", encoding="utf-8"
        )
        message = "Broken bundled documentation link"
    with pytest.raises(RuntimeError, match=message):
        frozen_smoke.verify_bundle_resources(bundle)


@pytest.mark.parametrize("platform_name,extension", [("windows", ".msi"), ("linux", ".deb")])
def test_versioned_packages_coexist(tmp_path, platform_name, extension):
    dist = tmp_path / "dist"
    dist.mkdir()
    old = dist / build.package_name("0.12.0", platform_name)
    old.write_bytes(b"old")
    package = tmp_path / build.package_name("0.12.1", platform_name)
    assert package.name == f"vastarmorai-0.12.1-{platform_name}-x86_64{extension}"
    package.write_bytes(b"new")
    build.publish_output(package, tmp_path, False, platform_name, "0.12.1")
    assert old.read_bytes() == b"old"
    assert (dist / package.name).read_bytes() == b"new"
    assert len(list(dist.iterdir())) == 2


@pytest.mark.parametrize("version", ["256.0.0", "1.256.0", "1.0.65536", "01.1.0", "1.2.3-alpha"])
def test_version_must_be_usable_on_both_platforms(tmp_path, version):
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    with pytest.raises(ValueError):
        build.project_version(tmp_path)


def test_replace_refuses_folder_or_outside_dist(tmp_path):
    name = build.package_name("0.12.0", "linux")
    output = tmp_path / "dist" / name
    output.mkdir(parents=True)
    with pytest.raises(ValueError, match="non-file"):
        build.validate_output(output, tmp_path, True, "linux", "0.12.0")
    with pytest.raises(ValueError, match="outside"):
        build.validate_output(tmp_path / name, tmp_path, True, "linux", "0.12.0")
    assert output.is_dir()


def test_manifest_rejects_unsynchronized_installed_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "run", lambda *args, **kwargs: '{"dependencies":{"vastarmorai":"1.12.33"}}')
    with pytest.raises(ValueError, match="Synchronize the build environment"):
        build.build_manifest(Path(sys.executable), tmp_path, "windows", "1.12.34")


def test_build_child_environment_keeps_caches_in_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = {}

    def fake_run(command, **kwargs):
        recorded.update(kwargs)
        return subprocess_result

    class Result:
        stdout = "ok"

    subprocess_result = Result()
    monkeypatch.setattr(build.subprocess, "run", fake_run)
    assert build.run(["uv", "sync"], tmp_path, capture=True) == "ok"
    assert recorded["env"]["UV_CACHE_DIR"] == str(tmp_path / "build/cache/uv")
    assert recorded["env"]["PYINSTALLER_CONFIG_DIR"] == str(tmp_path / "build/cache/pyinstaller")
    assert recorded["env"]["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    assert recorded["env"]["UV_PYTHON_DOWNLOADS"] == "never"


def bootstrap_config(root: Path, groups: list[str]) -> Path:
    config = root / "scripts/build-config.json"
    build.write_object(config, {
        "configurationVersion": 1,
        "python": {"version": "3.14.6", "installDirectory": "./.build-tools/python"},
        "dependencyGroups": groups,
    })
    return config


def test_build_sync_uses_local_uv_without_path_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import toolchain

    config = bootstrap_config(tmp_path, ["build"])
    uv = tmp_path / ".build-tools/uv" / toolchain.UV_VERSION / ("uv.exe" if os.name == "nt" else "uv")
    uv.parent.mkdir(parents=True)
    uv.write_bytes(b"placeholder")
    python = tmp_path / ".build-tools/python/base/python.exe"
    monkeypatch.setattr(toolchain, "validate_venv", lambda config: {"base_executable": str(python)})
    monkeypatch.setattr(toolchain, "_active_venv_processes", lambda venv: [os.getpid()])
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "wrong-environment"))
    calls = []
    monkeypatch.setattr(build, "run", lambda command, root, **kwargs: calls.append((command, root, kwargs)))
    build.synchronize_build_environment(tmp_path, config)
    command, root, kwargs = calls[0]
    assert command[0] == str(uv)
    assert command[command.index("--python") + 1] == "3.14.6"
    assert "--managed-python" in command
    assert command[-2:] == ["--group", "build"]
    assert "--locked" in command and "--no-default-groups" in command
    assert root == tmp_path
    assert kwargs["extra_environment"]["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")


def test_build_sync_requires_explicit_build_group(tmp_path: Path) -> None:
    bootstrap_config(tmp_path, ["dev"])
    with pytest.raises(ValueError, match="Enable the 'build'"):
        build.synchronize_build_environment(tmp_path)
    assert not (tmp_path / ".venv").exists()


def test_build_sync_missing_local_uv_has_bootstrap_guidance(tmp_path: Path) -> None:
    bootstrap_config(tmp_path, ["build"])
    with pytest.raises(FileNotFoundError, match="--Setup"):
        build.synchronize_build_environment(tmp_path)


def test_installer_cannot_embed_a_private_runtime_config():
    parser = build.build_parser()
    assert parser.parse_args(["--build-config", "tools.json"]).build_config == Path("tools.json")
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "service.json"])


def test_build_failure_retains_child_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "failed-build.log"
    monkeypatch.setattr(build, "BUILD_LOG", log)
    with pytest.raises(subprocess.CalledProcessError):
        build.run([sys.executable, "-B", "-c", "import sys; print('diagnostic marker', flush=True); sys.exit(17)"], tmp_path)
    assert "diagnostic marker" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("custom", [False, True])
def test_verify_isolates_and_removes_only_its_temporary_directory(tmp_path: Path, monkeypatch, custom) -> None:
    parent = tmp_path / ("独立 测试卷" if custom else "build")
    if custom:
        parent.mkdir()
        monkeypatch.setenv("VASTARMORAI_TEST_ROOT", str(parent))
    else:
        monkeypatch.delenv("VASTARMORAI_TEST_ROOT", raising=False)
    spec = importlib.util.spec_from_file_location("vastarmor_verify_contract", build.ROOT / "scripts/run-python-tests.py")
    assert spec is not None and spec.loader is not None
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run-python-tests.py", "-q"])
    python = tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"placeholder")
    prior_cache = tmp_path / "src/vastarmorai-mcp-materials/__pycache__/unrelated.pyc"
    prior_cache.parent.mkdir(parents=True)
    prior_cache.write_bytes(b"preserve")
    recorded = {}

    def fake_run(command, env):
        recorded["env"] = env
        isolated = Path(env["TEMP"])
        assert isolated.parent == parent.resolve() and "VASTARMORAI_TEST_ROOT" not in env
        (isolated / "test-output").write_text("temporary", encoding="utf-8")
        assert env["TMP"] == env["TMPDIR"] == str(isolated)
        assert Path(env["PYINSTALLER_CONFIG_DIR"]).is_relative_to(isolated)
        assert Path(env["VASTARMORAI_HOME"]).is_relative_to(isolated)
        assert command[-2] == "--basetemp"
        return 0

    monkeypatch.setattr(verify, "run_worker", fake_run)
    assert verify.main() == 0
    assert not Path(recorded["env"]["TEMP"]).exists()
    assert prior_cache.read_bytes() == b"preserve"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink creation requires separate Windows privileges")
def test_materials_reject_external_symlink(tmp_path: Path) -> None:
    materials = tmp_path / "materials"
    materials.mkdir()
    external = tmp_path / "private.txt"
    external.write_text("private", encoding="utf-8")
    (materials / "outside.txt").symlink_to(external)
    with pytest.raises(ValueError, match="escapes"):
        build.validate_material_tree(materials)


def test_prepared_child_keeps_build_flags_and_isolated_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    interpreter = build.virtualenv_python(tmp_path, build.native_platform())
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    calls = []
    monkeypatch.setattr(build, "run", lambda command, root: calls.append(command))
    assert build.main(["--skip-sync", "--skip-browser", "--replace"]) == 0
    assert calls[-1] == [
        str(interpreter), "-I", "-B", str(Path(build.__file__).resolve()), "--_prepared",
        "--skip-sync", "--skip-browser", "--replace",
    ]
    assert not list((tmp_path / "build").glob("build-session-*"))


def test_freezing_holds_committed_ui_pair_read_lock(tmp_path, monkeypatch, deployment_source):
    from contextlib import contextmanager
    from scripts import ui_build
    from vastarmorai_service_manager import ui_assets

    root = deployment_source
    (root / "build").mkdir()
    monkeypatch.setattr(build, "ROOT", root)
    monkeypatch.setattr(sys, "prefix", str(root / ".venv"))
    monkeypatch.setattr(build, "build_manifest", lambda *args: {})
    events = []

    @contextmanager
    def read_lock(project):
        assert project == root
        events.append("read")
        try:
            yield
        finally:
            events.append("release")

    def prepare(project, skip_browser):
        assert project == root and skip_browser
        events.append("prepare")

    def freeze(command, project):
        assert project == root and command[-1] == str(root / "scripts/vastarmorai-cli.spec")
        assert "PyInstaller" in command
        events.append("freeze")
        raise OSError("frozen build failed")

    monkeypatch.setattr(ui_build, "build_frontends", prepare)
    monkeypatch.setattr(ui_assets, "ui_read_lock", read_lock)
    monkeypatch.setattr(build, "run", freeze)
    args = build.build_parser().parse_args(["--skip-browser"])
    with pytest.raises(OSError, match="frozen build failed"):
        build.prepared_build(args, "linux", "1.2.3")
    assert events == ["prepare", "read", "freeze", "release"]
    assert not list((root / "build").iterdir())


def test_build_digest_identifies_original_staged_bytes_only(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "staged.deb"
    output = tmp_path / "output"
    staged.write_bytes(b"original")
    output.write_bytes(b"other=value\n")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    build.record_package_digest(staged)
    digest = hashlib.sha256(b"original").hexdigest()
    assert capsys.readouterr().out == f"Package SHA-256: {digest}  staged.deb\n"
    assert output.read_bytes() == b"other=value\n"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    build.record_package_digest(staged)
    staged.write_bytes(b"after switch")
    assert output.read_bytes() == f"other=value\npackage_sha256={digest}\n".encode()


@pytest.mark.parametrize("operation", ["--Build", "--Test"])
def test_build_sync_exempts_only_build_invocation(tmp_path, monkeypatch, operation):
    from types import SimpleNamespace

    import psutil
    from scripts import toolchain

    command = ["python", "-I", "-B", "-X", "utf8", str(tmp_path / "scripts/dev-commands.py"), operation]
    parent = SimpleNamespace(pid=os.getpid() + 1, cmdline=lambda: command, parent=lambda: None)
    unrelated = parent.pid + 1
    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(parent=lambda: parent))
    monkeypatch.setattr(toolchain, "_active_venv_processes", lambda venv: [os.getpid(), parent.pid, unrelated])
    expected = [unrelated] if operation == "--Build" else [parent.pid, unrelated]
    assert build.other_environment_users(tmp_path) == expected


def test_build_sync_requires_exclusive_ui_access_and_unused_venv(tmp_path, monkeypatch):
    from scripts import toolchain
    from vastarmorai_service_manager.ui_assets import ui_write_lock

    config = bootstrap_config(tmp_path, ["build"])
    uv = tmp_path / ".build-tools/uv" / toolchain.UV_VERSION / ("uv.exe" if os.name == "nt" else "uv")
    uv.parent.mkdir(parents=True)
    uv.touch()
    monkeypatch.setattr(toolchain, "validate_venv", lambda config: None)
    monkeypatch.setattr(build, "run", lambda *args, **kwargs: pytest.fail("unexpected sync"))
    with ui_write_lock(tmp_path), pytest.raises(ValueError, match="前端资源"):
        build.synchronize_build_environment(tmp_path, config)

    def busy(venv):
        assert venv == tmp_path / ".venv"
        with pytest.raises(ValueError, match="前端资源"), ui_write_lock(tmp_path):
            pytest.fail("sync must hold the UI lock")
        return [os.getpid(), 99999999]

    monkeypatch.setattr(toolchain, "_active_venv_processes", busy)
    with pytest.raises(ValueError, match="in use by processes"):
        build.synchronize_build_environment(tmp_path, config)

    def unavailable(venv):
        raise subprocess.TimeoutExpired("Get-CimInstance", timeout=30)

    monkeypatch.setattr(toolchain, "_active_venv_processes", unavailable)
    with pytest.raises(RuntimeError, match="Could not determine"):
        build.synchronize_build_environment(tmp_path, config)

    monkeypatch.setattr(toolchain, "_active_venv_processes", lambda venv: [os.getpid()])

    def synchronize(*args, **kwargs):
        with pytest.raises(ValueError, match="前端资源"), ui_write_lock(tmp_path):
            pytest.fail("sync must hold the UI lock")

    monkeypatch.setattr(build, "run", synchronize)
    build.synchronize_build_environment(tmp_path, config)
    with ui_write_lock(tmp_path):
        assert (tmp_path / ".build-tools/locks/ui.lock").is_file()


@pytest.fixture
def installer_pair(tmp_path):
    target = build.native_platform()
    name = build.package_name("0.12.0", target)
    staged = tmp_path / "build" / name
    output = tmp_path / "dist" / name
    staged.parent.mkdir()
    output.parent.mkdir()
    staged.write_bytes(b"new")
    return target, staged, output


def test_replace_preserves_unrecognized_package(tmp_path, installer_pair):
    system, staged, output = installer_pair
    output.write_bytes(b"not an installer")
    with pytest.raises(RuntimeError):
        build.publish_output(staged, tmp_path, True, system, "0.12.0")
    assert output.read_bytes() == b"not an installer"


@pytest.mark.parametrize("interrupt_after", [1, 2])
def test_interrupted_publication_restores_previous_package(tmp_path, installer_pair, monkeypatch, interrupt_after):
    from scripts import package_validation
    from vastarmorai_service_manager import update_package

    system, staged, output = installer_pair
    output.write_bytes(b"previous")
    monkeypatch.setattr(update_package, "inspect_package",
                        lambda path: update_package.Package(path, "0.12.0", "a" * 64, 8))
    rename = package_validation.rename_no_replace
    moves = []

    def interrupt(source, target):
        rename(source, target)
        moves.append(target)
        if len(moves) == interrupt_after:
            raise KeyboardInterrupt

    monkeypatch.setattr(package_validation, "rename_no_replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        build.publish_output(staged, tmp_path, True, system, "0.12.0")
    assert output.read_bytes() == b"previous"
    assert staged.read_bytes() == b"new"
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("replace", [False, True])
def test_concurrent_output_creation_never_overwritten(tmp_path, monkeypatch, installer_pair, replace):
    from scripts import package_validation

    system, staged, output = installer_pair
    rename = package_validation.rename_no_replace

    def race(source, target):
        target.write_bytes(b"external writer")
        rename(source, target)

    monkeypatch.setattr(package_validation, "rename_no_replace", race)
    with pytest.raises(FileExistsError):
        build.publish_output(staged, tmp_path, replace, system, "0.12.0")
    assert output.read_bytes() == b"external writer"
    assert staged.read_bytes() == b"new"


def test_linux_zstd_rejects_changed_binary_before_execution(tmp_path, monkeypatch):
    from scripts import installer_tools

    def copy(_source, target):
        target.write_bytes(b'#!/bin/sh\necho "Zstandard CLI v1.5.7, untrusted build"\n')

    monkeypatch.setattr(installer_tools.shutil, "copy2", copy)
    monkeypatch.setattr(installer_tools.subprocess, "check_output", lambda *a, **kw: pytest.fail("untrusted binary"))
    with pytest.raises(ValueError, match="zstd digest"):
        installer_tools.stage_tools(build.ROOT, tmp_path, "linux")
