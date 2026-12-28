"""Check the documented choices against runtime behavior without launching services."""
from pathlib import Path

import pytest

from tests.test_materials_repository import DOC, KEY
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_service_manager import cli, providers, state, update_delta, update_package
from vastarmorai_service_manager.config import child_settings, load_config, read_json
from vastarmorai_service_manager.materials_sync import runtime
from vastarmorai_service_manager.materials_sync.repository import Repository


ROOT = Path(__file__).resolve().parents[1]


def test_builtin_instances_share_database_without_the_original_directory(tmp_path, monkeypatch):
    schema = read_json(ROOT / "vastarmorai.schema.json")
    instances = schema["properties"]["mcpServers"]["items"]
    root = instances["then"]["properties"]["settings"]["properties"]["root"]
    effect = root["description"].split("影响：")[1]
    assert all(term in effect for term in ("内置", "共享", "SQLite", "建库后", "自定义"))

    # Both documented ways of selecting the built-in corpus map to the same profile.
    defaults = tmp_path / "distribution"
    monkeypatch.setattr(runtime, "default_root", lambda: defaults)
    path = state.default_config_path()
    document = read_json(ROOT / "vastarmorai.json")
    service = next(item for item in document["mcpServers"] if item["type"] == "materials")
    roots = [base / "src/vastarmorai-materials" for base in (defaults, state.paths().data)]
    document["mcpServers"] = [
        {**service, "id": f"vastarmorai-mcp-test-{i}", "settings": {**service["settings"], "root": str(folder)}}
        for i, folder in enumerate(roots)
    ]
    state.write_json(path, document)
    config = load_config(path, validate_files=False)
    first, second = config.raw["mcpServers"]
    with pytest.raises(ValueError, match="Missing materials.root"):
        child_settings(path, first, validate_files=True)
    seed = tmp_path / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(DOC, encoding="utf-8")
    database = state.data_dir(path) / "materials.sqlite3"
    Repository(database).initialize(seed)
    assert not any(folder.exists() for folder in roots)

    run = state.state_dir(path) / ("b" * 32)
    state.write_state(run.parent, {"runId": run.name, "configPath": str(path)})
    run.mkdir()
    calls = []
    monkeypatch.setattr(providers, "run_service", lambda kind, args: calls.append(args))
    for item in (first, second):
        assert runtime.is_builtin(path, item)
        child = run / f"{item['id']}.config.json"
        state.write_json(child, config.mcp_config(item, validate_files=True))
        assert cli._private_role([
            "_mcp", "--service-id", item["id"], "--type", "materials", "--run-directory", str(run),
            "--builtin-materials",
        ]) == 0
        args = calls.pop()
        source = Path(args[args.index("--materials-database") + 1])
        assert source.samefile(database)
        assert load_server_config(child, database=source).materials.database == source
        with pytest.raises(ValueError, match="Materials root"):
            load_server_config(child)
    custom = {**first, "settings": {**first["settings"], "root": "custom"}}
    assert not runtime.is_builtin(path, custom)
    with pytest.raises(ValueError, match="Missing materials.root"):
        config.mcp_config(custom, validate_files=True)
    (path.parent / "custom").mkdir()
    assert config.mcp_config(custom, validate_files=True)["materials"]["root"] == str(path.parent / "custom")


def test_update_descriptions_distinguish_package_limits_from_delta_eligibility():
    packages = read_json(ROOT / "scripts/update.schema.json")["properties"]["packages"]["properties"]
    limit = update_delta.LIMIT
    assert update_delta.fits(limit, limit, 1)
    assert not update_delta.fits(limit + 1, limit, 1)
    assert not update_delta.fits(limit, limit + 1, 1)
    for platform in packages.values():
        fields = platform["properties"]
        delta = fields["delta"]["properties"]
        for size in (fields["size"], delta["baseSize"]):
            assert size["maximum"] == update_package.MAX_SIZE > limit
            effect = size["description"].split("影响：")[1]
            assert f"{limit // 1024**2} MiB" in effect and "完整包" in effect
        maximum = delta["size"]["maximum"]
        assert update_delta.fits(limit, limit, maximum)
        assert not update_delta.fits(limit, limit, maximum + 1)
