from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vastarmorai_mcp_runtime.paths import home_environment, home_lease
from vastarmorai_mcp_websearch.config import installation_key_file
from vastarmorai_service_manager import installation, state
from vastarmorai_service_manager.admin_settings import AdminSettings, RevisionConflict
from vastarmorai_service_manager.config import load_config, read_json
from vastarmorai_service_manager.deployment_paths import CONFIGURATION_VERSION

PROJECT = Path(__file__).resolve().parents[1]
_version_prefix, _patch = installation.__version__.rsplit(".", 1)
NEXT_VERSION = f"{_version_prefix}.{int(_patch) + 1}"


def sandbox(tmp_path, monkeypatch):
    # The synthetic one-document distribution has its own retirement policy.
    monkeypatch.setattr(installation, "RETIRED_MATERIALS", ())
    monkeypatch.setattr(installation, "RETIREMENT_SHA256", "")
    executable = tmp_path / "程序 目录" / "vastarmorai-gui"
    templates = executable.parent / "defaults"
    (templates / "configure").mkdir(parents=True)
    for filename in ("vastarmorai.json", "vastarmorai.schema.json", "configure/SmartXH.ini",
                     "configure/embeddinggemma-2.ini", "configure/websearch-references.json"):
        shutil.copyfile(PROJECT / filename, templates / filename)
    material = templates / "src/vastarmorai-materials/index.md"
    material.parent.mkdir(parents=True)
    material.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "_MEIPASS", str(templates), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    monkeypatch.delenv("VASTARMORAI_HOME", raising=False)
    return installation.paths()


@pytest.fixture
def user(tmp_path, monkeypatch):
    return sandbox(tmp_path, monkeypatch)


def _registered_profile(user, default):
    """Simulate enrollment without assigning ownership of an existing profile file."""
    marker = user.config / "layout.json"
    layout = read_json(marker)
    primary, secondary = "a" * 24, "b" * 24
    path = user.config / "profiles" / secondary / "vastarmorai.json"
    state.write_json(path, read_json(default))
    origin = {"directory": str(user.home.parent / "legacy")}
    layout.update(defaultProfile=primary, importedFrom=origin, sharedFiles=[], profiles={
        identifier: {
            "source": origin, "config": str(config), "data": str(state.data_dir(config)),
            "runtime": str(state.state_dir(config)), "files": [],
        }
        for identifier, config in ((primary, default), (secondary, path))
    })
    state.write_json(marker, layout)
    return path


def _assert_layout(user, home):
    assert user.home == home
    for name in ("config", "data", "state", "cache"):
        assert getattr(user, name) == home / name


@pytest.mark.parametrize("name", ["llamaServer", "embeddingServer"])
def test_retired_scan_paths_are_rejected_without_rewriting_any_profile(user, monkeypatch, name):
    from vastarmorai_service_manager import maintenance_data

    path = installation.initialize()
    old = read_json(path)
    old[name]["modelsDirectory"] = str(user.data / "src/vastarmorai-materials")
    state.write_json(path, old)
    second = _registered_profile(user, path)
    before = {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()}
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    with pytest.raises(ValueError, match="additionalProperties"):
        load_config(path, validate_files=False)
    with pytest.raises(ValueError, match="additionalProperties"):
        installation.initialize()
    with pytest.raises(ValueError, match="additionalProperties"):
        installation.prepare_config(second)
    with home_lease(exclusive=True), pytest.raises(RuntimeError):
        maintenance_data.purge()
    assert {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("legacy", [None, "before", "after"])
def test_interrupted_edit_only_resumes_with_matching_configuration_versions(user, monkeypatch, legacy):
    from vastarmorai_service_manager.admin_settings import _digest

    path = installation.initialize()
    before = read_json(path)
    after = {**before, "publicUrl": "https://new.example.org/"}
    if legacy == "before":
        before["configurationVersion"] = 5
        state.write_json(path, before)
    elif legacy == "after":
        after["configurationVersion"] = 5
    store = AdminSettings(path)
    state.write_json(store.pending, {
        "configPath": str(path), "before": _digest(before), "after": after,
        "keysDigest": _digest(store._secrets()),
    })
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    if legacy:
        original = {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()}
        for operation in (installation.initialize, store.recover_pending):
            with pytest.raises(ValueError, match="configurationVersion"):
                operation()
            assert {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()} == original
        return
    installation.initialize()
    assert not store.pending.exists()
    assert read_json(path) == after


def test_new_install_and_concurrent_initialization(user, tmp_path, monkeypatch):
    _assert_layout(user, tmp_path / ("local" if os.name == "nt" else "data") / "vastarmorai")
    assert not user.home.exists()
    before = list(state.application_root().rglob("*"))
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda _: installation.initialize(), range(3)))
    path = user.config / "vastarmorai.json"
    assert results == [path] * 3
    assert path == state.default_config_path()
    assert list(state.application_root().rglob("*")) == before
    assert state.state_dir(path).parent == state.io_directory(user.state)
    assert state.data_dir(path).parent == state.io_directory(user.data)
    assert state.data_dir(path).name == state.state_dir(path).name
    assert len(state.data_dir(path).name) == 24
    assert "directory" not in read_json(path)["logging"]
    assert load_config(path, validate_files=False).log_dir == user.state / "logs"
    assert Path(read_json(path)["mcpServers"][0]["settings"]["root"]) == user.data / "src/vastarmorai-materials"
    assert read_json(path)["configurationVersion"] == CONFIGURATION_VERSION
    layout = read_json(user.config / "layout.json")
    assert layout["formats"]["configurationVersion"] == CONFIGURATION_VERSION
    for section in ("llamaServer", "embeddingServer"):
        preset = Path(read_json(path)[section]["modelsPreset"])
        assert (user.config / preset).read_bytes() == (installation.default_root() / preset).read_bytes()
        assert "config/" + preset.as_posix() in layout["managedFiles"]
    assert (user.data / "src/vastarmorai-materials/index.md").is_file()
    assert user.cache.is_dir()
    assert installation_key_file() == user.config / "vastarmorai-secrets.json"
    assert read_json(installation_key_file()) == {"keys": {}}
    records = read_json(user.config / "managed-configs.json")["profiles"]
    assert len(records) == 1
    assert records[0]["logs"] == str(state.io_directory(user.state / "logs"))
    override = tmp_path / "service state"
    monkeypatch.setenv("VASTARMORAI_STATE_DIR", str(override))
    assert installation.initialize() == path
    assert state.data_dir(path).parent == state.io_directory(user.data)
    assert state.state_dir(path).parent == state.io_directory(user.state)
    assert not override.exists()


def test_source_and_installed_build_share_home_and_rebase_source_models(user, monkeypatch):
    root = installation.default_root()
    source = root / "vastarmorai.json"
    original = source.read_bytes()
    with monkeypatch.context() as patch:
        patch.delattr(sys, "frozen")
        patch.setattr(state, "application_root", lambda: root)
        config = installation.initialize()
        assert config == state.default_config_path() == user.config / "vastarmorai.json"
        assert installation_key_file() == user.config / "vastarmorai-secrets.json"
        data, runtime = state.data_dir(config), state.state_dir(config)
        raw = read_json(config)
        for key in ("installDirectory", "modelsRoot"):
            assert Path(raw["llamaServer"][key]) == (root / read_json(source)["llamaServer"][key]).resolve()
        raw["admin"]["port"] = 4234
        state.write_json(config, raw)
    assert installation.initialize() == config
    assert state.data_dir(config) == data and state.state_dir(config) == runtime
    assert read_json(config) == raw and source.read_bytes() == original


def test_relative_platform_values_and_empty_home_use_defaults(user, tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", "")
    monkeypatch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", "relative")
    for key in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", "relative")
    base = tmp_path / ("AppData/Local" if os.name == "nt" else ".local/share")
    _assert_layout(installation.paths(), base / "vastarmorai")
    assert not base.exists()


def test_custom_home_isolates_data_keys_and_settings(user, tmp_path, monkeypatch):
    first = installation.initialize()
    keys = {"keys": {"brave": "first"}}
    state.write_json(installation_key_file(), keys)
    state.write_json(state.data_dir(first) / "sentinel.json", {"first": True})
    target = tmp_path / "自定义 目录"
    with monkeypatch.context() as patch:
        patch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(tmp_path))
        patch.setenv("VASTARMORAI_HOME", "~/自定义 目录")
        second = installation.paths()
        _assert_layout(second, target)
        env = {"OTHER": "value"}
        assert home_environment(env) == {"OTHER": "value", "VASTARMORAI_HOME": str(target)}
        assert env == {"OTHER": "value"}
        assert not target.exists()
        path = installation.initialize()
        assert path == target / "config/vastarmorai.json"
        assert state.data_dir(path).parent == state.io_directory(second.data)
        assert state.state_dir(path).parent == state.io_directory(second.state)
        assert not (state.data_dir(path) / "sentinel.json").exists()
        assert AdminSettings(path).pending == state.io_directory(second.config / ".settings/pending.json")
        assert read_json(installation_key_file()) == {"keys": {}}
        with pytest.raises(ValueError):
            installation.prepare_config(first)
    assert installation.initialize() == first
    assert read_json(installation_key_file()) == keys
    assert (state.data_dir(first) / "sentinel.json").exists()


def test_long_home_supports_configuration_and_data_files(user, tmp_path, monkeypatch):
    with TemporaryDirectory(dir=state.io_directory(tmp_path)) as directory:
        root = Path(directory) / ("a" * 128) / ("b" * 128)
        assert len(str(root)) > 260
        monkeypatch.setenv("VASTARMORAI_HOME", str(root))
        config = installation.initialize()
        assert state.io_directory(config) == state.io_directory(root / "config/vastarmorai.json")
        if os.name == "nt":
            plain = tmp_path / Path(directory).name / ("a" * 128) / ("b" * 128)
            monkeypatch.setenv("VASTARMORAI_HOME", str(plain))
            assert installation.initialize() == config
            assert state.require_managed_config(plain / "config/vastarmorai.json") == config
        record = state.data_dir(config) / "test.json"
        state.write_json(record, {"saved": True})
        assert read_json(record) == {"saved": True}
        assert not user.home.exists()


def test_invalid_home_and_overlapping_templates_never_fall_back(user, tmp_path, monkeypatch):
    file = tmp_path / "file"
    file.write_bytes(b"untouched")
    root = installation.default_root()
    for invalid in ("relative", "C:relative", tmp_path.anchor, str(file)):
        monkeypatch.setenv("VASTARMORAI_HOME", invalid)
        with pytest.raises(ValueError):
            installation.paths()
    for invalid in (root, root / "configure/home", root / "src/vastarmorai-materials/home"):
        monkeypatch.setenv("VASTARMORAI_HOME", str(invalid))
        with pytest.raises(ValueError):
            installation.initialize()
    assert not user.home.exists()
    assert file.read_bytes() == b"untouched"
    assert not (root / "configure/home").exists()
    assert not (root / "src/vastarmorai-materials/home").exists()


def test_unwritable_home_does_not_fall_back(user, tmp_path, monkeypatch):
    target = tmp_path / "read only"
    monkeypatch.setenv("VASTARMORAI_HOME", str(target))
    original = os.open

    def deny_lock(file, *args, **kwargs):
        if Path(file) == target / ".home.lock":
            raise PermissionError("denied")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_lock)
    with pytest.raises(PermissionError, match="denied"):
        installation.initialize()
    assert not user.home.exists()
    assert not (target / "config").exists()


def test_home_lock_shared_exclusive_and_hardlink_protection(user, tmp_path):
    lock = user.home / ".home.lock"
    with home_lease(), home_lease():
        initial = lock.stat()
        with pytest.raises(RuntimeError), home_lease(exclusive=True):
            pytest.fail("exclusive cleanup permitted with active readers")
        with home_lease(tmp_path / "other", exclusive=True):
            assert os.path.samestat(lock.stat(), initial)
    with home_lease(exclusive=True):
        with pytest.raises(RuntimeError):
            installation.initialize()
        assert not user.config.exists()
    assert os.path.samestat(lock.stat(), initial)
    (tmp_path / "alias").hardlink_to(lock)
    with pytest.raises(ValueError):
        installation.initialize()


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX symlink creation")
def test_link_in_managed_paths_never_writes_outside_home(user, tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    user.home.mkdir(parents=True)
    for link in (user.config, user.state, user.data, user.cache, user.home / ".home.lock"):
        link.symlink_to(target, target_is_directory=True)
        with pytest.raises(ValueError, match="链接"):
            installation.initialize()
        link.unlink()
    assert not list(target.iterdir())


def test_linked_database_and_keys_never_open_foreign_files(user, tmp_path):
    config = installation.initialize()
    foreign = tmp_path / "unrelated"
    foreign.write_bytes(b"private")
    for path in (state.data_dir(config) / "sessions.sqlite3", installation_key_file()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        path.hardlink_to(foreign)
        with pytest.raises(ValueError, match="链接|独立"):
            installation.prepare_config(config)
        assert foreign.read_bytes() == b"private"
        path.unlink()


def test_upgrade_refreshes_only_unmodified_resources(user, monkeypatch):
    config = installation.initialize()
    editor = AdminSettings(config)
    raw, revision = editor.launch_snapshot()
    editor.save_paths(revision, {"modelsRoot": "我的模型"})
    with pytest.raises(RevisionConflict):
        editor.save_paths(revision, {"modelsRoot": "stale"})
    assert editor.launch_snapshot()[0]["llamaServer"]["modelsRoot"] == "我的模型"
    with pytest.raises(ValueError):
        editor.save_paths(editor.launch_snapshot()[1], {"arguments": "overridden"})
    state.write_json(installation_key_file(), {"keys": {"tavily": "example"}})
    original = config.read_bytes()
    preset = user.config / "configure/SmartXH.ini"
    preset.write_bytes(b"operator")
    refs = user.config / "configure/websearch-references.json"
    refs.unlink()
    defaults = installation.default_root()
    for file in ("configure/SmartXH.ini", "src/vastarmorai-materials/index.md", "configure/extra.ini"):
        (defaults / file).write_bytes(b"changed")
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    assert installation.initialize() == config
    assert config.read_bytes() == original
    assert preset.read_bytes() == b"operator"
    assert not refs.exists()
    assert (user.config / "configure/extra.ini").read_bytes() == b"changed"
    assert (user.data / "src/vastarmorai-materials/index.md").read_bytes() == b"changed"
    assert read_json(installation_key_file())["keys"]["tavily"] == "example"
    assert read_json(user.config / "layout.json")["applicationVersion"] == NEXT_VERSION


def test_nested_distribution_presets_are_updated_and_removed_only_when_owned(user, monkeypatch):
    from vastarmorai_service_manager import maintenance_data

    root = installation.default_root()
    template = root / "vastarmorai.json"
    raw = read_json(template)
    presets = []
    for name in ("llamaServer", "embeddingServer"):
        source = Path(raw[name]["modelsPreset"])
        nested = Path("configure/团队") / source.name
        (root / nested).parent.mkdir(exist_ok=True)
        (root / source).rename(root / nested)
        raw[name]["modelsPreset"] = nested.as_posix()
        presets.append(nested)
    state.write_json(template, raw)
    # An existing copy, even byte-identical to this release, belongs to the user.
    existing, installed = presets
    (user.config / existing).parent.mkdir(parents=True)
    shutil.copyfile(root / existing, user.config / existing)
    original = (user.config / existing).read_bytes()
    installation.initialize()
    marker = read_json(user.config / "layout.json")
    record, = read_json(user.config / "managed-configs.json")["profiles"]
    assert "config/" + existing.as_posix() not in marker["managedFiles"]
    assert str(user.config / existing) in record["protectedPaths"]
    assert "config/" + installed.as_posix() in marker["managedFiles"]
    assert str(user.config / installed) not in record["protectedPaths"]
    for preset in presets:
        (root / preset).write_bytes(b"updated")
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    monkeypatch.setattr(maintenance_data, "__version__", NEXT_VERSION)
    installation.initialize()
    assert (user.config / existing).read_bytes() == original
    assert (user.config / installed).read_bytes() == b"updated"
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert (user.config / existing).read_bytes() == original
    assert not (user.config / installed).exists()


@pytest.mark.parametrize("historical", [True, False])
def test_model_paths_and_disabled_embedding_preset_survive_refresh_and_purge(user, monkeypatch, historical):
    from vastarmorai_service_manager import maintenance_data

    defaults = installation.default_root()
    (defaults / "src/data").mkdir()
    (defaults / "src/data/custom.ini").write_bytes(b"model preset")
    config = installation.initialize()
    models = user.data / "src/vastarmorai-materials"
    preset = user.data / "src/data/custom.ini"
    original = read_json(config)
    raw = read_json(config)
    raw["materialsSync"]["hybrid"] = False
    raw["llamaServer"]["modelsRoot"] = str(models)
    raw["embeddingServer"]["modelsPreset"] = "../data/src/data/custom.ini"
    state.write_json(config, raw)
    if historical:
        installation.prepare_config(config)
        record, = read_json(user.config / "managed-configs.json")["profiles"]
        assert {str(models), str(preset)} <= set(record["protectedPaths"])
        state.write_json(config, original)
    (defaults / "src/data/custom.ini").write_bytes(b"new preset")
    (defaults / "src/vastarmorai-materials/index.md").write_bytes(b"new material")
    (defaults / "src/vastarmorai-materials/new.md").write_bytes(b"new entry")
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    monkeypatch.setattr(maintenance_data, "__version__", NEXT_VERSION)
    installation.initialize()
    assert not (models / "new.md").exists()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert not config.exists()
    assert (models / "index.md").read_bytes() == b"original"
    assert preset.read_bytes() == b"model preset"


@pytest.mark.parametrize("change", ["legacy", "protected"])
def test_interrupted_upgrade_rechecks_configuration_before_replay(user, monkeypatch, change):
    config = installation.initialize()
    preset = user.config / "configure/embeddinggemma-2.ini"
    original = preset.read_bytes()
    (installation.default_root() / "configure/embeddinggemma-2.ini").write_bytes(b"update")
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    replace = os.replace

    def interrupt(source, destination):
        if Path(destination) == state.io_directory(preset):
            raise OSError("interrupted")
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            installation.initialize()
    journal = user.config / "layout-pending.json"
    assert read_json(journal)["ready"]
    raw = read_json(config)
    if change == "legacy":
        raw["configurationVersion"] = 5
    else:
        raw["llamaServer"]["modelsRoot"] = str(preset.parent)
    state.write_json(config, raw)
    before = {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()}
    with pytest.raises(ValueError, match="configurationVersion|受保护"):
        installation.initialize()
    assert {file: file.read_bytes() for file in user.home.rglob("*") if file.is_file()} == before
    assert preset.read_bytes() == original
    shutil.copyfile(installation.default_root() / "vastarmorai.json", config)
    installation.initialize()
    assert preset.read_bytes() == b"update" and not journal.exists()
    assert not list(user.home.rglob("*.tmp"))


RETIRED = "Products/旧资料.md"
RETIRED_KEY = installation.MATERIALS + RETIRED


def test_shipping_retirement_list_matches_distribution():
    sources = installation.templates(installation.paths())
    assert installation._retirement_keys(sources) == [
        installation.MATERIALS + name for name in installation.RETIRED_MATERIALS
    ]


@pytest.fixture
def retirement_case(monkeypatch):
    with TemporaryDirectory(prefix="vai-retire-") as directory:
        user = sandbox(Path(directory), monkeypatch)
        root = installation.default_root() / "src/vastarmorai-materials"
        old = root / RETIRED
        old.parent.mkdir()
        old.write_bytes(b"previous")
        installation.initialize()
        old.rename(root / "Products/new.md")
        monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
        monkeypatch.setattr(installation, "RETIRED_MATERIALS", (RETIRED,))
        monkeypatch.setattr(installation, "RETIREMENT_SHA256",
                            installation.retirement_digest(installation.templates(user)))
        yield user, user.data / "src/vastarmorai-materials" / RETIRED


@pytest.mark.parametrize("missing", [False, True])
def test_retire_owned_markdown_and_reintroduce_same_name(retirement_case, monkeypatch, missing):
    user, retirement = retirement_case
    if missing:
        retirement.unlink()
    installation.initialize()
    marker = read_json(user.config / "layout.json")
    assert not retirement.exists()
    assert retirement.with_name("new.md").read_bytes() == b"previous"
    assert RETIRED_KEY not in marker["templates"] and RETIRED_KEY not in marker["managedFiles"]
    assert "retirementConflicts" not in marker

    (installation.default_root() / "src/vastarmorai-materials" / RETIRED).write_bytes(b"new edition")
    monkeypatch.setattr(installation, "RETIRED_MATERIALS", ())
    monkeypatch.setattr(installation, "RETIREMENT_SHA256", "")
    monkeypatch.setattr(installation, "__version__", f"{_version_prefix}.{int(_patch) + 2}")
    installation.initialize()
    assert retirement.read_bytes() == b"new edition"
    marker = read_json(user.config / "layout.json")
    assert marker["templates"][RETIRED_KEY] == installation.digest(retirement)
    assert RETIRED_KEY in marker["managedFiles"]


@pytest.mark.parametrize("condition", ["edited", "unowned", "no_digest", "imported", "custom", "historical", "link"])
def test_retirement_preserves_conflicts_and_reports_relative_path(retirement_case, condition, caplog):
    user, retirement = retirement_case
    config = user.config / "vastarmorai.json"
    path = user.config / "layout.json"
    if condition == "edited":
        retirement.write_bytes(b"custom")
    elif condition in {"unowned", "no_digest", "imported"}:
        if condition == "imported":
            _registered_profile(user, config)
        marker = read_json(path)
        if condition == "imported":
            marker["sharedFiles"].append(RETIRED_KEY)
        elif condition == "unowned":
            marker["managedFiles"].remove(RETIRED_KEY)
        else:
            del marker["templates"][RETIRED_KEY]
        state.write_json(path, marker)
    elif condition == "custom":
        custom = _registered_profile(user, config)
        raw = read_json(custom)
        raw["mcpServers"][0]["settings"]["root"] = str(retirement.parent)
        state.write_json(custom, raw)
    elif condition == "historical":
        catalog = user.config / "managed-configs.json"
        raw = read_json(catalog)
        raw["profiles"][0]["protectedPaths"].append(str(retirement.parent))
        state.write_json(catalog, raw)
    else:
        retirement.with_name("independent.md").hardlink_to(retirement)
    original = retirement.read_bytes()
    installation.initialize()
    assert retirement.read_bytes() == original
    assert RETIRED_KEY in caplog.text
    assert read_json(path)["retirementConflicts"] == [RETIRED_KEY]


@pytest.mark.parametrize("names", [
    ("Products/../index.md",), ("Products/C:outside.md",), ("Products//old.md",),
    ("Products/old.xlsx",), ("_maintenance/README.md",), ("/Products/old.md",),
    ("Products/new.md",), ("Products/NEW.md",), (RETIRED, RETIRED), (False,),
])
def test_invalid_retirement_rejects_whole_list(retirement_case, monkeypatch, names):
    user, retirement = retirement_case
    monkeypatch.setattr(installation, "RETIRED_MATERIALS", names)
    with pytest.raises(ValueError, match="退役路径"):
        installation.initialize()
    assert retirement.read_bytes() == b"previous"
    assert not (user.config / "layout-pending.json").exists()


@pytest.mark.parametrize("damage", ["missing", "changed", "list", "unlisted"])
def test_retirement_requires_complete_distribution_and_explicit_instruction(retirement_case, monkeypatch, damage):
    user, retirement = retirement_case
    replacement = installation.default_root() / "src/vastarmorai-materials/Products/new.md"
    if damage == "unlisted":
        monkeypatch.setattr(installation, "RETIRED_MATERIALS", ())
        monkeypatch.setattr(installation, "RETIREMENT_SHA256", "")
        installation.initialize()
    else:
        if damage == "missing":
            replacement.unlink()
        elif damage == "changed":
            replacement.write_bytes(b"damaged")
        else:
            monkeypatch.setattr(installation, "RETIRED_MATERIALS", (RETIRED, "Products/unexpected.md"))
        with pytest.raises(ValueError, match="不完整"):
            installation.initialize()
        assert read_json(user.config / "layout.json")["applicationVersion"] != NEXT_VERSION
    assert retirement.read_bytes() == b"previous"
    assert not (user.config / "layout-pending.json").exists()


@pytest.mark.parametrize("interruption", ["before_delete", "before_marker"])
def test_retirement_replays_journal_and_never_overwrites_intervening_edit(retirement_case, monkeypatch, interruption):
    user, retirement = retirement_case
    unlink, replace = Path.unlink, os.replace
    journal = user.config / "layout-pending.json"
    marker = user.config / "layout.json"

    def interrupt_unlink(path, **kwargs):
        if path == state.io_directory(retirement):
            raise OSError("interrupted")
        return unlink(path, **kwargs)

    def interrupt_replace(source, target):
        if Path(target) == state.io_directory(marker):
            raise OSError("interrupted")
        return replace(source, target)

    with monkeypatch.context() as patch:
        if interruption == "before_delete":
            patch.setattr(Path, "unlink", interrupt_unlink)
        else:
            patch.setattr(os, "replace", interrupt_replace)
        with pytest.raises(OSError, match="interrupted"):
            installation.initialize()
    assert read_json(journal)["ready"] is True
    if interruption == "before_delete":
        retirement.write_bytes(b"operator")
        with pytest.raises(ValueError, match="文件内容已改变"):
            installation.initialize()
        assert retirement.read_bytes() == b"operator"
        retirement.write_bytes(b"previous")
    else:
        assert not retirement.exists()
    installation.initialize()
    assert not retirement.exists() and not journal.exists()
    assert not list(user.home.rglob("*.tmp"))
    assert RETIRED_KEY not in read_json(marker)["templates"]


def test_damaged_or_future_layout_refuses_writes(user):
    config = installation.initialize()
    original = config.read_bytes()
    marker = user.config / "layout.json"
    state.write_json(marker, {**read_json(marker), "layoutVersion": 2})
    with pytest.raises(ValueError, match="版本不兼容"):
        installation.initialize()
    assert config.read_bytes() == original


def test_no_first_run_overwrite_and_no_staged_files_on_disk_error(user, monkeypatch):
    path = state.default_config_path()
    state.write_json(path, {"operator": True})
    with pytest.raises(ValueError, match="缺少布局记录"):
        installation.initialize()
    assert read_json(path) == {"operator": True}
    path.unlink()

    def fail(*_):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfileobj", fail)
        with pytest.raises(OSError, match="disk full"):
            installation.initialize()
    assert not list(user.config.rglob("*.tmp"))
    assert not (user.config / "layout-pending.json").exists()
    assert not path.exists()
    assert installation.initialize() == path


def test_invalid_individual_key_is_repairable_but_corrupt_file_blocks_startup(user):
    config = installation.initialize()
    raw = read_json(config)
    service = next(item for item in raw["mcpServers"] if item["type"] == "websearch")
    service["settings"]["provider"] = "deepseek"
    state.write_json(config, raw)
    secrets = installation_key_file()
    keys = {"keys": {"brave": "some-key", "deepseek": "invalid key"}}
    state.write_json(secrets, keys)
    installation.prepare_config(config)
    load_config(config, validate_files=False)
    assert read_json(secrets) == keys
    for invalid in (b"{", b'{"keys":[]}', b'{}'):
        secrets.write_bytes(invalid)
        with pytest.raises(ValueError):
            installation.prepare_config(config)
        assert secrets.read_bytes() == invalid
    state.write_json(secrets, {"keys": {}})
    assert installation.initialize() == config


def test_unregistered_configs_are_rejected_without_edits_or_recovery(user, tmp_path):
    default = installation.initialize()
    pending = user.config / ".settings/pending.json"
    state.write_json(pending, {"unrelated": True})
    with pytest.raises(ValueError):
        installation.require_managed_config(tmp_path / "external.json")
    assert installation.require_managed_config(default) == default
    assert read_json(pending) == {"unrelated": True}
    pending.unlink()
    original = default.read_bytes()
    for config in (tmp_path / "external.json", user.config / "other.json",
                   user.config / "profiles" / ("c" * 24) / "vastarmorai.json"):
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_bytes(original)
        with pytest.raises(ValueError):
            installation.prepare_config(config)
        with pytest.raises(ValueError):
            AdminSettings(config).launch_snapshot()
        assert config.read_bytes() == original
    assert read_json(user.config / "layout.json")["profiles"] == {}


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX symlink creation")
def test_managed_profile_rejects_redirect_to_external_config(user, tmp_path):
    custom = _registered_profile(user, installation.initialize())
    external = custom.rename(tmp_path / "external.json")
    original = external.read_bytes()
    custom.symlink_to(external)
    with pytest.raises(ValueError):
        installation.require_managed_config(custom)
    with pytest.raises(ValueError):
        installation.prepare_config(custom)
    assert external.read_bytes() == original


def test_runtime_directory_setting_cannot_redirect_logs(user, tmp_path):
    config = installation.initialize()
    raw = read_json(config)
    external = tmp_path / "logs"
    raw["logging"]["directory"] = str(external)
    state.write_json(config, raw)
    with pytest.raises(ValueError):
        load_config(config, validate_files=False)
    assert not external.exists()
    assert read_json(config) == raw


def test_shared_settings_lock_is_anchored_to_config(user, tmp_path, monkeypatch):
    config = installation.initialize()
    first = AdminSettings(config)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "elsewhere"))
    second = AdminSettings(_registered_profile(user, config))
    assert second.pending == first.pending == state.io_directory(user.config / ".settings/pending.json")
    assert second.secrets_path == first.secrets_path == user.config / "vastarmorai-secrets.json"


def test_registered_configuration_works_with_broken_default_and_rejects_damaged_own_data(user):
    default = installation.initialize()
    custom = _registered_profile(user, default)
    state.write_json(default, {"configurationVersion": 999})
    foreign = state.data_dir(default) / "sessions.sqlite3"
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_bytes(b"damaged")
    installation.prepare_config(custom)
    assert read_json(default) == {"configurationVersion": 999}
    assert foreign.read_bytes() == b"damaged"
    assert read_json(installation_key_file()) == {"keys": {}}
    state.write_json(state.data_dir(custom) / "admin-auth.json", {"algorithm": "unknown"})
    with pytest.raises(ValueError, match="凭据"):
        installation.prepare_config(custom)
    assert not (user.config / "layout-pending.json").exists()


def test_registration_excludes_unmanaged_sentinels_and_rejects_external_first(user, tmp_path):
    custom = tmp_path / "first.json"
    shutil.copyfile(PROJECT / "vastarmorai.json", custom)
    config = state.default_config_path()
    data = state.data_dir(config)
    runtime = state.state_dir(config)
    state.write_json(data / "unrelated.json", {})
    state.write_json(runtime / "last-run.json", {"unrelated": True})
    state.write_json(user.state / "logs/external", {})
    state.write_json(user.config / "keep-me.json", {})
    with pytest.raises(ValueError):
        installation.prepare_config(custom)
    assert not (user.config / "layout.json").exists()
    assert not state.default_config_path().exists()
    assert installation.initialize() == state.default_config_path()
    manifest = read_json(user.config / "layout.json")
    assert "config/keep-me.json" not in manifest["managedFiles"]
    assert "config/managed-configs.json" in manifest["managedFiles"]
    records = read_json(user.config / "managed-configs.json")["profiles"]
    assert {r["config"] for r in records} == {str(config)}
    assert records[0]["preexisting"] == {
        "data": ["unrelated.json"], "runtime": ["last-run.json"], "logs": ["external"],
    }


@pytest.mark.parametrize("condition", ["missing", "damaged", "external", "unregistered", "logs"])
def test_uninstall_rejects_unsafe_profile_before_removing_any_file(user, tmp_path, condition):
    from vastarmorai_service_manager import maintenance_data

    path = installation.initialize()
    custom = _registered_profile(user, path)
    installation.prepare_config(custom)
    if condition == "missing":
        custom.unlink()
    elif condition == "damaged":
        custom.write_bytes(b"{")
    else:
        catalog = user.config / "managed-configs.json"
        document = read_json(catalog)
        entry = document["profiles"][1]
        if condition == "logs":
            entry["logs"] = str(tmp_path / "elsewhere")
        else:
            foreign = tmp_path / "external.json" if condition == "external" else user.config / "unregistered.json"
            shutil.copyfile(custom, foreign)
            entry["config"] = str(foreign)
        state.write_json(catalog, document)

    def snapshot():
        return {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}

    before = snapshot()
    with home_lease(exclusive=True), pytest.raises(RuntimeError):
        maintenance_data.purge()
    assert snapshot() == before


def test_uninstall_inventory_preserves_unrelated_and_existing_profile_files(user, tmp_path, monkeypatch):
    from vastarmorai_service_manager import maintenance_data

    with monkeypatch.context() as patch:
        patch.setenv("VASTARMORAI_HOME", str(tmp_path / "another account"))
        second = installation.initialize()
        original_second = second.read_bytes()
    path = state.default_config_path()
    existing = state.state_dir(path) / "last-run.json"
    state.write_json(existing, {"private": True})
    other = user.data / "src/vastarmorai-materials/keep.txt"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"personal")
    state.write_json(user.config / "unrelated.json", {})
    installation.initialize()
    generated = state.data_dir(path) / "admin-auth.json"
    state.write_json(generated, {"created": True})
    custom = _registered_profile(user, path)
    raw = read_json(path)
    # A stopped profile may reference a path inside a usually managed subtree.
    raw["llamaServer"]["modelsRoot"] = str(user.config / "configure")
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    before = custom.read_bytes()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert second.read_bytes() == original_second
    assert existing.exists() and other.read_bytes() == b"personal"
    assert (user.config / "unrelated.json").exists()
    assert custom.read_bytes() == before
    assert (user.config / "configure/SmartXH.ini").exists()
    assert not (user.data / "src/vastarmorai-materials/index.md").exists()
    assert not path.exists() and not generated.exists()
    preset = user.config / "configure/SmartXH.ini"
    original = preset.read_bytes()
    assert installation.initialize() == path
    assert "config/configure/SmartXH.ini" not in read_json(user.config / "layout.json")["managedFiles"]
    (installation.default_root() / "configure/SmartXH.ini").write_bytes(b"new template")
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    monkeypatch.setattr(maintenance_data, "__version__", NEXT_VERSION)
    installation.initialize()
    assert preset.read_bytes() == original
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert preset.read_bytes() == original


def test_registration_protects_historical_external_resources_before_config_loss(user):
    custom = _registered_profile(user, installation.initialize())
    raw = read_json(custom)
    llama = raw["llamaServer"]
    llama.update(installDirectory="../llama", modelsRoot="../models")
    raw["mcpServers"][0]["settings"]["root"] = "../external-materials"
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    catalog = user.config / "managed-configs.json"
    initial = read_json(catalog)
    record = initial["profiles"][1]
    assert set(record["protectedPaths"]) == {
        str(custom.parent.parent / folder) for folder in ("llama", "models", "external-materials")
    } | {str(custom.parent / raw[key]["modelsPreset"]) for key in ("llamaServer", "embeddingServer")}
    assert str(user.data / "src/vastarmorai-materials") not in initial["profiles"][0]["protectedPaths"]

    llama["modelsRoot"] = str(user.data / "src/vastarmorai-materials")
    state.write_json(custom, raw)
    installation.prepare_config(custom)
    second = read_json(catalog)
    assert len(second["profiles"]) == 2
    assert set(record["protectedPaths"]) | {llama["modelsRoot"]} == set(second["profiles"][1]["protectedPaths"])
    installation.prepare_config(custom)
    assert read_json(catalog) == second


def _materials_database(config):
    from vastarmorai_service_manager.materials_sync.repository import Repository

    seed = installation.default_root() / "src/vastarmorai-materials"
    (seed / "Products").mkdir()
    (seed / "Products/index.md").write_text(
        '+++\nsection = "Products"\nsource_url = "https://example.org/"\n+++\n\n# Product\n', encoding="utf-8"
    )
    path = state.data_dir(config) / "materials.sqlite3"
    Repository(path).initialize(seed)
    return path


def test_existing_material_database_removes_dependency_on_the_installed_directory_only(user):
    path = installation.initialize()
    launcher = load_config(path, validate_files=False)
    service = launcher.raw["mcpServers"][0]
    shutil.rmtree(user.data / "src/vastarmorai-materials")
    with pytest.raises(ValueError, match="materials.root"):
        launcher.mcp_config(service, validate_files=True)
    _materials_database(path)
    assert launcher.mcp_config(service, validate_files=True)["materials"] == service["settings"]
    store = AdminSettings(path)
    snapshot = store.snapshot()
    assert store.apply(service["id"], snapshot["revision"], service["settings"]) == []
    service["settings"]["root"] = "./missing-custom-materials"
    with pytest.raises(ValueError, match="materials.root"):
        launcher.mcp_config(service, validate_files=True)
    with pytest.raises(ValueError, match="materials.root"):
        store.apply(service["id"], snapshot["revision"], service["settings"])


@pytest.mark.parametrize("kind", ["owned", "legacy", "replaced", "journal", "migrated", "converting"])
def test_uninstall_removes_only_materials_created_after_enrollment(user, kind):
    from vastarmorai_service_manager import maintenance_data

    path = installation.initialize()
    db = _materials_database(path)
    marker = db.with_suffix(".registration.json")
    uid = read_json(marker)["uuid"]
    cache = user.cache / db.parent.name
    review = cache / f"materials-reviews-{uid}.json"
    queue = cache / f"materials-wechat-{uid}.json"
    unclaimed = cache / "materials-reviews-other.json"
    state.write_json(review, {"cache": "materials-reviews", "uuid": uid})
    state.write_json(queue, {"cache": "materials-wechat", "uuid": uid})
    state.write_json(unclaimed, {"cache": "materials-reviews", "uuid": uid})
    journal = db.with_name(db.name + "-journal")
    activation = db.with_suffix(".activation.json")
    migration = db.with_suffix(".migration.json")
    backup = db.with_suffix(".v1-" + "a" * 32 + ".sqlite3")
    backup.write_bytes(b"original copy")
    state.write_json(activation, {} if kind == "replaced" else {"format": "vastarmorai-materials-activation-v1"})
    if kind == "legacy":
        catalog = user.config / "managed-configs.json"
        document = read_json(catalog)
        del document["profiles"][0]["materialsEnrolled"]
        state.write_json(catalog, document)
        journal.write_bytes(b"pre-existing")
        installation.initialize()
        previous = read_json(catalog)["profiles"][0]["preexisting"]["data"]
        assert {db.name, marker.name, journal.name, activation.name} <= set(previous)
        journal.unlink()
    elif kind == "replaced":
        copied = db.with_name("copy")
        shutil.copyfile(db, copied)
        copied.replace(db)
    elif kind == "journal":
        journal.write_bytes(b"unrecovered")
    elif kind == "migrated":
        state.write_json(marker, {**read_json(marker), "owned": False})
    elif kind == "converting":
        state.write_json(migration, {"phase": "ready"})
    installation.initialize()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert db.exists() == marker.exists() == (kind != "owned")
    assert review.exists() == queue.exists() == (kind != "owned")
    assert unclaimed.exists()
    assert journal.exists() == (kind == "journal")
    assert activation.exists() == (kind in {"legacy", "replaced"})
    assert migration.exists() == (kind == "converting")
    assert backup.read_bytes() == b"original copy"


@pytest.mark.parametrize("kind", ["owned", "legacy", "replaced", "journal", "deleted", "unrelated", "preexisting"])
def test_uninstall_checks_vector_cache_enrollment_and_identity(user, kind):
    from vastarmorai_mcp_materials import vector_store
    from vastarmorai_service_manager import maintenance_data
    from vastarmorai_service_manager.materials_sync import vector_cache

    path = state.default_config_path()
    db = vector_store.cache_path(state.data_dir(path) / "materials.sqlite3")
    if kind != "preexisting":
        installation.initialize()
    vector_cache.prepare(db, vector_store.Manifest("revision", "model", "manifest", 768, {}, {}))
    marker = db.with_suffix(".registration.json")
    journal = db.with_name(db.name + "-journal")
    quarantine = db.with_name(db.name + ".corrupt-" + "a" * 32)
    quarantine.write_bytes(b"preserved for inspection")
    if kind == "legacy":
        catalog = user.config / "managed-configs.json"
        document = read_json(catalog)
        del document["profiles"][0]["vectorCacheEnrolled"]
        state.write_json(catalog, document)
    elif kind == "replaced":
        copy = db.with_name("copy")
        shutil.copyfile(db, copy)
        copy.replace(db)
    elif kind == "journal":
        journal.write_bytes(b"interrupted operation")
    elif kind == "deleted":
        db.unlink()
    elif kind == "unrelated":
        db.unlink()
        state.write_json(marker, {"other": True})
    installation.initialize()
    with home_lease(exclusive=True):
        maintenance_data.purge()
    assert db.exists() == (kind not in {"owned", "deleted", "unrelated"})
    assert marker.exists() == (kind not in {"owned", "deleted"})
    assert journal.exists() == (kind == "journal")
    assert quarantine.read_bytes() == b"preserved for inspection"


@pytest.mark.parametrize("hybrid", [None, False, True])
@pytest.mark.parametrize("rate", [None, 1])
def test_upgrade_keeps_explicit_or_missing_materials_settings(user, monkeypatch, hybrid, rate):
    config = installation.initialize()
    raw = read_json(config)
    raw["materialsSync"] = {"enabled": True, "dailyAt": "17:15"}
    if hybrid is not None:
        raw["materialsSync"]["hybrid"] = hybrid
    if rate is not None:
        raw["materialsSync"]["requestsPerSecond"] = rate
    state.write_json(config, raw)
    original = config.read_bytes()
    template = installation.default_root() / "vastarmorai.json"
    updated = read_json(template)
    updated["materialsSync"]["hybrid"] = hybrid is not True
    state.write_json(template, updated)
    monkeypatch.setattr(installation, "__version__", NEXT_VERSION)
    assert installation.initialize() == config
    assert config.read_bytes() == original
    assert load_config(config, validate_files=False).raw["materialsSync"] == {
        "enabled": True, "dailyAt": "17:15", "hybrid": hybrid is not False, "maxVersions": 3,
        "idleSeconds": 30, "requestsPerSecond": 2 if rate is None else rate,
        "validityEffort": "auto", "reasoningEffort": "auto", "reviewEffort": "auto",
        "previewEffort": "auto", "reasoningModel": "",
        "maxInFlight": 4, "parserThreads": 2, "networkRetries": 2, "maxRoundMinutes": 45, "maxRequests": 2000,
    }


def test_previous_catalog_without_protected_paths_is_backfilled(user):
    config = installation.initialize()
    catalog = user.config / "managed-configs.json"
    initial = read_json(catalog)
    legacy = read_json(catalog)
    del legacy["profiles"][0]["protectedPaths"]
    state.write_json(catalog, legacy)
    installation.prepare_config(config)
    assert read_json(catalog) == initial


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX double slash alias")
def test_home_alias_is_normalized_before_protecting_templates(user, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", "/" + str(user.home))
    assert home_environment({})["VASTARMORAI_HOME"] == str(user.home)
    assert state.default_config_path() == user.config / "vastarmorai.json"
    nested = installation.default_root() / "configure/alias"
    monkeypatch.setenv("VASTARMORAI_HOME", "/" + str(nested))
    with pytest.raises(ValueError, match="重叠"):
        installation.initialize()
    assert not nested.exists()


@pytest.mark.skipif(os.name != "nt", reason="Tests Windows network path forms")
@pytest.mark.parametrize("home", [r"\\server\share\app", r"\\?\UNC\server\share\app", r"C:relative"])
def test_reject_nonlocal_home_before_accessing_it(monkeypatch, home):
    monkeypatch.setenv("VASTARMORAI_HOME", home)
    with pytest.raises(ValueError):
        state.default_config_path()


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX symlink creation")
def test_reopened_databases_do_not_follow_replaced_directory(user, tmp_path):
    import sqlite3

    from vastarmorai_service_manager import admin_auth, analytics, session_archive

    directory = state.data_dir(installation.initialize())
    store = analytics.UsageStore(directory / "analytics.sqlite3")
    directory.rename(tmp_path / "saved")
    other = tmp_path / "other"
    other.mkdir()
    directory.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="链接"):
        store._connection()
    with pytest.raises(sqlite3.OperationalError, match="链接"), session_archive.open_db(directory / "sessions.sqlite3"):
        pytest.fail("must not open a redirected archive")
    with pytest.raises(sqlite3.OperationalError, match="链接"):
        session_archive.lookup_live_archive(directory / "sessions.sqlite3", "source", "conv", 1)
    with pytest.raises(sqlite3.OperationalError, match="链接"):
        session_archive.live_archive_states(directory / "sessions.sqlite3", ["archive"])
    with pytest.raises(sqlite3.OperationalError, match="链接"):
        session_archive.published_message_hashes(directory / "sessions.sqlite3", "archive", 1, ["message"])
    with pytest.raises(sqlite3.OperationalError, match="链接"):
        session_archive.expire_live_reservations(directory / "sessions.sqlite3")
    with pytest.raises(ValueError, match="链接"):
        admin_auth.AdminAuth(directory)
    assert list(other.iterdir()) == []
