import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests import frozen_smoke
from vastarmorai_service_manager.config import read_json, validate_configuration_data


TEMPLATE = Path("configure/websearch-references.json")


def test_smoke_profile_exists_before_first_launch(tmp_path):
    root = tmp_path / "用户 C"
    profile = frozen_smoke.profile_environment(root)
    assert Path(profile["USERPROFILE"]) == root
    for key, name in (("LOCALAPPDATA", "Local"), ("APPDATA", "Roaming")):
        folder = Path(profile[key])
        assert folder == root / "AppData" / name and folder.is_dir()
    assert profile["VASTARMORAI_HOME"] == ""
    data = Path(profile["LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"])
    assert frozen_smoke.profile_config(profile) == data / "vastarmorai/config/vastarmorai.json"
    assert not frozen_smoke.profile_config(profile).exists()
    if os.name == "nt":
        subprocess.run(
            [sys.executable, "-I", "-B", "-c",
             "from vastarmorai_service_manager.lifecycle_gate import local_app_data\n"
             "from vastarmorai_mcp_runtime.paths import paths\n"
             "from pathlib import Path\n"
             "assert local_app_data().is_dir()\n"
             "assert paths().config == Path.cwd() / '用户 C/AppData/Local/vastarmorai/config'"],
            cwd=tmp_path, env=dict(os.environ, **profile), check=True, timeout=30,
        )


@pytest.mark.skipif(sys.platform != "linux", reason="Requires native Linux public launchers and persistent setting")
def test_smoke_first_launch_checks_independent_home_and_public_entries(tmp_path, monkeypatch):
    root = tmp_path / "installation"
    root.mkdir()
    monkeypatch.setenv("_VASTARMORAI_HOME_HANDOFF", "stale")
    profile = tmp_path / "profile"
    terminal = frozen_smoke.isolated_environment(profile)
    assert "_VASTARMORAI_HOME_HANDOFF" not in terminal
    expected = tmp_path / "数据 C"
    override = tmp_path / "旧目录"
    terminal["VASTARMORAI_HOME"] = str(override)
    setting = profile / ".config/vastarmorai/vastarmorai.conf"
    cli = root / "bin/vastarmorai-cli"
    gui = root / "bin/vastarmorai-gui"
    config = expected / "config/vastarmorai.json"
    events = []

    def status(path, argv, cwd, env):
        assert path == cli and cwd == root and argv == ["--Status", "--Json"]
        events.append(("status", env.get("VASTARMORAI_HOME")))
        if setting.exists():
            assert setting.read_text(encoding="utf-8") == f"VASTARMORAI_HOME={expected}\n"
            return json.dumps({"status": "stopped", "configPath": str(config)})
        return json.dumps({"status": "stopped", "configPath": str(override / "config/vastarmorai.json")})

    class First:
        def __init__(self, argv, *, env, **kwargs):
            assert argv == [gui] and env["XDG_CONFIG_HOME"] != terminal["XDG_CONFIG_HOME"]
            events.append(("gui", env.get("VASTARMORAI_HOME")))
            directory = frozen_smoke.state.state_dir(config, base=expected / "state")
            directory.mkdir(parents=True)
            (directory / "desktop.lock").touch()

        def poll(self):
            return None

        def terminate(self):
            events.append(("terminate", None))

        def wait(self, timeout):
            return 0

    def second(argv, *, env, **kwargs):
        assert argv == [gui]
        events.append(("gui", env.get("VASTARMORAI_HOME")))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(frozen_smoke, "command", status)
    monkeypatch.setattr(frozen_smoke.subprocess, "Popen", First)
    monkeypatch.setattr(frozen_smoke.subprocess, "run", second)
    frozen_smoke.verify_first_launch(root, cli, terminal, expected)
    assert events == [
        ("status", str(override)), ("status", None), ("status", str(override)),
        ("gui", None), ("gui", str(override)), ("terminate", None),
    ]


def test_two_zero_argument_launches_use_per_user_state(tmp_path, monkeypatch):
    version = frozen_smoke.source_version(frozen_smoke.PROJECT)
    root = tmp_path / frozen_smoke.version_directory(version)
    (root / "_internal").mkdir(parents=True)
    executable = root / ("vastarmorai-cli.exe" if os.name == "nt" else "bin/vastarmorai-cli")
    executable.parent.mkdir(exist_ok=True)
    executable.touch()
    (root / "models.ini").write_text("[smoke]\n", encoding="utf-8")
    active = {}
    state_bases = set()
    events = []

    class Foreground:
        def __init__(self, argv, *, cwd, env, **kwargs):
            assert len(argv) == 1 and cwd == tmp_path
            self.path = Path(argv[0])
            assert self.path == executable
            config = frozen_smoke.profile_config(env)
            assert config.is_file()
            assert env["VASTARMORAI_HOME"] == ""
            base = config.parent.parent / "state"
            state_bases.add(base)
            self.directory = frozen_smoke.state.state_dir(config, base=base)
            self.pid = 100 + len(active)
            self.running = True
            frozen_smoke.state.write_state(self.directory, {
                "status": "running", "runId": f"{self.pid:032x}", "configPath": str(config),
                "supervisor": {"pid": self.pid}, "supervisorAlive": True,
                "processStates": {"llama": "running", "gateway": "running"},
            })
            active[config] = self
            events.append(("start", self.pid))

        def poll(self):
            return None if self.running else 0

        def wait(self, timeout):
            assert not self.running
            return 0

        def terminate(self):
            self.running = False

    def command(path, argv, cwd, env, **kwargs):
        config = frozen_smoke.profile_config(env)
        if argv == ["--Initialize"]:
            config.parent.mkdir(parents=True, exist_ok=True)
            if not config.exists():
                config.write_bytes((frozen_smoke.PROJECT / "vastarmorai.json").read_bytes())
                config.with_name("vastarmorai-secrets.json").touch()
            return ""
        child = active[config]
        snapshot = frozen_smoke.state.read_state(child.directory)
        if argv == ["--Status", "--Json"]:
            return json.dumps(snapshot or {"status": "stopped"})
        assert argv == ["--Stop", "--RunId", snapshot["runId"]]
        events.append(("stop", child.pid))
        child.running = False
        (child.directory / "runtime.json").unlink()
        return ""

    monkeypatch.setattr(frozen_smoke.subprocess, "Popen", Foreground)
    monkeypatch.setattr(frozen_smoke, "command", command)
    monkeypatch.setattr(frozen_smoke.processes, "refresh_owned", lambda _: None)
    monkeypatch.setattr(frozen_smoke.processes, "all_alive", lambda _: [])
    monkeypatch.setattr(frozen_smoke.processes, "terminate_owned", lambda _: True)
    frozen_smoke.verify_foreground_pair(executable, {"VASTARMORAI_HOME": str(tmp_path / "operator")}, root=root)
    assert len(state_bases) == 2
    assert not (tmp_path / "operator").exists()
    assert len({child.directory for child in active.values()}) == 2
    assert events == [("start", 100), ("start", 101), ("stop", 101), ("stop", 100)]


def test_foreground_timeout_terminates_unregistered_launcher(tmp_path, monkeypatch):
    calls = []

    class Stuck:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            calls.append("wait")
            return 1

    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setattr(frozen_smoke.subprocess, "Popen", lambda *args, **kwargs: Stuck())
    profile = frozen_smoke.profile_environment(tmp_path / "user")
    frozen_smoke.profile_config(profile).parent.mkdir(parents=True)
    with pytest.raises(TimeoutError, match="never became ready"):
        with frozen_smoke.foreground_instance(folder / "launcher", tmp_path, profile, timeout=0):
            pytest.fail("An unregistered launcher must not signal readiness")
    assert calls == ["terminate", "wait"]


def test_smoke_overrides_personal_model_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_CACHE", str(tmp_path / "personal"))
    for profile in (tmp_path / "user-a", tmp_path / "user-b"):
        env = frozen_smoke.isolated_environment(profile)
        assert Path(env["LLAMA_CACHE"]) == profile / "llama-cache"


@pytest.mark.parametrize("name", ["llamaServer", "embeddingServer"])
def test_release_rejects_retired_scan_directories(tmp_path, name):
    raw = read_json(frozen_smoke.PROJECT / "vastarmorai.json")
    raw[name]["modelsDirectory"] = "models"
    frozen_smoke.write_json(tmp_path / "vastarmorai.json", raw)
    with pytest.raises(ValueError, match=rf"{name} \(additionalProperties\)"):
        frozen_smoke.verify_bundle_resources(tmp_path)


@pytest.mark.parametrize("name", ["llamaServer", "embeddingServer"])
def test_release_requires_matching_presets_before_simulation(tmp_path, name):
    raw = validate_configuration_data(read_json(frozen_smoke.PROJECT / "vastarmorai.json"))
    for server in ("llamaServer", "embeddingServer"):
        relative = Path(raw[server]["modelsPreset"])
        packaged = tmp_path / relative
        packaged.parent.mkdir(exist_ok=True)
        source = frozen_smoke.PROJECT / relative
        packaged.write_bytes(frozen_smoke.portable_preset(source).encode("utf-8"))
    frozen_smoke.verify_default_models(tmp_path, raw)
    for key in ("modelsPreset", "device" if name == "embeddingServer" else "modelsRoot"):
        with pytest.raises(ValueError, match=key):
            frozen_smoke.verify_default_models(tmp_path, {**raw, name: {**raw[name], key: "other"}})
    (tmp_path / raw[name]["modelsPreset"]).write_bytes(b"[other]\n")
    with pytest.raises(ValueError, match="differs"):
        frozen_smoke.verify_default_models(tmp_path, raw)


def test_frozen_smoke_requires_preset_only(tmp_path):
    records = tmp_path / "fake-records.jsonl"
    preset = ["--models-preset", "models.ini"]

    def check(arguments):
        records.write_text(json.dumps({"kind": "server", "pid": 101, "arguments": arguments}), encoding="utf-8")
        return frozen_smoke.fake_process_kinds(records, 0, {101})

    assert check(preset) == {"server"}
    for invalid in ([], [*preset, "--models-dir", "models"]):
        with pytest.raises(RuntimeError, match="only the configured preset"):
            check(invalid)


def test_legacy_upgrade_fixture_provides_the_v4_model_directory(tmp_path, monkeypatch):
    from tests import check_deb_upgrade

    config = tmp_path / "config/vastarmorai.json"
    (config.parent / "configure").mkdir(parents=True)
    frozen_smoke.write_json(config, {
        "configurationVersion": 4, "llamaServer": {"modelsDirectory": "SmartXH"},
        "admin": {}, "gateway": {}, "mcpServers": [],
    })
    monkeypatch.setattr(frozen_smoke, "command", lambda *_: "")
    monkeypatch.setattr(frozen_smoke, "profile_config", lambda _: config)
    monkeypatch.setattr(frozen_smoke, "build_fake_llama", lambda _: None)
    monkeypatch.setattr(frozen_smoke, "deployment_ports", lambda count: range(31400, 31400 + count))
    old = check_deb_upgrade.prepare(tmp_path, tmp_path / "old", {}, current=False)["llamaServer"]
    assert (Path(old["modelsRoot"]) / old["modelsDirectory"]).is_dir()


def test_interrupted_stack_reclaims_recorded_processes_if_stop_fails(tmp_path, monkeypatch):
    config = tmp_path / "config/vastarmorai.json"
    directory = frozen_smoke.state.state_dir(config, base=tmp_path / "state")
    frozen_smoke.state.write_state(directory, {
        "runId": "a" * 32, "configPath": str(config), "supervisor": {"pid": 100},
        "processes": {"llama": {"pid": 101}},
    })
    calls = []

    def stop(run_id):
        calls.append(run_id)
        raise TimeoutError("stop timeout")

    def terminate(record):
        calls.append(record["pid"])
        return True

    monkeypatch.setattr(frozen_smoke.processes, "refresh_owned", lambda _: None)
    monkeypatch.setattr(frozen_smoke.processes, "terminate_owned", terminate)
    monkeypatch.setattr(frozen_smoke.processes, "all_alive", lambda _: [])
    with pytest.raises(RuntimeError, match="stop timeout"):
        frozen_smoke.cleanup_stack(config, {}, stop)
    assert calls == ["a" * 32, 100, 101]


def test_smoke_launcher_uses_a_fresh_installation(tmp_path):
    bundle = tmp_path / "installed"
    root = tmp_path / "smoke"
    root.mkdir()
    (bundle / "_internal").mkdir(parents=True)
    (bundle / "defaults").mkdir()
    (bundle / "defaults/vastarmorai-secrets.json").write_bytes(b'{"keys":{}}')
    lock = bundle / "config/.settings/launcher.lock"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(b"existing operator state")
    suffix = ".exe" if os.name == "nt" else ""
    for role in ("cli", "gui", "maintenance"):
        (bundle / f"vastarmorai-{role}{suffix}").write_bytes(role.encode())
    (bundle / "_internal" / "resource").write_bytes(b"test resource")
    (bundle / "config/vastarmorai-secrets.json").write_bytes(b"existing operator credentials")
    isolated = frozen_smoke.isolated_launcher(bundle, root)
    assert isolated.parent == root
    assert isolated.read_bytes() == b"cli"
    assert (root / f"vastarmorai-gui{suffix}").read_bytes() == b"gui"
    assert (root / f"vastarmorai-maintenance{suffix}").read_bytes() == b"maintenance"
    assert (root / "_internal" / "resource").read_bytes() == b"test resource"
    assert not (root / "config").exists()
    assert json.loads((root / "defaults/vastarmorai-secrets.json").read_bytes()) == {"keys": {}}
    assert lock.read_bytes() == b"existing operator state"
    assert (bundle / "config/vastarmorai-secrets.json").read_bytes() == b"existing operator credentials"


def stage_template(tmp_path, monkeypatch, data):
    project = tmp_path / "project"
    bundle = tmp_path / "bundle"
    monkeypatch.setattr(frozen_smoke, "PROJECT", project)
    for tree in (project, bundle):
        (tree / TEMPLATE).parent.mkdir(parents=True)
        (tree / TEMPLATE).write_bytes(data)
    return bundle


@pytest.mark.parametrize("configuration,flags,approved", [
    (None, [], False), (None, ["--approved-references"], True),
    ("default", [], True), ("local", [], False),
])
def test_frozen_smoke_release_mode(monkeypatch, tmp_path, configuration, flags, approved):
    if configuration is not None:
        (tmp_path / "manifest.json").write_text(json.dumps({"configuration": configuration}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(frozen_smoke, "smoke_bundle",
                        lambda bundle, *, approved_references: calls.append((bundle, approved_references)))
    frozen_smoke.main([str(tmp_path), *flags])
    assert calls == [(tmp_path, approved)]


@pytest.mark.parametrize("obsolete", ["WebSearch-References.INI", "WEBSEARCH-REFERENCES.Txt"])
@pytest.mark.parametrize("folder", ["configure/nested", "src/materials/Products/prior"])
def test_release_rejects_nested_obsolete_templates(tmp_path, obsolete, folder):
    references = Path("configure/websearch-references.json")
    nested = tmp_path / folder
    nested.mkdir(parents=True)
    (tmp_path / "configure").mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / references, tmp_path / references)
    model_dir = nested / "websearch-references.ini" / "presets"
    model_dir.mkdir(parents=True)
    (model_dir / "models.INI").write_text("[model]\nctx-size = 64\n", encoding="utf-8")
    frozen_smoke.verify_default_references(tmp_path, str(references))

    (model_dir / obsolete).touch()
    with pytest.raises(ValueError, match="JSON references template"):
        frozen_smoke.verify_default_references(tmp_path, str(references))


def test_release_expectation_tracks_the_current_source(tmp_path, monkeypatch):
    def entry(label, url):
        return {"description": label, "url": url}

    template = {"groups": [
        {"name": "First", "references": [
            entry("Mixed", "HTTPS://EXAMPLE.ORG:443/first?#anchor"),
            entry("Repeated", "https://example.org/first?#anchor"),
            entry("Missing host", "https:///"),
        ]},
        {"name": "Skipped", "references": [
            entry("x" * 4096, "https://example.org/long-label"),
            entry("Too long", "https://example.org/" + "x" * 2048),
        ]},
        {"name": "Last", "references": [
            entry("Duplicate of skipped", "https://example.org/long-label"),
            entry("Small", "https://example.org/fits"),
        ]},
        {"name": "Empty", "references": []},
    ]}
    bundle = stage_template(tmp_path, monkeypatch, json.dumps(template).encode("utf-8-sig"))
    assert frozen_smoke.verify_default_references(bundle, str(TEMPLATE)) == (
        frozen_smoke.REFERENCE_HEADING + "[First]\nMixed = https://example.org/first?#anchor"
        "\n\n[Last]\nSmall = https://example.org/fits"
    )


def test_edited_release_and_empty_template(tmp_path, monkeypatch):
    bundle = stage_template(tmp_path, monkeypatch, b'{"groups":[]}')
    assert frozen_smoke.verify_default_references(bundle, str(TEMPLATE)) == ""
    # Equal length makes the byte comparison essential.
    (bundle / TEMPLATE).write_bytes(b'{"Groups":[]}')
    with pytest.raises(ValueError, match="differ from the source"):
        frozen_smoke.verify_default_references(bundle, str(TEMPLATE))


@pytest.mark.parametrize("damaged", [b'{"groups":[],"groups":[]}', b'{"groups":{}}', b"\xff"])
def test_damaged_release_template_does_not_pass_as_empty(tmp_path, monkeypatch, damaged):
    bundle = stage_template(tmp_path, monkeypatch, damaged)
    with pytest.raises(ValueError):
        frozen_smoke.verify_default_references(bundle, str(TEMPLATE))


@pytest.fixture
def protocol_metadata():
    contracts = frozen_smoke.PROJECT / "src/vastarmorai-mcp-websearch/src/vastarmorai_mcp_websearch/contracts"
    registry = json.loads((contracts / "tools.json").read_text(encoding="utf-8"))
    tools = registry["tools"]
    for tool in tools:
        tool["inputSchema"] = json.loads((contracts / (tool["name"] + ".schema.json")).read_text(encoding="utf-8"))
    return registry["instructions"], tools


def test_frozen_contract_checks_instructions_and_descriptions(protocol_metadata):
    instructions, tools = protocol_metadata
    frozen_smoke.verify_websearch_metadata(instructions, tools, "")
    with pytest.raises(RuntimeError, match="instructions differ"):
        frozen_smoke.verify_websearch_metadata(instructions[1:], tools, "")
    tools[-1]["description"] = tools[-1]["description"][1:]
    with pytest.raises(RuntimeError, match="expected description"):
        frozen_smoke.verify_websearch_metadata(instructions, tools, "")


@pytest.mark.parametrize("rows", [
    "B = https://example.org/b",
    "B = https://example.org/b\nA = https://example.org/a",
    "A = https://example.org/a\nB = https://example.org/b\nOld = https://example.org/old",
])
def test_frozen_contract_rejects_missing_reordered_or_stale_rows(protocol_metadata, rows):
    instructions, tools = protocol_metadata
    search = next(tool for tool in tools if tool["name"] == "web_search")
    search["description"] += frozen_smoke.REFERENCE_HEADING + "[Sites]\n" + rows
    expected = frozen_smoke.REFERENCE_HEADING + "[Sites]\nA = https://example.org/a\nB = https://example.org/b"
    with pytest.raises(RuntimeError, match="expected description and references"):
        frozen_smoke.verify_websearch_metadata(instructions, tools, expected)


@pytest.mark.parametrize("field,value", [("title", "Old title"), ("annotations", {"readOnlyHint": False})])
def test_frozen_contract_rejects_stale_tool_metadata(protocol_metadata, field, value):
    instructions, tools = protocol_metadata
    tools[0][field] = value
    with pytest.raises(RuntimeError, match="title or annotations"):
        frozen_smoke.verify_websearch_metadata(instructions, tools, "")
