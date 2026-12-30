"""No installed CLI, user profile or accelerator is used by these calibration tests."""

import json
import os
import sys

import pytest

from tests.fixtures.setup import sandbox
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import installation, lifecycle_gate, maintenance_system, state
from vastarmorai_service_manager.materials_sync import vision_calibration as calibration


KEY = "a" * 64


@pytest.mark.parametrize("change", ["none", "inode", "size", "modification", "during-read"])
def test_private_read_checks_the_same_handle_before_and_after_read(tmp_path, monkeypatch, change):
    from types import SimpleNamespace

    path = tmp_path / "width"
    path.write_bytes(b"3")
    reads = 0

    def snapshot(fd):
        nonlocal reads
        reads += 1
        info = os.fstat(fd)
        return SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino + (change == "inode"),
                               st_size=info.st_size + (change == "size"),
                               st_mtime_ns=info.st_mtime_ns + (change == "modification"),
                               st_ctime_ns=1 + (change == "during-read" and reads > 1))

    # Exercise both clock domains without changing process-wide platform detection.
    monkeypatch.setattr(calibration, "os", SimpleNamespace(name="nt", fstat=snapshot, open=os.open,
                                                         fdopen=os.fdopen, O_RDONLY=os.O_RDONLY))
    if change == "none":
        assert calibration.read_private_bytes(path, 3) == b"3"
    else:
        with pytest.raises(ValueError, match="变化"):
            calibration.read_private_bytes(path, 3)


def tier(width=2):
    return dict(width=width, bindings=[KEY], vram=[0, 1], foreground=[17, 0], ram=0, cpu=1.25, tokens=8192,
                p95=-30.5, release=5000.0, recoveries=19, trials=20, prefill=True, embedding=width, overlap=False)


@pytest.fixture
def config(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    return installation.initialize()


def test_cache_round_trip_and_stale_key(config):
    target = state.paths().cache / state.state_dir(config).name / "vision-calibration.json"
    assert calibration.read(config, KEY) == ("missing", [])
    assert not target.exists()
    rows = [tier(i) for i in range(2, 8)]
    calibration.write(config, KEY, rows)
    assert target.is_file()
    if os.name != "nt":
        assert target.stat().st_mode & 0o077 == 0
    assert calibration.read(config, KEY) == ("ready", rows)
    assert calibration.read(config, "b" * 64) == ("invalid", [])
    calibration.write(config, "b" * 64, [tier()])
    assert calibration.read(config, "b" * 64) == ("ready", [tier()])


@pytest.mark.parametrize("format_tag", ["vision-calibration-v1", "vision-calibration-v1/0.22.1"])
def test_old_release_cache_is_inert_until_fresh_local_measurement(config, monkeypatch, format_tag):
    monkeypatch.setattr(calibration, "__version__", "0.23.0")
    path = calibration._cache(config)
    state.write_json(path, dict(cache=format_tag, profile=path.parent.name, key=KEY, tiers=[tier()]))
    before = path.read_bytes()
    assert calibration.read(config, KEY) == ("invalid", [])
    assert path.read_bytes() == before
    calibration.write(config, KEY, [tier(), tier(3)])
    assert calibration.read(config, KEY) == ("ready", [tier(), tier(3)])
    monkeypatch.setattr(calibration, "__version__", "0.23.1")
    assert calibration.read(config, KEY) == ("invalid", [])


@pytest.mark.parametrize("patch", [
    {"width": 3}, {"width": True}, {"width": 2.0}, {"vram": []}, {"vram": [-1, 0]},
    {"vram": [0, True]}, {"foreground": [0]}, {"foreground": [0.0, 2]},
    {"ram": 2**63}, {"ram": -1}, {"cpu": -0.1}, {"cpu": float("nan")}, {"cpu": True},
    {"tokens": 8191}, {"tokens": 524289}, {"p95": 301}, {"p95": -float("inf")},
    {"release": 0}, {"release": 5001}, {"recoveries": 18}, {"recoveries": 21}, {"trials": 19},
    {"prefill": 1}, {"prefill": False}, {"embedding": 0}, {"embedding": 3}, {"overlap": True},
    {"overlap": 0}, {"reply": "must never be stored"},
])
def test_invalid_tiers(patch):
    with pytest.raises(ValueError):
        calibration.validate_tiers([{**tier(), **patch}])


def test_tiers_are_a_prefix_with_a_single_gpu_count():
    for rows in [[], [tier(), tier()], [tier(), tier(4)], [tier(n) for n in range(2, 9)],
                 [tier(), {**tier(3), "vram": [0], "foreground": [0]}],
                 [{**tier(), "vram": [1] * 65, "foreground": [0] * 65}]]:
        with pytest.raises(ValueError):
            calibration.validate_tiers(rows)


def test_invalid_data_cannot_replace_cache(config, monkeypatch):
    path = calibration._cache(config)
    calibration.write(config, KEY, [tier()])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        calibration.write(config, KEY.upper(), [tier()])
    with pytest.raises(ValueError):
        calibration.write(config, KEY, [tier(3)])
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("power failure before replace")

        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            calibration.write(config, KEY, [tier(), tier(3)])
    assert list(path.parent.iterdir()) == [path]
    assert before == path.read_bytes()
    state.write_json(path, {**json.loads(before), "profile": "other"})
    assert calibration.read(config, KEY) == ("invalid", [])
    with pytest.raises(ValueError):
        calibration.write(config, KEY, [tier()])
    assert state.read_json(path)["profile"] == "other"


@pytest.mark.parametrize("data", [b"[]", b'{"tiers":[],"tiers":[]}', b'{"tiers":[{"x":0,"x":1}]}',
                                  b'{"cpu":NaN}', b'{"cpu":1e309}', b'{"cpu":Infinity}', b" " * 129])
def test_private_object_rejects_invalid_data(tmp_path, data):
    path = tmp_path / "handoff"
    path.write_bytes(data)
    path.chmod(0o600)
    with pytest.raises(ValueError):
        calibration.read_private(path, 128)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only isolation and calibration")
def test_isolation_requires_the_real_workspace_and_own_marker(tmp_path, monkeypatch):
    root = tmp_path / "build/knowledge-live-8d5g_b3m"
    home = root / "stack/home"
    config = home / "config/vastarmorai.json"
    state.write_json(config, {})
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    marker = root / "calibration-width"
    assert calibration.testing(config) is None
    assert calibration.width(root) == 1
    marker.write_text("7")
    marker.chmod(0o600)
    assert calibration.testing(config) == root
    assert calibration.width(root) == 7
    assert calibration.testing(home / "config/profiles/abc/vastarmorai.json") is None
    with monkeypatch.context() as patch:
        patch.setattr(os, "getuid", lambda: home.stat().st_uid + 1)
        assert calibration.testing(config) is None
    for value in ("+3", "00", "７", "3.0", "0", "8", "4\x00", "99", "3e2"):
        marker.write_text(value, encoding="utf-8")
        assert calibration.width(root) == 1
    data = marker.rename(tmp_path / "redirect")
    data.write_text("4")
    marker.symlink_to(data)
    assert calibration.testing(config) is None
    assert calibration.width(root) == 1
    marker.unlink()
    marker.hardlink_to(data)
    assert calibration.testing(config) is None
    marker.unlink()
    data.rename(marker)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path))
    assert calibration.testing(config) is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only file ownership checks")
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "readable", "wrong-owner", "oversize", "nested-link"])
def test_unsafe_cache_never_enables_parallelism(config, kind, tmp_path, monkeypatch):
    calibration.write(config, KEY, [tier()])
    path = calibration._cache(config)
    other = tmp_path / "other"
    if kind == "nested-link":
        path.parent.rename(other)
        path.parent.symlink_to(other, target_is_directory=True)
    elif kind == "symlink":
        path.rename(other)
        path.symlink_to(other)
    elif kind == "hardlink":
        other.hardlink_to(path)
    elif kind == "readable":
        path.chmod(0o644)
    elif kind == "wrong-owner":
        monkeypatch.setattr(os, "getuid", lambda: path.stat().st_uid + 1)
    elif kind == "oversize":
        path.write_bytes(b"x" * 65537)
    before = path.read_bytes()
    assert calibration.read(config, KEY) == ("invalid", [])
    with pytest.raises(ValueError):
        calibration.write(config, KEY, [tier()])
    assert path.read_bytes() == before


@pytest.fixture
def offline(config, tmp_path, monkeypatch):
    native = tmp_path / "fake-deb"
    native.mkdir()
    (native / "runtime.lock").touch()
    monkeypatch.setattr(lifecycle_gate, "_package", lambda: native)
    monkeypatch.setattr(lifecycle_gate, "_catalog", lambda: native)
    package = {"version": calibration.__version__, "generation": "a" * 32}
    monkeypatch.setattr(maintenance_system, "registration", lambda: maintenance_system.Installation(**package))
    return config, package, native


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only DEB calibration")
def test_offline_apply_requires_same_target_and_never_replays(offline):
    config, package, _ = offline
    ticket = calibration.token(config)
    assert ticket == calibration.token(config)
    calibration.apply(config, KEY, [tier()], ticket)
    assert calibration.read(config, KEY) == ("ready", [tier()])
    with pytest.raises(ValueError):
        calibration.apply(config, KEY, [tier()], ticket)
    ticket = calibration.token(config)
    package["generation"] = "b" * 32
    with pytest.raises(ValueError):
        calibration.apply(config, KEY, [tier()], ticket)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only DEB calibration")
def test_disabled_hybrid_ignores_removed_embedding_profile(offline):
    config, _, _ = offline
    raw = state.read_json(config)
    raw["materialsSync"]["hybrid"] = False
    state.write_json(config, raw)
    ticket = calibration.token(config)
    preset = config.parent / raw["embeddingServer"]["modelsPreset"]
    preset.with_suffix(".embedding.json").unlink()
    preset.unlink()
    assert calibration.token(config) == ticket


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only DEB calibration")
def test_offline_recalibration_requires_matching_tool_before_and_after_measurement(offline, monkeypatch):
    config, _, _ = offline
    ticket = calibration.token(config)
    monkeypatch.setattr(calibration, "__version__", "other")
    with pytest.raises(ValueError, match="版本不匹配"):
        calibration.token(config)
    with pytest.raises(ValueError, match="版本不匹配"):
        calibration.apply(config, KEY, [tier()], ticket)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only DEB calibration")
def test_offline_handoff_never_crosses_releases_or_accepts_legacy_upgrade_tokens(offline, monkeypatch):
    config, package, _ = offline
    package["version"] = "0.22.1"
    monkeypatch.setattr(calibration, "__version__", package["version"])
    regular = calibration.token(config)
    package["version"] = "0.23.0"
    monkeypatch.setattr(calibration, "__version__", package["version"])
    ticket = calibration.token(config)
    for stale in (regular, f"0.22.0/{'b'*32}/{ticket}"):
        with pytest.raises(ValueError):
            calibration.apply(config, KEY, [tier()], stale)
        assert not calibration._cache(config).exists()
    calibration.apply(config, KEY, [tier()], ticket)
    assert calibration.read(config, KEY) == ("ready", [tier()])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only DEB calibration")
@pytest.mark.parametrize("changed", [
    "config", "preset", "profile", "started", "stopped", "lease", "transaction", "running", "materials", "cache",
])
def test_application_revalidates_all_identities(offline, changed):
    config, _, native = offline
    old = calibration.token(config)
    runtime = state.state_dir(config)
    if changed == "config":
        state.write_json(config, state.read_json(config))
    elif changed == "preset":
        (config.parent / "configure/SmartXH.ini").touch()
    elif changed == "profile":
        path = (config.parent / state.read_json(config)["embeddingServer"]["modelsPreset"]).with_suffix(".embedding.json")
        profile = state.read_json(path)
        profile["backgroundTimeoutSeconds"] += 1
        state.write_json(path, profile)
    elif changed == "started":
        state.write_json(runtime / "runtime.json", {})
    elif changed == "stopped":
        state.write_json(runtime / "last-run.json", {"runId": "c" * 32})
    elif changed == "materials":
        state.write_json(state.data_dir(config) / "materials.registration.json", {"uuid": "b" * 32})
    elif changed == "cache":
        directory = calibration._cache(config).parent
        if directory.exists():
            directory.rename(directory.with_name("retired"))
        directory.mkdir(parents=True)
    elif changed == "transaction":
        (native / "maintenance").touch()
    elif changed == "running":
        state.write_json(native / "runs/job.json", {})
    elif changed == "lease":
        with home_lease(), pytest.raises(RuntimeError):
            calibration.apply(config, KEY, [tier()], old)
        return
    with pytest.raises((ValueError, RuntimeError)):
        calibration.apply(config, KEY, [tier()], old)
    assert not calibration._cache(config).exists()
