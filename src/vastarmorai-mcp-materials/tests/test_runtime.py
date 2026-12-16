"""Discovery records stay in their HOME and are never shared by two servers."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from vastarmorai_mcp_runtime.paths import ordinary_path, paths
from vastarmorai_mcp_runtime.runtime import discovery_path, remove_owned_runtime, write_runtime


def test_standalone_location_cannot_reach_managed_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    state = paths().state
    directory = state / "standalone"
    assert discovery_path(None, managed=False) is None
    path = directory / "资料 健康检查.json"
    assert discovery_path(path, managed=False) == path
    for other in (directory, state / "runtime.json", tmp_path / "external.json", directory / ".." / "runtime.json"):
        with pytest.raises(ValueError):
            discovery_path(other, managed=False)
    assert not state.exists()


def test_long_home_uses_the_canonical_standalone_directory(tmp_path, monkeypatch):
    home = tmp_path / ("a" * 128) / ("b" * 128)
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    directory = paths().state / "standalone"
    target = directory / "sub" / "service.json"
    if os.name == "nt":
        assert ordinary_path(target) != target
    assert discovery_path(ordinary_path(target), managed=False) == target
    assert discovery_path(target, managed=False) == target
    for other in (directory, directory.parent / "runtime.json", directory / ".." / "runtime.json"):
        with pytest.raises(ValueError):
            discovery_path(ordinary_path(other), managed=False)


def _discovery_target(managed):
    state = paths().state
    if managed:
        return state / ("a" * 24) / ("b" * 32) / "vastarmorai-mcp-materials.runtime.json"
    return state / "standalone" / "service.json"


@pytest.mark.parametrize("managed", [True, False])
def test_discovery_rechecks_parent_before_publication_and_cleanup(tmp_path, monkeypatch, managed):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    target = _discovery_target(managed)
    assert discovery_path(target, managed=managed) == target
    target.parent.mkdir(parents=True)
    identity = write_runtime(target, {"instanceId": "owner"})
    moved = target.parent.rename(tmp_path / "moved")
    try:
        target.parent.symlink_to(moved, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires privileges")
    with pytest.raises(ValueError):
        discovery_path(target, managed=managed)
    with pytest.raises(ValueError):
        write_runtime(target.with_name("other.json"), {"instanceId": "another"})
    remove_owned_runtime(target, "owner", identity)
    assert list(moved.iterdir()) == [moved / target.name]


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX rename of an open file's directory")
def test_publication_interrupted_by_redirect_preserves_external_temporary_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    target = _discovery_target(False)
    outside = tmp_path / "outside"
    outside.mkdir()
    dump = json.dump

    def redirect(payload, stream, **kwargs):
        dump(payload, stream, **kwargs)
        target.parent.rename(tmp_path / "moved")
        (outside / Path(stream.name).name).write_bytes(b"unrelated")
        target.parent.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(json, "dump", redirect)
    with pytest.raises(ValueError):
        write_runtime(target, {"instanceId": "owner"})
    assert [item.read_bytes() for item in outside.iterdir()] == [b"unrelated"]


def test_standalone_discovery_rejects_redirects(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    directory = paths().state / "standalone"
    directory.parent.mkdir(parents=True)
    try:
        directory.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires privileges")
    with pytest.raises(ValueError):
        discovery_path(directory / "external.json", managed=False)
    assert not (tmp_path / "external.json").exists()


def test_concurrent_runtime_publication_is_exclusive_and_cleanup_checks_identity(tmp_path):
    path = tmp_path / "standalone" / "service.json"

    def publish(identifier):
        try:
            return write_runtime(path, {"instanceId": identifier})
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(publish, ["a", "b", "c", "d"]))
    owner = json.loads(path.read_text(encoding="utf-8"))["instanceId"]
    winner = results["abcd".index(owner)]
    assert winner is not None and results.count(None) == 3
    assert list(path.parent.iterdir()) == [path]
    other = path.with_suffix(".new")
    other.write_bytes(path.read_bytes())
    other.replace(path)
    remove_owned_runtime(path, owner, winner)
    assert path.exists()
    path.unlink()
    identity = write_runtime(path, {"instanceId": owner})
    remove_owned_runtime(path, owner, identity)
    assert not path.exists()
