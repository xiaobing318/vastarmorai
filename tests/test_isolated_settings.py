"""Exercise every guard against decoys created inside this pytest run."""

from hashlib import sha256
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import isolated_settings as guard
from vastarmorai_mcp_runtime.paths import bind_home, paths


def inventory(root):
    def record(p):
        info = p.lstat()
        return (info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns,
                sha256(p.read_bytes()).digest() if p.is_file() else None)

    return {p.relative_to(root): record(p) for p in [root, *root.rglob("*")]}


@pytest.fixture
def decoy(tmp_path, monkeypatch):
    root = tmp_path / "诱饵 目录"
    app = root / "existing"
    (app / "config").mkdir(parents=True)
    (app / "config/vastarmorai.json").write_bytes(b"do not change")
    (app / "data").mkdir()
    (app / "data/sessions.sqlite3").write_bytes(b"do not open")
    registration = root / ".config/vastarmorai/vastarmorai.conf"
    registration.parent.mkdir(parents=True)
    registration.write_text(f"VASTARMORAI_HOME={app}\n", encoding="utf-8")
    registration.chmod(0o600)
    for key in ("HOME", "USERPROFILE", "VASTARMORAI_HOME", "_VASTARMORAI_HOME_HANDOFF"):
        monkeypatch.setenv(key, str(root))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "other"))
    before = inventory(root)
    yield app
    assert before == inventory(root)


def test_registered_decoy_is_never_used(tmp_path, tmp_path_factory, monkeypatch, decoy):
    folder = tmp_path / "中文 目录"
    folder.mkdir()
    monkeypatch.chdir(folder)
    path, home, identity = guard.initialize(folder, tmp_path_factory.getbasetemp(), monkeypatch)
    assert path.is_file() and path.is_relative_to(folder)
    assert paths().config == path.parent and Path.home().is_relative_to(folder)
    assert "_VASTARMORAI_HOME_HANDOFF" not in os.environ
    with pytest.raises(ValueError, match="Unexpected settings test path"):
        guard.verify(home, identity, path.parent / "foreign/vastarmorai.json")
    home.rename(folder / "retired")
    home.mkdir()
    with pytest.raises(ValueError, match="private profile"):
        guard.verify(home, identity, path)


def test_prebound_decoy_rejected_before_initialize(tmp_path, tmp_path_factory, monkeypatch, decoy):
    start = Mock()
    monkeypatch.setattr(guard.installation, "initialize", start)
    with bind_home():
        with pytest.raises(ValueError, match="private profile"):
            guard.initialize(tmp_path, tmp_path_factory.getbasetemp(), monkeypatch)
    start.assert_not_called()


def test_bad_result_is_rejected_before_settings_write(tmp_path, tmp_path_factory, monkeypatch, decoy):
    start = Mock(return_value=decoy / "config/vastarmorai.json")
    monkeypatch.setattr(guard.installation, "initialize", start)
    with pytest.raises(ValueError, match="initialization target"):
        guard.initialize(tmp_path, tmp_path_factory.getbasetemp(), monkeypatch)
    start.assert_called_once_with()


def test_parent_link_rejected_before_initialization(tmp_path, tmp_path_factory, monkeypatch, decoy):
    link = tmp_path / "redirect"
    try:
        link.symlink_to(decoy, target_is_directory=True)
    except OSError:
        pytest.skip("Directory links unavailable")
    start = Mock()
    monkeypatch.setattr(guard.installation, "initialize", start)
    with pytest.raises(ValueError):
        guard.initialize(link / "data", tmp_path_factory.getbasetemp(), monkeypatch)
    start.assert_not_called()


@pytest.mark.parametrize("change", ["replace", "hardlink", "registration"])
def test_new_home_must_stay_private(tmp_path, tmp_path_factory, monkeypatch, decoy, change):
    original = guard._owned

    def changed(path):
        identity = original(path)
        if path.parent == tmp_path and path.name.startswith("settings-") and not (tmp_path / "retired").exists() and not any(path.iterdir()):
            if change == "replace":
                path.rename(tmp_path / "retired")
                path.mkdir()
            elif change == "registration":
                file = path / "profile/.config/vastarmorai/vastarmorai.conf"
                file.parent.mkdir(parents=True)
                file.write_text(f"VASTARMORAI_HOME={decoy}\n", encoding="utf-8")
            else:
                (path / "config").mkdir()
                target = tmp_path / "protected"
                target.write_bytes(b"keep")
                (path / "config/vastarmorai.json").hardlink_to(target)
        return identity

    start = Mock()
    monkeypatch.setattr(guard.installation, "initialize", start)
    monkeypatch.setattr(guard, "_owned", changed)
    with pytest.raises(ValueError):
        guard.initialize(tmp_path, tmp_path_factory.getbasetemp(), monkeypatch)
    start.assert_not_called()
