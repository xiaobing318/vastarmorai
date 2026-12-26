"""Do not initialize a configuration until all implicit path lookups select this test's home."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

from scripts.temporary_workspace import profile_environment
from vastarmorai_mcp_runtime.paths import bind_home, checked_path, linux_home_file, ordinary_path, paths
from vastarmorai_service_manager import admin_settings, installation, state


def _owned(path: Path):
    info = checked_path(path).lstat()
    if not path.is_dir() or os.name == "posix" and info.st_uid != os.geteuid():
        raise ValueError("Expected an owned test directory")
    return info.st_dev, info.st_ino


def verify(home: Path, identity: tuple[int, int], config: Path) -> None:
    expected = paths(home)
    profile = home / "profile"
    if (_owned(home) != identity or ordinary_path(expected.home) != ordinary_path(home)
            or Path.home() != profile or os.environ.get("_VASTARMORAI_HOME_HANDOFF")
            or any(os.environ.get(k) != v for k, v in profile_environment(home).items())
            or os.path.lexists(checked_path(linux_home_file()))
            or paths() != expected or state.default_config_path() != expected.config / "vastarmorai.json"
            or admin_settings.installation_key_file() != expected.config / "vastarmorai-secrets.json"):
        raise ValueError("Settings test escaped its private profile")
    valid = (expected.config / "vastarmorai.json", expected.config / "profiles" / ("b" * 24) / "vastarmorai.json")
    if checked_path(config) not in valid:
        raise ValueError("Unexpected settings test path")
    for path in (home / ".home.lock", expected.config / ".settings/pending.json",
                 expected.config / "layout.json", expected.config / "managed-configs.json",
                 expected.config / "corpus"):
        checked_path(path)


def initialize(tmp_path: Path, base: Path, monkeypatch) -> tuple[Path, Path, tuple[int, int]]:
    if not tmp_path.is_relative_to(base) or tmp_path == base:
        raise ValueError("Expected a pytest workspace")
    _owned(base)
    _owned(tmp_path)
    home = Path(tempfile.mkdtemp(dir=tmp_path, prefix="settings-"))
    identity = _owned(home)
    for key, value in profile_environment(home).items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("_VASTARMORAI_HOME_HANDOFF", raising=False)
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config = paths(home).config / "vastarmorai.json"
    verify(home, identity, config)
    with bind_home():
        verify(home, identity, config)
        if any(home.iterdir()):
            raise ValueError("New settings test profile is not empty")
        result = installation.initialize()
        if result != config:
            raise ValueError("Unexpected settings initialization target")
        verify(home, identity, config)
    return config, home, identity
