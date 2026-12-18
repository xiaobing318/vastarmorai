"""Never let a direct pytest invocation access the operator's runtime profile."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Give concurrent direct runs separate roots, including failed tests."""
    if config.option.basetemp is None:
        workspace = TemporaryDirectory(prefix="vastarmorai-pytest-")
        config.add_cleanup(workspace.cleanup)
        config.option.basetemp = str(Path(workspace.name) / "pytest")


@pytest.fixture(autouse=True)
def isolated_application_home():
    with TemporaryDirectory(prefix="vai-") as root, pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("VASTARMORAI_HOME", root)
        monkeypatch.delenv("_VASTARMORAI_HOME_HANDOFF", raising=False)
        profile = Path(root) / "profile"
        monkeypatch.setenv("HOME", str(profile))
        for name in ("CONFIG", "DATA", "STATE", "CACHE"):
            monkeypatch.setenv(f"XDG_{name}_HOME", str(profile / name.lower()))
        yield
