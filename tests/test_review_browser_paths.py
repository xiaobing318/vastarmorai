"""The review smoke test must reject a different profile before writing anything."""

import pytest

from tests.review_browser import _private_paths
from vastarmorai_mcp_runtime.paths import ordinary_path
from vastarmorai_service_manager import state


@pytest.mark.parametrize("escaped", ["none", "config", "data"])
def test_exact_private_pair_with_native_io_paths(tmp_path, monkeypatch, escaped):
    root = tmp_path.resolve()
    home = root / "home"
    other = root / "other"
    config = (other if escaped == "config" else home) / "config/vastarmorai.json"
    data = (other if escaped == "data" else home) / "data"
    folder = state.io_directory(data / ("a" * 24))
    monkeypatch.setattr(state, "default_config_path", lambda: config)
    monkeypatch.setattr(state, "data_dir", lambda _: folder)
    if escaped == "none":
        assert _private_paths(root) == (config, folder)
        assert ordinary_path(folder).parent == data
    else:
        with pytest.raises(ValueError, match="隔离实例"):
            _private_paths(root)
    assert not home.exists() and not other.exists()
