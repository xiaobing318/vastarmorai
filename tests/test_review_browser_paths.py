"""The review smoke test must reject a different profile before writing anything."""

import os
from pathlib import Path
import subprocess
import sys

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


def test_review_profile_from_a_dead_runner_is_reclaimed_on_next_start(tmp_path):
    # End the test process before opening any browser. No cleanup handlers run.
    command = """
import os, sys
from contextlib import nullcontext
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from scripts import chrome
from tests import review_browser
from vastarmorai_service_manager import ui_assets

async def interrupted(work, browser):
    assert work.parent.samefile(sys.argv[2])
    if sys.argv[3] == "crash":
        (work / "unfinished").touch()
        os._exit(91)

ui_assets.ui_read_lock = nullcontext
chrome.find_chrome = lambda: SimpleNamespace(path=sys.executable, product="workspace only")
review_browser._check = interrupted
review_browser.main()
"""
    other = tmp_path / "unrelated"
    other.mkdir()
    for stage, code in [("crash", 91), ("restart", 0)]:
        result = subprocess.run([sys.executable, "-IB", "-c", command, Path(__file__).resolve().parents[1],
                                 tmp_path, stage], timeout=60, stdout=subprocess.DEVNULL,
                                env=dict(os.environ, VASTARMORAI_BROWSER_TMPDIR=str(tmp_path)))
        assert result.returncode == code
        if stage == "crash":
            assert len(list(tmp_path.glob("*/unfinished"))) == 1
    assert list(tmp_path.iterdir()) == [other]
