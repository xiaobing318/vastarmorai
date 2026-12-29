"""A simulated frontend compiler and two-app publication workspace."""
import shutil
from pathlib import Path

import pytest
from scripts import ui_build
from scripts.chrome import Chrome


def compile_stub(root, stage, name, inputs, skip_browser):
    output = stage / name
    output.mkdir()
    (output / "index.html").write_text(inputs, encoding="ascii")
    if name == "chat":
        (output / "llama.cpp-LICENSE.txt").write_text("license", encoding="ascii")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "临时 checkout"
    for app in ("admin", "chat"):
        folder = root / "ui" / app
        folder.mkdir(parents=True)
        (folder / "test.ts").write_bytes(b"test")
    (root / "ui/admin/tests").mkdir()
    (root / "ui/admin/tests/browser-path.ts").write_bytes(b"browser")
    (root / "scripts").mkdir()
    (root / "scripts/build-chat-ui.py").touch()
    shutil.copyfile(Path(ui_build.__file__).with_name("chrome.py"), root / "scripts/chrome.py")
    monkeypatch.setattr(ui_build, "find_chrome", lambda: Chrome(root / "chrome", "Google Chrome 159.0.0.0"))
    for key in ("CI", "GITHUB_ACTIONS", "CHROME_BIN"):
        monkeypatch.delenv(key, raising=False)
    calls = []

    def compile_ui(*args):
        calls.append(args[2])
        compile_stub(*args)

    monkeypatch.setattr(ui_build, "_compile", compile_ui)
    monkeypatch.setattr(ui_build.shutil, "which", lambda name: name)
    monkeypatch.setattr(ui_build, "_run_ui", lambda cmd, **kwargs: b"v24")
    ui_build.build_frontends(root, skip_browser=True)
    assert calls == ["admin", "chat"]
    calls.clear()
    yield root, calls
    store = root / ".build-tools/ui"
    assert not (store / "pending.json").exists()
    assert not list(store.glob("stage-*"))
