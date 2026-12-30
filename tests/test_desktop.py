"""Exercise native startup without opening an external browser, deploying or loading a real model."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer, QUrl, Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QScrollArea, QWidget

from vastarmorai_service_manager import desktop as entry, desktop_startup, diagnostics, installation, processes, state
from vastarmorai_service_manager import desktop_window as desktop
from vastarmorai_service_manager.desktop_web import AdminPage, download_name, same_origin


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "用户 数据"))
    monkeypatch.setattr(diagnostics.ui_assets, "require_ui_assets", lambda: None)
    path = installation.initialize()
    raw = state.read_json(path)
    raw["llamaServer"].update(installDirectory="./推理 服务", modelsRoot="./模型", modelsPreset="models.ini")
    raw["mcpServers"][0]["settings"]["root"] = "missing"
    raw["mcpServers"][1]["enabled"] = False
    state.write_json(path, raw)
    return path


@pytest.fixture
def chat_root(config, monkeypatch):
    monkeypatch.setattr(diagnostics.psutil, "net_connections", lambda kind: [])
    root = config.parent
    (root / "models.ini").write_text("[test]\nmodel=chat/demo.gguf\n", encoding="utf-8")
    return root


def install_chat_files(root):
    (root / "模型/chat").mkdir(parents=True)
    (root / "模型/chat/demo.gguf").touch()
    executable = root / "推理 服务/bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o700)
    return executable


def test_preflight_reports_missing_files_and_non_blocking_mcp(config, chat_root, monkeypatch):
    missing = diagnostics.inspect_config(config)
    errors = {item.name: item.detail for item in missing.checks if item.level == "error"}
    assert not missing.ready and "demo.gguf" in errors["模型文件"]
    assert errors.keys() == {"llama-server", "模型根目录", "模型文件"}
    install_chat_files(chat_root)
    complete = diagnostics.inspect_config(config)
    assert complete.ready
    assert any(item.name == "嵌入模型" and item.level == "warning" for item in complete.checks)
    assert any(item.name.endswith("materials") and item.level == "warning" for item in complete.checks)
    assert any("31811" in item.detail for item in complete.checks)
    assert complete.log_dir == state.paths().state / "logs"
    listener = SimpleNamespace(status="LISTEN", pid=123, laddr=SimpleNamespace(port=31811, ip="127.0.0.1"))
    monkeypatch.setattr(diagnostics.psutil, "net_connections", lambda kind: [listener])
    busy = diagnostics.inspect_config(config)
    assert not busy.ready and any("PID 123" in check.detail and check.level == "error" for check in busy.checks)


def test_embedding_preflight_uses_shared_root_and_stays_lightweight(config, chat_root, monkeypatch):
    executable = install_chat_files(chat_root)
    monkeypatch.delenv("GGML_CUDA_DEVICES", raising=False)
    monkeypatch.delenv("GGML_BACKEND_PATH", raising=False)
    document = state.read_json(config)
    document["materialsSync"].pop("hybrid")
    document["embeddingServer"]["device"] = "cpu"
    state.write_json(config, document)
    directory = config.parent / "模型/Qwen3-VL-Embedding-8B"
    directory.mkdir(parents=True)
    weights = directory / "Qwen3-VL-Embedding-8B.Q8_0.gguf"
    projection = directory / "Qwen3-VL-Embedding-8B.mmproj-Q8_0.gguf"
    weights.touch()
    projection.touch()
    preset = config.parent / "configure/Qwen3-VL-Embedding-8B.ini"
    original = Path.open

    def guard(path, *args, **kwargs):
        assert path.suffix != ".gguf", "preflight must not read model contents"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected hardware probe"))
    report = diagnostics.inspect_config(config)
    assert report.ready and report.hybrid and report.embedding["device"] == "cpu"
    assert any("仅使用 CPU" in item.detail for item in report.checks)
    ok = {item.name: item.detail for item in report.checks if item.level == "ok"}
    assert ok["模型预设"] == str(chat_root / "models.ini")
    assert ok["嵌入预设"] == str(preset)
    assert str(weights) in ok["嵌入模型"] and str(projection) in ok["嵌入模型"]
    assert "池化 last" in ok["嵌入参数"] and "2000 字节" in ok["嵌入参数"]
    assert str(preset.with_suffix(".embedding.json")) in ok["检索配置"]
    document["embeddingServer"]["device"] = "gpu"
    state.write_json(config, document)
    report = diagnostics.inspect_config(config)
    fit = executable.with_name("llama-fit-params" + executable.suffix)
    assert any(str(fit) in c.detail and "CPU" in c.detail and c.level == "warning" for c in report.checks)
    fit.touch(mode=0o700)
    report = diagnostics.inspect_config(config)
    if sys.platform == "linux":
        assert any("HIP" in c.detail and "CPU" in c.detail and c.level == "warning" for c in report.checks)
        backend = executable.with_name("libggml-hip.so")
        backend.symlink_to(fit)
        assert any("HIP" in c.detail and c.level == "warning" for c in diagnostics.inspect_config(config).checks)
        backend.unlink()
        backend.touch()
        report = diagnostics.inspect_config(config)
        assert any(c.name == "嵌入设备" and "自动" in c.detail and c.level == "info" for c in report.checks)
        for tool in fit, executable:
            real = tool.rename(tool.with_suffix(".real"))
            tool.symlink_to(real)
            warning = diagnostics.embedding_device(SimpleNamespace(executable=executable, raw=document))
            assert warning.level == "warning" and str(tool) in warning.detail and "CPU" in warning.detail
            tool.unlink()
            real.rename(tool)
        with monkeypatch.context() as env:
            env.setenv("GGML_BACKEND_PATH", str(backend))
            warning = diagnostics.embedding_device(SimpleNamespace(executable=executable, raw=document))
            assert warning.level == "warning" and "外部设备" in warning.detail and "CPU" in warning.detail
    else:
        assert any(c.name == "嵌入设备" and "CPU" in c.detail and c.level == "warning" for c in report.checks)
    other = SimpleNamespace(executable=executable.with_name("llama-server.exe"), raw=document)
    other.executable.with_name("llama-fit-params.exe").touch(mode=0o700)
    warning = diagnostics.embedding_device(other)
    assert warning.level == "warning" and "Linux" in warning.detail and "CPU" in warning.detail
    profile = preset.with_suffix(".embedding.json")
    original_profile = profile.read_bytes()
    for change in (lambda: profile.write_text("{}", encoding="utf-8"), profile.unlink):
        change()
        report = diagnostics.inspect_config(config)
        assert report.ready and any(profile.name in c.detail and c.level == "warning" for c in report.checks)
    profile.write_bytes(original_profile)
    for change in (projection.unlink, lambda: preset.write_text("[broken]", encoding="utf-8"), preset.unlink):
        change()
        report = diagnostics.inspect_config(config)
        assert report.ready
        assert any(c.name == "嵌入模型" and c.level == "warning" and "关键词" in c.detail for c in report.checks)

    document["materialsSync"]["hybrid"] = False
    state.write_json(config, document)
    monkeypatch.setattr(diagnostics.embedding_model, "read_preset", lambda _: pytest.fail("hybrid is off"))
    report = diagnostics.inspect_config(config)
    assert not report.hybrid and any(item.name == "资料混合检索" and item.level == "info" for item in report.checks)


def test_embedding_preflight_checks_text_only_preset_pooling_and_shards(config, chat_root):
    install_chat_files(chat_root)
    document = state.read_json(config)
    document["embeddingServer"].update(modelsPreset="独立.ini", device="cpu")
    state.write_json(config, document)
    report = diagnostics.inspect_config(config)
    missing = next(item.detail for item in report.checks if item.name == "嵌入模型")
    assert report.ready and "独立.ini" in missing
    prefix = config.parent / "模型"
    first, second = (prefix / f"encoder-{number:05d}-of-00002.gguf" for number in (1, 2))
    first.touch()
    preset = config.parent / "独立.ini"
    source = f"[text-encoder]\nmodel = {first.name}\nbatch-size = 512\nparallel = 2\n"
    preset.write_text(source, encoding="utf-8")
    profile = state.read_json(config.parent / "configure/embeddinggemma-2.embedding.json")
    state.write_json(preset.with_suffix(".embedding.json"), profile | {"model": "text-encoder"})
    report = diagnostics.inspect_config(config)
    assert report.ready and any(str(second) in item.detail and item.level == "warning" for item in report.checks)
    second.touch()
    for pooling in ("", "last", "none"):
        preset.write_text(source + (f"pooling = {pooling}\n" if pooling else ""), encoding="utf-8")
        report = diagnostics.inspect_config(config)
        assert report.ready
        checks = {item.name: item for item in report.checks}
        if pooling == "none":
            assert checks["嵌入模型"].level == "warning" and "pooling" in checks["嵌入模型"].detail
            continue
        assert checks["嵌入设备"].level == "info" and "仅使用 CPU" in checks["嵌入设备"].detail
        assert "text-encoder" in checks["嵌入模型"].detail and "投影" not in checks["嵌入模型"].detail
        assert f"池化 {pooling or '模型默认'}" in checks["嵌入参数"].detail
        assert "并行 2" in checks["嵌入参数"].detail and "批次 512" in checks["嵌入参数"].detail


def test_service_command_uses_sibling_cli_and_exact_run_id(config, monkeypatch):
    calls = []

    def popen(args, **kwargs):
        calls.append((args, kwargs))
        kwargs["stdout"].write("启动失败".encode())
        return SimpleNamespace(poll=lambda: 1, returncode=1)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(state, "application_root", lambda: state.paths().home.parent / "安装 目录")
    monkeypatch.setattr(desktop_startup.subprocess, "Popen", popen)
    monkeypatch.setenv("PATH", "")
    assert desktop_startup.ServiceCommand(config).result() == "启动失败"
    assert desktop_startup.ServiceCommand(config, stop_run_id="a" * 32).result() == "启动失败"
    assert Path(calls[0][0][0]).stem == "vastarmorai-cli"
    assert calls[0][0][1:] == ["--Start", "--Detach", "--RuntimeConfig", str(config)]
    assert calls[1][0][1:] == ["--Stop", "--RunId", "a" * 32, "--RuntimeConfig", str(config)]
    assert calls[0][1]["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert calls[0][1]["env"]["VASTARMORAI_HOME"] == str(state.paths().home)
    assert all(kwargs["stdout"].closed for _, kwargs in calls)


def test_service_command_rejects_unknown_config(config):
    with pytest.raises(ValueError):
        desktop_startup.ServiceCommand(config.with_name("unregistered.json"))
    with pytest.raises(ValueError):
        desktop_startup.ServiceCommand(state.paths().home.parent / "outside.json")


def test_runtime_verifies_config_owner_session_and_run_id(config, monkeypatch):
    class Session(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/vastarmorai/admin/api/session"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"authenticated":false}')

        def log_message(self, *args):
            pass

    root = state.state_dir(config)
    record = {
        "runId": "b" * 32, "configPath": str(config), "status": "running",
        "logDirectory": str(state.paths().state / "logs" / ("b" * 32)),
        "supervisor": processes.identity(os.getpid(), "supervisor"),
    }
    with HTTPServer(("127.0.0.1", 0), Session) as server:
        port = server.server_port
        url = f"http://127.0.0.1:{port}"
        record["endpoints"] = {"admin": url}
        state.write_state(root, record)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            runtime = desktop_startup.inspect_runtime(config)
            assert runtime.origin() == url + "/" and runtime.run_id == record["runId"]
        finally:
            server.shutdown()
            thread.join(timeout=5)
        monkeypatch.setattr(processes, "listener_ownership", lambda *args, **kwargs: "foreign")
        monkeypatch.setattr(desktop_startup, "_is_admin", lambda _: pytest.fail("Unverified endpoint probed"))
        with pytest.raises(RuntimeError, match="端口"):
            desktop_startup.inspect_runtime(config)
    for invalid in ("http://localhost:31811", "http://127.0.0.1:31811@other", "http://127.0.0.1:65536"):
        state.write_state(root, {**record, "endpoints": {"admin": invalid}})
        with pytest.raises(RuntimeError, match="管理地址"):
            desktop_startup.inspect_runtime(config)
    for key, value in (("configPath", str(config.parent)), ("runId", "bad"), ("logDirectory", str(config.parent))):
        state.write_state(root, {**record, key: value})
        with pytest.raises(RuntimeError, match="不匹配"):
            desktop_startup.inspect_runtime(config)


def test_webview_allows_only_the_verified_origin_and_safe_names():
    page = SimpleNamespace(port=32100)
    for url in (
        "http://localhost:32100/", "http://127.0.0.1:31811/", "https://127.0.0.1:32100/",
        "http://name@127.0.0.1:32100/", "javascript:alert(1)", "file:///tmp/local",
    ):
        assert not same_origin(QUrl(url), page.port)
    origin = "http://127.0.0.1:32100/"
    assert AdminPage.acceptNavigationRequest(page, QUrl(origin), 0, True)
    assert not AdminPage.acceptNavigationRequest(page, QUrl(origin), 0, False)
    assert not AdminPage.acceptNavigationRequest(page, QUrl(origin + "other"), 0, True)
    assert download_name("../../重要文档.txt") == "重要文档.txt"
    assert download_name(r"..\..\NUL.txt") == "attachment"
    assert download_name("..") == "attachment"
    assert download_name("name\u202e.exe") == "name_.exe"


def test_wayland_editor_transitions_do_not_restart_composition(monkeypatch):
    from vastarmorai_service_manager import desktop_web

    changes = []
    proxy = SimpleNamespace(enabled=True, testAttribute=lambda _: proxy.enabled)
    view = SimpleNamespace(focusProxy=lambda: proxy, _input_enabled=False)
    notify = desktop_web.AdminView._sync_input_focus

    def changed(target):
        assert target is proxy
        changes.append(target.enabled)
        notify(view)  # A focus notification can itself move the caret.

    window = SimpleNamespace(focusObjectChanged=SimpleNamespace(emit=changed))
    app = SimpleNamespace(focusObject=lambda: proxy, focusWindow=lambda: window)
    monkeypatch.setattr(desktop_web, "QApplication", app)
    notify(view)
    notify(view)
    assert changes == [True]
    proxy.enabled = False
    notify(view)
    assert changes == [True, False]
    app.focusObject = lambda: object()
    proxy.enabled = True
    notify(view)
    assert changes == [True, False]
    app.focusObject = lambda: proxy
    notify(view)
    assert changes == [True, False, True]


@pytest.fixture
def window(config, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(config.parent))
    app = QApplication.instance() or QApplication([])
    previous = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    shell = desktop.Window(config)
    shell.show()
    try:
        yield shell
    finally:
        shell.shutdown()
        shell.close()
        shell.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.setQuitOnLastWindowClosed(previous)


def until(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline, "Timeout waiting for Qt"
        QCoreApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture
def measured_rows(window, monkeypatch):
    check = diagnostics.Check("模型根目录", "找不到文件 / 模型根目录 / example.gguf " * 25, "error")
    window.prepared(diagnostics.Report({"modelsRoot": "./模型"}, "revision", [check]), automatic=False)
    # A long configuration path can raise the minimum width on Windows runners.
    narrow = max(800, window.minimumWidth(), window.minimumSizeHint().width())
    window.resize(narrow * 2, 1200)
    table = window.setup.table
    timer = window.setup._row_timer
    until(lambda: not timer.isActive())
    assert table.rowHeight(0) == table.sizeHintForRow(0)
    widths = []
    resize = table.resizeRowsToContents

    def measure():
        widths.append(table.columnWidth(2))
        resize()

    monkeypatch.setattr(table, "resizeRowsToContents", measure)
    return table, timer, widths


def test_window_fills_client_area_without_recoloring_menu(window):
    for widget in (window, window.stack):
        assert widget.autoFillBackground()
        assert widget.palette().window().color().name() == "#f8faf8"
    assert window.menuBar().palette().window() == QApplication.palette(window.menuBar()).window()


def test_short_screen_keeps_actions_visible_while_scrolling_model_fields(window):
    window.prepared(diagnostics.Report({}, "revision"), automatic=False)
    window.resize(800, 600)
    form = window.setup
    scroll = form.findChild(QScrollArea)
    until(lambda: scroll.verticalScrollBar().maximum() > 0)
    assert window.height() <= 600
    start = form.start.geometry()
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    QCoreApplication.processEvents()
    assert form.start.geometry() == start and form.rect().contains(start)
    assert form.rect().contains(form.retry.geometry()) and form.start.isEnabled()


def test_setup_coalesces_width_changes_and_preserves_draft(window, measured_rows):
    table, timer, widths = measured_rows
    edit = window.setup.fields["modelsRoot"]
    edit.setFocus()
    edit.setText("正在编辑的路径")
    edit.setCursorPosition(2)
    wide_height = table.rowHeight(0)
    for width in range(window.width() - 10, window.width() // 2 - 1, -10):
        window.resize(width, window.height())
    assert not widths and timer.isActive() and timer.isSingleShot()
    assert [t for t in window.setup.findChildren(QTimer) if t.interval() == 80] == [timer]
    until(lambda: not timer.isActive())
    assert widths == [table.columnWidth(2)]
    assert table.rowHeight(0) == table.sizeHintForRow(0) > wide_height
    assert edit.hasFocus() and edit.text() == "正在编辑的路径" and edit.cursorPosition() == 2

    for height in range(1210, 1400, 10):
        window.resize(window.width(), height)
    QCoreApplication.processEvents()
    assert widths == [table.columnWidth(2)] and not timer.isActive()

    # The stretched detail column can change without a window resize.
    table.item(0, 1).setText("模型根目录及预设文件检查")
    until(lambda: len(widths) > 1 and not timer.isActive())
    assert len(widths) == 2 and widths[0] > widths[1] == table.columnWidth(2)
    assert table.rowHeight(0) == table.sizeHintForRow(0)


def test_setup_corrects_for_scrollbar_at_most_once(window, measured_rows):
    table, timer, widths = measured_rows
    table.setFixedHeight(table.rowHeight(0) + 12)
    QCoreApplication.processEvents()
    assert not table.verticalScrollBar().isVisible()
    for width in range(window.width() - 20, window.width() // 2 - 1, -20):
        window.resize(width, window.height())
    until(lambda: table.verticalScrollBar().isVisible() and not timer.isActive())
    assert 1 <= len(widths) <= 2 and widths[-1] == table.columnWidth(2)
    assert table.rowHeight(0) == table.sizeHintForRow(0)


def test_setup_remeasures_font_and_dpi_without_losing_selection(window, measured_rows):
    table, timer, widths = measured_rows
    checks = [diagnostics.Check("检查", f"{i} " + "long path 目录 " * 32, "error") for i in range(40)]
    window.setup.show_checks(checks)
    until(lambda: table.verticalScrollBar().isVisible() and not timer.isActive())
    table.setCurrentCell(6, 2)
    table.verticalScrollBar().setValue(250)
    widths.clear()
    for widget, kind in ((table, QEvent.Type.FontChange), (window, QEvent.Type.DevicePixelRatioChange)):
        QCoreApplication.sendEvent(widget, QEvent(kind))
        until(lambda: not timer.isActive())
        assert widths == [table.columnWidth(2)]
        widths.clear()
    window.resize(window.width() - 300, window.height())
    until(lambda: widths and not timer.isActive())
    assert table.rowHeight(6) == table.sizeHintForRow(6)
    assert table.currentRow() == 6 and table.item(6, 2).isSelected()
    assert table.verticalScrollBar().value() == 250


def test_setup_pauses_hidden_measurement_and_destroys_pending_timer(window, measured_rows):
    table, timer, widths = measured_rows
    other = QWidget()
    window.stack.addWidget(other)
    window.resize(window.width() - 200, window.height())
    assert timer.isActive()
    window.stack.setCurrentWidget(other)
    window.resize(window.width() - 100, window.height())
    detail = "新诊断 <示例> & 模型文件 " * 40
    window.setup.show_checks([diagnostics.Check("检查", detail)])
    QCoreApplication.processEvents()
    assert not widths and not timer.isActive()
    window.stack.setCurrentWidget(window.setup)
    until(lambda: widths and not timer.isActive())
    assert widths[-1] == table.columnWidth(2)
    assert table.rowHeight(0) == table.sizeHintForRow(0)
    assert table.item(0, 2).text() == detail and "&lt;示例&gt; &amp;" in table.item(0, 2).toolTip()

    widths.clear()
    destroyed = []
    timer.destroyed.connect(lambda: destroyed.append(True))
    window.resize(window.width() + 200, window.height())
    assert timer.isActive()
    window.setup.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert destroyed and not widths


def test_single_instance_wakes_only_the_matching_profile(window, config, monkeypatch):
    first = desktop.SingleInstance(config)
    assert first.acquire()
    try:
        assert desktop.SingleInstance(config).acquire() is False
        until(first.server.hasPendingConnections)
        first.notify(window)
        key = desktop_startup.instance_key(config)
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert desktop_startup.instance_key(config) == key
        monkeypatch.setenv("VASTARMORAI_HOME", str(state.paths().home.parent / "other home"))
        assert desktop_startup.instance_key(state.default_config_path()) != key
    finally:
        first.close()


def test_model_browsers_resolve_draft_paths_and_save_independent_settings(window, config, monkeypatch):
    window.begin()
    until(lambda: window.job is None)
    form = window.setup
    assert form.hybrid.isChecked()
    assert [form.device.itemData(i) for i in range(form.device.count())] == ["cpu", "gpu"]
    assert [form.device.itemText(i) for i in range(form.device.count())] == ["CPU", "GPU"]
    assert form.device.currentData() == "gpu"
    original = state.read_json(config)
    form.fields["modelsRoot"].setText("草稿")
    form.device.setCurrentIndex(0)
    form.hybrid.setChecked(False)
    starts = []
    directory = config.parent / "草稿/独立目录"
    chat = config.parent / "配置/主模型.ini"
    embedding = config.parent / "配置/嵌入模型.ini"

    def choose_directory(parent, title, start):
        starts.append(Path(start))
        return str(directory)

    def choose_file(parent, title, start, extensions):
        starts.append(Path(start))
        return str(chat if title == "主模型预设文件" else embedding), ""

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_directory)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose_file)
    buttons = {button.accessibleName(): button for button in form.findChildren(QPushButton)}
    buttons["选择模型根目录"].click()
    buttons["选择主模型预设文件"].click()
    buttons["选择嵌入模型预设文件"].click()
    assert starts == [
        config.parent / "草稿", config.parent / "models.ini", config.parent / "configure/Qwen3-VL-Embedding-8B.ini",
    ]
    form.start.click()
    until(lambda: window.job is None)
    assert state.read_json(config) == {
        **original,
        "llamaServer": {**original["llamaServer"], "modelsRoot": str(directory), "modelsPreset": str(chat)},
        "embeddingServer": {**original["embeddingServer"], "modelsPreset": str(embedding), "device": "cpu"},
        "materialsSync": {**original["materialsSync"], "hybrid": False},
    }
    assert form.device.currentData() == "cpu" and not form.hybrid.isChecked()
    assert form.fields["modelsPreset"].text() == str(chat)
    assert form.embedding_fields["modelsPreset"].text() == str(embedding)


def test_missing_embedding_weights_allow_start_after_saving(window, config, chat_root, monkeypatch):
    install_chat_files(chat_root)
    launched = []
    monkeypatch.setattr(window, "start_command", lambda: launched.append(True))
    window.prepare(automatic=False)
    until(lambda: window.job is None)
    table = window.setup.table
    warnings = [table.item(i, 2).text() for i in range(table.rowCount()) if table.item(i, 0).text() == "注意"]
    assert not launched and any("Qwen3-VL-Embedding-8B.Q8_0.gguf" in warning for warning in warnings)
    window.setup.start.click()
    until(lambda: window.job is None)
    assert launched == [True] and state.read_json(config)["embeddingServer"]["device"] == "gpu"


def test_missing_device_suggests_gpu_without_changing_configuration(window, config):
    document = state.read_json(config)
    del document["embeddingServer"]["device"]
    state.write_json(config, document)
    window.begin()
    until(lambda: window.job is None)
    assert window.setup.device.currentData() == "gpu"
    assert state.read_json(config) == document
    window.setup.start.click()
    until(lambda: window.job is None)
    assert state.read_json(config)["embeddingServer"]["device"] == "gpu"


def test_invalid_device_can_be_repaired_but_old_configuration_cannot_be_saved(window, config):
    document = state.read_json(config)
    document["embeddingServer"]["device"] = "bad-device"
    state.write_json(config, document)
    window.begin()
    until(lambda: window.job is None)
    assert window.setup.device.currentIndex() == -1
    window.setup.start.click()
    assert "请选择" in window.setup.message.text() and state.read_json(config) == document
    window.setup.device.setCurrentIndex(0)
    window.setup.start.click()
    until(lambda: window.job is None)
    assert state.read_json(config)["embeddingServer"]["device"] == "cpu"

    document["configurationVersion"] = 4
    state.write_json(config, document)
    window.setup.retry.click()
    until(lambda: window.job is None)
    assert not window.setup.start.isEnabled() and not window.setup.revision
    assert "configurationVersion" in window.setup.table.item(0, 2).text()
    assert state.read_json(config) == document


def test_stop_to_edit_rechecks_revision_without_restarting(window, config, monkeypatch):
    runtime = desktop.Runtime("3" * 32, {}, "running", config.parent, 31811, ())
    calls = []

    def command(path, *, stop_run_id):
        calls.append((path, stop_run_id))
        return SimpleNamespace(stopping=True, result=lambda: "")

    monkeypatch.setattr(desktop, "ServiceCommand", command)
    monkeypatch.setattr(desktop, "inspect_runtime", lambda path: None)
    monkeypatch.setattr(desktop, "inspect_config", lambda path: diagnostics.Report({}, "updated"))
    window.current = runtime
    window.busy(False)
    window.edit_action.trigger()
    assert calls == [(config, runtime.run_id)]
    assert not window.setup.start.isEnabled() and not window.edit_action.isEnabled()
    window.poll()
    until(lambda: window.job is None)
    assert window.setup.revision == "updated" and window.setup.start.isEnabled()
    assert window.current is None and window.command is None and len(calls) == 1
    assert not window.edit_action.isEnabled() and not window.stop_action.isEnabled()


def test_configuration_conflict_cannot_overwrite_concurrent_admin_change(window, config):
    window.begin()
    until(lambda: window.job is None)
    assert window.maintenance.isEnabled() and window.setup.start.isEnabled()
    assert window.setup.fields["modelsRoot"].text() == "./模型"
    document = state.read_json(config)
    document["llamaServer"]["modelsRoot"] = "changed"
    state.write_json(config, document)
    window.setup.fields["modelsRoot"].setText("draft")
    window.setup.start.click()
    until(lambda: window.job is None)
    assert "重新检查" in window.setup.table.item(0, 2).text()
    assert state.read_json(config)["llamaServer"]["modelsRoot"] == "changed"
    window.setup.retry.click()
    until(lambda: window.job is None)
    assert window.setup.fields["modelsRoot"].text() == "changed"
    window.setup.fields["modelsRoot"].setText("changed-again")
    window.setup.start.click()
    until(lambda: window.job is None)
    assert state.read_json(config)["llamaServer"]["modelsRoot"] == "changed-again"


def test_existing_supervisor_and_restart_reuse_only_verified_admin_view(window, config, monkeypatch):
    opened = []
    stopped = []

    class View(QWidget):
        loadFinished = Signal(bool)
        renderProcessTerminated = Signal(int, int)

        def __init__(self, runtime, directory, parent):
            super().__init__(parent)
            self.runtime = runtime

        def load(self, url):
            opened.append(url.toString())
            self.loadFinished.emit(True)

        def shutdown(self):
            self.deleteLater()

    def command(path, *, stop_run_id):
        assert path == config
        stopped.append(stop_run_id)
        return None

    runtime = desktop.Runtime("1" * 32, {}, "starting", config.parent, None, ())
    monkeypatch.setattr(desktop, "inspect_runtime", lambda path: runtime)
    monkeypatch.setattr(desktop, "AdminView", View)
    monkeypatch.setattr(desktop, "ServiceCommand", command)
    window.begin()
    until(lambda: window.job is None)
    assert not opened and "等待" in window.setup.message.text()
    runtime = desktop.Runtime("1" * 32, {}, "running", config.parent, 31811, ())
    window.poll()
    until(lambda: window.job is None)
    assert opened == ["http://127.0.0.1:31811/"]
    view = window.view
    for width in (920, 1280, 1024):
        window.resize(width, 900)
    runtime = desktop.Runtime("1" * 32, {}, "running", config.parent, 31811, ())
    window.poll()
    until(lambda: window.job is None)
    assert window.view is window.stack.currentWidget() is view
    assert view.geometry() == window.stack.contentsRect()
    assert opened == ["http://127.0.0.1:31811/"]
    runtime = desktop.Runtime("2" * 32, {}, "running", config.parent, 32222, ())
    window.poll()
    until(lambda: window.job is None)
    assert opened[-1] == "http://127.0.0.1:32222/"
    window.close()
    assert not stopped
    window.stop_services()
    assert stopped == ["2" * 32]


def test_stop_while_starting_and_wait_for_maintenance_handoff(window, config, monkeypatch):
    commands = []

    class Pending:
        def __init__(self, path, *, stop_run_id):
            commands.append(stop_run_id)
            self.stopping = stop_run_id is not None
            self.output = SimpleNamespace(close=lambda: None)

        def result(self):
            return None

    monkeypatch.setattr(desktop, "ServiceCommand", Pending)
    window.prepared(diagnostics.Report({}, "revision"), automatic=True)
    assert commands == [None]
    runtime = desktop.Runtime("3" * 32, {}, "starting", config.parent, None, ())
    window.connected(runtime)
    assert window.stop_action.isEnabled()
    window.stop_action.trigger()
    assert commands == [None, runtime.run_id]
    assert not window.stop_action.isEnabled()

    requested = []
    monkeypatch.setattr(desktop, "QApplication", SimpleNamespace(quit=lambda: requested.append(True)))
    monkeypatch.setattr(desktop.lifecycle_gate, "maintenance_pending", lambda: True)
    monkeypatch.setattr(desktop.lifecycle_gate, "windows_should_exit", lambda: False)
    window.check_maintenance()
    assert not requested
    monkeypatch.setattr(desktop.lifecycle_gate, "windows_should_exit", lambda: True)
    window.setProperty("maintenanceHandoff", True)
    window.check_maintenance()
    assert not requested
    window.setProperty("maintenanceHandoff", False)
    window.check_maintenance()
    assert requested == [True]


@pytest.mark.parametrize("frozen", [False, True])
def test_first_launch_shows_model_form_before_starting(window, config, chat_root, monkeypatch, frozen):
    install_chat_files(chat_root)
    document = state.read_json(config)
    config.unlink()
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(Path(__file__).resolve().parents[1]), raising=False)
    if frozen:
        # Resolve the MSI path inside the window fixture's profile without consulting the host shell.
        monkeypatch.setattr(desktop.lifecycle_gate, "local_app_data", lambda: Path(os.environ["LOCALAPPDATA"]))
    assert window.default
    calls = []

    def initialize(path, *, allow_repair):
        assert path == config and allow_repair
        calls.append(True)
        state.write_json(config, document)

    monkeypatch.setattr(desktop.installation, "prepare_config", initialize)
    monkeypatch.setattr(window, "start_command", lambda: pytest.fail("unexpected automatic first launch"))
    window.begin()
    until(lambda: window.job is None)
    assert window.setup.welcome.isVisible() and not calls
    assert not window.setup.import_materials.isEnabled() and not window.import_action.isEnabled()
    checks = window.setup.table
    assert checks.rowCount() == 4
    paths = {checks.item(i, 1).text(): checks.item(i, 2).text() for i in range(checks.rowCount())}
    assert paths == {
        "配置目录": str(config.parent), "会话与统计": str(state.data_dir(config)),
        "运行状态": str(state.state_dir(config)), "缓存与下载": str(desktop.installation.paths().cache),
    }
    assert paths["会话与统计"] != paths["运行状态"]
    assert Path(paths["会话与统计"]).name == Path(paths["运行状态"]).name
    assert window.maintenance.isEnabled() and not window.setup.start.isVisible()
    window.setup.initialize.click()
    until(lambda: window.job is None)
    assert not window.setup.welcome.isVisible() and calls == [True]
    assert window.setup.form.isVisible() and window.maintenance.isEnabled()
    assert window.setup.import_materials.isEnabled() and window.import_action.isEnabled()
    assert window.setup.hybrid.isChecked() and window.setup.device.currentData() == "gpu"
    assert set(window.setup.fields) == {"installDirectory", "modelsRoot", "modelsPreset"}
    assert set(window.setup.embedding_fields) == {"modelsPreset"}
    for section, fields in (("llamaServer", window.setup.fields), ("embeddingServer", window.setup.embedding_fields)):
        assert all(edit.text() == document[section][name] for name, edit in fields.items())
    assert window.setup.start.isEnabled()


@pytest.mark.parametrize("content", [None, b"{", b"{}", b'{"groups": []}'])
def test_websearch_references_missing_or_invalid_is_a_warning(config, monkeypatch, content):
    monkeypatch.setattr(diagnostics.psutil, "net_connections", lambda kind: [])
    document = state.read_json(config)
    web = document["mcpServers"][1]
    web["enabled"] = True
    template = config.parent / "推荐清单.json"
    web["settings"]["referencesFile"] = template.name
    if content is not None:
        template.write_bytes(content)
    state.write_json(config, document)
    report = diagnostics.inspect_config(config)
    results = [item for item in report.checks if item.name == web["id"] and "端口" not in item.detail]
    if content == b'{"groups": []}':
        assert all(item.level == "ok" for item in results)
    else:
        assert any(item.level == "warning" and str(template) in item.detail for item in results)
        assert all(item.level != "error" for item in results)


def test_missing_pyside_explains_build_group(monkeypatch, capsys):
    import builtins

    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "desktop_window":
            raise ModuleNotFoundError("No module named PySide6", name="PySide6")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    assert entry.main([]) == 1
    message = capsys.readouterr().err
    assert "PySide6" in message and "build" in message and "--Setup" in message


def test_profile_marker_never_claims_existing_directory(config, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(config.parent))
    monkeypatch.setenv("LOCALAPPDATA", str(config.parent))
    profile = desktop_startup.profile_directory(config)
    marker = profile / ".vastarmorai-webengine.json"
    assert state.read_json(marker) == {"version": 1, "key": desktop_startup.instance_key(config)}
    marker.unlink()
    (profile / "personal").touch()
    assert desktop_startup.profile_directory(config) == profile
    assert not marker.exists()


def test_missing_default_configuration_reuses_a_verified_service(window, config, monkeypatch):
    config.unlink()
    assert window.default
    runtime = desktop.Runtime("5" * 32, {}, "running", config.parent, 32111, ())
    connected = []
    monkeypatch.setattr(desktop, "inspect_runtime", lambda path: runtime)
    monkeypatch.setattr(window, "connected", connected.append)
    monkeypatch.setattr(installation, "prepare_config", lambda *a, **kw: pytest.fail("unexpected initialization"))
    window.begin()
    until(lambda: window.job is None)
    assert connected == [runtime]
    assert not window.setup.welcome.isVisible() and not config.exists()


def test_restored_window_neither_consumes_primary_result_nor_starts_stopped_services(window, monkeypatch):
    from vastarmorai_service_manager import maintenance

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(maintenance, "result_message", lambda: pytest.fail("only the primary window reads this"))
    monkeypatch.setattr(desktop, "inspect_runtime", lambda path: None)
    monkeypatch.setattr(installation, "prepare_config", lambda path, *, allow_repair: None)
    monkeypatch.setattr(desktop, "inspect_config", lambda path: diagnostics.Report({}, "ready"))
    monkeypatch.setattr(window, "start_command", lambda: pytest.fail("unexpected launch after maintenance"))
    window.begin(resume=True)
    until(lambda: window.job is None)
    assert window.setup.start.isEnabled()


def test_gui_child_preserves_boot_lease_after_parent_closes(config, monkeypatch):
    gate = desktop.lifecycle_gate
    (config.parent / "runtime.lock").touch()
    monkeypatch.setattr(gate, "_package", lambda: config.parent)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    children = []
    launch = desktop_startup.subprocess.Popen
    ready = config.parent / "ready"

    def run_placeholder(argv, **options):
        assert argv[-2:] == ["--RuntimeConfig", str(config)]
        code = "import pathlib,sys,time\npathlib.Path(sys.argv[1]).touch()\ntime.sleep(20)"
        child = launch([sys.executable, "-I", "-B", "-c", code, str(ready)], **options)
        children.append(child)
        return child

    monkeypatch.setattr(desktop_startup.subprocess, "Popen", run_placeholder)
    try:
        with gate._lease(exclusive=False) as handle:
            monkeypatch.setattr(gate, "_boot_handle", handle)
            desktop_startup.ServiceCommand(config).output.close()
        monkeypatch.setattr(gate, "_boot_handle", None)
        until(lambda: ready.is_file() or children[0].poll() is not None)
        assert ready.is_file()
        with pytest.raises(BlockingIOError), gate._lease(exclusive=True):
            pytest.fail("child lost the lease before its own bootstrap")
    finally:
        for child in children:
            child.terminate()
            child.wait(timeout=5)
    with gate._lease(exclusive=True):
        pass


def test_resume_argument_registers_and_retires_exact_window(config):
    # A fresh interpreter owns the event loop, avoiding shared QApplication state across tests.
    import subprocess

    source = """
import sys
from contextlib import contextmanager
from pathlib import Path
from vastarmorai_service_manager import desktop, desktop_window as shell

expected = Path(sys.argv[1]).resolve()
events = []

@contextmanager
def register(path):
    events.append(("enter", path))
    try:
        yield
    finally:
        events.append(("leave", path))

def begin(self, *, resume=False):
    events.append(("resume" if resume else "start", self.path))
    shell.QApplication.quit()

shell.lifecycle_gate.register_window = register
shell.Window.begin = begin
assert desktop.main(["--RuntimeConfig", str(expected), "--ResumeWindow"]) == 0
assert events == [(step, expected) for step in ("enter", "resume", "leave")], events
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "APPDATA", "LOCALAPPDATA"):
        env[name] = str(config.parent)
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-c", source, str(config)], env=env,
        cwd=config.parent, capture_output=True, timeout=25,
    )
    assert child.returncode == 0, child.stderr.decode("utf-8", "replace")
