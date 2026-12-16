"""Exercise the real Qt event loop without network, installers or user data."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QRadioButton

from vastarmorai_service_manager import desktop_dialogs as dialogs
from vastarmorai_service_manager import maintenance, updater


def _until(predicate) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, "Timed out while processing Qt events"
        QTest.qWait(10)


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "自选 数据目录"))
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path))
    app = QApplication.instance() or QApplication([])
    previous = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    launches = []
    closed = []
    monkeypatch.setattr(dialogs, "QApplication", SimpleNamespace(instance=lambda: app, quit=lambda: closed.append(True)))
    monkeypatch.setattr(maintenance, "launch", lambda path, **options: launches.append((path, options)))
    monkeypatch.setattr(maintenance, "available", lambda: True)
    window = QMainWindow()
    window.show()
    try:
        yield SimpleNamespace(
            window=window, config=dialogs.state.default_config_path(), closed=closed, launches=launches,
            package=updater.Package(tmp_path / "缓存 安装包", "0.12.1", "f" * 64, 128 * 1024**2),
        )
    finally:
        for dialog in window.findChildren(dialogs._MaintenanceDialog):
            dialog._shutdown()
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.setQuitOnLastWindowClosed(previous)


def _open(ui, name):
    menu = dialogs.add_maintenance_menu(ui.window, ui.config)
    action = next(item for item in menu.actions() if item.text().startswith(name))
    assert action.isEnabled()
    action.trigger()
    return ui.window.findChild(dialogs._MaintenanceDialog)


def test_check_download_and_install_require_separate_confirmation(ui, monkeypatch):
    release = updater.Update(
        version=ui.package.version, notes='<img src="file:///untrusted">', size=ui.package.size,
        sha256=ui.package.sha256, delta=updater.Delta(1024**2, "d" * 64, ui.package.size, "a" * 64),
    )
    started = threading.Event()
    resume = threading.Event()

    def download(update, *, cancel, progress):
        assert threading.current_thread() is not threading.main_thread()
        assert update is release and not cancel.is_set()
        started.set()
        progress(1024, release.delta_size)
        progress(4096, release.size)
        assert resume.wait(5)
        return ui.package

    monkeypatch.setattr(updater, "check_for_updates", lambda *, cancel: release)
    monkeypatch.setattr(updater, "download_update", download)
    dialog = _open(ui, "检查更新")
    _until(lambda: dialog.task is None)
    assert dialog.notes.toPlainText() == release.notes
    assert "增量" in dialog.text.text() and not started.is_set()
    dialog.submit.click()
    try:
        _until(lambda: dialog.bar.maximum() == release.size)
        assert "改为下载完整" in dialog.heading.text()
    finally:
        resume.set()
    _until(lambda: dialog.task is None)
    assert ui.package.sha256 in dialog.notes.toPlainText()
    assert f"https://github.com/{updater.REPOSITORY}/releases/tag/{updater.TAG}{release.version}" in dialog.notes.toPlainText()
    assert "同源 SHA-256" in dialog.text.text() and "不验证数字签名" in dialog.text.text()
    assert "所有已登记的服务实例" in dialog.text.text() and "恢复原先运行的服务" in dialog.text.text()
    assert not ui.launches
    dialog.submit.click()
    assert ui.window.property("maintenanceHandoff")
    _until(lambda: ui.closed)
    assert ui.launches == [(ui.config, {
        "package": ui.package.path, "version": ui.package.version, "size": release.size, "sha256": ui.package.sha256,
    })]


def test_cancel_waits_for_cleanup_without_blocking_the_gui(ui, monkeypatch):
    cleaning = threading.Event()
    resume = threading.Event()

    def lookup(*, cancel):
        assert cancel.wait(5)
        cleaning.set()
        assert resume.wait(5)
        raise updater.UpdateCancelled("已取消")

    monkeypatch.setattr(updater, "check_for_updates", lookup)
    dialog = _open(ui, "检查更新")
    dialog.close()
    try:
        _until(cleaning.is_set)
        assert dialog.isVisible() and not dialog.back.isEnabled()
    finally:
        resume.set()
    _until(lambda: ui.window.findChild(dialogs._MaintenanceDialog) is None)
    assert not ui.closed and not ui.launches


@pytest.mark.parametrize("cancel_while_preparing", [False, True])
def test_cancel_local_upgrade_before_and_after_copy(ui, tmp_path, monkeypatch, cancel_while_preparing):
    source = tmp_path / "外部目录" / "待验证的安装包"

    def prepare(path, *, cancel):
        assert path == source
        if cancel_while_preparing:
            # A copy may have finished just before cancellation, so even a success must be ignored.
            assert cancel.wait(5)
        return ui.package

    monkeypatch.setattr(updater, "prepare_local_package", prepare)
    dialog = dialogs._MaintenanceDialog(ui.window, ui.config, "本地升级")
    dialog.local(source, cache=False)
    dialog.open()
    if not cancel_while_preparing:
        _until(lambda: dialog.task is None)
        details = dialog.notes.toPlainText()
        assert str(source) in details and str(ui.package.path) in details
        assert "GitHub" not in details and ui.package.sha256 in details
        assert "发布者身份" in dialog.text.text()
        assert dialog.submit.isVisible() and dialog.back.text() == "取消安装"
    dialog.back.click()
    _until(lambda: ui.window.findChild(dialogs._MaintenanceDialog) is None)
    assert not ui.launches and not ui.closed and not ui.window.property("maintenanceHandoff")


@pytest.mark.parametrize("cache", [False, True])
def test_local_package_can_be_inspected_or_cached_in_source_mode(ui, monkeypatch, cache):
    selected = []

    def inspect(path, *, cancel):
        selected.append(path)
        return ui.package

    monkeypatch.setattr(maintenance, "available", lambda: False)
    monkeypatch.setattr(updater, "cache_base" if cache else "prepare_local_package", inspect)
    menu = dialogs.add_maintenance_menu(ui.window, ui.config)
    assert not menu.actions()[-1].isEnabled()
    dialog = dialogs._MaintenanceDialog(ui.window, ui.config, "本地安装包")
    dialog.local(ui.package.path, cache=cache)
    dialog.open()
    _until(lambda: dialog.task is None)
    assert selected == [ui.package.path]
    if cache:
        assert "已缓存" in dialog.heading.text()
    else:
        assert ui.package.sha256 in dialog.notes.toPlainText()
    assert not dialog.submit.isVisible() and not ui.launches


@pytest.mark.parametrize("purge", [None, False, True])
def test_uninstall_is_explicit_and_defaults_to_retain(ui, purge):
    dialog = _open(ui, "卸载")
    keep, delete = dialog.findChildren(QRadioButton)
    assert "所有已登记的服务实例" in dialog.text.text() and "关闭应用窗口" in dialog.text.text()
    assert str(ui.config.parent.parent) in dialog.text.text()
    warning = dialog.findChild(QLabel, "note")
    assert "自定义文件" in warning.text() and "其他用户" in warning.text()
    assert keep.isChecked() and not delete.isChecked()
    if purge is None:
        dialog.back.click()
        assert not ui.closed and not ui.launches
        return
    if purge:
        delete.click()
        assert "删除数据" in dialog.submit.text()
        assert "卸载成功后" in warning.text() and "无法恢复" in warning.text()
    dialog.submit.click()
    _until(lambda: ui.closed)
    assert ui.launches == [(ui.config, {"purge": purge})]


def test_helper_failure_does_not_exit_or_retry(ui, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("服务被占用")

    monkeypatch.setattr(maintenance, "launch", fail)
    dialog = _open(ui, "卸载")
    dialog.submit.click()
    assert ui.window.property("maintenanceHandoff")
    dialog.reject()
    _until(lambda: dialog.task is None)
    assert not ui.window.property("maintenanceHandoff")
    assert dialog.isVisible() and dialog.notes.toPlainText() == "服务被占用"
    assert not ui.closed and not dialog.submit.isVisible()
