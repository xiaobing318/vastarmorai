"""Native maintenance controls, available even before the admin service starts."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QHBoxLayout, QMainWindow, QMenu,
    QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QVBoxLayout,
)

from . import __version__, maintenance, state, updater
from .desktop_setup import STYLE, label


DIALOG_STYLE = STYLE + """
QWidget#setup QRadioButton { color: #1b2822; font-size: 14px; padding: 5px 0; }
QWidget#setup QPlainTextEdit {
    color: #1b2822; background: white; font-size: 14px; padding: 8px;
    border: 1px solid #dbe2dd; border-radius: 7px;
}
QWidget#setup QPushButton#remove { background: #a6312c; color: white; border-color: #a6312c; }
QWidget#setup QPushButton#remove:hover { background: #90211a; }
"""
STOP_NOTICE = "请先保存工作。操作会停止本账号下所有已登记的服务实例，并关闭应用窗口。"
SOURCE_NOTICE = "本应用不验证数字签名。同源 SHA-256 无法独立证明发布者身份，请通过独立可信渠道核对后再安装。"


def _size(count: int) -> str:
    return f"{count / 1024**2:.2f} MiB" if count >= 1024**2 else f"{count / 1024:.1f} KiB"


class _Task(QThread):
    """Carry the result back only after the worker has left its cleanup blocks."""

    progress = Signal(int, int)

    def __init__(self, operation: Callable, success: Callable) -> None:
        super().__init__()
        self.operation = operation
        self.success = success
        self.cancel = Event()
        self.error: str | None = None
        self.last_progress = None

    def report(self, done: int, total: int) -> None:
        step = (done * 1000 // max(total, 1), total)
        if step != self.last_progress:
            self.last_progress = step
            self.progress.emit(done, total)

    def run(self) -> None:
        try:
            self.result = self.operation(self)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class _MaintenanceDialog(QDialog):
    def __init__(self, window: QMainWindow, config: Path, title: str) -> None:
        super().__init__(window)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setObjectName("setup")
        self.setStyleSheet(DIALOG_STYLE)
        self.config = config
        self.task: _Task | None = None
        self.update: updater.Update | None = None
        self.action: Callable | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)
        self.heading = label("", "heading")
        self.text = label("")
        for line in (self.heading, self.text):
            line.setWordWrap(True)
            line.setMinimumWidth(560)
            layout.addWidget(line)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMinimumHeight(150)
        self.notes.hide()
        layout.addWidget(self.notes)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        self.bar.hide()
        layout.addWidget(self.bar)
        self.choices = QVBoxLayout()
        layout.addLayout(self.choices)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.back = QPushButton("关闭")
        self.back.setDefault(True)
        self.back.clicked.connect(self.reject)
        self.submit = QPushButton()
        self.submit.setAutoDefault(False)
        self.submit.setObjectName("primary")
        self.submit.clicked.connect(self._submit)
        self.submit.hide()
        buttons.addWidget(self.back)
        buttons.addWidget(self.submit)
        layout.addLayout(buttons)
        QApplication.instance().aboutToQuit.connect(self._shutdown)

    def _prompt(self, button: str, action: Callable) -> None:
        self.action = action
        self.submit.setText(button)
        self.submit.show()
        self.back.setFocus()

    @Slot()
    def _submit(self) -> None:
        if self.action and not self.task:
            action, self.action = self.action, None
            action()

    def _start(self, title: str, operation: Callable, success: Callable, *, cancellable=True) -> None:
        self.heading.setText(title)
        self.text.setText(f"当前版本  {__version__}" if cancellable else
                          "请稍候，维护助手正在核验安装信息及服务状态。通过后窗口将自动关闭。")
        self.notes.hide()
        self.bar.setRange(0, 0)
        self.bar.show()
        self.submit.hide()
        self.back.setText("取消" if cancellable else "请稍候")
        self.back.setEnabled(cancellable)
        self.adjustSize()
        self.task = _Task(operation, success)
        self.task.progress.connect(self._progress)
        self.task.finished.connect(self._finished)
        self.task.start()

    @Slot(int, int)
    def _progress(self, done: int, total: int) -> None:
        if not self.task or self.task.cancel.is_set() or not self.update:
            return
        delta = total == self.update.delta_size
        if done == total:
            self.heading.setText("正在重建并校验安装包…" if delta else "正在校验安装包…")
        elif delta:
            self.heading.setText("正在下载增量更新…")
        elif self.update.delta_size:
            self.heading.setText("增量更新不可用，已改为下载完整安装包")
        else:
            self.heading.setText("正在下载完整安装包…")
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.text.setText(f"{_size(done)} / {_size(total)}")

    @Slot()
    def _finished(self) -> None:
        task = self.task
        task.wait()
        self.task = None
        task.deleteLater()
        if task.error or task.cancel.is_set():
            self.parentWidget().setProperty("maintenanceHandoff", False)
        if task.cancel.is_set():
            self.reject()
            return
        self.bar.hide()
        self.back.setEnabled(True)
        self.back.setText("关闭")
        if task.error:
            self.heading.setText("操作未完成")
            self.text.setText("请检查以下提示后重试。")
            self.notes.setPlainText(task.error)
            self.notes.show()
        else:
            task.success(task.result)
        self.adjustSize()

    def reject(self) -> None:
        if not self.task:
            self.action = None
            super().reject()
        elif self.back.isEnabled():
            self.back.setEnabled(False)
            self.heading.setText("正在取消…")
            self.task.cancel.set()

    @Slot()
    def _shutdown(self) -> None:
        if self.task:
            self.task.cancel.set()
            self.task.wait()

    def check(self) -> None:
        self._start("正在检查 GitHub Releases…",
                    lambda task: updater.check_for_updates(cancel=task.cancel), self._checked)

    def _checked(self, update: updater.Update | None) -> None:
        if update is None:
            self.heading.setText("已是最新版本")
            return
        self.update = update
        self.heading.setText(f"发现新版本  {update.version}")
        description = f"当前版本 {__version__}，完整安装包 {_size(update.size)}。"
        if update.delta_size:
            description += f"\n优先下载 {_size(update.delta_size)} 增量包，失败时自动下载完整安装包。"
        self.text.setText(description)
        self.notes.setPlainText(update.notes or "此版本未提供发布说明。")
        self.notes.show()
        self._prompt("下载更新", lambda: self._start(
            "正在准备下载…", lambda task: updater.download_update(
                update, cancel=task.cancel, progress=task.report), self._ready,
        ))

    def local(self, path: Path, *, cache: bool) -> None:
        prepare = updater.cache_base if cache else updater.prepare_local_package
        self._start("正在校验当前版本的安装包…" if cache else "正在校验本地安装包…",
                    lambda task: prepare(path, cancel=task.cancel),
                    lambda package: self._ready(package, origin=path, cached=cache))

    def _ready(self, package: updater.Package, *, origin: Path | None = None, cached=False) -> None:
        if origin is None:
            source = f"GitHub Releases\nhttps://github.com/{updater.REPOSITORY}/releases/tag/{updater.TAG}{package.version}"
        else:
            source = f"本地原始文件\n{origin}"
        self.notes.setPlainText(f"SHA-256\n{package.sha256}\n\n{source}\n\n缓存位置\n{package.path}")
        self.notes.show()
        if cached:
            self.heading.setText(f"已缓存 {package.version} 安装包")
            self.text.setText("下次更新时，如果有匹配的增量包，将优先使用增量更新。")
            return
        self.heading.setText(f"安装包已就绪  {package.version}")
        if not maintenance.available():
            self.text.setText(f"仅通过 MSI 或 DEB 安装的应用支持自动升级。\n{SOURCE_NOTICE}")
            return
        self.text.setText(
            f"从 {__version__} 升级至 {package.version}，安装包大小 {_size(package.size)}。\n"
            f"{STOP_NOTICE}\n升级成功后将重新打开窗口，并尝试恢复原先运行的服务。\n\n{SOURCE_NOTICE}"
        )
        self.back.setText("取消安装")
        self._prompt("安装更新", lambda: self._launch(package=package))

    def uninstall(self) -> None:
        self.heading.setText("卸载 vastarmorai")
        scope = "系统将移除所有用户共享的程序。\n" if os.name != "nt" else ""
        self.text.setText(f"{scope}{STOP_NOTICE}\n\n是否同时删除以下目录中的受管配置和应用数据？\n{state.paths().home}")
        keep = QRadioButton("保留配置和应用数据（推荐）")
        purge = QRadioButton("同时删除配置和应用数据")
        keep.setChecked(True)
        self.choices.addWidget(keep)
        self.choices.addWidget(purge)
        warning = label("", "note")
        warning.setWordWrap(True)
        self.choices.addWidget(warning)
        self.back.setText("取消卸载")
        self.submit.setObjectName("remove")
        self._prompt("确认卸载", lambda: self._launch(purge=purge.isChecked()))

        def describe(checked: bool) -> None:
            self.submit.setText("确认卸载并删除数据" if checked else "确认卸载")
            risk = "卸载成功后将删除受管理的会话、附件、密钥和设置，无法恢复。\n" if checked else ""
            warning.setText(f"{risk}其他数据目录、自定义文件、外部模型和资料、llama.cpp、旧版原件及其他用户的数据均会保留。")
            self.adjustSize()

        purge.toggled.connect(describe)
        describe(False)

    def _launch(self, *, package: updater.Package | None = None, purge=False) -> None:
        for index in range(self.choices.count()):
            self.choices.itemAt(index).widget().hide()
        config = self.config

        def launch(task: _Task) -> None:
            if package:
                maintenance.launch(config, package=package.path, sha256=package.sha256,
                                   version=package.version, size=package.size)
            else:
                maintenance.launch(config, purge=purge)

        # The helper sets its maintenance flag before it acknowledges our request.
        # The main window must let this handshake finish before releasing its lease.
        self.parentWidget().setProperty("maintenanceHandoff", True)
        self._start("正在启动维护助手…", launch, lambda _: QApplication.quit(), cancellable=False)


def add_maintenance_menu(window: QMainWindow, config_path: Path) -> QMenu:
    menu = window.menuBar().addMenu("维护")

    def show(title: str, begin: Callable) -> None:
        dialog = _MaintenanceDialog(window, config_path, title)
        begin(dialog)
        dialog.open()

    def choose(cache: bool) -> None:
        title = f"选择当前版本 {__version__} 的原始安装包" if cache else "选择要升级到的安装包"
        picker = QFileDialog(window, title)
        picker.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        picker.setFileMode(QFileDialog.FileMode.ExistingFile)
        picker.setNameFilter("Windows 安装包 (*.msi)" if os.name == "nt" else "Debian 安装包 (*.deb)")
        picker.fileSelected.connect(lambda path: show(
            "缓存安装包" if cache else "本地升级", lambda dialog: dialog.local(Path(path), cache=cache)
        ))
        picker.open()

    menu.addAction("检查更新…").triggered.connect(lambda: show("检查更新", _MaintenanceDialog.check))
    menu.addAction("从本地安装包升级…").triggered.connect(lambda: choose(False))
    menu.addAction("缓存当前版本安装包…").triggered.connect(lambda: choose(True))
    menu.addSeparator()
    uninstall = menu.addAction("卸载 vastarmorai…")
    uninstall.setEnabled(maintenance.available())
    uninstall.triggered.connect(lambda: show("卸载 vastarmorai", _MaintenanceDialog.uninstall))
    return menu
