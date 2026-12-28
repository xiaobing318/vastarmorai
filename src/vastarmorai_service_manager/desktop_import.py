"""Offline materials import wizard. Keep file validation and shutdown waits off the GUI thread."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout,
)

from .desktop_dialogs import DIALOG_STYLE
from .desktop_setup import label
from .materials_import_ui import CANCELLING, describe, receipt


class _Task(QThread):
    progress = Signal(str)

    def __init__(self, config: Path, source: Path, *, plan=None, replace=False):
        super().__init__()
        self.config, self.source, self.plan, self.replace = config, source, plan, replace
        self.cancel = Event()
        self.result = self.error = None

    def run(self):
        try:
            from .materials_sync.import_materials import import_materials, inspect_import

            if self.plan is None:
                self.result = inspect_import(self.config, self.source)
                if self.cancel.is_set():
                    raise InterruptedError("已取消核验，未执行停服或替换。")
            else:
                self.result = import_materials(self.plan, replace=self.replace, progress=self.progress.emit,
                                               cancelled=self.cancel.is_set)
        except Exception as exc:
            self.error = exc


class ImportDialog(QDialog):
    def __init__(self, parent, config: Path):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("导入资料库")
        self.setObjectName("setup")
        self.setStyleSheet(DIALOG_STYLE + """
            QWidget#setup QPushButton#primary:disabled { color: #61746a; background: #eff3f0; border-color: #ccd6ce; }
        """)
        self.config = config
        self.plan = None
        self.task: _Task | None = None
        self.started = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        self.heading = label("选择资料文件", "heading")
        self.message = label("可导入从管理后台导出的单版或整库文件。核验文件不会停止服务。")
        self.message.setWordWrap(True)
        layout.addWidget(self.heading)
        layout.addWidget(self.message)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("资料库信息和导入记录")
        self.details.setMaximumBlockCount(100)
        self.details.setPlainText(f"运行配置  {config}\n\n导入只会更换本配置的资料库，保留聊天记录与服务设置。")
        layout.addWidget(self.details, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setFixedHeight(5)
        self.bar.hide()
        layout.addWidget(self.bar)
        self.replace = QCheckBox("我已核对目标并同意备份、替换现有资料库")
        self.replace.hide()
        self.replace.toggled.connect(self._can_submit)
        layout.addWidget(self.replace)
        buttons = QHBoxLayout()
        self.choose = QPushButton("选择文件…")
        self.choose.clicked.connect(self.browse)
        buttons.addWidget(self.choose)
        buttons.addStretch()
        self.back = QPushButton("关闭")
        self.back.clicked.connect(self.reject)
        buttons.addWidget(self.back)
        self.submit = QPushButton("开始导入")
        self.submit.setObjectName("primary")
        self.submit.clicked.connect(self.start)
        self.submit.hide()
        buttons.addWidget(self.submit)
        for button in (self.choose, self.back, self.submit):
            button.setAutoDefault(False)
        layout.addLayout(buttons)
        self.resize(640, 440)

    @Slot()
    def browse(self):
        if self.task:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "选择导出的资料库", "", "资料库 (*.sqlite3 *.sqlite *.db);;所有文件 (*)",
            options=QFileDialog.Option.DontResolveSymlinks,
        )
        if selected:
            self.plan = None
            self.replace.setChecked(False)
            self.details.setPlainText(f"运行配置  {self.config}\n导入文件  {selected}")
            self._begin(_Task(self.config, Path(selected)))

    def _can_submit(self):
        allowed = self.plan is not None and not self.task and (not self.plan.exists or self.replace.isChecked())
        self.submit.setEnabled(allowed)
        return allowed

    @Slot()
    def start(self):
        if self._can_submit():
            self.started = True
            self._begin(_Task(self.config, self.plan.source, plan=self.plan, replace=self.replace.isChecked()))

    def _begin(self, task: _Task):
        self.task = task
        self.choose.hide()
        self.replace.hide()
        self.submit.hide()
        self.bar.show()
        self.back.setText("取消")
        self.heading.setText("正在导入资料库" if task.plan else "正在核验资料文件")
        self.message.setText("可以请求取消。已提交停服时，需等待当前操作安全结束。" if task.plan else
                             "正在检查文件完整性、目标配置和服务状态。")
        task.progress.connect(self._progress)
        task.finished.connect(self._finished)
        task.start()

    @Slot(str)
    def _progress(self, message):
        if self.task:
            self.details.appendPlainText(message)
            if not self.task.cancel.is_set():
                self.message.setText(message)

    @Slot()
    def _finished(self):
        task = self.task
        task.wait()
        self.task = None
        task.deleteLater()
        self.plan = None
        self.bar.hide()
        self.back.setEnabled(True)
        self.back.setText("关闭")
        self.back.setFocus()
        self.choose.setText("重新选择…")
        self.choose.show()
        if task.error:
            cancelled = isinstance(task.error, InterruptedError)
            self.heading.setText("已取消" if cancelled else "导入未完成")
            self.message.setText("可以关闭向导或重新选择文件。" if cancelled else "请核对下方提示后再操作。")
            self.details.appendPlainText(str(task.error) or type(task.error).__name__)
        elif task.plan is None:
            self.plan = task.result
            self.heading.setText("核对导入内容")
            self.message.setText("请确认导入文件、目标资料库和停服安排。")
            self.details.setPlainText(describe(self.plan))
            self.replace.setVisible(self.plan.exists)
            self.submit.setText("备份并替换" if self.plan.exists else "开始导入")
            self._can_submit()
            self.submit.show()
        else:
            # A cancellation request after the commit point must not hide a successful result.
            self.heading.setText("导入完成")
            self.message.setText("资料库已生效，请查看下方清理警告。" if task.result.cleanup_warning else "新资料库已通过检查。")
            self.details.appendPlainText(receipt(task.result))
            self.choose.hide()

    def done(self, result):
        if self.task:
            self.task.cancel.set()
            self.back.setEnabled(False)
            self.message.setText(CANCELLING if self.task.plan else "已请求取消，正在等待文件核验结束。")
            return
        super().done(result)

    def shutdown(self):
        if self.task:
            self.task.cancel.set()
            self.task.wait()
