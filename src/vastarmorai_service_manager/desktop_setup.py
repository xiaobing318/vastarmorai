"""Native configuration and diagnostics available before any local model is running."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import __version__, state
from .config import resolve_path
from .desktop import BACKGROUND
from .diagnostics import PATH_LABELS, Check, Report

STYLE = f"QWidget#setup {{ background: {BACKGROUND}; }}\n" + """
QWidget#setup QLabel { color: #1b2822; font-size: 14px; }
QWidget#setup QLabel#brand { font-size: 24px; font-weight: 750; color: #132f22; }
QWidget#setup QLabel#heading { font-size: 17px; font-weight: 650; }
QWidget#setup QLabel#note { color: #56665e; font-size: 13px; }
QWidget#setup QFrame#panel { background: white; border: 1px solid #dbe2dd; border-radius: 10px; }
QWidget#setup QLineEdit, QWidget#setup QPushButton {
    background: white; border: 1px solid #ccd6ce; border-radius: 7px;
    color: #1b2822; font-size: 14px; padding: 8px 12px;
}
QWidget#setup QLineEdit:focus, QWidget#setup QPushButton:focus { border: 1px solid #126443; }
QWidget#setup QPushButton:hover { background: #edf5ef; border-color: #819e89; }
QWidget#setup QPushButton#primary { background: #126443; color: white; border-color: #126443; padding: 10px 20px; }
QWidget#setup QPushButton#primary:hover { background: #0d5035; }
QWidget#setup QPushButton:disabled, QWidget#setup QLineEdit:disabled { background: #eff3f0; color: #61746a; }
QWidget#setup QTableWidget { background: white; alternate-background-color: #f8faf8; color: #1b2822;
    selection-background-color: #edf5ef; selection-color: #1b2822; border: 0; font-size: 13px; }
QWidget#setup QTableWidget::item { padding: 5px 8px; }
QWidget#setup QProgressBar { border: none; background: #dbe2dd; }
QWidget#setup QProgressBar::chunk { background: #126443; }
"""


def label(text: str, style: str = "") -> QLabel:
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setObjectName(style)
    result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return result


def panel(layout) -> QFrame:
    frame = QFrame()
    frame.setObjectName("panel")
    layout.setContentsMargins(20, 16, 20, 16)
    layout.setSpacing(10)
    frame.setLayout(layout)
    return frame


class Setup(QWidget):
    import_requested = Signal()

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.revision = ""
        self.setObjectName("setup")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(STYLE)
        body = QVBoxLayout(self)
        body.setContentsMargins(30, 22, 30, 22)
        body.setSpacing(14)
        header = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(QApplication.windowIcon().pixmap(36, 36))
        header.addWidget(logo)
        header.addWidget(label("vastarmorai", "brand"))
        header.addWidget(label(__version__, "note"))
        header.addStretch()
        self.logs = QPushButton("打开日志目录")
        self.logs.setEnabled(False)
        header.addWidget(self.logs)
        body.addLayout(header)
        location = label(f"程序目录   {state.application_root()}\n数据目录   {state.paths().home}\n运行配置   {path}", "note")
        location.setWordWrap(True)
        body.addWidget(location)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(3)
        body.addWidget(self.progress)
        self.message = label("正在检查本机服务…", "heading")
        self.message.setWordWrap(True)
        body.addWidget(self.message)

        intro = QVBoxLayout()
        intro.addWidget(label("初次使用", "heading"))
        note = label("新建配置后可以设置 llama.cpp 和模型路径。使用过 0.11.0 的用户可以导入原配置、会话和资料。", "note")
        note.setWordWrap(True)
        intro.addWidget(note)
        actions = QHBoxLayout()
        self.initialize = QPushButton("新建配置")
        self.initialize.setObjectName("primary")
        migrate = QPushButton("导入旧版数据…")
        migrate.clicked.connect(self.import_requested)
        actions.addWidget(self.initialize)
        actions.addWidget(migrate)
        actions.addStretch()
        intro.addLayout(actions)
        self.welcome = panel(intro)
        body.addWidget(self.welcome)
        self.welcome.hide()

        grid = QGridLayout()
        grid.addWidget(label("运行路径", "heading"), 0, 0)
        grid.addWidget(label("扫描目录相对模型根目录解析，其他路径相对配置文件解析。", "note"), 0, 1, 1, 2)
        self.fields = {}
        for index, (key, title) in enumerate(PATH_LABELS.items(), start=1):
            edit = QLineEdit()
            edit.setAccessibleName(title)
            self.fields[key] = edit
            choose = QPushButton("选择…")
            choose.setAccessibleName("选择" + title)
            choose.clicked.connect(lambda checked=False, field=key: self.browse(field))
            grid.addWidget(label(title), index, 0)
            grid.addWidget(edit, index, 1)
            grid.addWidget(choose, index, 2)
        grid.setColumnStretch(1, 1)
        self.form = panel(grid)
        body.addWidget(self.form)

        results = QVBoxLayout()
        self.results_title = label("启动检查", "heading")
        results.addWidget(self.results_title)
        self.table = QTableWidget(0, 3)
        self.table.setAccessibleName("启动检查结果")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.hide()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._measured_width = None
        self._correcting = False
        self._row_timer = QTimer(self)
        self._row_timer.setSingleShot(True)
        self._row_timer.timeout.connect(self._fit_rows)
        self.table.installEventFilter(self)
        header.sectionResized.connect(self._column_resized)
        results.addWidget(self.table)
        body.addWidget(panel(results), 1)

        footer = QHBoxLayout()
        note = label("关闭窗口后服务会继续运行。", "note")
        footer.addWidget(note)
        footer.addStretch()
        self.retry = QPushButton("重新检查")
        self.start = QPushButton("保存并启动")
        self.start.setObjectName("primary")
        footer.addWidget(self.retry)
        footer.addWidget(self.start)
        body.addLayout(footer)

    def busy(self, active: bool) -> None:
        self.progress.setVisible(active)
        self.welcome.setEnabled(not active)
        self.form.setEnabled(not active and bool(self.revision))
        self.retry.setEnabled(not active)
        self.start.setEnabled(not active and bool(self.revision))

    def first_run(self, active: bool):
        self.welcome.setVisible(active)
        self.results_title.setText("当前用户目录" if active else "启动检查")
        self.table.verticalHeader().setMinimumSectionSize(55 if active else 26)
        self.form.setVisible(not active)
        self.start.setVisible(not active)
        self._invalidate_rows()

    def show_report(self, report: Report):
        self.revision = report.revision
        for key, edit in self.fields.items():
            edit.setText(report.paths.get(key, ""))
            edit.setCursorPosition(0)
        self.show_checks(report.checks)

    def show_checks(self, checks: list[Check]):
        kinds = {
            "error": ("错误", "#ad362e"), "warning": ("注意", "#925708"),
            "ok": ("通过", "#126443"), "info": ("信息", "#56665e"),
        }
        self.table.setRowCount(len(checks))
        for index, check in enumerate(sorted(checks, key=lambda item: list(kinds).index(item.level))):
            caption, color = kinds[check.level]
            for column, text in enumerate((caption, check.name, check.detail)):
                item = QTableWidgetItem(text)
                if column == 0:
                    item.setForeground(QColor(color))
                item.setToolTip("<pre>" + escape(text) + "</pre>")
                self.table.setItem(index, column, item)
        self._invalidate_rows()
        self.table.scrollToTop()

    def _invalidate_rows(self):
        self._measured_width = None
        self._correcting = False
        if self.isVisible():
            self._row_timer.start(0)

    def _column_resized(self, column, old, width):
        if column != 2 or self._correcting or not self.isVisible():
            return
        if width == self._measured_width:
            self._row_timer.stop()
        else:
            self._row_timer.start(0 if self._measured_width is None else 80)

    def _fit_rows(self):
        correction = self._correcting
        width = self.table.columnWidth(2)
        if self.isVisible() and width > 0 and width != self._measured_width:
            # Row heights can change scrollbar visibility. Check the settled width once.
            self._correcting = True
            self._measured_width = width
            self.table.resizeRowsToContents()
            if not correction:
                self._row_timer.start(0)
                return
        self._correcting = False

    def showEvent(self, event):
        super().showEvent(event)
        self.window().installEventFilter(self)
        self._row_timer.start(0)

    def hideEvent(self, event):
        self._row_timer.stop()
        self._correcting = False
        super().hideEvent(event)

    def eventFilter(self, source, event):
        # Font changes can be local to the table. Screen changes reach the window.
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.DevicePixelRatioChange):
            self._invalidate_rows()
        return super().eventFilter(source, event)

    def browse(self, key: str):
        edit = self.fields[key]
        try:
            base = self.path.parent
            if key == "modelsDirectory":
                base = resolve_path(self.fields["modelsRoot"].text(), base)
            start = str(resolve_path(edit.text(), base))
        except (ValueError, OSError, RuntimeError):
            start = str(self.path.parent)
        if key == "modelsPreset":
            chosen, _ = QFileDialog.getOpenFileName(self, PATH_LABELS[key], start, "INI 文件 (*.ini);;所有文件 (*)")
        else:
            chosen = QFileDialog.getExistingDirectory(self, PATH_LABELS[key], start)
        if chosen:
            edit.setText(chosen)


class LegacyDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("导入旧版数据")
        self.resize(650, 220)
        layout = QGridLayout(self)
        layout.addWidget(label("请先停止旧版服务。未单独指定的配置和状态目录将从旧目录读取。"), 0, 0, 1, 3)
        self.directory, self.config, self.state_root = QLineEdit(), QLineEdit(), QLineEdit()
        for row, (title, edit) in enumerate((
            ("旧版目录", self.directory), ("配置文件（可选）", self.config), ("外部状态根（可选）", self.state_root),
        ), start=1):
            edit.setAccessibleName(title)
            browse = QPushButton("选择…")
            browse.clicked.connect(lambda checked=False, field=edit: self.pick(field))
            layout.addWidget(label(title), row, 0)
            layout.addWidget(edit, row, 1)
            layout.addWidget(browse, row, 2)
        buttons = QDialogButtonBox()
        confirm = buttons.addButton("开始导入", QDialogButtonBox.ButtonRole.AcceptRole)
        confirm.setEnabled(False)
        self.directory.textChanged.connect(lambda text: confirm.setEnabled(bool(text.strip())))
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons, 4, 0, 1, 3)

    def pick(self, field):
        if field is self.config:
            selected, _ = QFileDialog.getOpenFileName(self, "选择配置文件", self.directory.text(), "JSON 文件 (*.json)")
        else:
            selected = QFileDialog.getExistingDirectory(self, field.accessibleName(), self.directory.text())
        if selected:
            field.setText(selected)
