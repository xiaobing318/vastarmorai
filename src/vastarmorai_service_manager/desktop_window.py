"""Native desktop launcher and verified loopback administration window."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QLockFile, QThread, QTimer, QUrl, Qt, Slot
from PySide6.QtGui import QDesktopServices, QIcon, QPalette
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication, QInputDialog, QMainWindow, QMessageBox, QProgressDialog, QStackedWidget,
)

from vastarmorai_mcp_runtime.paths import bind_home, checked_path, home_lease

from . import __version__, installation, lifecycle_gate, state
from .admin_settings import AdminSettings, RevisionConflict
from .desktop_setup import LegacyDialog, Setup
from .desktop_startup import Runtime, ServiceCommand, inspect_runtime, instance_key, open_profile, profile_directory
from .desktop_web import AdminView, fill_background
from .diagnostics import Check, Report, inspect_config


class SingleInstance:
    """Serialize listen and stale-socket recovery. IPC carries no commands or files."""

    def __init__(self, path: Path):
        root = state.state_dir(path)
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.lock = QLockFile(str(checked_path(root / "desktop.lock")))
        self.lock.setStaleLockTime(0)
        self.name = "vastarmorai-gui-" + instance_key(path)
        self.server = QLocalServer()
        # Abstract Linux sockets are independent of TMPDIR length and disappear on exit.
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption if os.name == "nt"
                                     else QLocalServer.SocketOption.AbstractNamespaceOption)

    def acquire(self) -> bool:
        for _ in range(12):
            if self.lock.tryLock(100):
                if not self.server.listen(self.name):
                    self.lock.unlock()
                    raise RuntimeError(f"无法创建本机窗口通信通道：{self.server.errorString()}")
                return True
            client = QLocalSocket()
            if os.name != "nt":
                client.setSocketOptions(QLocalSocket.SocketOption.AbstractNamespaceOption)
            client.connectToServer(self.name)
            if client.waitForConnected(200):
                client.disconnectFromServer()
                return False
        raise RuntimeError("无法唤醒已有窗口，请检查当前用户的状态目录权限")

    def notify(self, window):
        while self.server.hasPendingConnections():
            self.server.nextPendingConnection().deleteLater()
        if window.isMinimized():
            window.showNormal()
        window.raise_()
        window.activateWindow()

    def close(self):
        self.server.close()
        self.lock.unlock()


class Worker(QThread):
    """Run filesystem checks, migration and process verification outside the Qt event loop."""

    def __init__(self, function: Callable, completed: Callable):
        super().__init__()
        self.function = function
        self.completed = completed
        self.error = None
        self.result = None

    def run(self):
        try:
            self.result = self.function()
        except Exception as exc:
            self.error = exc


class Window(QMainWindow):
    def __init__(self, path: Path):
        super().__init__()
        from .desktop_dialogs import add_maintenance_menu

        self.setWindowTitle("vastarmorai")
        self.resize(1120, 820)
        self.path = path
        self.default = path == state.canonical_config()
        # Keep the native menu's background independent of the client area.
        bar = self.menuBar()
        palette = bar.palette()
        palette.setBrush(QPalette.ColorRole.Window, palette.window())
        bar.setPalette(palette)
        fill_background(self)
        self.setup = Setup(path)
        self.stack = QStackedWidget()
        fill_background(self.stack)
        self.stack.addWidget(self.setup)
        self.setCentralWidget(self.stack)
        self.job: Worker | None = None
        self.queued = None
        self.command: ServiceCommand | None = None
        self.launching: ServiceCommand | None = None
        self.view: AdminView | None = None
        self.current: Runtime | None = None
        self.log_dir: Path | None = None
        self.watch = QTimer(self)
        self.watch.setSingleShot(True)
        self.watch.timeout.connect(self.poll)
        self.gate = QTimer(self)
        self.gate.timeout.connect(self.check_maintenance)
        self.gate.start(1000)

        menu = bar.addMenu("服务")
        self.migrate_action = menu.addAction("导入旧版数据…", self.import_data)
        self.profiles_action = menu.addAction("打开已导入配置…", self.choose_profile)
        self.log_action = menu.addAction("打开日志目录", self.open_logs)
        self.log_action.setEnabled(False)
        menu.addSeparator()
        self.stop_action = menu.addAction("停止服务并退出", self.stop_services)
        self.stop_action.setEnabled(False)
        menu.addAction("关闭窗口", self.close)
        self.maintenance = add_maintenance_menu(self, path)
        self.setup.logs.clicked.connect(self.open_logs)
        self.setup.initialize.clicked.connect(lambda: self.prepare(initialize=True))
        self.setup.import_requested.connect(self.import_data)
        self.setup.retry.clicked.connect(lambda: self.prepare())
        self.setup.start.clicked.connect(self.save)
        self.busy(True)
        QApplication.instance().aboutToQuit.connect(self.shutdown)

    def begin(self, *, resume=False):
        from .maintenance import result_message

        if resume:
            # Only the initiating window consumes the result and explains recovery.
            self.prepare(automatic=False)
            return
        try:
            message = result_message() if getattr(sys, "frozen", False) else None
        except (ValueError, RuntimeError, OSError) as exc:
            self.failure(exc)
            return
        if message:
            QMessageBox.information(self, "维护结果", message)
        self.prepare(automatic=not message)

    def check_maintenance(self):
        if not self.property("maintenanceHandoff") and lifecycle_gate.windows_should_exit():
            QApplication.quit()

    def shutdown(self):
        self.watch.stop()
        self.gate.stop()
        if self.job is not None:
            self.job.wait()
        self.drop_view()
        # The detached CLI owns its in-progress launch, including timeout and cleanup.
        for command in (self.command, self.launching):
            if command:
                command.output.close()

    def submit(self, function, completed):
        self.watch.stop()
        if self.job is not None:
            # A user action can supersede a scheduled status check, never a running write.
            self.queued = (function, completed)
            return
        self.job = Worker(function, completed)
        self.job.finished.connect(self.complete)
        self.job.start()

    @Slot()
    def complete(self):
        job = self.job
        self.job = None
        job.deleteLater()
        if self.queued:
            queued, self.queued = self.queued, None
            self.submit(*queued)
            return
        if self.command and self.command.stopping:
            self.watch.start(350)
            return
        if job.error:
            self.failure(job.error)
            return
        try:
            job.completed(job.result)
        except (ValueError, OSError, RuntimeError) as exc:
            self.failure(exc)

    def busy(self, active):
        self.setup.busy(active)
        self.migrate_action.setEnabled(not active)
        self.profiles_action.setEnabled(not active)
        self.maintenance.setEnabled(not active)
        self.stop_action.setEnabled(self.current is not None and not (self.command and self.command.stopping))

    def set_logs(self, directory):
        self.log_dir = directory
        self.log_action.setEnabled(bool(directory))
        self.setup.logs.setEnabled(bool(directory))

    def open_logs(self):
        try:
            directory = installation.paths().state / "logs"
            if self.current:
                directory /= self.current.run_id
            if self.log_dir == directory and checked_path(directory).is_dir():
                if QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
                    return
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "日志目录", str(exc))
            return
        QMessageBox.information(self, "日志目录", f"目录尚未创建或无法打开。\n{self.log_dir}")

    def prepare(self, *, automatic=True, initialize=False):
        self.watch.stop()
        self.busy(True)
        self.setup.first_run(False)
        self.setup.message.setText("正在检查应用资源和运行环境…")

        def check():
            existing = inspect_runtime(self.path)
            if existing:
                return existing
            if self.default and not initialize and not self.path.exists():
                return None
            installation.prepare_config(self.path)
            report = inspect_config(self.path)
            # An independent CLI may have launched while we checked files and ports.
            return inspect_runtime(self.path) or report

        self.submit(check, lambda result: self.prepared(result, automatic))

    def prepared(self, result: Runtime | Report | None, automatic: bool):
        if isinstance(result, Runtime):
            self.connected(result)
            return
        self.current = None
        if result is None:
            self.set_logs(None)
            self.setup.first_run(True)
            self.setup.message.setText("选择如何开始使用 vastarmorai")
            self.setup.show_checks([
                Check("配置目录", str(self.path.parent), "info"),
                Check("会话与统计", str(state.data_dir(self.path)), "info"),
                Check("运行状态", str(state.state_dir(self.path)), "info"),
                Check("缓存与下载", str(installation.paths().cache), "info"),
            ])
            self.busy(False)
            return
        self.set_logs(result.log_dir)
        self.setup.show_report(result)
        self.busy(False)
        if not result.ready:
            self.setup.message.setText("请根据检查结果修正配置，再保存并启动。")
        elif automatic:
            self.start_command()
        else:
            self.setup.message.setText("检查已完成，确认配置后即可启动服务。")

    def import_data(self):
        from .migration import import_legacy

        dialog = LegacyDialog(self)
        if not dialog.exec():
            return
        directory = Path(dialog.directory.text())
        config = Path(dialog.config.text()) if dialog.config.text() else None
        root = Path(dialog.state_root.text()) if dialog.state_root.text() else None
        self.busy(True)
        self.stop_action.setEnabled(False)
        progress = QProgressDialog("正在检查并导入旧版数据，请勿关闭窗口…", "", 0, 0, self)
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()

        def migrate():
            try:
                return import_legacy(directory, config_path=config, state_root=root)
            except Exception as exc:
                # An import error must not disconnect an unrelated running profile.
                return exc

        def finished(result):
            progress.close()
            progress.deleteLater()
            self.busy(False)
            if self.current:
                self.watch.start(1000)
            if isinstance(result, Exception):
                QMessageBox.warning(self, "未能导入旧版数据", str(result))
                return
            QMessageBox.information(self, "导入完成", f"即将打开已导入配置。\n{result}")
            self.open_config(result)

        self.submit(migrate, finished)

    def open_config(self, path: Path):
        if path == self.path:
            if not self.current:
                self.prepare()
            return
        try:
            open_profile(path)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "无法打开配置", f"{path}\n{exc}")

    def choose_profile(self):
        try:
            items = [str(path) for path in installation.imported_configs()]
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "无法读取配置列表", str(exc))
            return
        if not items:
            QMessageBox.information(self, "已导入配置", "还没有从旧版导入的配置。")
            return
        value, accepted = QInputDialog.getItem(self, "打开已导入配置", "选择配置文件", items, 0, False)
        if accepted:
            self.open_config(Path(value))

    def save(self):
        values = {key: edit.text() for key, edit in self.setup.fields.items()}
        revision = self.setup.revision
        self.busy(True)
        self.setup.message.setText("正在保存配置…")

        def write():
            if inspect_runtime(self.path):
                raise RuntimeError("服务已启动，请重新检查并连接现有实例")
            AdminSettings(self.path).save_paths(revision, values)

        self.submit(write, lambda _: self.prepare())

    def start_command(self, stop=False):
        if self.command and (not stop or self.command.stopping):
            return
        command = ServiceCommand(self.path, stop_run_id=self.current.run_id if stop else None)
        if stop and self.command:
            self.launching = self.command
        self.command = command
        self.busy(True)
        self.setup.message.setText("正在停止本次服务并保存数据…" if stop else "正在启动 MCP、模型和聊天网关…")
        self.watch.start(350)

    def stop_services(self):
        if self.current and not (self.command and self.command.stopping):
            self.drop_view()
            try:
                self.start_command(stop=True)
            except (OSError, ValueError, RuntimeError) as exc:
                self.failure(exc)

    def poll(self):
        if self.job:
            return
        if self.view and QApplication.activeModalWidget():
            # A native save dialog must finish before its WebEngine request can be retired.
            self.watch.start(500)
            return
        if self.launching and self.launching.result() is not None:
            self.launching = None
        error = ""
        if self.command:
            error = self.command.result()
            if error is not None:
                stopping = self.command.stopping
                self.command = None
                if stopping:
                    if error:
                        self.failure(RuntimeError(error))
                    else:
                        QApplication.quit()
                    return
            elif self.command.stopping:
                self.watch.start(350)
                return

        def checked(runtime):
            if runtime:
                self.connected(runtime)
            elif self.command:
                self.watch.start(500)
            else:
                self.failure(RuntimeError(error or "后台服务已停止。等待重新连接，或点击「重新检查」启动。"))

        self.submit(lambda: inspect_runtime(self.path), checked)

    def connected(self, runtime: Runtime):
        self.current = runtime
        self.set_logs(runtime.log_dir)
        if runtime.port is None:
            self.drop_view()
            self.busy(True)
            self.setup.message.setText({
                "launching": "正在启动监控器…", "starting": "正在等待模型、网关和管理后台就绪…",
                "stopping": "正在等待服务停止…",
            }.get(runtime.status, f"服务状态：{runtime.status}"))
            self.watch.start(800)
            return
        self.busy(False)
        if self.view is None or self.view.runtime.run_id != runtime.run_id or self.view.runtime.port != runtime.port:
            self.drop_view()
            directory = profile_directory(self.path)
            view = AdminView(runtime, directory, self.stack)
            self.view = view
            self.stack.addWidget(view)
            view.loadFinished.connect(lambda ok: self.loaded(view, ok))
            view.renderProcessTerminated.connect(lambda *_: self.render_failed(view))
            self.setup.message.setText("正在打开管理后台…")
            self.setup.busy(True)
            view.load(QUrl(runtime.origin()))
            if runtime.warnings:
                self.statusBar().showMessage("部分 MCP 服务不可用，请在管理后台查看详情。", 15000)
        self.watch.start(3000)

    def loaded(self, view, ok):
        if view is not self.view or self.stack.currentWidget() is view:
            return
        if not ok:
            self.failure(RuntimeError("管理页面载入失败，请检查服务日志"))
            return
        self.stack.setCurrentWidget(view)
        view.setFocus()

    def render_failed(self, view):
        if view is self.view:
            self.failure(RuntimeError("管理页面进程意外退出，正在重新连接。"))

    def drop_view(self):
        if self.view:
            view, self.view = self.view, None
            self.stack.setCurrentWidget(self.setup)
            self.stack.removeWidget(view)
            view.shutdown()

    def failure(self, error):
        self.drop_view()
        if isinstance(error, RevisionConflict):
            text = "配置已被其他窗口修改，请点击「重新检查」加载最新配置。"
        else:
            text = str(error) or type(error).__name__
        self.setup.message.setText("暂时无法进入管理后台")
        self.setup.show_checks([Check("提示", text, "error")])
        self.busy(bool(self.command))
        if self.current:
            self.setup.form.setEnabled(False)
            self.setup.start.setEnabled(False)
        if self.current or self.command:
            self.watch.start(1000 if self.command else 3000)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vastarmorai-gui", allow_abbrev=False)
    parser.add_argument("--RuntimeConfig", metavar="FILE", help="指定当前数据目录的默认配置或已登记配置")
    parser.add_argument("--ResumeWindow", action="store_true", dest="resume", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    for name in ("QTWEBENGINE_DISABLE_SANDBOX", "QTWEBENGINE_CHROMIUM_FLAGS", "QTWEBENGINE_REMOTE_DEBUGGING"):
        os.environ.pop(name, None)
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(["vastarmorai-gui"])
    app.setApplicationName("vastarmorai")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("vastarmorai")
    assets = Path(getattr(sys, "_MEIPASS", state.application_root())) / "assets"
    app.setWindowIcon(QIcon(str(assets / "vastarmorai.ico")))
    try:
        with bind_home(internal=arguments.RuntimeConfig is not None):
            selected = (Path(arguments.RuntimeConfig) if arguments.RuntimeConfig is not None
                        else state.default_config_path())
            path = state.require_managed_config(selected)
            with lifecycle_gate.runtime_lease(), home_lease():
                owner = SingleInstance(path)
                if not owner.acquire():
                    return 0
                try:
                    with lifecycle_gate.register_window(path):
                        window = Window(path)
                        owner.server.newConnection.connect(lambda: owner.notify(window))
                        window.show()
                        QTimer.singleShot(0, lambda: window.begin(resume=arguments.resume))
                        result = app.exec()
                        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                        return result
                finally:
                    owner.close()
    except (OSError, RuntimeError, ValueError) as exc:
        QMessageBox.critical(None, "vastarmorai", str(exc))
        return 1
