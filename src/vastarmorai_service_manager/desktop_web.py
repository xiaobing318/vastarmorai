"""An isolated WebEngine profile restricted to the verified administration origin."""

from __future__ import annotations

import re
from pathlib import Path, PureWindowsPath

from PySide6.QtCore import QStandardPaths, Qt, QUrl, Slot
from PySide6.QtGui import QColor
from PySide6.QtWebEngineCore import (
    QWebEngineDownloadRequest,
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog
from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path, paths

from . import processes
from .admin_auth import API_PATH
from .desktop import BACKGROUND
from .desktop_startup import Runtime
from .materials_sync.downloads import DOWNLOAD_PATH

_DOWNLOAD = re.compile(API_PATH + r"/sessions/[^/]+/(?:attachments/[^/]+|messages/[^/]+/export)")
_EXPORT = re.compile(DOWNLOAD_PATH + r"[a-f0-9]{64}")
_DATABASE = re.compile(
    r"\.?(?:materials(?:-vectors)?|sessions|analytics)(?:\.v[12]-.+|[.-]pre-migration(?:[.-].+)?)?"
    r"\.sqlite3(?:-wal|-shm|-journal|\.corrupt-.+|\.pre-migration(?:[.-].+)?)?", re.I,
)


def allowed_download(url: QUrl) -> bool:
    return bool(_DOWNLOAD.fullmatch(url.path()) or
                (_EXPORT.fullmatch(url.path()) and not url.hasQuery() and not url.hasFragment()))


def safe_download_target(target: Path, *, export: bool) -> bool:
    """Protect the live databases and journals, including aliases of managed paths."""
    try:
        destination = ordinary_path(checked_path(target).resolve())
        if destination.is_relative_to(ordinary_path(paths().home)) or _DATABASE.fullmatch(destination.name.rstrip(" .")):
            return False
        return not export or not destination.exists()
    except (ValueError, OSError):
        return False


def fill_background(widget):
    """Cover newly exposed client areas while the renderer catches up."""
    palette = widget.palette()
    palette.setColor(widget.backgroundRole(), QColor(BACKGROUND))
    widget.setPalette(palette)
    widget.setAutoFillBackground(True)


def same_origin(url: QUrl, port: int) -> bool:
    return (
        url.isValid() and url.scheme() == "http" and url.host() == "127.0.0.1"
        and url.port(80) == port and not url.userInfo()
    )


def download_name(name: str) -> str:
    name = PureWindowsPath(name).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]', "_", name).strip(" .")
    if not name or re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", name, re.I):
        return "attachment"
    return name


class OriginFilter(QWebEngineUrlRequestInterceptor):
    def __init__(self, runtime: Runtime, profile: QWebEngineProfile):
        super().__init__(profile)
        self.runtime = runtime

    def interceptRequest(self, info):
        url = info.requestUrl()
        if url.scheme() == "data" and info.resourceType() == info.ResourceType.ResourceTypeImage:
            return
        if not same_origin(url, self.runtime.port) or not processes.is_alive(self.runtime.supervisor):
            info.block(True)


class AdminPage(QWebEnginePage):
    def __init__(self, profile, view, port):
        super().__init__(profile, view)
        self.port = port
        self.setBackgroundColor(QColor(BACKGROUND))

    def acceptNavigationRequest(self, url, navigation_type, main_frame):
        return bool(
            main_frame and same_origin(url, self.port)
            and (url.path() == "/" or allowed_download(url))
        )

    def createWindow(self, window_type):
        return None


class AdminView(QWebEngineView):
    def __init__(self, runtime: Runtime, directory: Path, parent):
        super().__init__(parent)
        fill_background(self)
        self.runtime = runtime
        self.profile = QWebEngineProfile(directory.name, parent)
        # Let the page route exports through QFileDialog even when Chromium exposes file pickers.
        self.profile.setHttpUserAgent(self.profile.httpUserAgent() + " VastarmorAI-Desktop")
        self.profile.setCachePath(str(directory / "cache"))
        self.profile.setPersistentStoragePath(str(directory / "storage"))
        self.profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
        self.filter = OriginFilter(runtime, self.profile)
        self.profile.setUrlRequestInterceptor(self.filter)
        self.profile.downloadRequested.connect(self.download)
        self.setPage(AdminPage(self.profile, self, runtime.port))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        for feature in (
            "JavascriptCanOpenWindows", "LocalContentCanAccessFileUrls",
            "LocalContentCanAccessRemoteUrls", "AllowRunningInsecureContent", "PluginsEnabled",
            "ScreenCaptureEnabled", "FullScreenSupportEnabled",
        ):
            self.settings().setAttribute(getattr(QWebEngineSettings.WebAttribute, feature), False)
        self.downloads = {}
        self._input_enabled = False
        if QApplication.platformName().startswith("wayland"):
            QApplication.inputMethod().cursorRectangleChanged.connect(self._sync_input_focus)

    @Slot()
    def _sync_input_focus(self) -> None:
        # WebEngine keeps one Qt focus proxy when DOM focus enters or leaves an editor.
        # Wayland text-input-v3 needs a focus notification to enable the new input context.
        proxy = self.focusProxy()
        window = QApplication.focusWindow()
        if window is None or proxy is None or proxy is not QApplication.focusObject():
            self._input_enabled = False
            return
        enabled = proxy.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
        if enabled != self._input_enabled:
            # Set the guard first. The notification can synchronously update the caret.
            self._input_enabled = enabled
            window.focusObjectChanged.emit(proxy)

    def shutdown(self) -> None:
        for request in list(self.downloads):
            request.cancel()
        self.stop()
        self.deleteLater()
        self.profile.deleteLater()

    def download(self, request: QWebEngineDownloadRequest) -> None:
        url = request.url()
        if (
            not same_origin(url, self.runtime.port) or not allowed_download(url)
            or not processes.is_alive(self.runtime.supervisor)
        ):
            request.cancel()
            return
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        suggested = Path(folder) / download_name(request.suggestedFileName())
        export = bool(_EXPORT.fullmatch(url.path()))
        title = "保存资料库或原件" if export else "保存附件或消息"
        selected, _ = QFileDialog.getSaveFileName(self, title, str(suggested))
        if not selected:
            request.cancel()
            return
        target = Path(selected)
        if not safe_download_target(target, export=export):
            request.cancel()
            QMessageBox.warning(self, "文件保存失败", "请在应用数据目录之外选择新的文件名，避开运行数据库名称。")
            return
        request.setDownloadDirectory(str(target.parent))
        request.setDownloadFileName(target.name)
        progress = QProgressDialog("正在保存文件…", "取消", 0, 0, self)
        self.downloads[request] = progress
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.canceled.connect(request.cancel)
        request.receivedBytesChanged.connect(lambda: self.update_download(request))
        request.isFinishedChanged.connect(lambda: self.update_download(request))
        request.accept()

    def update_download(self, request: QWebEngineDownloadRequest) -> None:
        progress = self.downloads.get(request)
        if progress is None:
            return
        if request.isFinished():
            self.downloads.pop(request)
            progress.hide()
            progress.deleteLater()
            if request.state() == request.DownloadState.DownloadInterrupted:
                QMessageBox.warning(self, "文件保存失败", request.interruptReasonString())
            request.deleteLater()
        elif request.totalBytes() > 0:
            progress.setRange(0, 100)
            progress.setValue(request.receivedBytes() * 100 // request.totalBytes())
        else:
            progress.show()
