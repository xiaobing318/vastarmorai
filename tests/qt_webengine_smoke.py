"""Exercise the real desktop view against an isolated frozen admin with the Qt sandbox enabled."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QColor, QInputMethodEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from vastarmorai_mcp_materials.database import reader, snapshot
from vastarmorai_service_manager import desktop_window
from vastarmorai_service_manager.desktop_startup import Runtime
from vastarmorai_service_manager.desktop_web import same_origin


def wait_for(condition, message: str) -> None:
    deadline = time.monotonic() + 15
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError(message)
        QApplication.processEvents()
        time.sleep(0.02)


def script(view, source: str):
    results = []
    view.page().runJavaScript(source, 0, results.append)
    wait_for(lambda: results, "No response from the administration renderer")
    return results[0]


def fill(view, selector: str, value: str) -> None:
    script(view, f"""(() => {{
        const input = document.querySelector({json.dumps(selector)})
        input.value = {json.dumps(value)}
        input.dispatchEvent(new Event('input', {{bubbles:true}}))
    }})()""")


def verify_resize(window, view) -> None:
    stack = window.stack
    background = QColor("#f8faf8")
    for widget in (window, stack, view):
        if not widget.autoFillBackground() or widget.palette().color(widget.backgroundRole()) != background:
            raise RuntimeError(f"Missing resize background on {type(widget).__name__}")
    if view.page().backgroundColor() != background:
        raise RuntimeError("Administration page has a different background")
    reloads = QSignalSpy(view.loadStarted)
    for _ in range(10):
        window.showMaximized()
        QApplication.processEvents()
        window.showNormal()
        QApplication.processEvents()
    for width, height in ((900, 760), (1360, 900), (980, 820), (1210, 860)):
        window.resize(width, height)
        QApplication.processEvents()
    # Chromium can round the viewport up by one CSS pixel at fractional display scales.
    tolerance = 0 if view.devicePixelRatioF().is_integer() else 1
    wait_for(lambda: stack.currentWidget() is view and view.geometry() == stack.contentsRect()
             and script(view, f"""Math.abs(innerWidth - {view.width()}) <= {tolerance}
                               && Math.abs(innerHeight - {view.height()}) <= {tolerance}"""),
             "WebEngine viewport did not follow the final stack size")
    if reloads.count() or not script(view, """document.querySelectorAll('[role=tab]').length >= 5
            && getComputedStyle(document.documentElement).backgroundColor === 'rgb(248, 250, 248)'"""):
        raise RuntimeError("Resizing reloaded the page or changed the signed-in administration site")


def verify_collection_input(view) -> None:
    """Keep the IME's preedit selection across a real status refresh in the desktop renderer."""
    script(view, "document.querySelector('.materials button[data-view=knowledge]').click()")
    create = ".knowledge button[data-action=create]"
    wait_for(lambda: script(view, f"document.querySelector('{create}')?.disabled === false"),
             "The collection creation action is unavailable")
    script(view, f"document.querySelector('{create}').click()")
    wait_for(lambda: script(view, "document.activeElement?.id === 'collection-name' && document.hasFocus()"),
             "The new collection name did not receive focus")
    target = QApplication.focusObject()
    if target is None or target is not view.focusProxy():
        raise RuntimeError("The WebEngine input method has no focus target")
    script(view, """(() => {
        const input = document.querySelector('dialog[open] input[type=file]')
        const data = new DataTransfer()
        data.items.add(new File(['中文资料'], '说明.txt', {type: 'text/plain'}))
        input.files = data.files
        input.dispatchEvent(new Event('change', {bubbles: true}))
    })()""")
    QApplication.sendEvent(target, QInputMethodEvent("zhongwen", []))
    wait_for(lambda: script(view, "document.activeElement.value === 'zhongwen'"),
             "Preedit text did not reach WebEngine")
    poll = """performance.getEntriesByType('resource').filter(
        item => new URL(item.name).pathname.endsWith('/knowledge/status')).length"""
    before = script(view, poll)
    script(view, "document.dispatchEvent(new Event('visibilitychange'))")
    wait_for(lambda: script(view, poll) > before, "Missing collection status refresh during composition")
    QTest.keyClick(target, Qt.Key.Key_Return)
    if not script(view, """document.activeElement.id === 'collection-name'
            && document.activeElement.value === 'zhongwen'
            && document.querySelector('button[data-action=preview]')?.disabled"""):
        raise RuntimeError("Preedit was interrupted or could be submitted while composing")
    commit = QInputMethodEvent()
    commit.setCommitString("中文")
    QApplication.sendEvent(target, commit)
    wait_for(lambda: script(view, "document.activeElement.value === '中文'"),
             "The Chinese candidate did not replace preedit text")
    QTest.keyClicks(target, "A3")
    wait_for(lambda: script(view, """document.activeElement.value === '中文A3'
             && !document.querySelector('button[data-action=preview]').disabled"""),
             "The mixed collection name is not ready for preview")
    script(view, "document.querySelector('button[data-action=preview]').click()")
    wait_for(lambda: script(view, "document.querySelector('dialog[open] h3')?.textContent.includes('中文A3')"),
             "Collection preview did not retain the committed name")
    script(view, "document.querySelector('button[data-action=discard]').click()")
    wait_for(lambda: script(view, "!document.querySelector('#collection-name')"),
             "Cancelling the uploaded draft did not close the form")


def verify_materials_export(view, root: Path) -> None:
    """Use the WebEngine session to obtain a different ticket after cancellation."""
    script(view, """Array.from(document.querySelectorAll('[role=tab]')).find(
        item => ['资料库', 'Materials'].includes(item.textContent.trim())).click()""")
    button = ".materials .switcher .download button:first-child"
    full = ".materials .switcher .download button:nth-child(2)"
    navigation = ".materials button[data-view=knowledge], .materials .unavailable"
    wait_for(lambda: script(view, f"!!document.querySelector('{navigation}')"),
             "Materials administration did not load")
    if script(view, "!!document.querySelector('.materials .unavailable')"):
        return  # A custom directory has no managed database.
    verify_collection_input(view)
    script(view, "document.querySelector('.materials button[data-view=versions]').click()")
    wait_for(lambda: script(view, f"!!document.querySelector('{button}')"), "Missing export action")
    # Pick the oldest edition if multiple are retained. This must not activate it.
    version = script(view, """(() => {
        const select = document.querySelector('.materials .selection select')
        select.selectedIndex = select.options.length - 1
        select.dispatchEvent(new Event('change', { bubbles: true }))
        return Number(select.value)
    })()""")
    if not version or not script(view, "navigator.userAgent.includes('VastarmorAI-Desktop')"):
        raise RuntimeError("Desktop export did not select a version through the native file dialog route")

    output = root / "资料库.sqlite3"
    library = root / "完整资料库.sqlite3"
    try:
        choices = [("", ""), (str(output), ""), (str(library), "")]
        with patch.object(QFileDialog, "getSaveFileName", side_effect=choices) as choose:
            script(view, f"document.querySelector('{button}').click()")
            wait_for(lambda: choose.call_count == 1, "Missing database save dialog")
            if view.downloads or output.exists():
                raise RuntimeError("Cancelled database download left a file or running transfer")
            for ordinal, selector, target in ((2, button, output), (3, full, library)):
                wait_for(lambda: script(view, f"!document.querySelector('{selector}').disabled"),
                         "The database export action did not reset")
                script(view, f"document.querySelector('{selector}').click()")
                wait_for(lambda: choose.call_count == ordinal and not view.downloads and target.is_file(),
                         "The database export did not finish")
                if not snapshot(target).documents:
                    raise RuntimeError("The database export does not contain a readable materials snapshot")
                with reader(target) as db:
                    editions = {v: datetime.fromisoformat(created) for v, created in db.execute(
                        "SELECT id,created FROM versions")}
                    if (target == output and len(editions) != 1) or version not in editions:
                        raise RuntimeError("The export contains the wrong edition")
                    stamp = max(editions.values()).astimezone(ZoneInfo("Asia/Shanghai"))
                    prefix = "materials" if target == output else "materials-all"
                    suggested = Path(choose.call_args_list[ordinal - 1].args[2]).name
                    if suggested != f"{prefix}-{stamp:%Y-%m-%d-%H-%M-%S}.sqlite3":
                        raise RuntimeError("导出文件名与版本创建时间不一致")
                    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='vectors'").fetchone():
                        raise RuntimeError("The export contains the derived index")
    finally:
        output.unlink(missing_ok=True)
        library.unlink(missing_ok=True)


def main() -> None:
    case = json.load(sys.stdin)
    root = Path.cwd()
    runtime = Runtime(case["runId"], case["supervisor"], "running", root, case["port"], ())
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(["vastarmorai-gui"])
    window = desktop_window.Window(root / "vastarmorai.json")
    try:
        window.gate.stop()
        window.show()
        with patch.object(desktop_window, "profile_directory", return_value=root / "profile"):
            window.connected(runtime)
        window.watch.stop()  # The verified runtime belongs to the separate frozen installation.
        view = window.view
        if "setupPath" in case:
            path = Path(case["setupPath"])
            wait_for(lambda: script(view, "!!document.querySelector('#setup-form')"), "Missing setup form")
            if script(view, "document.querySelector('.setup code')?.textContent") != "/".join(path.parts[-4:]):
                raise RuntimeError("The setup page did not identify the current run's code file")
            fill(view, "#setup-code", path.read_text().strip())
            fill(view, "#setup-password", case["password"])
            fill(view, "#setup-confirmation", case["password"])
            script(view, "document.querySelector('#setup-submit').click()")
        login = ".login-panel input[autocomplete=current-password]"
        wait_for(lambda: script(view, f"!!document.querySelector('{login}')"), "Missing login form")
        fill(view, login, case["password"])
        script(view, f"document.querySelector('{login}').form.requestSubmit()")
        wait_for(lambda: script(view, "document.querySelectorAll('[role=tab]').length >= 5"),
                 "WebEngine did not sign in to the administration site")
        if "setupPath" in case:
            return
        export = QUrl(case["url"])
        if not same_origin(export, runtime.port):
            raise ValueError("Expected a local export from the isolated gateway")
        verify_resize(window, view)
        output = root / "导出消息.txt"
        with patch.object(QFileDialog, "getSaveFileName", side_effect=[("", ""), (str(output), "")]) as choose:
            view.page().download(export)
            wait_for(lambda: choose.call_count == 1, "No download dialog")
            if view.downloads or output.exists():
                raise RuntimeError("Cancelled download left a file or a running transfer")
            view.page().download(export)
            wait_for(lambda: choose.call_count == 2 and not view.downloads and output.is_file(),
                     "The message export did not finish")
            if hashlib.sha256(output.read_bytes()).hexdigest() != case["sha256"]:
                raise RuntimeError("WebEngine did not download the authenticated message")
        verify_materials_export(view, root)
    finally:
        window.shutdown()
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    main()
