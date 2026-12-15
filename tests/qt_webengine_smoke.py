"""Exercise the real desktop view against an isolated frozen admin with the Qt sandbox enabled."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, QUrl
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from vastarmorai_service_manager.desktop_startup import Runtime
from vastarmorai_service_manager.desktop_web import AdminView, same_origin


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


def main() -> None:
    case = json.load(sys.stdin)
    root = Path.cwd()
    runtime = Runtime(case["runId"], case["supervisor"], "running", root, case["port"], ())
    export = QUrl(case["url"])
    if not same_origin(export, runtime.port):
        raise ValueError("Expected a local export from the isolated gateway")
    app = QApplication(["vastarmorai-gui"])
    parent = QWidget()
    view = AdminView(runtime, root / "profile", parent)
    try:
        parent.show()
        view.setUrl(QUrl(runtime.origin()))
        wait_for(lambda: script(view, "!!document.querySelector('.login-panel input')"), "Missing login form")
        script(view, """(() => {
            const input = document.querySelector('.login-panel input')
            input.value = 'xbyang'
            input.dispatchEvent(new Event('input', {bubbles:true}))
            input.form.requestSubmit()
        })()""")
        wait_for(lambda: script(view, "document.querySelectorAll('[role=tab]').length >= 5"),
                 "WebEngine did not sign in to the administration site")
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
    finally:
        view.shutdown()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    main()
