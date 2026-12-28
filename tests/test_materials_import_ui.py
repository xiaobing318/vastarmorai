"""Exercise the public import controls without a service, model, network or installed application."""
from __future__ import annotations

from pathlib import Path
import signal
import sys
from threading import Event, current_thread, main_thread
import time
from types import SimpleNamespace

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QFileDialog
import pytest

from vastarmorai_service_manager import cli, desktop_window, diagnostics, state
from vastarmorai_service_manager.materials_sync import import_materials as real_engine


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "隔离配置"))
    path = state.default_config_path()
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    source = tmp_path / "导出的 资料.sqlite3"
    source.touch()
    target = state.data_dir(path) / "materials.sqlite3"
    transfer = SimpleNamespace(complete=True, versions=(2, 5), active=5, uuid="c" * 32, sha256="f" * 64, size=7234)
    plan = SimpleNamespace(config=path, source=source, target=target, exists=True, run_id="a" * 32, transfer=transfer)
    result = SimpleNamespace(target=target, backup=tmp_path / "原库备份", versions=(2, 5), active=5,
                             uuid="c" * 32, cleanup_warning="")
    calls = []

    def inspect(config, file):
        assert config == path and file == source
        calls.append("inspect")
        return plan

    def execute(selected, *, replace, progress, cancelled):
        assert selected is plan
        calls.append(("import", replace))
        progress("等待原任务保存")
        assert not cancelled()
        return result

    backend = SimpleNamespace(inspect_import=inspect, import_materials=execute, plan=plan, result=result, calls=calls)
    monkeypatch.setitem(sys.modules, "vastarmorai_service_manager.materials_sync.import_materials", backend)
    return backend


def test_cli_requires_existing_managed_config_and_explicit_replacement(engine, capsys, monkeypatch):
    plan = engine.plan
    monkeypatch.chdir(plan.source.parent)
    args = ["--ImportMaterials", plan.source.name]
    assert cli.main(args) == 1 and engine.calls == ["inspect"]
    out, err = capsys.readouterr()
    assert plan.run_id in out and str(plan.target) in out and plan.transfer.sha256 in out
    assert "--Replace" in err and "等待原任务保存" not in out
    assert cli.main([*args, "--Replace", "--RuntimeConfig", str(plan.config)]) == 0
    assert engine.calls[-1] == ("import", True)
    out, err = capsys.readouterr()
    assert not err and "导入完成" in out and str(engine.result.backup) in out and "等待原任务保存" in out
    engine.calls.clear()
    plan.config.unlink()
    assert cli.main(args) == 1 and "--Initialize" in capsys.readouterr().err
    assert cli.main([*args, "--RuntimeConfig", str(plan.source)]) == 1
    assert not engine.calls and not plan.config.exists()


def test_cli_empty_target_and_single_edition(engine, capsys):
    engine.plan.exists, engine.plan.run_id = False, None
    engine.plan.transfer.complete = False
    engine.plan.transfer.versions = engine.result.versions = (5,)
    engine.result.backup = None
    assert cli.main(["--ImportMaterials", str(engine.plan.source)]) == 0
    assert engine.calls == ["inspect", ("import", False)]
    out, err = capsys.readouterr()
    assert not err and "单版" in out and "生效版本 5" in out and "原资料备份" not in out and "运行号" not in out


@pytest.mark.parametrize("stage", ["inspect", "wait", "commit"])
def test_interrupt_only_requests_cancellation_at_safe_boundaries(engine, stage, capsys):
    old = signal.getsignal(signal.SIGINT)

    def inspect(config, file):
        if stage == "inspect":
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return engine.plan

    def execute(plan, *, replace, progress, cancelled):
        assert stage != "inspect" and replace and not cancelled()
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert cancelled()
        if stage == "wait":
            raise InterruptedError("已取消等待，现有任务继续运行")
        return engine.result

    engine.inspect_import, engine.import_materials = inspect, execute
    code = cli.main(["--ImportMaterials", str(engine.plan.source), "--Replace"])
    out, err = capsys.readouterr()
    assert signal.getsignal(signal.SIGINT) == old
    if stage == "commit":
        assert code == 0 and "导入完成" in out and not err
    else:
        assert code == 130 and "取消" in err and "导入完成" not in out


def _until(condition):
    limit = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < limit
        QCoreApplication.processEvents()
        time.sleep(.005)


@pytest.fixture
def window(engine, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(desktop_window.lifecycle_gate, "windows_should_exit", lambda: False)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(engine.plan.source), ""))
    app = QApplication.instance() or QApplication([])
    previous = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    shell = desktop_window.Window(engine.plan.config)
    shell.show()
    shell.prepared(diagnostics.Report({}, "test"), automatic=False)
    try:
        yield shell
    finally:
        shell.shutdown()
        shell.close()
        shell.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.setQuitOnLastWindowClosed(previous)


def _select(dialog):
    dialog.choose.click()
    _until(lambda: dialog.task is None)


def test_dialog_binds_consent_to_one_plan_and_preserves_edits(engine, window):
    draft = window.setup.fields["modelsRoot"]
    draft.setText("未保存的路径")
    window.setup.import_materials.click()
    dialog = window.import_dialog
    _select(dialog)
    assert str(engine.plan.target) in dialog.details.toPlainText() and engine.plan.run_id in dialog.details.toPlainText()
    assert dialog.replace.isVisible() and not dialog.submit.isEnabled()
    dialog.start()
    assert engine.calls == ["inspect"]
    dialog.replace.click()
    assert dialog.submit.isEnabled()
    _select(dialog)
    assert not dialog.replace.isChecked() and not dialog.submit.isEnabled()
    dialog.replace.click()
    dialog.submit.click()
    _until(lambda: dialog.task is None)
    assert engine.calls == ["inspect", "inspect", ("import", True)]
    assert "等待原任务保存" in dialog.details.toPlainText() and str(engine.result.backup) in dialog.details.toPlainText()
    assert dialog.heading.text() == "导入完成"
    dialog.back.click()
    assert window.import_dialog is None and draft.text() == "未保存的路径"


@pytest.mark.parametrize("stage", ["inspect", "wait", "commit", "rollback"])
def test_dialog_waits_for_cleanup_and_shows_committed_or_failed_result(engine, window, stage):
    engine.plan.exists = False
    waiting, release = Event(), Event()

    def block():
        assert current_thread() is not main_thread()
        waiting.set()
        assert release.wait(5)

    def inspect(config, file):
        if stage == "inspect":
            block()
        return engine.plan

    def execute(plan, *, replace, progress, cancelled):
        assert not replace and stage != "inspect"
        progress("等待任务落库")
        block()
        assert cancelled()
        if stage == "wait":
            raise InterruptedError("任务仍在运行")
        if stage == "rollback":
            raise RuntimeError("回滚失败，已保留现场")
        return engine.result

    engine.inspect_import, engine.import_materials = inspect, execute
    window.import_action.trigger()
    dialog = window.import_dialog
    dialog.choose.click()
    if stage != "inspect":
        _until(lambda: dialog.task is None)
        assert dialog.submit.isEnabled() and not dialog.replace.isVisible()
        dialog.submit.click()
    try:
        _until(waiting.is_set)
        dialog.close()
        assert dialog.task.cancel.is_set() and dialog.isVisible() and not dialog.back.isEnabled()
    finally:
        release.set()
    _until(lambda: dialog.task is None)
    if stage == "commit":
        assert dialog.heading.text() == "导入完成"
    elif stage == "rollback":
        assert "保留现场" in dialog.details.toPlainText() and dialog.heading.text() == "导入未完成"
    else:
        assert dialog.heading.text() == "已取消"
    dialog.close()
    assert window.import_dialog is None


def test_running_service_is_checked_after_import_without_automatic_restart(engine, window, monkeypatch):
    window.current = SimpleNamespace(run_id=engine.plan.run_id)
    window.busy(False)
    window.watch.start(5000)
    checks = []
    monkeypatch.setattr(desktop_window, "inspect_runtime", lambda path: None)
    monkeypatch.setattr(window, "prepare", lambda *, automatic: checks.append(automatic))
    window.import_action.trigger()
    dialog = window.import_dialog
    window.poll()  # A timer tick already queued when the dialog opened must also stay paused.
    assert not window.watch.isActive() and window.job is None
    _select(dialog)
    dialog.replace.click()
    dialog.submit.click()
    _until(lambda: dialog.task is None)
    dialog.close()
    _until(lambda: window.job is None)
    assert checks == [False] and window.current is None


@pytest.mark.parametrize("deny_cleanup", [False, True])
def test_offline_desktop_imports_and_backs_up_without_models_or_automatic_start(
        engine, window, tmp_path, monkeypatch, deny_cleanup):
    from tests.test_import_materials import deny_work_cleanup
    from tests.materials_exchange import _DOCUMENT, _IMAGE, _KEY
    from vastarmorai_mcp_runtime.paths import bind_home, home_lease
    from vastarmorai_service_manager.materials_sync.backup import export_database
    from vastarmorai_service_manager.materials_sync.repository import Repository

    engine.inspect_import = real_engine.inspect_import
    engine.import_materials = real_engine.import_materials
    config = engine.plan.config
    state.write_json(config, state.read_json(Path(__file__).resolve().parents[1] / "vastarmorai.json"))
    seed = tmp_path / "seed"
    (seed / _KEY).parent.mkdir(parents=True)
    (seed / _KEY).write_text(_DOCUMENT, encoding="utf-8", newline="")
    (seed / "Products/图.png").write_bytes(_IMAGE)
    repo = Repository(tmp_path / "original/materials.sqlite3")
    repo.initialize(seed)
    engine.plan.source.unlink()
    export_database(repo.path, engine.plan.source)
    target = state.data_dir(config) / "materials.sqlite3"
    if deny_cleanup:
        deny_work_cleanup(monkeypatch, target)
    with bind_home(), home_lease():
        for replace in (False, True):
            window.setup.import_materials.click()
            dialog = window.import_dialog
            _select(dialog)
            assert dialog.plan.exists == replace and dialog.submit.isEnabled() != replace
            if replace:
                dialog.replace.click()
            dialog.submit.click()
            _until(lambda: dialog.task is None)
            assert dialog.heading.text() == "导入完成", dialog.details.toPlainText()
            if replace:
                assert "原资料备份" in dialog.details.toPlainText()
                assert "警告" not in dialog.details.toPlainText()
            elif deny_cleanup:
                work, = target.parent.glob("materials-backup-*")
                assert "已生效" in dialog.message.text() and "警告" in dialog.message.text()
                assert str(work) in dialog.details.toPlainText() and "手动" in dialog.details.toPlainText()
            dialog.close()
    backup, = target.parent.glob("materials-backup-*/materials.sqlite3")
    assert Repository(target).snapshot().documents == Repository(backup).snapshot().documents == {_KEY: _DOCUMENT}
    assert not state.read_state(state.state_dir(config)) and window.command is None
