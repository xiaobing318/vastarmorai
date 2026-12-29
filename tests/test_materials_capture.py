from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests import materials_capture as capture, materials_exchange as exchange
from tests.validation_report import Report
from vastarmorai_service_manager.materials_sync import backup


@pytest.mark.parametrize("fault", ("enabled", "hybrid", "context", "live", "full_update", "restart",
                                    "materials_only", "unpinned", "modified", "missing", None))
def test_schedule_requires_a_pinned_fresh_copy(tmp_path, fault):
    snapshot = tmp_path / "frozen.sqlite3"
    snapshot.write_bytes(b"original")
    args = SimpleNamespace(live=True, materials_only=True, full_update=False,
                           frozen_sha256=capture.digest_file(snapshot))
    sync = {"enabled": False, "hybrid": False, "idleSeconds": 5}
    if fault is None:
        capture.prepare(sync, args, snapshot, restart=False)
        assert sync["idleSeconds"] == 3600
        return
    if fault in sync:
        sync[fault] = True
    elif fault == "unpinned":
        del args.frozen_sha256
    elif fault == "modified":
        snapshot.write_bytes(b"changed")
    elif fault == "missing":
        snapshot = None
    elif fault != "restart":
        setattr(args, fault, {"context": 4096, "full_update": True}.get(fault, False))
    with pytest.raises(ValueError):
        capture.prepare(sync, args, snapshot, restart=fault == "restart")
    assert sync["idleSeconds"] == 5


def test_capture_digest_is_portable_and_ignores_live_library_identity(tmp_path):
    source = exchange.initialize(tmp_path / "原件").path
    copied = tmp_path / "副本.sqlite3"
    backup.export_database(source, copied)
    before = capture.inventory(source)
    assert capture.inventory(copied) == before
    assert before.documents > 0 and before.assets > 0
    with closing(sqlite3.connect(copied)) as db, db:
        db.execute("UPDATE documents SET restriction='withdrawn' WHERE version=(SELECT active FROM publication)")
    assert capture.inventory(copied).fingerprint != before.fingerprint


@pytest.mark.parametrize("field,value", [
    ("understanding", "{}"), ("knowledge", "{}"), ("reviewedFacts", "[{}]"), ("summaryDisposition", "{}"),
])
def test_no_contamination_even_in_inactive_history(tmp_path, field, value):
    repository = exchange.initialize(tmp_path / "原件")
    source = repository.path
    previous = repository.head().active
    change = {exchange._KEY: exchange._DOCUMENT + "\n2\n"}
    repository.activate(repository.stage(previous, change), previous)
    with closing(sqlite3.connect(source)) as db, db:
        assert db.execute(
            "UPDATE documents SET source=json_set(source,?,json(?)) WHERE version<>(SELECT active FROM publication)",
            ("$." + field, value)).rowcount
    with pytest.raises(ValueError, match="已含"):
        capture.inventory(source)


@pytest.mark.parametrize("fault", ("missingLogs", "active", "unreleased", "done", "dispatched", "enabled",
                                   "hybrid", "idleSeconds"))
def test_idle_threshold_is_verified_against_actual_runtime_and_logs(tmp_path, fault):
    config = {"enabled": False, "hybrid": False, "idleSeconds": capture.IDLE_SECONDS}
    progress = {"done": 0, "active": 0, "unreleased": 0}
    logs = tmp_path / "logs"
    log = logs / "run" / "supervisor.log"
    log.parent.mkdir(parents=True)
    log.touch()
    capture.check_idle(config, progress, logs, "run")
    if fault in config:
        config[fault] = True
    elif fault in progress:
        progress[fault] = 1
    elif fault == "missingLogs":
        log.unlink()
    else:
        log.with_suffix(".log.1").write_text("materials-vision dispatch monotonic_ns=64 purpose=verify")
    with pytest.raises(ValueError):
        capture.check_idle(config, progress, logs, "run")


def test_capture_reports_use_fixed_metric_keys_and_never_record_site_content(tmp_path):
    run = Report(tmp_path, "S0", "report")
    with run.recording():
        capture._record({"errors": ["unsanitized"], "coverage": {"Products": {"parsed": 9}},
                         "discovery": {"unsupported": ["unsanitized"]}, "external": {"unsanitized": 12},
                         "counts": {"pages": 3, "unsanitized": 10}}, "round", run)
    text = run.path.read_text()
    assert "unsanitized" not in text
    records = {row["step"]: row["metrics"] for row in map(json.loads, text.splitlines())}
    assert records["round-discovery"]["unsupported"] == 1
    assert records["round-Products"] == {"parsed": 9}
    assert records["round"]["errors"] == 1
