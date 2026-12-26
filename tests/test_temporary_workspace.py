"""Strict acceptance runs must account for every verified workspace."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import psutil

from scripts import temporary_workspace as scratch


_PREFIX = "installed-"
_MARKER = ".vastarmorai-test"


def _abandoned(parent):
    folder = parent.resolve() / (_PREFIX + "abandoned")
    folder.mkdir()
    process = dict(scratch.identity(os.getpid()), createTime=1)
    owner = dict(path=str(folder), directory=scratch._directory_id(folder), id="a" * 32, process=process)
    (folder / _MARKER).write_text(json.dumps(owner), encoding="utf-8")
    return folder, owner


def test_active_and_unverified_directories_are_preserved(tmp_path):
    foreign, owner = _abandoned(tmp_path)
    (foreign / _MARKER).write_text(json.dumps(dict(owner, directory=[1, 2])), encoding="utf-8")
    unknown = tmp_path / (".reclaim-" + _PREFIX + "d" * 32)
    unknown.mkdir()
    recover = Mock()
    with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover) as current:
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover) as other:
            assert current != other and Path(current, _MARKER).exists()
    recover.assert_not_called()
    assert set(tmp_path.iterdir()) == {foreign, unknown}


def test_strict_exit_rejects_a_missing_marker(tmp_path):
    with pytest.raises(RuntimeError, match="cleanup failed"):
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True) as current:
            folder = Path(current)
            (folder / _MARKER).unlink()
            (folder / "keep").touch()
    assert (folder / "keep").exists()


@pytest.mark.parametrize("resolved", ["gone", "occupied", "unknown"])
def test_recheck_unreadable_process_before_reclaim(tmp_path, monkeypatch, resolved):
    process = Mock(pid=123, info={"username": psutil.Process().username()})
    process.create_time.return_value = 100
    process.status.return_value = psutil.STATUS_RUNNING
    process.is_running.return_value = True
    process.cwd.side_effect = psutil.AccessDenied(process.pid)
    child = Mock(pid=124, info=process.info)
    child.create_time.return_value = 101
    child.cwd.return_value = str(tmp_path)
    child.cmdline.return_value = []
    child.environ.return_value = {}
    scans = [[process], {"gone": [], "occupied": [child], "unknown": [process]}[resolved]]
    if resolved == "unknown":
        scans.extend([[process], [process]])
    inventory = Mock(side_effect=scans)
    monkeypatch.setattr(psutil, "process_iter", inventory)
    monkeypatch.setattr(scratch.time, "sleep", Mock())
    assert scratch._in_use(tmp_path, 100) is (resolved != "gone")
    assert inventory.call_count == len(scans)


def test_strict_exit_does_not_rename_a_busy_folder(tmp_path, monkeypatch):
    recover = Mock()
    busy = Mock(return_value=True)
    monkeypatch.setattr(scratch, "_in_use", busy)
    with pytest.raises(RuntimeError, match="still in use"):
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover) as current:
            folder = Path(current)
    recover.assert_not_called()
    assert busy.call_args.kwargs == {"creator_pid": os.getpid()}
    assert set(tmp_path.iterdir()) == {folder} and (folder / _MARKER).exists()


def test_verified_recovery_stops_the_service_before_renaming(tmp_path, monkeypatch):
    folder, owner = _abandoned(tmp_path)
    busy = {folder}
    monkeypatch.setattr(scratch, "_in_use", lambda path, *a, **kw: path in busy)

    def recover(path, record):
        assert path == folder and record["id"] == owner["id"]
        assert record["path"] == str(path) and (path / _MARKER).is_file()
        busy.remove(path)

    with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover):
        assert not folder.exists() and not busy
    assert not list(tmp_path.iterdir())


def test_claim_removal_failure_cannot_report_a_clean_exit(tmp_path, monkeypatch):
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="cleanup failed"):
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True):
            patch.setattr(Path, "unlink", Mock(side_effect=PermissionError("claim locked")))
    proof, = tmp_path.iterdir()
    assert proof.match(".reclaim-*.json") and not proof.with_suffix("").exists()


@pytest.mark.parametrize("reason", ["still busy", "stop failed", "changed marker", "rename failed"])
def test_dead_creator_must_be_recovered_before_a_new_run(tmp_path, monkeypatch, reason):
    folder, owner = _abandoned(tmp_path)
    calls = []

    def recover(current, record):
        calls.append(current)
        assert current == folder and record == dict(owner, created=(folder / _MARKER).stat().st_mtime)
        if reason == "stop failed":
            raise ValueError("unverified service")
        if reason == "changed marker":
            (folder / _MARKER).write_text(json.dumps(dict(owner, id="b" * 32)), encoding="utf-8")

    monkeypatch.setattr(scratch, "_in_use", lambda *a, **kw: reason == "still busy")
    if reason == "rename failed":
        monkeypatch.setattr(Path, "rename", Mock(side_effect=PermissionError("locked")))
    with pytest.raises(RuntimeError, match="still in use|cleanup failed"):
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover):
            pytest.fail("A verified previous run was not reclaimed")
    assert calls == [folder] and (folder / _MARKER).exists()
    assert list(tmp_path.glob(_PREFIX + "*")) == [folder]


@pytest.mark.parametrize("busy_path", ["original", "claim"])
def test_strict_exit_rechecks_both_paths_after_rename(tmp_path, monkeypatch, busy_path):
    def active(path, created, *, creator_pid):
        assert creator_pid == os.getpid()
        return not original.exists() and (path == original) == (busy_path == "original")

    with pytest.raises(RuntimeError, match="still in use"):
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True) as current:
            original = Path(current)
            monkeypatch.setattr(scratch, "_in_use", active)
    proof, = tmp_path.glob(".reclaim-*.json")
    assert not original.exists() and (proof.with_suffix("") / _MARKER).is_file()


@pytest.mark.parametrize("partial", [False, True])
def test_recover_a_verified_claim_even_after_the_marker_was_deleted(tmp_path, monkeypatch, partial):
    def fail(folder):
        if partial:
            (folder / _MARKER).unlink()
            raise PermissionError("directory locked")

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="cleanup failed"):
        patch.setattr(scratch.shutil, "rmtree", fail)
        with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True) as current:
            original = Path(current)
            (original / "run").touch()
    proof, = tmp_path.glob(".reclaim-*.json")
    claimed = proof.with_suffix("")
    record = json.loads(proof.read_bytes())
    assert record["path"] == str(original) and record["claim"] == str(claimed)
    assert (claimed / _MARKER).exists() != partial and (claimed / "run").exists()
    # An exited launcher can have its PID reused by the next test process.
    record["process"]["createTime"] = record["claimant"]["createTime"] = 1
    proof.write_text(json.dumps(record), encoding="utf-8")
    busy = {original, claimed}
    monkeypatch.setattr(scratch, "_in_use", lambda path, *a, **kw: path in busy)
    for path in (original, claimed):
        with pytest.raises(RuntimeError, match="still in use"):
            with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True):
                pytest.fail("A stale directory escaped recovery")
        assert proof.exists() and claimed.exists()
        busy.remove(path)
    busy.update((original, claimed))

    def recover(folder, owner):
        assert folder == claimed and owner == record and (folder / "run").exists()
        busy.clear()

    with scratch.temporary_workspace(tmp_path, _PREFIX, strict=True, recover=recover):
        assert not busy and not claimed.exists() and not proof.exists()
    assert not list(tmp_path.iterdir())
