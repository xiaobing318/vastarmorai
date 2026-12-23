"""Exercise the one-off reset only inside an enrolled synthetic installation."""

from pathlib import Path
import sys

import pytest

from scripts import reset_test_materials as reset
from tests.test_installation import _materials_database, sandbox
from vastarmorai_mcp_materials import vector_store
from vastarmorai_mcp_runtime.paths import home_lease
from vastarmorai_service_manager import installation, maintenance_system, state
from vastarmorai_service_manager.materials_sync import knowledge_intake, vector_cache
from vastarmorai_service_manager.materials_sync.repository import Repository


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="DEB-only maintenance")


@pytest.fixture
def sample(tmp_path, monkeypatch):
    user = sandbox(tmp_path, monkeypatch)
    config = installation.initialize()
    db = _materials_database(config)
    repo = Repository(db)
    uid = repo.head().uuid
    queue = knowledge_intake.Intake(repo)
    queue.create("owner", "资料集", repo.head().revision)
    targets = reset._targets(user, uid)
    for index in (0, 1):
        state.write_json(targets[index], {"cache": targets[index].name.split("-" + uid)[0], "uuid": uid})
    for index in (3, 5):
        vector_cache.prepare(targets[index], vector_store.Manifest("rev", "model", "manifest", 768, {}, {}))
    assert all(path.exists() for path in targets)

    # Keep every lock, registration and command lookup in the synthetic account.
    native = tmp_path / "native"
    native.mkdir()
    (native / "runtime.lock").touch()
    monkeypatch.setattr(reset.gate, "_package", lambda: native)
    monkeypatch.setattr(reset.gate, "_catalog", lambda: native)
    monkeypatch.setattr(reset.os, "geteuid", lambda: 1000)

    def registration():
        version = "0.19.1" if (native / "upgraded").exists() else "0.19.0"
        return maintenance_system.Installation(version, generation=version)

    monkeypatch.setattr(maintenance_system, "verify_installation",
                        lambda version: maintenance_system.Installation(version, generation=version))
    monkeypatch.setattr(maintenance_system, "registration", registration)
    return user, uid, targets, native


def test_reset_preserves_everything_outside_the_profile_materials(sample):
    user, uid, targets, native = sample
    data = targets[-1].parent
    kept = [data / name for name in ("admin-auth.json", "sessions.sqlite3", "analytics.sqlite3", "extra.txt")]
    kept.extend([user.cache / "other" / targets[3].name, user.data / "other" / targets[-2].name])
    for path in kept:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"kept")
    kept.extend([user.config / "vastarmorai.json", user.config / "managed-configs.json", user.config / "layout.json"])
    before = {p: p.read_bytes() for p in kept}
    ticket = reset.reset(user.home, uid)
    receipt = user.home / ".test-materials-reset.json"
    assert not receipt.stat().st_mode & 0o077
    assert all(p.exists() for p in targets)
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, execute=ticket)
    (native / "upgraded").touch()
    reset.reset(user.home, uid, execute=ticket)
    assert not receipt.exists() and all(not p.exists() for p in targets)
    assert before == {p: p.read_bytes() for p in kept}
    repo = Repository(targets[-2])
    repo.initialize(installation.default_root() / "src/vastarmorai-materials")
    assert repo.head().uuid != uid
    assert repo.overview()["documentCount"] == 1


@pytest.mark.parametrize("fault", ["id", "owner", "queue", "cache", "vector", "journal", "stage", "template",
                                    "running", "window", "sync", "home", "hardlink", "symlink", "disabled", "lease"])
def test_reset_rejects_unverified_targets(sample, fault):
    user, uid, paths, native = sample
    if fault == "id":
        uid = "0" * 32
    elif fault == "owner":
        state.write_json(paths[-1], {**state.read_json(paths[-1]), "owned": False})
    elif fault in ("queue", "vector"):
        path = paths[2 if fault == "queue" else 5]
        path.rename(path.with_name("other"))
        path.write_bytes(b"wrong")
    elif fault == "cache":
        state.write_json(paths[0], {"cache": "materials-wechat", "uuid": uid})
    elif fault == "template":
        state.write_json(paths[0], {"cache": "invalid"})
        layout = user.config / "layout.json"
        raw = state.read_json(layout)
        raw["managedFiles"].append(str(paths[0].relative_to(user.home)))
        state.write_json(layout, raw)
    elif fault == "journal":
        paths[2].with_suffix(".sqlite3-journal").touch()
    elif fault == "stage":
        paths[3].with_name(".materials-vectors.sqlite3.stage-abc").touch()
    elif fault == "running":
        state.write_json(state.state_dir(state.default_config_path()) / "runtime.json", {})
    elif fault == "window":
        state.write_json(native / "windows/window.json", {})
    elif fault == "sync":
        config = state.default_config_path()
        raw = state.read_json(config)
        raw["materialsSync"]["enabled"] = True
        state.write_json(config, raw)
    elif fault == "home":
        with home_lease(user.home), pytest.raises(RuntimeError):
            reset.reset(user.home, uid)
        return
    elif fault == "lease":
        with reset.gate._lease(exclusive=False), pytest.raises(BlockingIOError):
            reset.reset(user.home, uid)
        return
    elif fault == "hardlink":
        paths[1].with_name("retained").hardlink_to(paths[1])
    elif fault == "symlink":
        other = paths[-1].rename(paths[-1].with_name("retained"))
        paths[-1].symlink_to(other)
    elif fault == "disabled":
        catalog = user.config / "managed-configs.json"
        raw = state.read_json(catalog)
        raw["profiles"][0]["knowledgeCacheEnrolled"] = False
        state.write_json(catalog, raw)
    with pytest.raises((RuntimeError, ValueError)):
        reset.reset(user.home, uid)
    assert all(p.exists() for p in paths)
    assert not (user.home / ".test-materials-reset.json").exists()


@pytest.mark.parametrize("phase", ["preflight", "execute", "resume"])
@pytest.mark.parametrize("staging", ["seed", "registration", "cache", "knowledge"])
def test_staging_residue_blocks_reset_without_removing_evidence(sample, phase, staging):
    user, uid, paths, native = sample
    options = {}
    if phase != "preflight":
        options[phase] = reset.reset(user.home, uid)
        (native / "upgraded").touch()
    if staging == "seed":
        folder = paths[-2].parent / ".materials-w6_79m19"
        folder.mkdir()
        residual = folder / "materials.sqlite3"
    else:
        target = paths[{"registration": -1, "cache": 0, "knowledge": 5}[staging]]
        residual = target.parent / ".h1r3_a8w.tmp"
    residual.write_bytes(b"pending")
    with pytest.raises(RuntimeError, match="未确认的资料暂存项"):
        reset.reset(user.home, uid, **options)
    assert residual.read_bytes() == b"pending"
    assert all(p.exists() for p in paths)
    assert (user.home / ".test-materials-reset.json").exists() == bool(options)


@pytest.mark.parametrize("change", ["queue", "ticket", "replaced", "sidecar", "missing"])
def test_reset_detects_changes_before_first_unlink(sample, change):
    user, uid, paths, native = sample
    ticket = reset.reset(user.home, uid)
    (native / "upgraded").touch()
    receipt = user.home / ".test-materials-reset.json"
    if change == "queue":
        paths[2].touch()
    elif change == "ticket":
        ticket = "0" * 64
    elif change == "replaced":
        state.write_json(receipt, state.read_json(receipt))
    elif change == "missing":
        receipt.unlink()
    else:
        paths[-2].with_suffix(".sqlite3-journal").touch()
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, execute=ticket)
    assert all(p.exists() for p in paths)


@pytest.mark.parametrize("stop", [2, 4, 8])
def test_reset_resume_only_verified_tail(sample, monkeypatch, stop):
    user, uid, paths, native = sample
    ticket = reset.reset(user.home, uid)
    (native / "upgraded").touch()
    real = reset._unlink

    def interrupt(path: Path, *args):
        if path == paths[stop]:
            raise InterruptedError
        real(path, *args)

    with monkeypatch.context() as patch:
        patch.setattr(reset, "_unlink", interrupt)
        with pytest.raises(InterruptedError):
            reset.reset(user.home, uid, execute=ticket)
    assert [p.exists() for p in paths] == [i >= stop for i in range(len(paths))]
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, execute=ticket)
    reset.reset(user.home, uid, resume=ticket)
    assert not any(p.exists() for p in paths)


def test_resume_refuses_new_database_even_with_valid_old_ticket(sample):
    user, uid, paths, native = sample
    ticket = reset.reset(user.home, uid)
    (native / "upgraded").touch()
    for path in paths:
        path.unlink()
    repo = Repository(paths[-2])
    repo.initialize(installation.default_root() / "src/vastarmorai-materials")
    new = repo.head()
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, resume=ticket)
    assert repo.head() == new


def test_reappearing_path_stops_cleanup_and_resume(sample, monkeypatch):
    user, uid, paths, native = sample
    ticket = reset.reset(user.home, uid)
    (native / "upgraded").touch()
    real = reset._unlink

    def replace(path, *args):
        real(path, *args)
        path.write_bytes(b"another file")

    monkeypatch.setattr(reset, "_unlink", replace)
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, execute=ticket)
    with pytest.raises(RuntimeError):
        reset.reset(user.home, uid, resume=ticket)
    assert paths[0].read_bytes() == b"another file"
    assert all(p.exists() for p in paths)
