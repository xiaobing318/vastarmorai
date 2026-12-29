"""Profile isolation, persisted monitoring settings and concurrent admin writes."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pytest

from vastarmorai_service_manager import state
from vastarmorai_service_manager.admin_settings import RevisionConflict
from vastarmorai_service_manager.resource_settings import ResourceSettings, ResourceSettingsUnavailable


def test_monitor_ranges_round_trip_all_combinations_and_isolate_profiles(tmp_path):
    root = tmp_path / "监视 配置"
    store = ResourceSettings(root)
    view = store.snapshot()
    assert view["settings"] == view["defaults"] == {"windowMinutes": 5, "intervalMs": 500}
    assert view["ranges"] == {
        "windowMinutes": {"min": 1, "max": 10, "step": 1},
        "intervalMs": {"min": 100, "max": 5000, "step": 100},
    }
    assert not root.exists() and not view["invalid"]
    for minutes, interval in product(range(1, 11), range(100, 5001, 100)):
        settings = {"windowMinutes": minutes, "intervalMs": interval}
        previous = view["revision"]
        view = store.save({"revision": previous, "settings": settings})
        assert view["revision"] != previous and not view["invalid"]
        assert ResourceSettings(root).snapshot()["settings"] == view["settings"] == settings
    view["settings"]["windowMinutes"] = -1
    view["ranges"]["windowMinutes"]["min"] = 0
    assert store.snapshot()["settings"] == state.read_json(root / "resource-monitor.json") == settings
    assert ResourceSettings(tmp_path / "其他配置").snapshot()["settings"] == view["defaults"]


@pytest.mark.parametrize("field, bad", [
    ("windowMinutes", [None, False, True, 0, 11, "5", 1.0, 9.5, [], {}]),
    ("intervalMs", [None, False, 0, 99, 101, 350, 500.0, 5001, 5100, "500", [], {}]),
])
def test_monitor_rejects_partial_extra_or_invalid_settings_without_mutation(tmp_path, field, bad):
    store = ResourceSettings(tmp_path)
    before = store.snapshot()
    for settings in [None, [], {}, {field: 1}, {**before["settings"], "extra": True},
                     *({**before["settings"], field: value} for value in bad)]:
        with pytest.raises(ValueError):
            store.save({"revision": before["revision"], "settings": settings})
        assert store.snapshot() == before and not list(tmp_path.iterdir())


def test_only_one_admin_can_commit_the_same_revision(tmp_path):
    store = ResourceSettings(tmp_path)
    view = store.snapshot()

    def attempt(window):
        settings = {**view["settings"], "windowMinutes": window}
        try:
            return store.save({"revision": view["revision"], "settings": settings})
        except RevisionConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved, = (result for result in pool.map(attempt, (1, 10)) if result is not None)
    assert saved == store.snapshot()
    assert saved["settings"] == ResourceSettings(tmp_path).snapshot()["settings"]


@pytest.mark.parametrize("contents", [b"\xff", b"{", b"null", b"[]", b'{"windowMinutes":1,"intervalMs":101}'])
def test_damaged_monitor_file_uses_defaults_and_refuses_replacement(tmp_path, contents):
    path = tmp_path / "resource-monitor.json"
    path.write_bytes(contents)
    store = ResourceSettings(tmp_path)
    view = store.snapshot()
    assert view["invalid"] and view["settings"] == view["defaults"]
    with pytest.raises(ResourceSettingsUnavailable):
        store.save({"revision": view["revision"], "settings": view["settings"]})
    assert path.read_bytes() == contents


def test_monitor_does_not_overwrite_independent_edits(tmp_path):
    store = ResourceSettings(tmp_path)
    view = store.snapshot()
    other = {"windowMinutes": 7, "intervalMs": 900}
    state.write_json(tmp_path / "resource-monitor.json", other)
    with pytest.raises(RevisionConflict):
        store.save({"revision": view["revision"], "settings": view["settings"]})
    changed = store.snapshot()
    assert not changed["invalid"] and changed["settings"] == other
    assert changed["activeRevision"] == view["revision"] != changed["revision"]
    assert ResourceSettings(tmp_path).snapshot()["settings"] == other


@pytest.mark.parametrize("repair", ["edit", "remove"])
def test_refresh_after_disk_repair_does_not_activate_until_explicit_save(tmp_path, repair):
    from vastarmorai_service_manager.resource_monitor import ResourceMonitor

    path = tmp_path / "resource-monitor.json"
    active = {"windowMinutes": 2, "intervalMs": 700}
    state.write_json(path, active)
    monitor = ResourceMonitor(tmp_path, tmp_path, models=list, requests=list, services=list)
    initial = monitor.settings()
    path.write_bytes(b"{")
    damaged = monitor.settings()
    assert damaged["invalid"] and damaged["settings"] == active
    assert damaged["revision"] != initial["revision"] == damaged["activeRevision"]
    assert monitor.settings() == damaged
    with pytest.raises(RevisionConflict):
        monitor.save_settings({"revision": initial["revision"], "settings": active})
    with pytest.raises(ResourceSettingsUnavailable):
        monitor.save_settings({"revision": damaged["revision"], "settings": active})
    assert path.read_bytes() == b"{"
    if repair == "edit":
        expected = {"windowMinutes": 10, "intervalMs": 100}
        state.write_json(path, expected)
    else:
        expected = damaged["defaults"]
        path.unlink()
    with pytest.raises(RevisionConflict):
        monitor.save_settings({"revision": damaged["revision"], "settings": active})
    refreshed = monitor.settings()
    assert not refreshed["invalid"] and refreshed["settings"] == expected
    assert refreshed["revision"] not in {initial["revision"], damaged["revision"]}
    old = monitor.snapshot()
    assert old["revision"] == refreshed["activeRevision"] == initial["revision"]
    assert old["windowMinutes"] == 2 and old["intervalSeconds"] == 0.7
    result = monitor.save_settings({"revision": refreshed["revision"], "settings": expected})
    report = monitor.snapshot(old["cursor"])
    assert result["revision"] == result["activeRevision"] == report["revision"]
    assert report["reset"] and report["windowMinutes"] == expected["windowMinutes"]
    assert report["intervalSeconds"] == expected["intervalMs"] / 1000
    assert state.read_json(path) == expected


@pytest.mark.parametrize("exists", [False, True])
def test_same_value_replacement_during_staging_invalidates_the_request(tmp_path, exists, monkeypatch):
    path = tmp_path / "resource-monitor.json"
    original = {"windowMinutes": 3, "intervalMs": 500}
    if exists:
        state.write_json(path, original)
    store = ResourceSettings(tmp_path)
    view = store.snapshot()
    write = state.write_json

    def replace_while_saving(destination, payload):
        write(destination, payload)
        write(path, original)

    monkeypatch.setattr(state, "write_json", replace_while_saving)
    with pytest.raises(RevisionConflict):
        store.save({"revision": view["revision"], "settings": {"windowMinutes": 5, "intervalMs": 900}})
    assert state.read_json(path) == original and list(tmp_path.iterdir()) == [path]
    assert store.snapshot()["revision"] != view["revision"]


def test_first_save_cannot_clobber_a_file_created_at_publication(tmp_path, monkeypatch):
    store = ResourceSettings(tmp_path)
    view = store.snapshot()
    external = {"windowMinutes": 1, "intervalMs": 300}
    publish = state.publish_new

    def concurrent_create(source, target):
        state.write_json(target, external)
        publish(source, target)

    monkeypatch.setattr(state, "publish_new", concurrent_create)
    with pytest.raises(RevisionConflict):
        store.save({"revision": view["revision"], "settings": view["settings"]})
    path = tmp_path / "resource-monitor.json"
    assert state.read_json(path) == external and list(tmp_path.iterdir()) == [path]
    assert store.snapshot()["revision"] != view["revision"]


def test_unreadable_monitor_file_recovers_without_restarting(tmp_path, monkeypatch):
    path = tmp_path / "resource-monitor.json"
    settings = {"windowMinutes": 8, "intervalMs": 1900}
    state.write_json(path, settings)

    def denied(_):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(state, "read_json", denied)
        store = ResourceSettings(tmp_path)
        before = store.snapshot()
        assert before["invalid"] and before["settings"] == before["defaults"]
        with pytest.raises(ResourceSettingsUnavailable):
            store.save({"revision": before["revision"], "settings": before["defaults"]})
    refreshed = store.snapshot()
    assert not refreshed["invalid"] and refreshed["settings"] == settings
    assert refreshed["activeRevision"] == before["revision"] != refreshed["revision"]
    saved = store.save({"revision": refreshed["revision"], "settings": settings})
    assert saved["activeRevision"] == saved["revision"] != refreshed["revision"]
