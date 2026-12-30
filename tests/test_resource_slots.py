"""Native llama slot counters independent of any installed model."""
import pytest

from vastarmorai_service_manager.resource_slots import SlotTracker


def busy(index=0, *, task=7, prompt=100, decoded=10, used=130):
    return {"id": index, "is_processing": True, "id_task": task, "n_prompt_tokens": used,
            "n_prompt_tokens_processed": prompt, "n_prompt_tokens_cache": 20,
            "next_token": [{"n_decoded": decoded, "n_remain": -1}]}


def idle(index=0, **fields):
    return {"id": index, "is_processing": False, **fields}


def test_one_busy_seven_idle_reports_accepted_output_without_double_counting():
    tracker = SlotTracker(8, 500)
    rows = [idle(i) for i in range(8)]
    rows[4] = dict(busy(4), prompt="private", generated="private", params={"sensitive": "private"})
    first = tracker.observe(rows, 1_800_000_000, 8)
    assert first["liveStatus"] == "partial" and first["liveUsed"] == 130
    assert first["livePromptTps"] is first["liveGenerationTps"] is None
    rows[4].update(n_prompt_tokens=125, next_token=[{"n_decoded": 25}], n_drafted=300)
    rows[2] = idle(2, id_task=4, n_prompt_tokens=90, n_prompt_tokens_cache=40, next_token=[{"n_decoded": 80}])
    current = tracker.observe(rows[::-1], 1_800_000_000.75, 8.5)
    assert current == {
        "liveAt": 1_800_000_000.75, "liveIntervalMs": 500, "liveActive": 1, "liveUsed": 125,
        "idleCached": 90, "idleReportedSlots": 1, "liveStatus": "live",
        "livePromptWindowMs": 500, "liveGenerationWindowMs": 500,
        "livePromptTps": 0, "liveGenerationTps": 30,
    }
    assert "private" not in str(vars(tracker))


def test_short_task_release_breaks_aggregate_without_losing_long_task_usage():
    tracker = SlotTracker(2, 500)
    tracker.observe([idle(), idle(1)], 0, 0)
    first = tracker.observe([busy(), idle(1)], .5, .5)
    assert first["liveGenerationTps"] == 20 and first["livePromptTps"] == 200
    both = tracker.observe([busy(decoded=20), busy(1, task=8, prompt=20, decoded=5)], 1, 1)
    assert both["liveActive"] == 2 and both["liveUsed"] == 260
    assert both["liveGenerationTps"] == 25 and both["livePromptTps"] == 120
    after = tracker.observe([busy(decoded=30), idle(1, n_prompt_tokens=22)], 1.5, 1.5)
    assert after["liveActive"] == 1 and after["liveUsed"] == 130
    assert after["liveGenerationTps"] is after["livePromptTps"] is None
    resumed = tracker.observe([busy(decoded=40), idle(1)], 2, 2)
    assert resumed["liveGenerationTps"] == 20 and resumed["liveGenerationWindowMs"] == 500
    done = tracker.observe([idle(), idle(1)], 2.5, 2.5)
    assert done["liveActive"] == done["liveUsed"] == done["liveGenerationTps"] == done["livePromptTps"] == 0


def test_rolling_window_uses_whole_intervals_and_monotonic_elapsed_time():
    tracker = SlotTracker(1, 1000)
    for now, count in [(0, 0), (.7, 70), (1.5, 150), (2.9, 290), (3.25, 300)]:
        current = tracker.observe([busy(decoded=count)], 100 + now, now)
    assert current["liveGenerationWindowMs"] == pytest.approx(2550)
    assert current["liveGenerationTps"] == pytest.approx(230 / 2.55)
    assert current["livePromptTps"] == 0


@pytest.mark.parametrize("period, stamps", [
    (2000, [0, 1.7, 5.1]), (3100, [0, 1.1, 2.5]), (5000, [0, 5, 9.9]),
])
def test_adjacent_observations_cover_slow_periods_or_long_actual_intervals(period, stamps):
    tracker = SlotTracker(1, period)
    for now, count in zip(stamps, [5, 90, 100], strict=True):
        current = tracker.observe([busy(decoded=count)], now, now)
    span = stamps[-1] - stamps[-2]
    assert current["liveGenerationWindowMs"] == pytest.approx(span * 1000)
    assert current["liveGenerationTps"] == pytest.approx(10 / span)


def test_rollback_in_one_lane_breaks_only_its_metric_even_with_increasing_total():
    tracker = SlotTracker(2, 500)
    tracker.observe([busy(), busy(1, task=8)], 0, 0)
    current = tracker.observe([busy(prompt=90, decoded=20), busy(1, task=8, prompt=180, decoded=15)], .5, .5)
    assert current["liveGenerationTps"] == 30
    assert current["livePromptTps"] is current["livePromptWindowMs"] is None
    resumed = tracker.observe([busy(prompt=110, decoded=30), busy(1, task=8, prompt=200, decoded=5)], 1, 1)
    assert resumed["livePromptTps"] == 80 and resumed["livePromptWindowMs"] == 500
    assert resumed["liveGenerationTps"] is resumed["liveGenerationWindowMs"] is None


@pytest.mark.parametrize("field", ["n_prompt_tokens_processed", "next_token", "n_decoded"])
def test_missing_counter_rebuilds_only_its_own_window(field):
    tracker = SlotTracker(1, 500)
    tracker.observe([busy()], 0, 0)
    row = busy(prompt=110, decoded=20)
    del (row["next_token"][0] if field == "n_decoded" else row)[field]
    missing = tracker.observe([row], .5, .5)
    baseline = tracker.observe([busy(prompt=130, decoded=40)], 1, 1)
    resumed = tracker.observe([busy(prompt=150, decoded=60)], 1.5, 1.5)
    interrupted, continuing = ("Prompt", "Generation") if field == "n_prompt_tokens_processed" else (
        "Generation", "Prompt")
    for point in (missing, baseline):
        assert point["liveStatus"] == "partial" and point["liveUsed"] == 130
        assert point[f"live{interrupted}Tps"] is None
        assert point[f"live{continuing}Tps"] > 0
    assert resumed["liveStatus"] == "live"
    assert resumed[f"live{interrupted}WindowMs"] == 500 and resumed[f"live{interrupted}Tps"] == 40
    assert resumed[f"live{continuing}WindowMs"] == 1500


def test_incomplete_active_usage_never_shows_partial_total_or_interrupts_rates():
    tracker = SlotTracker(2, 500)
    tracker.observe([idle(), idle(1)], 0, 0)
    first = busy()
    del first["n_prompt_tokens"]
    row = tracker.observe([first, busy(1, task=2)], .5, .5)
    assert row["liveStatus"] == "partial" and row["liveUsed"] is None
    assert row["livePromptTps"] == 400 and row["liveGenerationTps"] == 40
    assert row["idleReportedSlots"] == row["idleCached"] == 0


def test_idle_cache_is_separate_from_unused_slots_and_warm_task_counters():
    tracker = SlotTracker(2, 100)
    empty = tracker.observe([idle(), idle(1)], 0, 0)
    assert empty["idleReportedSlots"] == 0 and empty["idleCached"] is None
    warm = tracker.observe([idle(n_prompt_tokens=0), idle(1, n_prompt_tokens=900, n_prompt_tokens_cache=1)], .1, .1)
    assert warm["idleCached"] == 900 and warm["idleReportedSlots"] == 2
    assert warm["liveActive"] == warm["liveUsed"] == warm["livePromptTps"] == warm["liveGenerationTps"] == 0
    assert warm["liveGenerationWindowMs"] is warm["livePromptWindowMs"] is None
    current = tracker.observe([idle(n_prompt_tokens=0), busy(1, prompt=7, used=410)], .2, .2)
    assert current["livePromptTps"] == 70 and current["liveUsed"] == 410
    assert current["idleCached"] == 0 and current["idleReportedSlots"] == 1


@pytest.mark.parametrize("period, age", [(100, 1.5), (1000, 3), (5000, 15), (7000, 15)])
def test_stale_boundary_is_inclusive_but_older_observation_must_not_be_bridged(period, age):
    tracker = SlotTracker(1, period)
    tracker.observe([busy()], 1, 1)
    current = tracker.observe([busy(decoded=25)], 1 + age, 1 + age)
    assert current["liveGenerationTps"] == pytest.approx(15 / age)
    gap = tracker.observe([busy(decoded=30)], 1 + age * 2 + .01, 1 + age * 2 + .01)
    assert gap["liveGenerationTps"] is gap["livePromptTps"] is None


@pytest.mark.parametrize("task, at, now", [(9, 8.5, 8.5), (7, 7, 8.5), (7, 8.5, 8), (7, 8.5, 6)])
def test_new_task_or_time_rollback_discontinues_both_series(task, at, now):
    tracker = SlotTracker(1, 500)
    tracker.observe([busy()], 8, 8)
    broken = tracker.observe([busy(task=task, decoded=80)], at, now)
    assert broken["liveGenerationTps"] is broken["livePromptTps"] is None
    resumed = tracker.observe([busy(task=task, decoded=82)], at + .5, now + .5)
    assert resumed["liveGenerationTps"] == 4 and resumed["livePromptTps"] == 0


@pytest.mark.parametrize("rows", [
    None, {}, [], [idle()], [idle(), idle(1), idle(2)], [idle(), idle()], [idle(), idle(2)],
    [idle(), None], [idle(), idle(True)], [idle(), dict(idle(1), is_processing=1)],
    [busy(), busy(1)], [busy(), {"id": 1, "is_processing": True}],
    [busy(), busy(1, task=False)], [busy(), busy(1, task=-1)], [busy(), busy(1, task=2**53)],
    [busy(), idle(1, n_prompt_tokens=None)], [busy(), idle(1, n_prompt_tokens_cache=-2)],
    [busy(), idle(1, n_ctx=2**53)], [busy(prompt=True), idle(1)], [busy(decoded=2.0), idle(1)],
    [busy(decoded=-1), idle(1)], [busy(decoded=2**53), idle(1)], [busy(used=2**53), idle(1)],
    [busy(used=2**52), busy(1, task=8, used=2**52)],
    [idle(), idle(1, next_token=[])], [idle(), idle(1, next_token=[1])],
    [idle(), idle(1, next_token=[{}, {}])], [idle(), idle(1, next_token={})],
])
def test_structural_fault_rejects_the_whole_observation_and_resets_baselines(rows):
    tracker = SlotTracker(2, 100)
    tracker.observe([busy(), idle(1)], 1, 1)
    with pytest.raises(ValueError):
        tracker.observe(rows, 1.1, 1.1)
    current = tracker.observe([busy(decoded=50), idle(1)], 1.2, 1.2)
    assert current["liveGenerationTps"] is current["livePromptTps"] is None


def test_scheduling_contract_stays_strict_about_unusable_decode_records():
    from vastarmorai_service_manager.resource_slots import index_slots, slot_counters

    row = dict(busy(), next_token=[{}])
    with pytest.raises(ValueError, match="解码计数"):
        slot_counters(index_slots([row]))
    # A partial observation must never be used as a scheduling permit.
    live = SlotTracker(1, 500).observe([row], 1, 1)
    assert live["liveStatus"] == "partial" and live["liveGenerationTps"] is None


def test_encoder_separates_idle_from_unchanged_busy_input_without_decode_counters():
    tracker = SlotTracker(1, 200, embedding=True)
    row = busy()
    del row["next_token"]
    tracker.observe([row], 10, 1)
    stationary = tracker.observe([row], 10.5, 1.5)
    assert stationary["liveStatus"] == "partial" and stationary["liveUsed"] == 130
    assert stationary["livePromptTps"] is None and "liveGenerationTps" not in stationary
    resting = tracker.observe([idle()], 11, 2)
    assert resting["liveStatus"] == "live" and resting["livePromptTps"] == 0
