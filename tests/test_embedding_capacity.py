"""The indexer's own model, workload and foreground demand determine its grant."""
from contextlib import ExitStack
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.fixtures.manual_vectors import _publish, _worker, repository, settings
from vastarmorai_mcp_materials import embedding_client, retrieval
from vastarmorai_service_manager.materials_sync import embedding_capacity as policy, embeddings, knowledge_embeddings
from vastarmorai_service_manager.materials_sync.slot_policy import background_limit
from vastarmorai_service_manager.request_gate import Writes


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=4_000_000_000)
    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic_ns=clock, monotonic=lambda: clock() / 1e9))
    monkeypatch.setattr(policy.vision_model, "alive", lambda worker: True)
    monkeypatch.setattr(embedding_client, "resident_pressure", Mock(return_value=(0, 0)))
    return clock


@pytest.fixture
def capacity(tmp_path, clock):
    def create(slots=8, *, context=32768, probed=None):
        gate = SimpleNamespace(limit=background_limit(slots, 0), foreground=0, pressure_history=(), pause=Mock())
        options = {"parallel": str(slots), "kv-unified": "true", "ctx-size": str(context), "batch-size": "2048"}
        log = Mock()
        log.isEnabledFor.return_value = False
        return policy.EmbeddingCapacity(
            tmp_path / "config.json", "a" * 64, None, SimpleNamespace(options=options),
            SimpleNamespace(input_bytes=2000, query_batch_tokens=probed, worker_port=12345, worker_pid=456,
                            worker_started=1.0), (12345, 456, 1.0), gate, log,
        )

    return create


def sample(cap, clock, *, ticks=1, ram=64 << 30):
    for _ in range(ticks):
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), ram, 32, 31))


def complete(cap, width):
    with cap.wave(width), cap.request(width):
        embedding_client._ADMISSION.get()()
        assert cap.snapshot()["parallelActive"] == width
    assert cap.snapshot()["parallelActive"] == 0


@pytest.mark.parametrize("slots,ceiling", [(1, 1), (2, 1), (4, 3), (8, 6), (16, 12)])
def test_independent_cold_ramp_requires_stable_samples_and_success(capacity, clock, slots, ceiling):
    cap = capacity(slots)
    assert cap() == 1
    for current in range(1, ceiling):
        complete(cap, current)
        sample(cap, clock, ticks=2)
        assert cap() == current
        sample(cap, clock)
        assert cap() == current + 1
    sample(cap, clock, ticks=4)
    complete(cap, ceiling)
    assert cap() == ceiling
    assert cap(image=True) == 1
    assert cap() == ceiling
    cap.gate.limit = 0
    assert cap(1) == cap(1, image=True) == 0
    with pytest.raises(policy._Pause):
        with cap.wave(1):
            pytest.fail("zero grant admitted a singleton")


def test_full_embedding_partition_stops_dispatch_despite_idle_host(capacity, clock):
    cap = capacity()
    for local, expected in [(0, 0), (7, 1)]:
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), 64 << 30, 24, 17, pool_cores=7, pool_free=local))
        assert cap() == expected
    complete(cap, 1)
    for _ in range(3):
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), 64 << 30, 24, 17, pool_cores=7, pool_free=7))
    assert cap() == 2


def test_short_batches_accumulate_and_manual_limits_are_channel_specific(capacity, clock, monkeypatch):
    monkeypatch.setattr(policy.vision_calibration, "embedding_limit",
                        lambda path, key, channel: {"text": 3, "image": 1}[channel])
    cap = capacity()
    for expected in [2, 2, 3, 3, 3, 3]:
        sample(cap, clock, ticks=3)
        complete(cap, 1)
        assert cap() == expected
    assert cap(image=True) == 1
    sample(cap, clock, ticks=3)
    complete(cap, 1)
    assert cap(image=True) == 1
    assert cap() == 3


@pytest.mark.parametrize("context,probed", [(4050, None), (32768, 4050)])
def test_stale_pressure_and_distinct_context_budgets(capacity, clock, context, probed):
    cap = capacity(context=context, probed=probed)
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = cap.channels["text"].target = 6
    assert cap() == 2 and cap(image=True) == 1
    cap.gate.foreground = 2
    assert cap() == cap(image=True) == 0
    cap.gate.foreground = 0
    clock.return_value += 1_000_000_000
    assert cap() == 1
    sample(cap, clock)
    assert cap.channels["text"].target == 1
    sample(cap, clock, ram=2 << 30)
    assert cap() == 0


@pytest.mark.parametrize("mode", ["zero", "shrink", "dead"])
def test_lost_grant_before_socket_write_is_a_pause(capacity, clock, mode):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    sent = []

    def submit(*args, **kwargs):
        if mode == "dead":
            cap._identity_lost = True
        else:
            cap.gate.limit = 3 if mode == "shrink" else 0
        embedding_client._ADMISSION.get()()
        sent.append(True)

    settings = SimpleNamespace(pid=500, background_timeout_seconds=5)
    with pytest.raises(policy._Pause):
        embeddings._text_batch(settings, ["a"] * 6, submit, cap, lambda: False, Mock())
    assert not sent and cap.active == 0
    assert cap.channels["text"].target == 6


@pytest.mark.parametrize("pending", [(1, 1), (2, 0)])
def test_native_queue_or_unaccounted_work_needs_three_clean_ticks(capacity, clock, pending):
    cap = capacity()
    cap.gate.foreground = 1
    cap.channels["text"].target = 6
    cap.joint = Mock()
    cap.joint.limit.return_value = None
    cap.joint.reserve.return_value = SimpleNamespace(revoked=False)
    cap.joint.release.return_value = False

    def pressure(settings, deadline):
        assert not cap.lock.locked() and cap._grant is None
        assert settings is cap.settings and deadline == clock() / 1e9 + .25
        return current

    current = pending
    embedding_client.resident_pressure.side_effect = pressure
    for step in range(7):
        sample(cap, clock)
        current = pending if step in (0, 3) else (1, 0)
        if step == 6:
            complete(cap, 6)
            break
        for _ in range(2):
            with pytest.raises(policy._Pause):
                complete(cap, 6)
        assert cap.snapshot()["parallelReasonCode"] == "foreground_suspended"
        cap.joint.reserve.assert_not_called()
    cap.gate.pause.assert_not_called()
    cap.joint.reserve.assert_called_once()
    assert cap.channels["text"].target == 6


@pytest.mark.parametrize("result", [(8, 0), (7, 1), TimeoutError(), ConnectionError(), ValueError()])
def test_unavailable_or_saturated_native_model_restarts_idle(capacity, clock, result):
    cap = capacity()
    embedding_client.resident_pressure.side_effect = [result]
    with pytest.raises(policy._Pause):
        complete(cap, 1)
    cap.gate.pause.assert_called_once_with(unavailable=True)
    assert cap.interval is None and cap.submitted == 0


def test_replaced_worker_fences_generation_before_claiming_a_wave(capacity):
    cap = capacity()
    cap.joint = Mock()
    embedding_client.resident_pressure.side_effect = embedding_client.GenerationChanged()
    with pytest.raises(policy._Pause):
        complete(cap, 1)
    cap.joint.clear.assert_called_once_with("embedding")
    cap.joint.reserve.assert_not_called()
    assert cap.snapshot()["parallelReasonCode"] == "identity_lost"
    with pytest.raises(RuntimeError, match="身份"):
        cap.verify()


@pytest.mark.parametrize("failure", ["timeout", "after_send", "deferred", "rejected"])
def test_unconfirmed_wave_quarantines_before_releasing_capacity(capacity, clock, failure):
    cap = capacity()
    sample(cap, clock)
    cap.channels["image"].target = 2
    cap(image=True)
    cap.joint = Mock()
    cap.joint.limit.return_value = None
    cap.joint.valid.return_value = True
    cap.joint.reserve.return_value = SimpleNamespace(revoked=False)
    cap.joint.release.return_value = False
    expected = {"timeout": TimeoutError, "after_send": RuntimeError, "deferred": policy.Deferred,
                "rejected": policy._Pause}
    with pytest.raises(expected[failure]), cap.wave(2):
        try:
            with cap.request(1):
                embedding_client._ADMISSION.get()()
                if failure == "timeout":
                    raise TimeoutError
                if failure == "rejected":
                    raise embedding_client.EmbeddingHTTPError(422)
        except embedding_client.EmbeddingHTTPError:
            raise policy._Pause from None
        if failure == "after_send":
            raise RuntimeError
        cap.gate.limit = 0
        with cap.request(1):
            embedding_client._ADMISSION.get()()
    calls = [name for name, _, _ in cap.joint.method_calls if name in ("release", "quarantine")]
    assert calls == (["release"] if failure in ("deferred", "rejected") else ["quarantine", "release"])
    assert not cap.channels["image"].measured and cap._grant is None


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("duration", [300_000_000, 500_000_000, 500_000_001])
def test_excess_release_accounts_for_late_events_and_slow_drains(capacity, clock, late, duration):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        start = clock()
        if not late:
            cap.gate.pressure_history = ((start, 3),)
            cap.gate.limit = 3
        sample(cap, clock)
        assert not cap.log.debug.called
        clock.return_value = start + duration
    if late:
        cap.gate.pressure_history = ((start, 3),)
        sample(cap, clock)
    cap.log.debug.assert_called_once()
    assert cap.log.debug.call_args.args[2:6] == (start, start + duration, 6, 3)
    cap.gate.limit = 6
    assert cap() == (3 if duration > 500_000_000 else 6)


def test_only_excess_images_count_and_unsubmitted_images_yield(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 6
    assert cap(image=True) == 6
    with cap.wave(6), ExitStack() as retained:
        for _ in range(3):
            retained.enter_context(cap.request(1))
            embedding_client._ADMISSION.get()()
        with cap.request(1):
            embedding_client._ADMISSION.get()()
            start = clock()
            cap.gate.pressure_history = ((start, 3),)
            cap.gate.limit = 3
            sample(cap, clock)
        with pytest.raises(policy.Deferred):
            with cap.request(1):
                embedding_client._ADMISSION.get()()
        assert cap.active == 3
        cap.gate.pressure_history += ((clock(), 0),)
        cap.gate.limit = 0
        sample(cap, clock)
    assert [call.args[2:6] for call in cap.log.debug.call_args_list] == [
        (start, start + 250_000_000, 4, 3),
        (start + 250_000_000, start + 500_000_000, 3, 0),
    ]
    assert cap.channels["image"].slow_limit is None
    assert cap.channels["image"].protecting and cap.channels["image"].target == 2


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize("duration,guarded", [(124_999_999, False), (125_000_000, True), (160_000_000, True)])
def test_full_pressure_reserves_time_for_scoring_even_when_reported_late(capacity, clock, kind, duration, guarded):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels[kind]
    channel.target = 6
    image = kind == "image"
    assert cap(image=image) == 6
    with cap.wave(6), ExitStack() as requests:
        for _ in range(6 if image else 1):
            requests.enter_context(cap.request(1 if image else 6))
            embedding_client._ADMISSION.get()()
        start = clock()
        clock.return_value += duration
    cap(image=not image)
    cap.gate.pressure_history = ((start, 0),)
    cap.gate.limit = 0
    sample(cap, clock)
    assert cap(image=image) == 0
    cap.gate.limit = 6
    assert cap(image=image) == (3 if guarded else 6)
    assert channel.protecting is guarded and channel.slow_limit is None
    assert not cap.channels["text" if image else "image"].protecting
    assert (cap.snapshot()["parallelReasonCode"] == "release_slow") is guarded


def test_full_pressure_needs_three_fast_full_batches_per_step(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels["text"]
    channel.target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        cap.gate.pressure_history = ((clock(), 0),)
        clock.return_value += 160_000_000
    assert cap() == 3
    sample(cap, clock, ticks=3)
    complete(cap, 3)
    complete(cap, 3)
    complete(cap, 1)
    assert cap() == 3 and channel.protecting and not channel.fast
    complete(cap, 3)
    complete(cap, 3)
    with cap.wave(3), cap.request(3):
        embedding_client._ADMISSION.get()()
        clock.return_value += 125_000_000
    assert cap() == 3 and channel.protecting and not channel.fast
    for width in (3, 4, 5):
        sample(cap, clock, ticks=3)
        for _ in range(3):
            assert cap() == width and channel.protecting
            complete(cap, width)
    assert cap() == 6 and not channel.guarded


def test_hard_drain_limit_lifts_only_with_fresh_stable_evidence(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels["text"]
    channel.target = 6
    with cap.wave(6), cap.request(6):
        embedding_client._ADMISSION.get()()
        cap.gate.pressure_history = ((clock(), 0),)
        clock.return_value += 500_000_001
    assert cap() == channel.slow_limit == 3
    sample(cap, clock, ticks=3)
    complete(cap, 3)
    complete(cap, 3)
    assert cap() == 3
    sample(cap, clock, ram=(2 << 30) + (768 << 20))
    assert channel.fast == 0
    sample(cap, clock, ticks=3)
    for _ in range(3):
        complete(cap, 3)
    assert cap() == channel.slow_limit == 4


@pytest.mark.parametrize("mixed", [False, True])
def test_cost_learns_only_single_worker_samples_and_joint_limits_are_enforced(capacity, clock, mixed):
    cap = capacity()
    channel = cap.channels["text"]
    grant = SimpleNamespace(revoked=False)
    cap.joint = Mock()
    cap.joint.limit.return_value = 1
    cap.joint.reserve.return_value = grant
    cap.joint.release.return_value = mixed
    cap.joint.valid.return_value = True

    def measure(ram, rss, cpu):
        clock.return_value += 250_000_000
        usage = policy.resources.WorkerUsage((), rss << 20, cpu)
        cap.refresh(policy.resources.Sample(clock(), (), ram << 30, 32, 31, usage))

    for _ in range(3):
        measure(32, 1024, 1)
    with cap.wave(1), cap.request(1):
        embedding_client._ADMISSION.get()()
        measure(20, 1152, 1.5)
    cap.joint.valid.assert_called_once_with(grant)
    cap.joint.reserve.assert_called_once_with("embedding", 1, None)
    cap.joint.release.assert_called_once_with(grant, True)
    assert channel.measured is (not mixed)
    assert channel.target == 2 and cap() == 1
    assert cap.snapshot()["parallelReasonCode"] == "joint_capacity"
    assert channel.cost.cpu == (0 if mixed else 2)
    assert channel.cost.ram == (0 if mixed else 128 << 20)
    cap.joint.limit.return_value = None
    assert cap() == 2
    cap.joint.valid.return_value = False
    with pytest.raises(policy.Deferred):
        complete(cap, 1)
    cap.joint.release.assert_called_with(grant, False)
    assert cap.active == 0 and cap._grant is None
    cap.joint.reserve.return_value = None
    with pytest.raises(policy._Pause):
        complete(cap, 1)
    assert cap.joint.release.call_count == 2


def test_transient_suspension_retains_width_and_stops_new_senders(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    channel = cap.channels["text"]
    channel.target = 6
    with cap.wave(6), cap.request(1):
        embedding_client._ADMISSION.get()()
        cap.gate.limit, cap.gate.suspended = 0, True
        assert cap.snapshot()["parallelReasonCode"] == "foreground_suspended"
        with pytest.raises(policy.Deferred), cap.request(1):
            embedding_client._ADMISSION.get()()
    assert cap() == 0 and channel.target == 6
    cap.gate.limit, cap.gate.suspended = 6, False
    assert cap() == 6


@pytest.mark.parametrize("change", ["worker", "device", "revoked"])
def test_completed_batch_must_still_belong_to_the_worker(capacity, clock, monkeypatch, change):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.joint = Mock()
    cap.joint.limit.return_value = None
    cap.joint.valid.return_value = True
    cap.joint.reserve.return_value = grant = SimpleNamespace(revoked=False)
    cap.joint.release.return_value = False
    with pytest.raises(policy._Pause):
        with cap.wave(1), cap.request(1):
            embedding_client._ADMISSION.get()()
            if change == "worker":
                monkeypatch.setattr(policy.vision_model, "alive", lambda *_: False)
            elif change == "device":
                cap._identity_lost = True
            else:
                grant.revoked = True
    cap.joint.release.assert_called_once()
    assert not cap.active and cap.interval is None and cap._grant is None
    assert cap.channels["text"].target == 1


def test_shared_native_pool_and_idle_retry_after_smt_peak(capacity, clock):
    cap = capacity()
    channel = cap.channels["text"]
    channel.cost.observe(1, [], 0, 11)
    channel.target = 6
    cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 20))
    assert cap() == 6
    # CPU time across logical SMT siblings can exceed the total of physical cores.
    channel.cost.observe(1, [], 0, 30)
    assert cap() == 1
    cap.gate.foreground = 1
    assert cap() == 0
    cap.gate.foreground = 0
    cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 12))
    assert cap() == 0
    cap.refresh(policy.resources.Sample(clock(), (), 2 << 30, 24, 24))
    assert cap() == 0


def test_sparse_array_samples_bound_gaps_without_multiplying_the_native_pool(capacity, clock):
    cap = capacity()
    channel = cap.channels["text"]
    cost = channel.cost
    # Singletons completed between polls. A three-row array was the first
    # measured prefill on the shared pool.
    cost.observe(3, [], 0, 12.36)
    assert [cost.batch_estimate(i, 0)["cpu"] for i in range(1, 5)] == [12.36] * 3 + [13.36]
    cost.observe(1, [], 0, 11.4)
    cost.observe(2, [], 0, 15.8)
    cost.observe(5, [], 0, 14.1)
    assert [cost.batch_estimate(i, 0)["cpu"] for i in range(1, 7)] == [11.4] + [15.8] * 4 + [16.8]
    channel.target = 6
    cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 18))
    assert cap() == 6
    cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 12))
    assert cap() < 6


def test_decision_trace_changes_only_on_capacity_changes(capacity, clock):
    cap = capacity()
    cap.log.isEnabledFor.return_value = True
    sample(cap, clock, ticks=3)
    assert cap() == cap(1) == 1
    sample(cap, clock)
    assert cap() == 1
    cap.log.debug.assert_called_once()
    sample(cap, clock, ram=2 << 30)
    assert cap() == cap() == 0
    assert cap.log.debug.call_count == 2
    form, *fields = cap.log.debug.call_args.args
    message = form % tuple(fields)
    assert "reason=resource_pressure" in message and "workerCpu=" in message and "nextCpu=" in message


@pytest.mark.parametrize("interrupted", [None, "vision", "array", "images"])
def test_both_real_capacity_controllers_ramp_without_reusing_mixed_costs(capacity, clock, monkeypatch, interrupted):
    from vastarmorai_service_manager.materials_sync import joint_capacity, vision_capacity

    timer = SimpleNamespace(monotonic_ns=clock, monotonic=lambda: clock() / 1e9)
    monkeypatch.setattr(joint_capacity, "time", timer)
    monkeypatch.setattr(vision_capacity, "time", timer)
    joint = joint_capacity.JointCapacity()
    joint.pin("embedding", "rev")
    joint.pin("vision", "rev")
    cap = capacity()
    cap.joint = joint
    vision = SimpleNamespace(_lock=threading.Lock(), _progress={}, _resident=(8090, 123, 2.0),
                             scheduler=SimpleNamespace(log=Mock()))
    main = vision_capacity.Capacity(vision, joint=joint)
    main._worker = vision._resident
    main.profile = policy.resources.Profile("hw", "", "", ("gpu",), ("card",), (32 << 30,), 32768, 8, False)
    main.limit = 6
    main._bindings["verify", "text"] = "verify"
    main._tracks["verify"] = track = vision_capacity._Track(6)
    rows = {i: dict(id=i, is_processing=False, n_ctx=32768) for i in range(8)}

    def sample_both(multiplier=1):
        clock.return_value += 250_000_000
        for owner, cards in ((main, (16 << 30,)), (cap, ())):
            usage = policy.resources.WorkerUsage(cards, 4 << 30, timer.monotonic() * multiplier)
            owner.refresh(policy.resources.Sample(clock(), cards, 32 << 30, 32, 31, usage))

    for _ in range(3):
        sample_both()
    assert main.begin(rows, [256], purpose="verify") == 1
    with pytest.raises(policy._Pause):
        complete(cap, 1)  # Both owners must first measure their own generation.
    sample_both()
    main.end(True)
    with cap.wave(1), cap.request(1):
        embedding_client._ADMISSION.get()()
        sample_both()
    assert track.measured and cap.channels["text"].measured
    assert track.peak.cpu == cap.channels["text"].cost.cpu == 1
    for step in range(11):
        for _ in range(2):
            sample_both()
        if step:
            assert main.width() + cap() == 1 + step
        sample_both()
        width = main.begin(rows, [256] * 6, purpose="verify")
        count = cap()
        assert (width, count) == (1 + (step + 1) // 2, 1 + step // 2)
        if step == 2 and interrupted:
            assert (width, count) == (2, 2)
            if interrupted == "array":
                with pytest.raises(policy.Deferred), cap.wave(count), cap.request(count):
                    cap.gate.limit = 0
                    embedding_client._ADMISSION.get()()
            elif interrupted == "images":
                with cap.wave(count):
                    with cap.request(1):
                        embedding_client._ADMISSION.get()()
                    with pytest.raises(policy.Deferred), cap.request(1):
                        cap.gate.limit = 0
                        embedding_client._ADMISSION.get()()
            else:
                complete(cap, count)
                main.set_pressure(0, 3, 1, suspended=True)
            main.end(interrupted != "vision", deferred=interrupted == "vision")
            cap.gate.limit = 6
            main.set_pressure(6, 0)
            for _ in range(3):
                sample_both()
            assert (main.width(), cap()) == (2, 2)
            width = main.begin(rows, [256] * 6, purpose="verify")
            assert width == count == 2
        with cap.wave(count), cap.request(count):
            embedding_client._ADMISSION.get()()
            assert joint.snapshot()["mode"] == "shared" and main.authorized()
            sample_both(multiplier=2)
        main.end(True)
        assert track.peak.cpu == cap.channels["text"].cost.cpu == 1
        assert not joint.snapshot()["vision"] and not joint.snapshot()["embedding"]


def test_closed_gate_preserves_earned_width_but_rechecks_current_resources(capacity, clock):
    cap = capacity()
    for width in range(1, 7):
        sample(cap, clock, ticks=3)
        complete(cap, width)
    channel = cap.channels["text"]
    channel.cost.observe(1, [], 0, 10)
    cap.gate.limit = 0
    for _ in range(20):
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 9))
    assert cap() == 0 and channel.target == 6
    cap.gate.limit = 6
    assert cap() == 0
    with pytest.raises(policy._Pause), cap.wave(6):
        pytest.fail("reopened without CPU headroom")
    sample(cap, clock, ticks=3)
    assert cap() == 6
    complete(cap, 6)
    sample(cap, clock, ram=2 << 30)
    assert channel.target < 6 and cap() == 0


def test_transient_host_pressure_recovers_only_completed_widths(capacity, clock):
    cap = capacity()
    for width in range(1, 6):
        sample(cap, clock, ticks=3)
        complete(cap, width)
    assert cap() == 6
    sample(cap, clock, ram=2 << 30)
    assert cap() == 0
    sample(cap, clock, ticks=2)
    assert cap() == 3
    sample(cap, clock)
    assert cap() == 4
    sample(cap, clock, ticks=9)
    assert cap() == 5  # Six was eligible but no six-input batch had succeeded.
    complete(cap, 5)
    complete(cap, 6)
    sample(cap, clock, ram=2 << 30)
    sample(cap, clock, ticks=9)
    assert cap() == 6
    with pytest.raises(TimeoutError), cap.wave(6):
        raise TimeoutError
    sample(cap, clock, ticks=9)
    assert cap() == 3
    cap.refresh(None)
    sample(cap, clock, ticks=9)
    assert cap() == 1


def test_resource_backoff_and_model_failure(capacity, clock):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["text"].target = 6
    with pytest.raises(TimeoutError), cap.wave(6):
        raise TimeoutError
    assert cap() == 3
    sample(cap, clock, ram=(2 << 30) + (512 << 20))
    assert cap() == 1
    cap._identity_lost = True
    assert cap() == 0


@pytest.mark.parametrize("width", [lambda: 0, lambda limit: 0])
def test_zero_never_turns_into_an_automatic_singleton(width):
    with pytest.raises(policy._Pause):
        embeddings._width(width, 1)
    with pytest.raises(policy._Pause):
        embeddings._width(width, 9, image=True)


def test_official_tail_waits_for_admission_without_skipping_the_last_key(
        capacity, settings, repository, monkeypatch):
    cap = capacity()
    submitted = []

    def deny(settings, prompts, **kwargs):
        cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        pytest.fail("request sent after a zero grant")

    def send(settings, prompts, **kwargs):
        embedding_client._ADMISSION.get()()
        submitted.extend(prompts)
        return [retrieval.checked_vector([1, 0, 0])]

    def refresh():
        return embeddings._refresh(repository, settings.embedding, lambda: False, Writes(), Mock(), lambda: True,
                                   parallelism=cap)

    monkeypatch.setattr(embeddings, "request_embeddings", deny)
    with pytest.raises(policy._Pause):
        refresh()
    assert cap.active == 0
    cap.gate.limit = 6
    monkeypatch.setattr(embeddings, "request_embeddings", send)
    refresh()
    refresh()
    assert len(submitted) == 1


def test_late_image_sender_yields_without_losing_a_completed_sibling(
        capacity, clock, settings, repository, monkeypatch):
    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 2
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    vector = retrieval.checked_vector([1, 0, 0])
    images = []
    first = threading.Event()

    def send(settings, png, **kwargs):
        if png.startswith(b"0") and not index.progress["imageDone"]:
            assert first.wait(3)
            cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        images.append(png)
        first.set()
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_image", send)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(6):
        index.advance(lambda: True)
        if first.is_set():
            break
    assert index.progress["imageDone"] == 1 and len(index.pending) == 1 and index.retry == 0
    cap.gate.limit = 6
    index.advance(lambda: True)
    assert index.progress["imageDone"] == 2 and len(set(images)) == len(images) == 2


@pytest.mark.parametrize("reject_all", [True, False])
def test_rejected_fast_images_cannot_unlock_protected_channel(
        capacity, clock, settings, repository, monkeypatch, reject_all):
    cap = capacity()
    channel = cap.channels["image"]
    channel.target = 2
    channel.protecting = True
    sample(cap, clock, ticks=3)
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    vector = retrieval.checked_vector([1, 0, 0])

    def send(settings, png, **kwargs):
        embedding_client._ADMISSION.get()()
        if reject_all or png.startswith(b"0"):
            raise embedding_client.EmbeddingHTTPError(422)
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_image", send)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(6):
        index.advance(lambda: True)
        if index.retry:
            break
    assert cap.active == 0 and cap.submitted == 2
    assert cap.succeeded == index.progress["imageDone"] == (0 if reject_all else 1)
    assert len(index.pending) == 2 - cap.succeeded and index.retry
    assert channel.protecting and channel.target == 2 and channel.completed == 0


@pytest.mark.parametrize("mode", ["success", "rejected", "pressure"])
def test_managed_image_array_uses_one_grant_and_preserves_cursor(
        capacity, clock, settings, repository, monkeypatch, mode):
    from dataclasses import replace

    cap = capacity()
    sample(cap, clock, ticks=3)
    cap.channels["image"].target = 2
    _publish(repository, b"unused")
    index = _worker(repository, settings, [], parallelism=cap)
    index.settings = replace(index.settings, parallel=8)
    vector = retrieval.checked_vector([1, 0, 0])
    arrays, singles = [], []

    def batch(settings, images, **kwargs):
        arrays.append(images)
        if len(arrays) == 1 and mode == "pressure":
            cap.gate.limit = 0
        embedding_client._ADMISSION.get()()
        assert cap.active == cap.submitted == 2
        if mode == "rejected":
            raise embedding_client.EmbeddingHTTPError(422)
        return [vector] * len(images)

    def single(settings, png, **kwargs):
        embedding_client._ADMISSION.get()()
        singles.append(png)
        return vector

    monkeypatch.setattr(embedding_client, "request_embeddings", lambda _, prompts, **kw: [vector] * len(prompts))
    monkeypatch.setattr(embedding_client, "request_images", batch)
    monkeypatch.setattr(embedding_client, "request_image", single)
    monkeypatch.setattr(knowledge_embeddings, "_view", lambda repo, revision, item, *a: item["id"].encode())
    for _ in range(6):
        index.advance(lambda: True)
        if arrays:
            break
    assert len(arrays) == 1 and not singles and not cap.active
    if mode != "success":
        assert not index.progress["imageDone"] and len(index.pending) == 2 and not cap.succeeded
        cap.gate.limit = 6
        index.advance(lambda: True)
    assert index.progress["imageDone"] == 2 and not index.pending
    if mode == "rejected":
        assert len(arrays) == 1 and sorted(singles) == sorted(arrays[0])
    elif mode == "pressure":
        assert arrays[0] == arrays[1] and not singles


@pytest.mark.parametrize("interrupt", [None, "burst", "gap"])
def test_partition_credit_requires_two_active_samples_and_does_not_survive_release(capacity, clock, interrupt):
    cap = capacity()
    text, image = cap.channels["text"], cap.channels["image"]
    for channel in (text, image):
        channel.cost.observe(1, [], 0, 5)
    cap.gate.activity = 0

    def observe(free, step=250_000_000):
        clock.return_value += step
        usage = policy.resources.WorkerUsage((), 1024, 3)
        cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 14, usage, worker_cores=3,
                                            pool_cores=7, pool_free=free))

    observe(7)
    with cap.wave(1), cap.request(1):
        embedding_client._ADMISSION.get()()
        observe(2)
        assert cap._safe(text, cap.latest) == 0
        if interrupt == "burst":
            cap.gate.activity += 1
        observe(2, 1_100_000_000 if interrupt == "gap" else 250_000_000)
        assert cap._safe(text, cap.latest) == (1 if interrupt is None else 0)
        assert cap._safe(image, cap.latest) == 0
    assert not cap() and not cap(image=True)
    if interrupt:
        assert not text.measured


def test_late_image_sender_cannot_add_active_lane_to_full_batch_cpu_room(capacity, clock):
    cap = capacity()
    images = cap.channels["image"]
    images.target = 2
    images.cost.observe(1, [], 0, 5)

    def observe(free, charged):
        clock.return_value += 250_000_000
        usage = policy.resources.WorkerUsage((), 1024, 3)
        cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 17, usage, worker_cores=charged,
                                            pool_cores=7, pool_free=free))

    observe(7, 0)
    assert cap(image=True) == 2
    with cap.wave(2), cap.request(1):
        embedding_client._ADMISSION.get()()
        observe(2, 3)
        observe(2, 3)
        assert cap.measurement.pool_accounted == 3 and cap._safe(images, cap.latest) == 1
        with pytest.raises(policy.Deferred), cap.request(1):
            embedding_client._ADMISSION.get()()
        assert cap.active == cap.submitted == 1
    assert not cap.active and cap.succeeded == 1
    observe(7, 0)
    assert cap(image=True)
    complete(cap, 1)


def test_short_prefills_do_not_erase_idle_samples_or_grant_cross_batch_credit(capacity, clock):
    cap = capacity()
    text = cap.channels["text"]
    text.cost.observe(1, [], 0, 4)

    def tick(free, charged=0):
        clock.return_value += 250_000_000
        cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 17, worker_cores=charged,
                                            pool_cores=7, pool_free=free))

    tick(7)
    for stable in (1, 2):
        clock.return_value += 10_000_000
        complete(cap, 1)
        tick(2, 3)
        assert not cap() and text.target == 1 and text.stable == stable
        tick(7)
    assert cap() == 2
    clock.return_value += 10_000_000
    complete(cap, 2)
    tick(2, 3)
    assert not cap() and text.target == 2
    tick(2)
    assert not cap() and text.target == 1


def test_confirmed_background_cpu_does_not_block_successive_batches(capacity, clock):
    cap = capacity()
    channel = cap.channels["text"]
    channel.cost.observe(1, [], 0, 11)
    sample(cap, clock, ticks=3)

    def busy():
        clock.return_value += 250_000_000
        usage = policy.resources.WorkerUsage((), 1024 << 20, 12)
        cap.refresh(policy.resources.Sample(clock(), (), 32 << 30, 24, 7, usage, worker_cores=10))

    with cap.wave(1), cap.request(1):
        embedding_client._ADMISSION.get()()
        busy()
    assert cap() == 2
    cap.gate.foreground = 1
    assert cap() == 0
    cap.gate.foreground = 0
    busy()
    assert cap() == 0  # No background grant in the new sampling window.
