"""Resource telemetry must reuse usage probes and never influence their accounting."""
from asyncio import Event
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import analytics_sampler, resource_models
from vastarmorai_service_manager.supervisor import Supervisor


def test_resource_report_attaches_only_current_scheduling_without_changing_history():
    main = {"parallelBudget": 0, "parallelForeground": 6, "parallelForegroundWaiting": 1, "parallelActive": 2,
            "parallelTarget": 0, "parallelLimit": 6, "parallelReasonCode": "foreground_pressure",
            "parallelReason": "前台需求增加", "candidates": 9, "compatible": 4, "preparedWidth": 6,
            "width": 4, "waiting": 5, "parallelSubmitted": 1}
    embedding = {"parallelBudget": 6, "parallelForeground": 0, "parallelForegroundWaiting": 0,
                 "parallelBatch": 5, "parallelActive": 0}
    joint = {"mode": "rotation", "vision": 2, "embedding": 0, "reason": "resource"}
    sync = SimpleNamespace(
        vision=SimpleNamespace(scheduling=lambda: ("same", {**main, "requests": ["private"]})),
        embedding=SimpleNamespace(snapshot=lambda: {
            "embeddingModel": "same", "embeddingProgress": {**embedding, "query": "private", "width": 99},
            "jointProgress": {**joint, "revision": "private"},
            "_indexedRevision": "private",
        }),
    )
    supervisor = SimpleNamespace(
        resources=SimpleNamespace(snapshot=lambda cursor: {"samples": [], "cursor": cursor, "stale": False}),
        materials_sync=sync,
    )
    # Cursor polls may contain no new model samples while the scheduler is still changing.
    assert Supervisor.resource_snapshot(supervisor, "current") == {
        "samples": [], "cursor": "current", "stale": False,
        "scheduling": {"main:same": main, "embedding:same": embedding}, "jointProgress": joint,
    }
    sync.vision = None
    assert Supervisor.resource_snapshot(supervisor)["scheduling"] == {"embedding:same": embedding}
    sync.embedding.snapshot = lambda: {"embeddingModel": ""}
    assert not {"scheduling", "jointProgress"}.intersection(Supervisor.resource_snapshot(supervisor))
    supervisor.resources.snapshot = lambda _: {"stale": True}
    sync.vision = object()
    assert Supervisor.resource_snapshot(supervisor) == {"stale": True}


def test_resource_report_distinguishes_same_name_models_by_source():
    common = {"name": "same", "status": "loaded", "at": 12}
    main = {**common, "generation": "a", "promptTps": 12}
    embedding = {**common, "generation": "embedding-1", "slots": 4}
    supervisor = SimpleNamespace(
        sampler=SimpleNamespace(resource_models=lambda: [main]),
        materials_sync=SimpleNamespace(embedding=SimpleNamespace(resource_model=lambda: embedding)),
    )
    assert Supervisor._resource_models(supervisor) == [
        {**main, "role": "main"}, {**embedding, "role": "embedding"},
    ]
    supervisor.materials_sync = None
    assert Supervisor._resource_models(supervisor) == [{**main, "role": "main"}]
    assert "role" not in main and "role" not in embedding


def model(name, status="loaded", port=9001):
    return {
        "id": name, "aliases": ["alias"], "context_length": 65536, "meta": {"n_ctx": 32768},
        "status": {"value": status, "args": ["llama-server", "--port", str(port),
                                             "--ctx-size", "262144", "--parallel", "2",
                                             "--model", "/private/model.gguf", "--api-key", "secret"]},
    }


class Router:
    def __init__(self, monkeypatch):
        self.samples = []
        self.calls = []
        self.models = [model("owner/model")]
        self.listeners = {9000: (101, 1.0), 9001: (202, 2.0)}
        self.prompt = 10
        self.output = 20
        self.gauges = ""
        self.clock = 100
        self.epoch = 1_800_000_000.0
        self.after_read = None
        self.error = False
        self.reader = analytics_sampler.UsageSampler(
            self, "http://127.0.0.1:9000", {"pid": 101, "createTime": 1.0, "executablePath": "private"},
            "internal-run",
        )
        monkeypatch.setattr(analytics_sampler, "_listeners", lambda _: self.listeners.copy())
        monkeypatch.setattr(analytics_sampler, "time", SimpleNamespace(time=lambda: self.epoch))
        monkeypatch.setattr(resource_models, "monotonic", lambda: self.clock)
        monkeypatch.setattr(resource_models, "time", lambda: self.epoch)

    def submit(self, sample):
        self.samples.append(sample)

    def respond(self, request):
        self.calls.append((request.url.path, dict(request.url.params)))
        if self.error:
            return httpx.Response(503)
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": self.models})
        assert request.url.path == "/metrics" and request.url.params["autoload"] == "false"
        if self.after_read:
            self.after_read()
        return httpx.Response(200, text=f"llamacpp:prompt_tokens_total {self.prompt}\n"
                                        "llamacpp:prompt_tokens_cached_total 75\n"
                                        f"llamacpp:tokens_predicted_total {self.output}\n{self.gauges}")

    async def sample(self, elapsed=5):
        self.clock += elapsed
        self.epoch += elapsed
        async with httpx.AsyncClient(base_url=self.reader.url, transport=httpx.MockTransport(self.respond)) as client:
            await self.reader._sample(client)
        return self.reader.resource_models()


@pytest.fixture
def router(monkeypatch):
    return Router(monkeypatch)


async def test_two_verified_reads_native_and_settled_rates_are_distinct(router):
    router.gauges = (
        "llamacpp:prompt_tokens_seconds 360.50\nllamacpp:predicted_tokens_seconds 42\n"
        "llamacpp:requests_processing 1\nllamacpp:requests_deferred 0\nllamacpp:n_tokens_max 1000\n"
    )
    first, = await router.sample()
    assert first == {
        "name": "owner/model", "at": router.epoch, "generation": first["generation"], "status": "loaded",
        "statusAt": router.epoch, "slotsAt": None,
        "active": 1, "queued": 0, "context": 262144, "slots": 2, "used": None, "highWater": 1000,
        "promptTps": None, "generationTps": None, "nativePromptTps": 360.5, "nativeGenerationTps": 42,
    }
    assert 1 <= len(first["generation"]) <= 16
    assert router.samples[-1].workers["owner/model"].generation == "internal-run:202:2.0"
    assert router.samples[-1].workers["owner/model"].counts == (10, 75, 20)
    router.prompt, router.output = 30, 22
    router.epoch += 200  # wall-clock corrections never enter a rate
    second, = await router.sample(4)
    assert second == {**first, "at": router.epoch, "statusAt": router.epoch, "promptTps": 5, "generationTps": .5}
    second["active"] = 123
    assert router.reader.resource_models()[0]["active"] == 1
    assert router.calls == [("/models", {}), ("/metrics", {"model": "owner/model", "autoload": "false"}),
                            ("/models", {})] * 2
    idle, = await router.sample()
    assert idle["promptTps"] == idle["generationTps"] == 0


async def test_cached_metrics_never_appear_live_and_no_foreign_probes(router):
    router.models = [model("idle", "sleeping"), model("starting", "loading"), model("cold", "unloaded"),
                     model("foreign", port=9009), model("/private/model.gguf", "loading"),
                     model("C:\\private\\model.gguf", "unloaded"), model("private/model.gguf", "unloaded")]
    router.gauges = "llamacpp:requests_processing 7\nllamacpp:predicted_tokens_seconds 12"
    views = await router.sample()
    assert [(row["name"], row["status"]) for row in views] == [
        ("idle", "sleeping"), ("starting", "loading"), ("cold", "unloaded"), ("foreign", "unavailable"),
    ]
    assert all(row["active"] is None and row["nativeGenerationTps"] is None for row in views)
    assert router.calls == [("/models", {}), ("/metrics", {"model": "idle", "autoload": "false"}), ("/models", {})]
    assert router.samples[-1].workers["idle"].counts == (10, 75, 20)
    router.models = [model("idle", "sleeping")]
    router.after_read = lambda: router.models[0]["status"].update(value="loaded")
    transition, = await router.sample()
    assert transition["nativeGenerationTps"] is None
    awake, = await router.sample()
    assert awake["nativeGenerationTps"] == 12 and awake["generationTps"] is None


async def test_only_the_verified_router_and_its_distinct_worker_can_supply_telemetry(router):
    router.gauges = "llamacpp:requests_processing 2"
    router.listeners[9001] = router.listeners[9000]
    view, = await router.sample()
    assert view["status"] == "unavailable" and view["active"] is None
    router.listeners[9000] = (303, 3.0)
    assert await router.sample() == []


async def test_sse_sleep_cycle_during_read_drops_cached_gauges_without_splitting_usage(router):
    router.reader.wakeup = Event()
    router.gauges = "llamacpp:requests_processing 2"
    first, = await router.sample()

    def sleep_and_wake():
        for status in ("sleeping", "loaded"):
            router.reader._model_event({"event": "status_change", "model": "owner/model",
                                        "data": {"status": status}})

    router.after_read = sleep_and_wake
    changed, = await router.sample()
    assert changed["active"] is None and changed["generationTps"] is None
    assert not router.samples[-1].gaps and router.samples[-1].workers["owner/model"].counts == (10, 75, 20)
    router.after_read = None
    recovered, = await router.sample()
    assert recovered["active"] == 2 and recovered["generation"] != first["generation"]
    sleep_and_wake()
    next_row, = await router.sample()
    assert next_row["generation"] != recovered["generation"] and next_row["promptTps"] is None


@pytest.mark.parametrize("event", ["restart", "rollback", "gap", "missed", "same_tick", "reassigned"])
async def test_series_breaks_at_discontinuities(router, event):
    old, = await router.sample()
    if event == "restart":
        router.listeners[9001] = (202, 42.0)
    if event == "rollback":
        router.output -= 1
    if event == "gap":
        router.reader.gaps.add("")
    if event == "reassigned":
        router.after_read = lambda: router.listeners.update({9001: (303, 3.0)})
    current, = await router.sample({"missed": 10, "same_tick": 0}.get(event, 5))
    assert current["promptTps"] is None and current["generationTps"] is None
    assert current["generation"] != old["generation"]
    if event == "reassigned":
        assert current["status"] == "unavailable" and not router.samples[-1].workers


async def test_timeout_and_staleness_do_not_reuse_the_last_good_reading(router):
    router.gauges = "llamacpp:requests_processing 0"
    good, = await router.sample()
    router.clock += 15
    assert router.reader.resource_models()[0]["active"] == 0
    router.clock += .01
    stale, = router.reader.resource_models()
    assert stale["status"] == "unavailable" and stale["active"] is None and stale["at"] == good["at"]
    router.error = True
    down, = await router.sample()
    assert down == stale
    router.error = False
    recovered, = await router.sample()
    assert recovered["status"] == "loaded" and recovered["promptTps"] is None
    router.models.clear()
    assert await router.sample() == []


async def test_per_field_degradation_and_legacy_rounding(router):
    router.models[0]["status"]["args"] = ["--port", "9001", "-c", "0", "-np", "-1"]
    router.prompt = "1.23457e+06"
    router.gauges = (
        "llamacpp:requests_processing 0\nllamacpp:requests_processing 2\nllamacpp:requests_deferred 2.5\n"
        "llamacpp:n_tokens_max -4\nllamacpp:prompt_tokens_seconds inf\nllamacpp:predicted_tokens_seconds 12.25\n"
    )
    await router.sample()
    router.output += 15
    view, = await router.sample()
    assert all(view[field] is None for field in (
        "promptTps", "nativePromptTps", "active", "queued", "context", "slots", "used", "highWater",
    ))
    assert view["generationTps"] == 3 and view["nativeGenerationTps"] == 12.25
    assert router.samples[-1].workers["owner/model"].rounding == (10, 0, 0)


async def test_slot_estimate_is_scoped_to_matching_generation_and_expires_independently(router):
    await router.sample()
    rows = {
        0: {"is_processing": True, "n_prompt_tokens": 300, "n_prompt_tokens_processed": 110,
            "n_prompt_tokens_cache": 140, "next_token": [{"n_decoded": 30}]},
        1: {"is_processing": True, "n_prompt_tokens": 5, "n_prompt_tokens_processed": 5,
            "next_token": [{"n_decoded": 7}]},
    }
    reader = router.reader
    worker = (9001, 202, 2.0)
    reader.observe_slots("owner/model", worker, {0: {}})
    reader.observe_slots("owner/model", (9001, 202, 1.0), rows)
    assert reader.resource_models()[0]["used"] is None
    reader.observe_slots("owner/model", worker, rows)
    observed = router.epoch
    rows[0]["n_prompt_tokens"] = 9999
    for _ in range(3):
        view, = await router.sample()
        assert view["used"] == 312 and view["slotsAt"] == observed
    router.clock += .1
    view, = reader.resource_models()
    assert view["used"] is None and view["slotsAt"] == observed
    reader.observe_slots("owner/model", worker, rows)
    router.listeners[9001] = (303, 3.0)
    restarted, = await router.sample()
    assert restarted["used"] is restarted["slotsAt"] is None


async def test_slot_updates_and_status_confirmation_do_not_renew_throughput(router, monkeypatch):
    reader = router.reader
    models = reader._models

    async def delayed_confirmation(client):
        if router.calls and router.calls[-1][0] == "/metrics":
            router.epoch += .25
            router.clock += .25
        return await models(client)

    monkeypatch.setattr(reader, "_models", delayed_confirmation)
    router.gauges = "llamacpp:requests_processing 1"
    original, = await router.sample()
    assert original["active"] == 1
    assert original["statusAt"] == original["at"] + .25
    for count in (0, 9, 9):
        router.epoch += .125
        router.clock += .125
        reader.observe_slots("owner/model", (9001, 202, 2.0), {
            0: {"n_prompt_tokens": count}, 1: {"n_prompt_tokens": 0},
        })
        assert reader.resource_models() == [{**original, "slotsAt": router.epoch, "used": count}]
    router.clock += 14.5
    current, = reader.resource_models()
    assert current["active"] is None and current["status"] == "loaded" and current["used"] == 9
    router.clock += .25
    expired, = reader.resource_models()
    assert expired["status"] == "unavailable" and expired["used"] is None
    assert len(router.calls) == 3


async def test_slot_totals_distinguish_unknown_idle_cache_from_explicit_zero(router):
    await router.sample()
    reader = router.reader
    worker = (9001, 202, 2.0)
    unknown = {"is_processing": False}
    idle = {**unknown, "n_prompt_tokens": 0}
    for rows, expected in (([unknown, unknown], None), ([idle, unknown], None), ([idle, idle], 0),
                           ([idle, {**idle, "n_prompt_tokens": 12}], 12)):
        reader.observe_slots("owner/model", worker, dict(enumerate(rows)))
        assert reader.resource_models()[0]["used"] == expected


async def test_broken_optional_telemetry_never_aborts_usage_or_admission(router, monkeypatch):
    def broken(*_):
        raise RuntimeError("optional telemetry failed")

    monkeypatch.setattr(resource_models, "_gauges", broken)
    monkeypatch.setattr(resource_models, "slot_usage", broken)
    assert await router.sample() == []
    router.reader.observe_slots("owner/model", (9001, 202, 2.0), {0: {"is_processing": False}})
    assert router.samples[-1].workers["owner/model"].counts == (10, 75, 20)
    assert not router.reader.reopen


async def test_inflight_tokens_are_visible_before_metrics_settle(router, monkeypatch):
    """A busy slot reports a live buffer alongside seven unused slots with no task fields."""
    reader = router.reader
    router.models[0]["status"]["args"].extend(["--sleep-idle-seconds", "-1"])
    router.models[0]["status"]["args"][6] = "8"
    reader.live.configure(500)
    reader._allow_live = True
    reader._streaming = True
    monkeypatch.setattr(reader, "_restriction", lambda *_: None)
    monkeypatch.setattr(reader.live, "alive", lambda *_: True)
    await router.sample()
    rows = [{"id": number, "is_processing": False} for number in range(8)]
    rows[4].update(is_processing=True, id_task=2156, n_prompt_tokens_processed=1653,
                   n_prompt_tokens_cache=42, params={"generation_prompt": "private"})
    stream = reader.live._streams["owner/model"]
    for value in (644, 659):
        rows[4].update(n_prompt_tokens=1695 + value, next_token=[{"n_decoded": value}])
        router.clock += .5
        router.epoch += .5
        reader.live._publish(stream, rows, router.epoch, router.clock, router.clock + 1)
    with reader.live.publication(reader.resource_models()) as models:
        current, = models
        assert current["liveUsed"] == 2354 and current["liveActive"] == 1
        assert current["liveGenerationTps"] == 30 and current["livePromptTps"] == 0
        assert current["generationTps"] is None and current["used"] is None
        assert "private" not in str(current) and "id_task" not in current
    assert len(router.samples) == 1
    assert router.samples[0].workers["owner/model"].counts == (10, 75, 20)


@pytest.mark.parametrize("parallel", [[], ["-np", "-1"], ["--parallel=2", "-np", "4"]])
async def test_passive_slot_count_cannot_authorize_polling(router, monkeypatch, parallel):
    reader = router.reader
    reader.live.configure(500)
    reader._allow_live = reader._streaming = True
    args = router.models[0]["status"]["args"]
    index = args.index("--parallel")
    args[index:index + 2] = parallel
    args.extend(["--sleep-idle-seconds", "-1"])
    monkeypatch.setattr(reader, "_restriction", lambda *_: None)
    await router.sample()
    reader.observe_slots("owner/model", (9001, 202, 2.0), {
        i: {"is_processing": False, "n_prompt_tokens": 12} for i in range(2)
    })
    rows = await router.sample()
    with reader.live.publication(rows):
        assert rows[0]["slots"] == 2 and rows[0]["used"] == 24
        assert not reader.live._streams and rows[0]["liveStatus"] == "unverified"


async def test_live_worker_restriction_survives_reconciliation_and_reconnect(router, monkeypatch):
    reader = router.reader
    reader.live.configure(500)
    reader._allow_live = reader._streaming = True
    router.models[0]["status"]["args"].extend(["--sleep-idle-seconds", "-1"])
    seen = []

    def inspect(worker):
        seen.append(worker)
        # A config file found on the first check is later removed.
        return "unverified" if len(seen) == 1 else None

    monkeypatch.setattr(reader, "_restriction", inspect)
    for _ in range(2):
        rows = await router.sample()
        with reader.live.publication(rows):
            assert rows[0]["liveStatus"] == "unverified" and not reader.live._streams
        reader.live.revoke()
    assert len(seen) == 1
    router.listeners[9001] = (202, 3.0)
    rows = await router.sample()
    with reader.live.publication(rows):
        assert len(seen) == 2 and rows[0]["liveStatus"] == "waiting"
    assert len(reader.live._streams) == 1


async def test_launch_denial_cannot_be_reversed_by_deleting_implicit_config(router, monkeypatch):
    from vastarmorai_service_manager import resource_capability

    monkeypatch.setattr(resource_capability, "external_config", lambda _: True)
    reader = router.reader
    reader._allow_live = resource_capability.allow_at_launch({})
    reader.live.configure(500)
    reader._streaming = True
    router.models[0]["status"]["args"].extend(["--sleep-idle-seconds", "-1"])
    monkeypatch.setattr(resource_capability, "external_config", lambda _: False)
    monkeypatch.setattr(reader, "_restriction", lambda *_: None)
    for _ in range(2):
        await router.sample()
        assert not reader.live._streams
    assert len(router.samples) == 2 and not reader.reopen


async def test_stalled_check_does_not_exhaust_accounting_executor(router, monkeypatch):
    import threading

    reader = router.reader
    reader.live.configure(500)
    reader._allow_live = reader._streaming = True
    router.models[0]["status"]["args"].extend(["--sleep-idle-seconds", "-1"])
    release, done = threading.Event(), threading.Event()
    calls = []

    def slow(worker):
        calls.append(threading.current_thread().name)
        release.wait(5)
        done.set()
        return None

    monkeypatch.setattr(reader, "_restriction", slow)
    try:
        for _ in range(3):
            await router.sample()
        assert calls == ["resource-capability"] and not reader.live._streams
        assert len(router.samples) == 3 and not reader.reopen
    finally:
        release.set()
        assert done.wait(2)


@pytest.fixture
def encoder(router, monkeypatch):
    """The private model shares its ID with chat, but never a worker or counter."""
    from vastarmorai_mcp_materials import embedding_client

    reader = router.reader
    state = SimpleNamespace(generation="private1", pid=303, prompt=0, active=0, queued=1, fail=False)
    options = SimpleNamespace(model="owner/model", pid=302)
    runtime = SimpleNamespace(
        resource_target=lambda: (state.generation, options, (9003, state.pid, 3.0)),
        resource_model=lambda: dict(name=options.model, status="loaded", generation=state.generation,
                                    at=router.epoch, statusAt=router.epoch, slots=2, context=32768),
    )
    reader._embedding = lambda: runtime
    reader.live.configure(100)
    monkeypatch.setattr(analytics_sampler.EmbeddingTarget, "alive", lambda self: self.current())
    monkeypatch.setattr(reader, "_restriction", lambda worker, private: None)

    def metrics(settings):
        assert settings is options
        if state.fail:
            raise TimeoutError
        return (f"llamacpp:prompt_tokens_total {state.prompt}\nllamacpp:requests_processing {state.active}\n"
                f"llamacpp:predicted_tokens_seconds 1000\nllamacpp:requests_deferred {state.queued}\n"
                "llamacpp:n_tokens_max 80\n"
                "unrelated:counter secret\n")

    monkeypatch.setattr(embedding_client, "request_metrics", metrics)

    def snapshot():
        row = {**runtime.resource_model(), "role": "embedding"}
        with reader.live.publication([row]):
            assert "secret" not in str(row)
            return row

    async def sample(seconds=5):
        router.clock += seconds
        router.epoch += seconds
        await reader._sample_embedding()
        return snapshot()

    state.sample = sample
    state.snapshot = snapshot
    return state


async def test_encoder_short_requests_need_no_busy_slot_and_never_enter_chat_totals(router, encoder):
    first = await encoder.sample()
    assert first["promptTps"] is None and first["liveStatus"] == "waiting"
    encoder.prompt = 150
    second = await encoder.sample(3)
    assert second["promptTps"] == 50 and second["active"] == 0
    assert second["queued"] == 1 and second["highWater"] == 80
    assert "nativeGenerationTps" not in second and "generationTps" not in second
    assert not router.samples
    await router.sample()
    assert router.samples[-1].workers["owner/model"].counts == (10, 75, 20)
    assert encoder.snapshot()["promptTps"] == 50
    router.reader.live.revoke()
    assert encoder.snapshot()["promptTps"] == 50


async def test_encoder_discontinuities_and_metrics_failure_do_not_erase_independent_slots(router, encoder):
    await encoder.sample()
    encoder.prompt = 42
    assert (await encoder.sample())["promptTps"] == pytest.approx(8.4)
    assert (await encoder.sample())["promptTps"] is None
    encoder.queued = 0
    assert (await encoder.sample())["promptTps"] == 0
    encoder.active = 1
    assert (await encoder.sample())["promptTps"] is None
    encoder.prompt = 0
    assert (await encoder.sample())["promptTps"] is None
    encoder.prompt = "1.23e6"
    assert (await encoder.sample())["promptTps"] is None
    encoder.prompt = 2020202
    assert (await encoder.sample())["promptTps"] is None
    encoder.prompt += 30
    assert (await encoder.sample(9))["promptTps"] is None
    observer = router.reader.live
    stream = observer._streams[None]
    encoder.fail = True
    observer._publish(stream, [{"id": i, "is_processing": False} for i in range(2)],
                      router.epoch, router.clock, router.clock + 1)
    failed = await encoder.sample(.1)
    assert failed["at"] is None and failed["liveUsed"] == failed["liveActive"] == 0
    assert failed["status"] == "loaded" and failed["liveStatus"] == "live"
    encoder.fail = False
    assert (await encoder.sample())["promptTps"] is None
    encoder.prompt += 130
    assert (await encoder.sample())["promptTps"] == 26
    router.clock += 16
    assert encoder.snapshot()["liveStatus"] == "unverified" and encoder.snapshot()["at"] is None


async def test_main_revoke_preserves_private_stream_and_old_replies_are_fenced(router, encoder):
    await encoder.sample()
    live = router.reader.live
    live.reconcile({"owner/model": analytics_sampler.Target((9000, 12, 1.5), "main", 1, None)}, router.clock)
    stream = live._streams[None]
    assert stream.interval == live._streams["owner/model"].interval == 200
    active = [{"id": i, "is_processing": True, "id_task": 100 + i, "n_prompt_tokens": 80 + i,
               "n_prompt_tokens_processed": 40 + i, "prompt": "secret"} for i in range(2)]
    live._publish(stream, active, router.epoch, router.clock, router.clock + 1)
    for row in active:
        row["n_prompt_tokens_processed"] += 1
    live._publish(stream, active, router.epoch + .5, router.clock + .5, router.clock + 1)
    current = encoder.snapshot()
    assert current["liveUsed"] == 161 and current["context"] == 32768
    assert current["liveStatus"] == "live" and current["liveActive"] == 2 and current["livePromptTps"] == 4
    assert not any("Generation" in key for key in current)
    live.revoke()
    assert encoder.snapshot()["liveUsed"] == 161
    previous = live._streams[None]
    encoder.generation, encoder.pid = "private2", 304
    assert encoder.snapshot()["liveStatus"] == "unverified"
    encoder.prompt = 100
    assert (await encoder.sample())["promptTps"] is None
    live.metrics(previous.target, "", 777, router.epoch, router.clock)
    with pytest.raises(TimeoutError):
        live._publish(previous, active, router.epoch, router.clock, router.clock + 1)
    assert encoder.snapshot()["liveStatus"] == "waiting"
    encoder.prompt += 20
    assert (await encoder.sample())["promptTps"] == 4


async def test_private_socket_dates_first_body_and_denial_is_scoped_to_worker(router, encoder, monkeypatch):
    from vastarmorai_mcp_materials import embedding_client

    row = await encoder.sample()
    observer = router.reader.live
    stream = observer._streams[None]
    stream.last_start = router.clock

    def slots(settings, *, timeout):
        assert 0 < timeout <= 1 and settings.model == row["name"]
        assert embedding_client._REQUEST_OBSERVER.get() is None
        callback = embedding_client._MONITOR.get()
        callback("body")
        router.epoch += .1
        return [{"id": i, "is_processing": False} for i in range(2)]

    monkeypatch.setattr(embedding_client, "request_slots", slots)
    await observer._poll(None, stream)
    assert encoder.snapshot()["liveAt"] == row["at"] < router.epoch

    def denied(*args, **kwargs):
        raise embedding_client.EmbeddingHTTPError(401)

    monkeypatch.setattr(embedding_client, "request_slots", denied)
    await observer._poll(None, stream)
    assert encoder.snapshot()["liveStatus"] == "disabled"
    assert (await encoder.sample())["liveStatus"] == "disabled"
    assert None not in observer._streams
    encoder.generation, encoder.pid = "next", 304
    assert (await encoder.sample())["liveStatus"] == "waiting"
