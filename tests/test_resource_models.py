"""Resource telemetry must reuse usage probes and never influence their accounting."""
from asyncio import Event
from types import SimpleNamespace

import httpx
import pytest

from vastarmorai_service_manager import analytics_sampler, resource_models
from vastarmorai_service_manager.supervisor import Supervisor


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
