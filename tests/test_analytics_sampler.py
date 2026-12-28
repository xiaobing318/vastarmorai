import asyncio
import json
import os
import socket
import sqlite3
import sys
import threading
from contextlib import closing
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest

from vastarmorai_service_manager import analytics_sampler as sampler
from vastarmorai_service_manager.processes import identity


class CapturingStore:
    def __init__(self):
        self.samples = []

    def submit(self, sample):
        self.samples.append(sample)


@pytest.mark.parametrize("port", [80, 31812])
async def test_metrics_authorization_resolves_only_default_http_port(port):
    root = f"http://127.0.0.1:{port}"
    reader = sampler.UsageSampler(CapturingStore(), root, identity(os.getpid()), "sample-run")
    reader._bearer = b"local"
    request = httpx.Request("GET", root + "/models")
    await reader._authorize(request)
    assert request.headers["Authorization"] == "Bearer local"
    for foreign in (root.replace("http:", "https:"), "http://127.0.0.1:0", "http://127.0.0.1:31813"):
        unexpected = httpx.Request("GET", foreign + "/models")
        with pytest.raises(ValueError):
            await reader._authorize(unexpected)
        assert "Authorization" not in unexpected.headers


def test_native_counter_format_preserves_exclusive_buckets():
    assert sampler._counts(
        "# TYPE llamacpp:prompt_tokens_total counter\n"
        "llamacpp:prompt_tokens_total 60\nllamacpp:prompt_tokens_cached_total 40\n"
        "llamacpp:tokens_predicted_total 20\nllamacpp:spec_decode_num_draft_tokens_total 900"
    ) == ((60, 40, 20), (0, 0, 0))
    assert sampler._counts("llamacpp:prompt_tokens_total 1.23457e+06\n"
                           "llamacpp:tokens_predicted_total 0") == ((1_234_565, None, 0), (10, 0, 0))
    assert sampler._counts("llamacpp:prompt_tokens_total 1e+07\n"
                           "llamacpp:tokens_predicted_total 0") == ((9_999_995, None, 0), (55, 0, 0))
    previous, _ = sampler._counts("llamacpp:prompt_tokens_total 9.99999e+06\nllamacpp:tokens_predicted_total 0")
    assert previous[0] < 9_999_995
    for invalid in ("-1", "NaN", "1.5", "INF", "1e99"):
        with pytest.raises(ValueError):
            sampler._counts(f"llamacpp:prompt_tokens_total {invalid}\nllamacpp:tokens_predicted_total 0")


def test_only_owned_listeners_are_used():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        record = identity(os.getpid())
        assert sampler._listeners(record)[listener.getsockname()[1]] == (os.getpid(), record["createTime"])
        with pytest.raises(ValueError):
            sampler._listeners({**record, "createTime": record["createTime"] - 60})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs per-process connections")
def test_owned_root_socket_checks_both_endpoints_without_walking_other_processes(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as listener, \
            socket.create_connection(listener.getsockname()) as sender, listener.accept()[0] as receiver:
        record = identity(os.getpid())
        local, remote = sender.getsockname(), receiver.getsockname()
        monkeypatch.setattr(sampler.psutil, "net_connections", lambda **kw: pytest.fail("host-wide enumeration"))
        assert sampler._owned_connection(record, local, remote)
        assert not sampler._owned_connection({**record, "createTime": 0}, local, remote)
        monkeypatch.setattr(sampler.psutil, "net_connections", lambda **kw: [])
        wrong = ("127.0.0.1", 0)
        assert not sampler._owned_connection(record, wrong, remote)
        assert not sampler._owned_connection(record, local, wrong)
        receiver.close()
        assert not sampler._owned_connection(record, local, remote)


def model(name, state, port):
    return {"id": name, "aliases": ["alias"], "status": {
        "value": state, "args": ["llama-server", "--port", str(port)]}}


@pytest.mark.asyncio
async def test_owned_model_changes_and_foreign_port(monkeypatch):
    workers = {31812: (1, 20), 9011: (2, 40)}
    monkeypatch.setattr(sampler, "_listeners", lambda _: workers.copy())
    listing = [model("Smart X/H", "loaded", 9011), model("idle", "unloaded", 6033),
               model("foreign", "loaded", 8008)]
    calls = []

    async def respond(request):
        if request.url.path == "/metrics":
            calls.append(dict(request.url.params))
            return httpx.Response(200, text="llamacpp:prompt_tokens_total 40\nllamacpp:tokens_predicted_total 7")
        return httpx.Response(200, json={"data": listing})

    store = CapturingStore()
    reader = sampler.UsageSampler(store, "http://127.0.0.1:31812", identity(os.getpid()), "sample-run")
    async with httpx.AsyncClient(base_url=reader.url, transport=httpx.MockTransport(respond)) as client:
        await reader._sample(client)
        assert calls == [{"model": "Smart X/H", "autoload": "false"}]
        first = store.samples[-1]
        assert first.workers["Smart X/H"].counts == (40, None, 7)
        assert first.has_observation
        assert first.gaps == ("foreign",)
        workers[9011] = (22, 50)
        await reader._sample(client)
        second = store.samples[-1]
        assert second.workers["Smart X/H"].generation != first.workers["Smart X/H"].generation
        assert "Smart X/H" in second.gaps
        listing.clear()
        await reader._sample(client, final=True)
        assert store.samples[-1].final and "Smart X/H" in store.samples[-1].gaps


@pytest.mark.asyncio
async def test_reassignment_during_scrape_discards_snapshot(monkeypatch):
    ports = {31812: (1, 20), 9011: (2, 30)}
    monkeypatch.setattr(sampler, "_listeners", lambda _: ports.copy())
    data = [model("m", "loaded", 9011)]

    async def respond(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": data})
        ports[9011] = (3, 50)
        return httpx.Response(200, text="llamacpp:prompt_tokens_total 50\nllamacpp:tokens_predicted_total 7")

    store = CapturingStore()
    reader = sampler.UsageSampler(store, "http://127.0.0.1:31812", identity(os.getpid()), "sample-run")
    async with httpx.AsyncClient(base_url=reader.url, transport=httpx.MockTransport(respond)) as client:
        await reader._sample(client)
    assert store.samples[0].workers == {}
    assert store.samples[0].gaps == ("m",)
    assert store.samples[0].healthy and not store.samples[0].has_observation


@pytest.mark.asyncio
async def test_event_stream_flags_unobserved_short_lived_models(monkeypatch):
    monkeypatch.setattr(sampler, "_listeners", lambda _: {31812: (10, 20)})
    store = CapturingStore()
    reader = sampler.UsageSampler(store, "http://127.0.0.1:31812", identity(os.getpid()), "sample-run")
    reader.wakeup = asyncio.Event()
    reader._model_event({"event": "model_status", "model": "brief", "data": {"status": "loading"}})
    reader._model_event({"event": "status_change", "model": "brief", "data": {"status": "unloaded"}})
    assert reader.wakeup.is_set()
    async with httpx.AsyncClient(base_url=reader.url, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"data": []})
    )) as client:
        await reader._sample(client)
    assert store.samples[-1].gaps == ("brief",)
    assert not store.samples[-1].workers and not store.samples[-1].has_observation


@pytest.mark.asyncio
async def test_midnight_records_each_read_before_slow_revalidation(monkeypatch):
    midnight = datetime(2026, 12, 3, tzinfo=ZoneInfo("Asia/Singapore")).timestamp()
    clock = iter([midnight - 0.2, midnight - 0.1, midnight + 0.1, midnight + 0.2, midnight + 1.5])
    monkeypatch.setattr(sampler, "time", SimpleNamespace(time=lambda: next(clock)))
    monkeypatch.setattr(sampler, "_listeners", lambda _: {31812: (1, 0), 9011: (2, 0), 9012: (3, 0)})
    store = CapturingStore()
    reader = sampler.UsageSampler(store, "http://127.0.0.1:31812", identity(os.getpid()), "sample-run")

    def respond(request):
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": [model("a", "loaded", 9011), model("b", "loaded", 9012)]})
        return httpx.Response(200, text="llamacpp:prompt_tokens_total 7\nllamacpp:tokens_predicted_total 3")

    async with httpx.AsyncClient(base_url=reader.url, transport=httpx.MockTransport(respond)) as client:
        await reader._sample(client)
    sample = store.samples[-1]
    assert sample.workers["a"].read_until < midnight < sample.workers["b"].read_from
    assert sample.workers["a"].read_from <= sample.workers["a"].read_until
    assert sample.workers["b"].read_from <= sample.workers["b"].read_until < sample.when


@pytest.mark.parametrize("invalid_parent", [False, True])
def test_lazy_store_start_survives_unusable_database_then_recovers(tmp_path, monkeypatch, invalid_parent):
    failed, recovered = threading.Event(), threading.Event()
    path = tmp_path / "state" / "usage.sqlite3"
    if invalid_parent:
        obstacle = path.parent
    else:
        path.parent.mkdir()
        obstacle = path
    obstacle.write_bytes(b"this is not a sqlite database")
    monkeypatch.setattr(sampler, "_INTERVAL", 0.05)
    monkeypatch.setattr(sampler._LOG, "exception", lambda *_: failed.set())

    async def monitor(self):
        recovered.set()
        await asyncio.to_thread(self.stopping.wait)

    monkeypatch.setattr(sampler.UsageSampler, "_monitor", monitor)
    reader = sampler.UsageSampler.for_path(path, "http://127.0.0.1:31812", identity(os.getpid()), "run")
    assert reader.store is None
    try:
        reader.start()
        assert failed.wait(3) and not recovered.is_set()
        obstacle.unlink()
        assert recovered.wait(3)
        assert reader.store.report()["lifetimeTokens"] == 0
    finally:
        reader.stop()
    assert not reader.thread.is_alive()


def test_lost_store_schema_is_reinitialized_after_a_failed_sample(tmp_path, monkeypatch):
    from vastarmorai_service_manager.analytics import UsageStore

    lost, failed, recovered = threading.Event(), threading.Event(), threading.Event()
    path = tmp_path / "usage.sqlite3"
    submit = UsageStore.submit

    def replace_after_sample(store, sample):
        submit(store, sample)
        if not lost.is_set():
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP TABLE usage_config")
            lost.set()
        elif failed.is_set():
            recovered.set()

    async def no_models(self, client):
        return {}

    async def wait_for_events(self, client):
        await asyncio.Event().wait()

    monkeypatch.setattr(sampler, "_INTERVAL", 0.05)
    monkeypatch.setattr(sampler._LOG, "exception", lambda *_: failed.set())
    monkeypatch.setattr(UsageStore, "submit", replace_after_sample)
    monkeypatch.setattr(sampler, "_listeners", lambda _: {31812: (1, 0)})
    monkeypatch.setattr(sampler.UsageSampler, "_models", no_models)
    monkeypatch.setattr(sampler.UsageSampler, "_events", wait_for_events)
    reader = sampler.UsageSampler.for_path(path, "http://127.0.0.1:31812", identity(os.getpid()), "run")
    try:
        reader.start()
        assert lost.wait(3) and failed.wait(3) and recovered.wait(3)
        assert reader.store.report()["lifetimeTokens"] == 0
    finally:
        reader.stop()
    assert not reader.thread.is_alive()


@pytest.mark.parametrize("auth", [False, True])
def test_running_sampler_finishes_with_controlled_final_scrape(auth, monkeypatch):
    class Store(CapturingStore):
        zone = ZoneInfo("Asia/Singapore")

        def begin(self, **_):
            pass

        def submit(self, sample):
            super().submit(sample)
            if sample.workers:
                observed.set()

    observed = threading.Event()
    used_paths = set()
    with socket.socket() as worker:
        worker.bind(("127.0.0.1", 0))
        worker.listen()
        port = worker.getsockname()[1]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if auth and self.headers.get("Authorization") != "Bearer test-native-key":
                    self.send_error(401)
                    return
                used_paths.add(self.path.partition("?")[0])
                if self.path == "/models":
                    payload = json.dumps({"data": [model("active", "loaded", port)]}).encode()
                elif self.path.startswith("/metrics?"):
                    payload = b"llamacpp:prompt_tokens_total 60\nllamacpp:tokens_predicted_total 20\n"
                else:
                    payload = b""
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Type", "text/event-stream" if self.path == "/models/sse" else "text/plain")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            http_thread = threading.Thread(target=server.serve_forever, daemon=True)
            http_thread.start()
            store = Store()
            reader = sampler.UsageSampler(store, f"http://127.0.0.1:{server.server_port}",
                                          identity(os.getpid()), "real-loopback")
            if auth:
                reader._bearer = b"test-native-key"
                monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
            try:
                reader.start()
                assert observed.wait(8)
            finally:
                reader.stop()
                server.shutdown()
                http_thread.join()
            assert not reader.thread.is_alive()
            assert store.samples[-1].final and store.samples[-1].workers["active"].counts == (60, None, 20)
            assert used_paths == {"/models", "/models/sse", "/metrics"}


def test_native_key_selection_matches_child_arguments_and_working_directory(tmp_path, monkeypatch):
    record = identity(os.getpid())
    relative = "native-keys.txt"
    (tmp_path / relative).write_bytes(b"#ignored\n\nfrom-file\nsecond\n")
    monkeypatch.setenv("LLAMA_API_KEY", '"env,key",unused')
    monkeypatch.setenv("LLAMA_ARG_API_KEY_FILE", relative)
    read = sampler.UsageSampler.for_path(tmp_path / "db", "http://127.0.0.1:31812", record, "run",
                                         llama_args=["--api_key_file", relative], llama_cwd=tmp_path)
    assert read._bearer is None and read._llama_cwd == tmp_path
    assert sampler._native_key(read._auth_sources, tmp_path) == b"from-file"
    assert sampler._native_key(sampler._auth_sources(["--api-key", '"cli,key",other']), tmp_path) == b"cli,key"
    assert sampler._native_key(sampler._auth_sources([]), tmp_path) == b"env,key"
    monkeypatch.delenv("LLAMA_API_KEY")
    assert sampler._native_key(sampler._auth_sources([]), tmp_path) == b"from-file"


@pytest.mark.asyncio
async def test_key_is_withheld_on_unverified_loopback_connection(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            observed.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    observed = []
    monkeypatch.setattr(sampler, "_owned_connection", lambda *_: False)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        reader = sampler.UsageSampler(CapturingStore(), base, identity(os.getpid()), "run")
        reader._bearer = b"test-native-key"
        try:
            async with httpx.AsyncClient(base_url=base, trust_env=False,
                                         event_hooks={"request": [reader._authorize]}) as client:
                with pytest.raises(ValueError, match="ownership"):
                    await client.get("/models")
                with pytest.raises(ValueError, match="destination"):
                    await client.get("/health")
        finally:
            server.shutdown()
            thread.join()
    assert not observed
