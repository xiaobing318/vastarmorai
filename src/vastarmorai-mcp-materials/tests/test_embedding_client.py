"""Private queries may only be sent to the embedding process that accepted the socket."""
from base64 import b64decode
from concurrent.futures import CancelledError
from dataclasses import replace
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from vastarmorai_mcp_materials import embedding_client
from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import probe_embeddings, request_embeddings
from vastarmorai_mcp_materials.semantic_activity import SemanticAttempt, capture
from vastarmorai_mcp_runtime.activity import BusinessActivity


@pytest.fixture
def service(tmp_path):
    key = tmp_path / "materials-embedding-0123456789abcdef.key"
    key.write_bytes(b"a" * 64 + b"\n")
    key.chmod(0o600)
    return EmbeddingSettings(12345, "1" * 64, os.getpid(), psutil.Process().create_time(), "example", str(key))


@pytest.fixture
def local_embeddings(service):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization"), None))
            if self.path.startswith("/slots?model=denied&"):
                self.send_response(403)
                self.end_headers()
                return
            if self.path.startswith("/metrics?"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"llamacpp:prompt_tokens_total 37\n")
                return
            if self.path.startswith("/slots?"):
                self.respond([{"id": 0, "is_processing": False}])
                return
            self.respond({"default_generation_settings": {"n_ctx": 128}, "total_slots": 8})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            if payload["model"] in ("truncated", "invalid-json"):
                self.send_response(200)
                if payload["model"] == "truncated":
                    self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b'{"data":[')
                return
            if payload["model"] == "mismatch":
                self.respond({"model": "other", "data": [{"embedding": [1, 0]}]})
                return
            if payload["input"] == "slow-headers":
                try:
                    for byte in b"HTTP/1.0 200 OK\r\nX-Wait: true\r\n":
                        self.wfile.write(bytes([byte]))
                        time.sleep(0.05)
                except OSError:
                    pass
                return
            if payload["input"] == "redirect":
                self.send_response(307)
                self.send_header("Location", "/unexpected")
                self.end_headers()
                return
            if payload["input"] == "chunked":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"2000\r\n" + b" " * 8192 + b"\r\n0\r\n\r\n")
                return
            vector = [3, 4]
            if payload["input"] == "other-width":
                vector = [1]
            if payload["input"] == "oversized":
                vector = [1] * 5000
            if payload["input"] == "wide":
                vector = [0.1] * 16384
            self.respond({"model": payload["model"], "data": [{"index": 0, "embedding": vector}]})

        def respond(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield replace(service, port=server.server_port), requests
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_embeddings_verify_established_peer_before_sending(local_embeddings, monkeypatch):
    service, requests = local_embeddings
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:0/")
    monkeypatch.setenv("LLAMA_API_KEY", "must-not-be-sent")
    vector, = request_embeddings(service, ["示例提问"], timeout=3)
    assert list(vector) == pytest.approx([0.6, 0.8])
    assert requests == [("/v1/embeddings", "Bearer " + "a" * 64, {"model": "example", "input": "示例提问"})]
    with pytest.raises(ConnectionError):
        request_embeddings(replace(service, started=service.started - 1), ["机密信息"], timeout=3)
    assert len(requests) == 1


def test_embeddings_refuse_stale_or_unowned_socket(local_embeddings, monkeypatch):
    service, requests = local_embeddings
    monkeypatch.setattr(psutil.Process, "net_connections", lambda *args: [])
    with pytest.raises(ConnectionError):
        request_embeddings(service, ["机密信息"], timeout=3)
    assert not requests


def test_request_observer_marks_only_its_own_transport(local_embeddings):
    service, _ = local_embeddings
    png = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    events = []
    with embedding_client.observe_request(events.append):
        embedding_client.request_image(service, png, timeout=3)
    request_embeddings(service, ["other"], timeout=3)
    assert events == ["sent", "headers"]


@pytest.mark.parametrize("parallel", [True, "8", -1, 0, 2**31, 2.5])
def test_descriptor_rejects_invalid_slot_counts(service, parallel):
    with pytest.raises(ValueError, match="槽数"):
        replace(service, parallel=parallel)


@pytest.mark.parametrize("field,value", [
    ("worker_pid", None), ("worker_pid", True), pytest.param("worker_pid", os.getpid(), id="same-router"),
    ("worker_port", 12345), ("worker_port", 65536), ("worker_started", 1), ("worker_started", float("nan")),
])
def test_descriptor_requires_a_distinct_resident_worker(service, field, value):
    identity = dict(worker_pid=os.getpid() + 1, worker_port=12346, worker_started=service.started + 1)
    with pytest.raises(ValueError, match="驻留"):
        replace(service, **(identity | {field: value}))


@pytest.mark.parametrize("processing,queued,busy", [
    ("0", "0", False), ("3.0", "0", True), ("0", "1", True),
    ("-1", "1", None), ("0.1", "2", None), ("9", "0", None), ("1", "", None),
    ("2\nllamacpp:requests_processing 2", "0", None),
])
def test_resident_metrics_require_both_verified_gauges(service, monkeypatch, processing, queued, busy):
    model = replace(service, worker_port=32345, worker_pid=service.pid + 1,
                    worker_started=service.started + 1, parallel=8)
    socket = SimpleNamespace(status=psutil.CONN_LISTEN, laddr=("127.0.0.1", model.worker_port))
    worker = Mock()
    worker.net_connections.return_value = [socket]
    monkeypatch.setattr(psutil, "Process", lambda pid: worker)
    check = Mock()
    monkeypatch.setattr(embedding_client, "check_generation", check)
    read = Mock(return_value=f"llamacpp:requests_processing {processing}\nllamacpp:requests_deferred {queued}")
    monkeypatch.setattr(embedding_client, "request_metrics", read)
    if busy is None:
        with pytest.raises(ValueError):
            embedding_client.resident_busy(model, time.monotonic() + 1)
    else:
        counts = embedding_client.resident_pressure(model, time.monotonic() + 1)
        assert counts == (int(float(processing)), int(float(queued))) and any(counts) is busy
        assert check.call_count == 2
    socket.laddr = ("127.0.0.1", model.port)
    with pytest.raises(ValueError, match="端口"):
        embedding_client.resident_busy(model, time.monotonic() + 1)
    assert read.call_count == 1


def test_resident_pressure_rejects_generation_change_after_metrics(service, monkeypatch):
    model = replace(service, worker_port=32345, worker_pid=service.pid + 1,
                    worker_started=service.started + 1, parallel=8)
    socket = SimpleNamespace(status=psutil.CONN_LISTEN, laddr=("127.0.0.1", model.worker_port))
    worker = Mock()
    worker.net_connections.return_value = [socket]
    monkeypatch.setattr(psutil, "Process", lambda pid: worker)
    monkeypatch.setattr(embedding_client, "check_generation",
                        Mock(side_effect=[None, embedding_client.GenerationChanged]))
    read = Mock(return_value="llamacpp:requests_processing 1\nllamacpp:requests_deferred 0")
    monkeypatch.setattr(embedding_client, "request_metrics", read)
    with pytest.raises(embedding_client.GenerationChanged):
        embedding_client.resident_pressure(model, time.monotonic() + 1)
    assert read.call_count == 1


@pytest.mark.parametrize("changed", ["router", "worker", "parent", "zombie"])
def test_check_resident_generation(service, monkeypatch, changed):
    model = replace(service, worker_port=32345, worker_pid=service.pid + 1, worker_started=service.started + 1)
    router, worker = Mock(), Mock()
    router.create_time.return_value = service.started
    worker.create_time.return_value = model.worker_started
    worker.ppid.return_value = model.pid
    worker.status.return_value = psutil.STATUS_RUNNING
    monkeypatch.setattr(psutil, "Process", {model.pid: router, model.worker_pid: worker}.__getitem__)
    embedding_client.check_generation(model)
    if changed == "parent":
        worker.ppid.return_value += 1
    elif changed == "zombie":
        worker.status.return_value = psutil.STATUS_ZOMBIE
    else:
        (worker if changed == "worker" else router).create_time.return_value += 1
    with pytest.raises(ConnectionError):
        embedding_client.check_generation(model)


def test_model_width_and_response_budget_both_bound_dispatch(service):
    for parallel, ceiling in ((None, 8), (1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (128, 31)):
        current = replace(service, parallel=parallel, dimensions=4096)
        assert embedding_client.text_batch_limit(current) == ceiling
        assert embedding_client.text_payload(current, ["测试"] * ceiling)
        with pytest.raises(ValueError, match="数量"):
            embedding_client.text_payload(current, ["测试"] * (ceiling + 1))


def test_model_slots_and_last_admission_check_precede_body(local_embeddings):
    service, requests = local_embeddings
    with pytest.raises(ValueError, match="槽数"):
        probe_embeddings(replace(service, parallel=4))
    assert len(requests) == 1 and requests[0][0].startswith("/props?")
    matched = probe_embeddings(replace(service, parallel=8, query_batch_tokens=32768))
    assert matched.parallel == 8 and matched.query_batch_tokens == 128
    requests.clear()

    def pause():
        raise CancelledError

    with embedding_client.observe_admission(pause), pytest.raises(CancelledError):
        request_embeddings(matched, ["未派发"])
    assert not requests
    assert request_embeddings(matched, ["继续处理"])


@pytest.mark.parametrize("props", [{}, {"total_slots": None}, {"total_slots": True},
                                   {"total_slots": "8"}, {"total_slots": 1}])
def test_managed_warmup_requires_exact_native_slot_count(service, monkeypatch, props):
    monkeypatch.setattr(embedding_client, "router_request", lambda *a, **kw: props)
    send = Mock()
    monkeypatch.setattr(embedding_client, "request_embeddings", send)
    with pytest.raises(ValueError, match="槽数"):
        probe_embeddings(replace(service, parallel=8), warmup=True)
    send.assert_not_called()


def test_foreground_trace_follows_native_request_and_honours_original_deadline(local_embeddings):
    service, requests = local_embeddings
    activity = BusinessActivity(role="embedding")
    with capture(activity) as trace:
        deadline = time.monotonic() + 2
        attempt = SemanticAttempt(deadline)
        vector = attempt.request(request_embeddings, service, "检索")
        assert list(vector) == pytest.approx([0.6, 0.8])
        assert activity.snapshot()["embeddingDemand"] == 0
        assert trace.report()["status"] == "fallback"
        attempt.accept(1, ["private.md"])
        call, = trace.calls
        assert call["enteredNs"] <= call["sentNs"] <= call["headersNs"] <= call["endedNs"] <= call["scoredNs"]
        assert trace.report()["status"] == "scored"
        assert not trace.report([{"content": "关键词", "relativePath": "other.md"}])["returnedMatches"]
    with capture(activity) as expired:
        with pytest.raises(TimeoutError):
            SemanticAttempt(time.monotonic() - 1).request(request_embeddings, service, "过期")
        assert expired.report()["status"] == "timeout"
    assert len(requests) == 1
    assert activity.snapshot()["embeddingDemand"] == 0
    assert [event[2] for event in activity.snapshot()["embeddingEvents"]] == [1, 0]


@pytest.mark.parametrize("role", ["embedding", "main"])
def test_model_activity_retains_short_peaks_with_bounded_sequence(role):
    activity = BusinessActivity(role=role)
    for _ in range(70):
        activity.demand(1)
        activity.demand(-1)
    sample = activity.snapshot()
    assert not sample["sequence"] and not sample[role + "Demand"]
    events = sample[role + "Events"]
    assert [e[0] for e in events] == list(range(13, 141))
    assert [e[2] for e in events] == [1, 0] * 64
    assert all(a[1] <= b[1] <= sample["sampledNs"] for a, b in zip(events, events[1:]))
    events[-1][2] = 88
    assert activity.snapshot()[role + "Events"][-1][-1] == 0
    with pytest.raises(ValueError):
        activity.demand(-1)


@pytest.mark.parametrize("model,error", [
    ("truncated", IncompleteRead), ("invalid-json", json.JSONDecodeError), ("mismatch", ValueError),
])
def test_image_response_failure_is_not_a_local_rejection(local_embeddings, model, error):
    service, _ = local_embeddings
    with pytest.raises(error) as failure:
        embedding_client.request_image(replace(service, model=model), embedding_client._warmup_png(), timeout=3)
    assert not isinstance(failure.value, embedding_client.InvalidImage)
    if model == "truncated":
        assert failure.value.partial == b"" and failure.value.expected == 91


def test_observations_use_verified_resident_worker(local_embeddings):
    service, requests = local_embeddings
    events = []
    reject = Mock(side_effect=AssertionError("监控不能触发业务回调"))
    with (embedding_client.observe_request(reject), embedding_client.observe_admission(reject),
          embedding_client.observe_monitor(events.append)):
        assert embedding_client.request_metrics(service) == "llamacpp:prompt_tokens_total 37\n"
        assert embedding_client.request_slots(service) == [{"id": 0, "is_processing": False}]
    assert events == ["sent", "headers", "sent", "headers", "body"]
    for request in (embedding_client.request_metrics, embedding_client.request_slots):
        with pytest.raises(ConnectionError):
            request(replace(service, started=service.started - 1))
    assert requests == [(f"/{endpoint}?model=example&autoload=false", "Bearer " + "a" * 64, None)
                        for endpoint in ("metrics", "slots")]


def test_denied_slot_poll_exposes_status_without_body(local_embeddings):
    service, _ = local_embeddings
    events = []
    with embedding_client.observe_monitor(events.append):
        with pytest.raises(embedding_client.EmbeddingHTTPError, match="HTTP 403") as error:
            embedding_client.request_slots(replace(service, model="denied"))
    assert error.value.status == 403 and events == ["sent", "headers"]


def test_background_shutdown_interrupts_probe_transport(local_embeddings):
    service, requests = local_embeddings
    stop = threading.Event()
    started = time.monotonic()
    with embedding_client.observe_cancelled(stop.is_set), embedding_client.observe_request(lambda _: stop.set()):
        with pytest.raises(CancelledError):
            request_embeddings(service, ["slow-headers"], timeout=60)
        with pytest.raises(CancelledError):
            probe_embeddings(service, warmup=True)
    assert len(requests) == 1 and time.monotonic() - started < 1
    assert request_embeddings(service, ["online"])


@pytest.mark.parametrize("read", [embedding_client.request_slots, embedding_client.request_metrics])
def test_observation_caps_apply_even_with_a_longer_background_timeout(service, monkeypatch, read):
    send = Mock()
    monkeypatch.setattr(embedding_client, "time", SimpleNamespace(monotonic=lambda: 10.0))
    monkeypatch.setattr(embedding_client, "_request", send)
    read(replace(service, background_timeout_seconds=60), timeout=30)
    assert send.call_args.args[4:] == (11.0, 256 * 1024)


@pytest.mark.parametrize("field,value", [
    ("image_template", "{}"), ("image_template", "{image}{image}"), ("image_template", "{image}\0"),
    ("image_template", "{image}{text}"), ("image_template", "{image.__class__}"),
    ("image_template", "画" * 50 + "{image}"), ("image_template", "{image}" + "x" * 512),
    ("image_min_similarity", True), ("image_min_similarity", 1.1), ("image_min_similarity", float("nan")),
    ("background_timeout_seconds", -1), ("background_timeout_seconds", True), ("background_timeout_seconds", 61),
])
def test_descriptor_checks_image_profile_and_timeout(service, field, value):
    with pytest.raises(ValueError):
        replace(service, input_bytes=128, **{field: value})


def test_profile_warmup_uses_effective_frame_and_one_deadline_per_workload(service, monkeypatch):
    now, requests = [10.0], []
    service = replace(service, image_template="开头\n{image}\n结尾", background_timeout_seconds=5,
                      document_template="本文\n{text}\n结束")

    def send(settings, method, path, payload, deadline, limit):
        requests.append((deadline, payload))
        now[0] += 2
        if method == "GET":
            return {"default_generation_settings": {"n_ctx": 132}, "modalities": {"vision": True}}
        return {"data": [{"embedding": [0, 1]}]}

    monkeypatch.setattr(embedding_client, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(embedding_client, "_request", send)
    assert probe_embeddings(service, warmup=True) == replace(service, dimensions=2, input_bytes=128, vision=True)
    assert [deadline for deadline, _ in requests] == [15.0, 15.0, 19.0, 21.0]
    document = requests[2][1]["input"]
    assert document.startswith("本文\n") and document.endswith("\n结束")
    assert 126 <= len(document.encode()) <= 128
    before, image, after = requests[3][1]["input"]["content"]
    assert before == {"type": "text", "text": "开头\n"}
    assert after == {"type": "text", "text": "\n结尾"}
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/png;base64,")


def test_trickling_headers_cannot_extend_total_budget(local_embeddings):
    service, requests = local_embeddings
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        request_embeddings(service, ["slow-headers"], timeout=0.30)
    assert len(requests) == 1 and time.monotonic() - started < 1


def test_probe_detects_width_and_rejects_changed_or_oversized_responses(local_embeddings):
    service, requests = local_embeddings
    probed = probe_embeddings(replace(service, query_template="q{query}", document_template="d{text}"))
    assert probed.dimensions == 2 and probed.input_bytes == 124
    assert requests[0] == ("/props?model=example", "Bearer " + "a" * 64, None)
    assert [payload["input"] for _, _, payload in requests[1:]] == ["q问", "d答"]
    for prompts in ([], [""], ["卡" * 42]):
        with pytest.raises(ValueError, match="输入"):
            request_embeddings(probed, prompts)
    assert len(requests) == 3
    with pytest.raises(ValueError, match="维度"):
        request_embeddings(probed, ["other-width"])
    with pytest.raises(ValueError, match="响应过大"):
        request_embeddings(probed, ["oversized"])


def test_reply_limit_tracks_model_width_and_rejects_redirects_and_oversized_chunks(local_embeddings):
    service, requests = local_embeddings
    wide, = request_embeddings(service, ["wide"], timeout=3)
    assert len(wide) == 16384 and math.hypot(*wide) == pytest.approx(1)
    with pytest.raises(ValueError, match="响应过大"):
        request_embeddings(replace(service, dimensions=2), ["chunked"], timeout=3)
    with pytest.raises(ValueError, match="HTTP 307"):
        request_embeddings(service, ["redirect"], timeout=3)
    assert [path for path, _, _ in requests] == ["/v1/embeddings"] * 3


def test_invalid_api_key_blocks_request(local_embeddings):
    service, requests = local_embeddings
    key = Path(service.api_key_file)
    key.write_bytes(b"bad-key")
    with pytest.raises(ValueError, match="密钥"):
        request_embeddings(service, ["机密信息"])
    if os.name == "posix":
        key.write_bytes(b"a" * 64)
        key.chmod(0o644)
        with pytest.raises(ValueError, match="权限"):
            request_embeddings(service, ["机密信息"])
    assert not requests


def test_removed_or_linked_key_blocks_request(local_embeddings):
    service, requests = local_embeddings
    key = Path(service.api_key_file)
    key.with_suffix(".copy").hardlink_to(key)
    with pytest.raises(ValueError):
        request_embeddings(service, ["机密信息"])
    key.unlink()
    with pytest.raises(FileNotFoundError):
        request_embeddings(service, ["机密信息"])
    assert not requests


@pytest.mark.parametrize("defaults", [
    None, [], {"n_ctx": True}, {"n_ctx": "512"}, {"n_ctx": 0}, {"n_ctx": 4}, {"n_ctx": 25},
])
def test_probe_rejects_invalid_or_too_small_context_before_embedding(service, monkeypatch, defaults):
    request = Mock(return_value={"default_generation_settings": defaults})
    monkeypatch.setattr(embedding_client, "_request", request)
    with pytest.raises(ValueError, match="上下文|inputBytes"):
        probe_embeddings(service)
    request.assert_called_once()


@pytest.mark.parametrize("props", [{}, {"default_generation_settings": {"n_ctx": 8192}}])
def test_probe_keeps_smaller_preset_budget_and_checks_document_width(service, monkeypatch, props):
    vector = {"data": [{"embedding": [1]}]}
    request = Mock(side_effect=[props, vector, vector, props, vector, {"data": [{"embedding": [1, 2]}]}])
    monkeypatch.setattr(embedding_client, "_request", request)
    limited = replace(service, input_bytes=124)
    assert probe_embeddings(limited) == replace(limited, dimensions=1)
    with pytest.raises(ValueError, match="维度"):
        probe_embeddings(limited)


def test_probe_context_query_and_document_share_one_deadline(service, monkeypatch):
    now = [10.0]
    deadlines = []

    def request(settings, method, path, payload, deadline, limit):
        deadlines.append(deadline)
        now[0] += 0.7
        return {} if method == "GET" else {"data": [{"embedding": [1]}]}

    monkeypatch.setattr(embedding_client, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(embedding_client, "_request", request)
    with pytest.raises(TimeoutError):
        probe_embeddings(service)
    assert deadlines == pytest.approx([12.0, 12.0, 12.0])


@pytest.mark.parametrize("result", [
    {}, {"data": []}, {"data": [None]}, {"data": [{"embedding": "base64"}]},
    {"data": [{"index": False, "embedding": [1]}]}, {"data": [{"index": 1, "embedding": [1]}]},
    {"model": "unrelated", "data": [{"embedding": [1]}]},
    {"data": [{"embedding": [True]}]}, {"data": [{"embedding": [float("nan")]}]},
    {"data": [{"embedding": [10**400]}]}, {"data": [{"embedding": [0]}]},
])
def test_malformed_response_cannot_supply_vectors(service, monkeypatch, result):
    monkeypatch.setattr(embedding_client, "_request", Mock(return_value=result))
    with pytest.raises(ValueError):
        request_embeddings(service, ["提问"])


def test_multi_prompt_rows_require_matching_explicit_indices(service, monkeypatch):
    service = replace(service, dimensions=2)
    assert embedding_client.text_batch_limit(service) == 8
    assert embedding_client.text_batch_limit(replace(service, dimensions=16384)) == 7
    rows = [{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}]
    send = Mock(return_value={"data": rows})
    monkeypatch.setattr(embedding_client, "_request", send)
    assert [list(row) for row in request_embeddings(service, ["甲", "乙"])] == [[1, 0], [0, 1]]
    assert send.call_args.args[3]["input"] == ["甲", "乙"]
    for wrong in (rows[::-1], [rows[0], rows[0]], [rows[0], {"embedding": [0, 1]}]):
        send.return_value = {"data": wrong}
        with pytest.raises(ValueError, match="响应行"):
            request_embeddings(service, ["甲", "乙"])


@pytest.mark.parametrize("allowed", [0, 1, 2])
def test_each_warmup_requires_admission(service, monkeypatch, allowed):
    monkeypatch.setattr(embedding_client, "router_request", lambda *a, **kw: {"modalities": {"vision": True}})
    send = Mock(return_value=[[0, 1]])
    image = Mock()
    monkeypatch.setattr(embedding_client, "request_embeddings", send)
    monkeypatch.setattr(embedding_client, "request_image", image)
    gate = Mock(side_effect=[None] * allowed + [CancelledError])
    with pytest.raises(CancelledError):
        probe_embeddings(service, warmup=True, before_warmup=gate)
    assert send.call_count == allowed
    image.assert_not_called()


def test_image_array_preserves_per_image_prompts_and_checks_response_order(service, monkeypatch):
    settings = replace(service, parallel=2, dimensions=2, vision=True, image_template="before{image}after")
    png = embedding_client._warmup_png()
    images = [png, png]
    rows = [dict(index=i, embedding=v) for i, v in enumerate(([1, 0], [0, 1]))]
    send = Mock(return_value=dict(data=rows))
    monkeypatch.setattr(embedding_client, "_request", send)
    result = embedding_client.request_images(settings, images, timeout=2)
    assert len(result) == 2 and result[0] != result[1]
    assert send.call_args.args[3] == dict(
        model=service.model, input=[embedding_client.image_payload(settings, p)["input"] for p in images])
    rows.reverse()
    with pytest.raises(ValueError, match="行无效"):
        embedding_client.request_images(settings, images, timeout=2)
    for batch in ([], [png], [png] * 3, [png, b"x" * embedding_client.IMAGE_BYTES], [png, b"invalid"]):
        with pytest.raises(embedding_client.InvalidImage):
            embedding_client.request_images(settings, batch, timeout=2)
    assert send.call_count == 2
    assert not embedding_client.can_batch_images(service, images)
