"""Private queries may only be sent to the embedding process that accepted the socket."""
from base64 import b64decode
from dataclasses import replace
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
            self.respond({"default_generation_settings": {"n_ctx": 128}, "total_slots": 8})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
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


def test_image_observer_marks_only_its_own_transport(local_embeddings):
    service, _ = local_embeddings
    png = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    events = []
    with embedding_client.observe_image(events.append):
        embedding_client.request_image(service, png, timeout=3)
    request_embeddings(service, ["other"], timeout=3)
    assert events == ["sent", "headers"]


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
