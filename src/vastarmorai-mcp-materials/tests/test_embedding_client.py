"""Private queries may only be sent to the embedding process that accepted the socket."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time

import psutil
import pytest

from vastarmorai_mcp_materials.config import EmbeddingSettings
from vastarmorai_mcp_materials.embedding_client import request_embeddings


@pytest.fixture
def local_embeddings():
    requests = []

    class Handler(BaseHTTPRequestHandler):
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
            vector = [1.0] + [0.0] * 767
            data = json.dumps({"data": [{"embedding": vector}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield EmbeddingSettings(server.server_port, "1" * 64, os.getpid(), psutil.Process().create_time()), requests
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_embeddings_verify_established_peer_before_sending(local_embeddings, monkeypatch):
    service, requests = local_embeddings
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:0/")
    monkeypatch.setenv("LLAMA_API_KEY", "must-not-be-sent")
    vector, = request_embeddings(service, ["示例提问"], timeout=3)
    assert len(vector) == 768
    assert requests == [("/v1/embeddings", None, {"model": "embeddinggemma-2", "input": "示例提问"})]
    with pytest.raises(ConnectionError):
        request_embeddings(replace(service, started=service.started - 1), ["机密信息"], timeout=3)
    assert len(requests) == 1


def test_embeddings_refuse_stale_or_unowned_socket(local_embeddings, monkeypatch):
    service, requests = local_embeddings
    monkeypatch.setattr(psutil.Process, "net_connections", lambda *args: [])
    with pytest.raises(ConnectionError):
        request_embeddings(service, ["机密信息"], timeout=3)
    assert not requests


def test_trickling_headers_cannot_extend_total_budget(local_embeddings):
    service, requests = local_embeddings
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        request_embeddings(service, ["slow-headers"], timeout=0.30)
    assert len(requests) == 1 and time.monotonic() - started < 1
