"""Loopback protocol peer. Forward queries and echo MCP replies without interpreting their contents."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit


def response(payload: dict) -> dict:
    messages = payload["messages"]
    if messages[-1]["role"] == "user":
        # The test chooses which tools to offer. Keep input from every turn
        # and normalize spaces so the MCP query fits the server's length limit.
        query = " ".join(word for m in messages if m["role"] == "user" for word in m["content"].split())
        calls = []
        for item in payload["tools"]:
            tool = item["function"]
            if not tool["description"] or "query" not in tool["parameters"]["properties"]:
                raise ValueError("Incomplete forwarded tool description")
            calls.append({
                "type": "function", "id": f"turn-{len(messages)}-{len(calls)}",
                "function": {"name": tool["name"], "arguments": json.dumps({"query": query})},
            })
        return {"role": "assistant", "content": None, "tool_calls": calls}

    # Only the responses to this turn's requests belong in the reply.
    start = len(messages)
    while start and messages[start - 1]["role"] == "tool":
        start -= 1
    results = messages[start:]
    if not results or not start or messages[start - 1]["role"] != "assistant":
        raise ValueError("Missing assistant call or tool responses")
    ids = [call["id"] for call in messages[start - 1]["tool_calls"]]
    if [result["tool_call_id"] for result in results] != ids:
        raise ValueError("Tool responses did not match the model calls")
    return {"role": "assistant", "content": "\n".join(result["content"] for result in results)}


class Handler(BaseHTTPRequestHandler):
    def send(self, body: bytes, mime: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send(b'{"status":"ok"}')
        else:
            self.send(b"<!doctype html><html><body>Tool loop</body></html>", "text/html")

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        message = response(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        self.send(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())


_MODEL = "tool-loop"
_WORKER_FLAGS = ["--parallel", "8", "--ctx-size", "262144", "--sleep-idle-seconds", "-1"]
_EMBEDDING_FLAGS = ["--parallel", "8", "--ctx-size", "32768", "--sleep-idle-seconds", "-1", "--embedding"]


def _slots(decoded: int) -> list[dict]:
    rows = [dict(id=slot, n_ctx=32768, is_processing=slot == 0) for slot in range(8)]
    rows[0].update(id_task=1, n_prompt_tokens=96 + decoded, n_prompt_tokens_processed=80,
                   n_prompt_tokens_cache=16, next_token=[dict(n_decoded=decoded)])
    return rows


def _embedding_slots(processed: int) -> list[dict]:
    rows = [dict(id=slot, n_ctx=32768, is_processing=slot == 0) for slot in range(8)]
    task, used = divmod(processed, 1024)
    rows[0].update(id_task=task + 1, n_prompt_tokens=used, n_prompt_tokens_processed=used, n_prompt_tokens_cache=0)
    return rows


def _resource_handler(port: int, log, key: str | None = None):
    """Exercise independent slot and settled counters at fixed rates, irrespective of polling."""
    started = time.monotonic()
    flags = _EMBEDDING_FLAGS if key else _WORKER_FLAGS
    args = ["llama-server", "--port", str(port), *flags]
    listing = {"data": [{"id": _MODEL, "status": {"value": "loaded", "args": args}}]}
    lock = threading.Lock()

    def record(path, begin, first, end, count, size):
        with lock:
            print(json.dumps(dict(path=path, begin=begin, first=first, end=end, size=size,
                                  role="embedding" if key else "main", tokens=count)),
                  file=log, flush=True)

    class Router(Handler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def do_POST(self):
            if key:
                if self.headers.get("Authorization") != "Bearer " + key:
                    self.send_error(401)
                    return
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/embeddings" or payload.get("model") != _MODEL:
                    self.send_error(400)
                    return
                self.send(b'{"data":[{"embedding":[1.0,0.0]}]}')
                return
            if urlsplit(self.path).path == "/models/load":
                now = time.monotonic()
                record("invalid", now, now, now, 0, 0)
            super().do_POST()

        def do_GET(self):
            begin = time.monotonic()
            count = int((begin - started) * (512 if key else 40))
            url = urlsplit(self.path)
            if key and url.path != "/health":
                if self.headers.get("Authorization") != "Bearer " + key:
                    self.send_error(401)
                    return
                if url.path == "/props":
                    self.send(b'{"default_generation_settings":{"n_ctx":32768}}')
                    return
                if url.path not in ("/models", "/metrics", "/slots"):
                    record("invalid", begin, begin, begin, count, 0)
                    self.send_error(404)
                    return
            if url.path == "/models/sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                event = {"event": "model_status", "model": _MODEL, "data": {"status": "loaded"}}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                record(url.path, begin, begin, time.monotonic(), count, 0)
                try:
                    while True:
                        time.sleep(1)
                        self.wfile.write(b": keep-alive\n\n")
                except OSError:
                    record("disconnected", begin, begin, time.monotonic(), count, 0)
                    return
            if url.path == "/models":
                self.send(json.dumps(listing).encode())
                return
            if url.path not in ("/slots", "/metrics"):
                super().do_GET()
                return
            if parse_qs(url.query, keep_blank_values=True) != {"model": [_MODEL], "autoload": ["false"]}:
                record("invalid", begin, begin, begin, count, 0)
                self.send_error(400)
                return
            if url.path == "/metrics":
                if key:
                    # Short requests complete between observations. Their extra 128 tok/s
                    # are visible in the aggregate only, never in the busy lane's 512 tok/s.
                    total = int((begin - started) * 640)
                    metrics = (f"llamacpp:prompt_tokens_total {total}\nllamacpp:prompt_tokens_cached_total 0\n"
                               "llamacpp:tokens_predicted_total 0\nllamacpp:requests_processing 1\n"
                               "llamacpp:requests_deferred 2\nllamacpp:n_tokens_max 1024\n")
                    self.send(metrics.encode(), "text/plain")
                    record(url.path, begin, begin, time.monotonic(), total, len(metrics))
                    return
                # Only an earlier completed task has settled. Current decoding must stay off the ledger.
                metrics = ("llamacpp:prompt_tokens_total 80\nllamacpp:prompt_tokens_cached_total 16\n"
                           "llamacpp:tokens_predicted_total 300\nllamacpp:requests_processing 1\n"
                           f"llamacpp:requests_deferred 0\nllamacpp:n_tokens_max {96 + count}\n")
                self.send(metrics.encode(), "text/plain")
                record(url.path, begin, begin, time.monotonic(), 300, len(metrics))
                return
            body = json.dumps(_embedding_slots(count) if key else _slots(count)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            cut = len(body) // 2
            self.wfile.write(body[:cut])
            first = time.monotonic()
            self.wfile.write(body[cut:])
            record(url.path, begin, first, time.monotonic(), count, len(body))

    return Router


def _worker() -> None:
    # Keep the worker's listener in a separate child. EOF also retires it if its router dies.
    class Worker(Handler):
        def do_GET(self):
            if self.headers.get("Origin"):
                self.send_error(403)
                return
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), Worker) as server:
        print(server.server_port, flush=True)

        def watch():
            sys.stdin.read(1)
            server.shutdown()

        threading.Thread(target=watch, daemon=True).start()
        server.serve_forever(poll_interval=.1)


def _router(port: int, path: Path, key: str | None = None) -> None:
    command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, __file__]
    flags = _EMBEDDING_FLAGS if key else _WORKER_FLAGS
    command.extend(["--fake-resource-worker", "--port", "0", *flags])
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:
        worker_port = int(worker.stdout.readline())
        with path.open("x", encoding="utf-8") as log:
            with ThreadingHTTPServer(("127.0.0.1", port), _resource_handler(worker_port, log, key)) as server:
                server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--fake-resource-log", type=Path)
    parser.add_argument("--fake-resource-worker", action="store_true")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--metrics", action="store_true")
    args, _ = parser.parse_known_args()
    if args.fake_resource_worker:
        _worker()
    elif args.fake_resource_log:
        _router(args.port, args.fake_resource_log)
    elif args.api_key_file and "VASTARMORAI_TEST_EMBEDDING_LOG" in os.environ:
        if not args.metrics:
            parser.error("Missing --metrics on the private router")
        _router(args.port, Path(os.environ["VASTARMORAI_TEST_EMBEDDING_LOG"]), args.api_key_file.read_text().strip())
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.serve_forever()
