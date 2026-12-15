"""Local, gated llama-compatible model used by the real WebUI live-session browser test."""

from __future__ import annotations

import argparse
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


MODEL = "live-qa"
ROW = {"id": MODEL, "model": MODEL, "name": MODEL, "object": "model", "owned_by": "test",
       "status": {"value": "loaded"}, "capabilities": ["completion"]}


class ControlledModel:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []
        self.channels = {}

    def register(self, request, conversation):
        channel = queue.Queue()
        with self.lock:
            identifier = f"qa-{len(self.requests) + 1}"
            prompt = next((m.get("content") for m in reversed(request["messages"]) if m.get("role") == "user"), "")
            self.requests.append({"id": identifier, "conversationId": conversation, "prompt": prompt})
            self.channels[identifier] = channel
        return identifier, channel

    def state(self):
        with self.lock:
            return {"requests": list(self.requests), "active": next(reversed(self.channels), None)}


def model_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, code=200, mime="application/json"):
            body = json.dumps(value).encode() if mime == "application/json" else value.encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/health", "/v1/health"):
                self.reply({"status": "ok"})
            elif path == "/props":
                self.reply({"role": "model", "model_path": MODEL, "model_alias": MODEL,
                            "modalities": {"vision": False, "audio": False}, "total_slots": 1,
                            "default_generation_settings": {"n_ctx": 8192, "params": {}}})
            elif path in ("/models", "/v1/models"):
                self.reply({"object": "list", "data": [ROW], "models": [ROW]})
            elif path == "/slots":
                self.reply([])
            elif path == "/__qa/state":
                self.reply(model.state())
            elif path == "/":
                self.reply("<!doctype html><html><body>Controlled QA model</body></html>", mime="text/html")
            else:
                self.reply({"error": "unknown test endpoint"}, 404)

        def do_POST(self):
            path = urlsplit(self.path).path
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/__qa/emit":
                with model.lock:
                    channel = model.channels.get(data.get("id"))
                    if channel:
                        channel.put(data)
                self.reply({"accepted": channel is not None}, 200 if channel else 404)
                return
            if path == "/tokenize":
                self.reply({"tokens": list(range(len(str(data.get("content", "")).split())))})
                return
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self.reply({"error": "unknown test endpoint"}, 404)
                return
            if not data.get("stream"):
                self.reply({"object": "chat.completion", "model": MODEL, "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Live QA"}, "finish_reason": "stop"}]})
                return
            conversation = self.headers.get("x-conversation-id")
            if not conversation:
                # The native UI generates titles with a separate, unbound streaming request.
                title = {"id": "qa-title", "model": MODEL, "choices": [
                    {"index": 0, "delta": {"content": "Live QA"}, "finish_reason": "stop"}]}
                self.reply("data: " + json.dumps(title) + "\n\ndata: [DONE]\n\n", mime="text/event-stream")
                return
            identifier, channel = model.register(data, conversation)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    frame = channel.get(timeout=120)
                    delta = {key: frame[key] for key in ("content", "reasoning_content", "tool_calls") if key in frame}
                    done = frame.get("done", False)
                    piece = {"id": identifier, "model": MODEL, "object": "chat.completion.chunk",
                             "choices": [{"index": 0, "delta": delta, "finish_reason": "stop" if done else None}]}
                    self.wfile.write(b"data: " + json.dumps(piece).encode() + b"\n\n")
                    if done:
                        self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    if done:
                        break
            except (ConnectionError, queue.Empty):
                pass
            finally:
                with model.lock:
                    model.channels.pop(identifier, None)

        def log_message(self, *_):
            pass
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    args, _ = parser.parse_known_args()
    with ThreadingHTTPServer((args.host, args.port), model_handler(ControlledModel())) as server:
        server.serve_forever()
