"""Loopback protocol peer. Forward queries and echo MCP replies without interpreting their contents."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args, _ = parser.parse_known_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()
