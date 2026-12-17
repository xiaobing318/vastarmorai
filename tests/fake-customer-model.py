"""A deterministic OpenAI peer for the customer stack. It never reads the corpus."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def response(payload: dict) -> dict:
    messages = payload["messages"]
    last = messages[-1]
    if last["role"] == "user":
        query = last["content"]
        if len(query) > 4096:
            query = query.splitlines()[-1]
        if query == "这张卡要多大电源？":
            query = messages[-2]["content"].splitlines()[0] + " 电源"
        tool = "get_service_support_info"
        if any(term in query for term in ("规格", "电源", "对比")):
            tool = "get_products_info"
        if "最新发布" in query:
            tool = "get_social_media_info"
        available = {item["function"]["name"]: item["function"] for item in payload["tools"]}
        if not available[tool]["description"] or "query" not in available[tool]["parameters"]["properties"]:
            raise ValueError("Incomplete forwarded tool description")
        return {"role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": f"turn-{len(messages)}",
            "function": {"name": tool, "arguments": json.dumps({"query": query, "limit": 2})},
        }]}

    if last["role"] != "tool" or last["tool_call_id"] != messages[-2]["tool_calls"][0]["id"]:
        raise ValueError("Tool response did not match the model call")
    text = last["content"]
    if text.startswith("RESPONSE CONTRACT: source_unverified"):
        answer = text.split("SAFE_ANSWER:\n", 1)[1]
    elif text.startswith("RESPONSE CONTRACT: partial_evidence"):
        scopes = json.loads(text.split("\n\n", 1)[1])["evidenceScopes"]
        answer = "\n".join(f"{item['query']} {item['status']} {item.get('sourceUrl', '')}" for item in scopes)
    else:
        # Echo only the actual evidence the client sent back to the model.
        output = json.loads(text)
        if output["results"]:
            result = output["results"][0]
            answer = result["title"] + "\n" + result["content"] + "\n" + result["sourceUrl"]
        else:
            answer = output["message"] + "\n" + output["nextStep"]
    return {"role": "assistant", "content": answer}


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
            self.send(b"<!doctype html><html><body>Customer test</body></html>", "text/html")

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
