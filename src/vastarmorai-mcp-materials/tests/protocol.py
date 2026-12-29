"""Loopback protocol negotiation and event stream helpers."""
from __future__ import annotations

import json
from typing import Any

from starlette.testclient import TestClient


MCP_HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
    "origin": "http://127.0.0.1:8282",
}


def _sse_json(response) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise AssertionError(f"No SSE data found in response: {response.text}")


def _initialize_session(client: TestClient) -> dict[str, str]:
    response = client.post(
        "/mcp", headers=MCP_HEADERS,
        json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1"},
            },
        },
    )
    assert response.status_code == 200
    headers = MCP_HEADERS | {
        "mcp-session-id": response.headers["mcp-session-id"],
        "mcp-protocol-version": "2025-06-18",
    }
    initialized = client.post(
        "/mcp", headers=headers,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert initialized.status_code == 202
    return headers
