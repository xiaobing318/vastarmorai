"""Loopback protocol negotiation and event stream helpers."""
import base64
import xml.etree.ElementTree as ET
from importlib.resources import files


HEADERS = {"accept": "application/json, text/event-stream", "origin": "http://127.0.0.1:8282"}


async def _rpc(client, method, params, headers, request_id=1):
    data = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        data["id"] = request_id
    response = await client.post("/mcp", headers=headers, json=data)
    response.raise_for_status()
    return response


async def _connect(client):
    response = await _rpc(client, "initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "websearch-protocol-test", "version": "1"},
    }, HEADERS)
    server_info = response.json()["result"]["serverInfo"]
    instructions = response.json()["result"]["instructions"]
    assert "资料服务不可用" in instructions
    assert "官网当前公开的对应业务页面为准" in instructions
    assert "不得联网补答" in instructions
    assert instructions.index("先用 web_search") < instructions.index("再用 web_open 核对原文")
    assert server_info["name"] == "vastarmorai-mcp-websearch"
    icon, = server_info["icons"]
    assert icon["mimeType"] == "image/svg+xml"
    header, encoded = icon["src"].split(",", 1)
    assert header == "data:image/svg+xml;base64"
    content = base64.b64decode(encoded, validate=True)
    assert content == files("vastarmorai_mcp_websearch").joinpath("assets", "icon.svg").read_bytes()
    svg = ET.fromstring(content)
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    assert svg.findtext("{http://www.w3.org/2000/svg}title") == "联网搜索"
    headers = HEADERS | {
        "mcp-session-id": response.headers["mcp-session-id"], "mcp-protocol-version": "2025-06-18",
    }
    await _rpc(client, "notifications/initialized", {}, headers, None)
    return headers
