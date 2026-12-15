import json

import pytest

from vastarmorai_mcp_websearch.config import load_config


def _load(tmp_path, **changes):
    server = {
        "name": "vastarmorai-mcp-websearch", "host": "127.0.0.1", "preferredPort": 31814.0,
        "portSearchLimit": 1, "mcpPath": "/tools/mcp/", "healthPath": "/ready", "allowedOrigins": [],
        **changes,
    }
    path = tmp_path / "standalone.json"
    data = json.dumps({"server": server, "protocolVersion": "2025-06-18", "websearch": {}})
    path.write_text(data.replace('"portSearchLimit": 1,', '"portSearchLimit": 1e0,'), encoding="utf-8")
    return load_config(path).server


def test_standalone_integral_ports_and_explicit_origins(tmp_path):
    server = _load(tmp_path)
    assert type(server.preferred_port) is int and server.preferred_port == 31814
    assert list(range(server.port_search_limit)) == [0]
    assert server.mcp_path == "/tools/mcp"
    assert server.allowed_origins == ()
    server = _load(tmp_path, allowedOrigins=["HTTPS://例子.测试:443/", "http://[::1]:80"])
    assert server.allowed_origins == ("https://xn--fsqu00a.xn--0zwm56d", "http://[::1]")


@pytest.mark.parametrize("change", [
    {"preferredPort": 31814.5}, {"portSearchLimit": 1.5},
    {"sessionIdleTimeoutSeconds": 10**400},
    {"allowedOrigins": ["https://chat.example:*"]}, {"allowedOrigins": ["not an origin"]},
    {"allowedOrigins": ["https://chat.example", "https://CHAT.example:443/"]},
    {"mcpPath": "/{name:path}"}, {"healthPath": "/{x:bogus}"}, {"healthPath": "/tools/mcp"},
    {"mcpPath": "/tools/../ready"}, {"healthPath": "/ready\n"},
])
def test_standalone_rejects_invalid_endpoints(tmp_path, change):
    with pytest.raises(ValueError):
        _load(tmp_path, **change)
