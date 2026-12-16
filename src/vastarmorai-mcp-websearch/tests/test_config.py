import json

import pytest

from vastarmorai_mcp_websearch.config import installation_key_file, load_config, selected_key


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


def test_fallback_defaults_on_and_accepts_only_booleans(tmp_path):
    _load(tmp_path)
    path = tmp_path / "standalone.json"
    assert load_config(path).fallback_to_free is True
    config = json.loads(path.read_text(encoding="utf-8"))
    config["websearch"] = {"provider": "deepseek", "fallbackToFree": False}
    path.write_text(json.dumps(config), encoding="utf-8")
    assert load_config(path).fallback_to_free is False
    config["websearch"]["fallbackToFree"] = "false"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="fallbackToFree"):
        load_config(path)


def test_only_selected_key_is_required_and_unsafe_files_fail_closed(tmp_path, monkeypatch):
    home = tmp_path / "中文 home"
    monkeypatch.setenv("VASTARMORAI_HOME", str(home))
    keys = installation_key_file()
    assert keys == home / "config/vastarmorai-secrets.json"
    assert selected_key("deepseek") is None and not home.exists()
    keys.parent.mkdir(parents=True)
    keys.write_text('{"keys":{"deepseek":"a b","brave":"example"}}', encoding="utf-8-sig")
    assert selected_key("deepseek") is None and selected_key("brave") == "example"
    for malformed in ('{"keys":', '{}', '{"keys":true}', '[]'):
        keys.write_text(malformed, encoding="utf-8")
        assert selected_key("auto") is None
        with pytest.raises(ValueError):
            selected_key("deepseek")
    keys.write_text('{"keys":{"deepseek":"example"}}', encoding="utf-8")
    (tmp_path / "duplicate").hardlink_to(keys)
    with pytest.raises(ValueError):
        selected_key("deepseek")
    keys.unlink()
    try:
        keys.symlink_to(tmp_path / "missing")
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    with pytest.raises(ValueError):
        selected_key("deepseek")
