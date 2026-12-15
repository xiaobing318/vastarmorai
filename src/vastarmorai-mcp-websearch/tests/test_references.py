import codecs
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from vastarmorai_mcp_websearch.config import load_config
from vastarmorai_mcp_websearch.references import MAX_FILE_BYTES, read_reference_block
from vastarmorai_mcp_websearch import engines, search
from vastarmorai_mcp_websearch.serp import Candidate
from vastarmorai_mcp_websearch.server import create_app

from .test_protocol import HEADERS, _connect, _rpc


HEADING = "\n\n可选参考网址（按问题选用）\n"


def _json(*groups, indent=None):
    return json.dumps({"groups": [
        {"name": name, "references": [{"description": label, "url": url} for label, url in entries]}
        for name, entries in groups
    ]}, ensure_ascii=False, indent=indent)


def test_groups_labels_and_urls_keep_order_and_url_syntax(tmp_path, caplog):
    path = tmp_path / "参考网址.json"
    path.write_text(_json(
        ("个人", [("RX", "https://Example.org/info?q=a%2Fb=x;y#spec"), ("rx", "https://example.org/rx#")]),
        ("Other", [("另一个名字", "https://EXAMPLE.org/info?q=a%2Fb=x;y#spec"), ("RX", "http://example.net/next")]),
    ), encoding="utf-8-sig")
    assert read_reference_block(path) == (
        HEADING + "[个人]\nRX = https://example.org/info?q=a%2Fb=x;y#spec\nrx = https://example.org/rx#"
        "\n\n[Other]\nRX = http://example.net/next"
    )
    assert not caplog.records


def test_invalid_public_url_values_are_skipped_without_logging_contents(tmp_path, caplog):
    path = tmp_path / "sites.json"
    invalid = [
        "https://user:private-password@example.org/", "file:///tmp/private",
        "http://localhost/", "http://app.localhost/", "http://printer.local/", "http://intranet/",
        "http://127.0.0.1/", "http://192.168.1.7/", "http://[::1]/", "http://[::ffff:127.0.0.1]/",
        "http://127.1/", "https://broken host/",
    ]
    path.write_text(_json(("invalid", [(str(i), url) for i, url in enumerate(invalid)]),
                          ("valid", [("Help", "https://example.org/")])), encoding="utf-8")
    assert read_reference_block(path) == HEADING + "[valid]\nHelp = https://example.org/"
    assert str(path) in caplog.text and "first at $.groups[0].references[0].url" in caplog.text
    assert "private-password" not in caplog.text


@pytest.mark.parametrize(("contents", "diagnostic"), [
    ("# old\nhttps://example.org/private-token", "invalid JSON at line 1"),
    ("[group]\nprivate-token = https://example.org/", "invalid JSON at line 1"),
    ('{"groups": [], "groups": []}', "duplicate JSON key at $"),
    ('{"groups":[{"name":"a","name":"b","references":[]}]}', "duplicate JSON key at $.groups[0]"),
    ('{"groups":[{"name":"a","references":[{"description":"x","url":"first","url":"second"}]}]}',
     "duplicate JSON key at $.groups[0].references[0]"),
    ("{}", "invalid object fields at $"),
    ('{"groups":[],"private-token":1}', "invalid object fields at $"),
    ('{"groups":"private-token"}', "expected array at $.groups"),
    ('{"groups":[{"name":"a"}]}', "invalid object fields at $.groups[0]"),
    ('{"groups":[{"name":"a","references":{} }]}', "expected array at $.groups[0].references"),
    ('{"groups":[{"name":"a","references":[{"description":"x","url":"u","note":1}]}]}',
     "invalid object fields at $.groups[0].references[0]"),
    (_json(("A", []), ("A", [])), "duplicate group at $.groups[1].name"),
    (_json(("A", [("x", "https://example.org/"), ("x", "https://example.net/")])),
     "duplicate description at $.groups[0].references[1].description"),
    (_json((None, [])), "expected nonempty single-line text at $.groups[0].name"),
    (_json(("A", [("", "x")])), "expected nonempty single-line text at $.groups[0].references[0].description"),
    (_json(("\t", [])), "expected nonempty single-line text at $.groups[0].name"),
    (_json(("group\nname", [])), "expected nonempty single-line text at $.groups[0].name"),
    (_json(("A", [("private\x00token", "x")])), "expected nonempty single-line text at $.groups[0].references[0].description"),
    (_json(("A", [("a\u2028b", "x")])), "expected nonempty single-line text at $.groups[0].references[0].description"),
    (r'{"groups":[{"name":"\ud800","references":[]}]}', "expected nonempty single-line text at $.groups[0].name"),
    (_json(("A", [("x", None)])), "expected string at $.groups[0].references[0].url"),
    (_json(("A", [("x", {"private-token": 0})])), "expected string at $.groups[0].references[0].url"),
    pytest.param("[" * 2050 + "]" * 2050, "at $", id="deep-nesting"),
])
def test_structural_error_disables_only_references(tmp_path, caplog, contents, diagnostic):
    path = tmp_path / "sites.json"
    path.write_text(contents, encoding="utf-8")
    assert read_reference_block(path) == ""
    assert diagnostic in caplog.text and str(path) in caplog.text
    assert "private-token" not in caplog.text


def test_missing_empty_and_invalid_encoded_files_leave_references_optional(tmp_path, caplog):
    path = tmp_path / "sites.json"
    assert read_reference_block(None) == "" and not caplog.records
    assert read_reference_block(path) == "" and str(path) in caplog.text
    caplog.clear()
    for contents in [_json(), _json(("empty", []))]:
        path.write_text(contents, encoding="utf-8")
        assert read_reference_block(path) == "" and not caplog.records
    path.write_bytes(codecs.BOM_UTF8 + b'{\r\n"groups":[\r\n"secret\xff')
    assert read_reference_block(path) == "" and "invalid UTF-8 at line 3" in caplog.text
    assert "secret" not in caplog.text
    assert read_reference_block(tmp_path) == ""


def test_file_size_limit_counts_raw_bytes(tmp_path, caplog):
    path = tmp_path / "sites.json"
    valid = _json(("group", [("url", "https://example.org/")])).encode("utf-8-sig")
    content = valid.ljust(MAX_FILE_BYTES, b" ")
    path.write_bytes(content)
    assert read_reference_block(path) == HEADING + "[group]\nurl = https://example.org/"
    path.write_bytes(content + b" ")
    assert read_reference_block(path) == "" and "exceeds" in caplog.text


def test_url_character_budget_uses_normalized_urls_and_skips_whole_entries(tmp_path, caplog):
    path = tmp_path / "sites.json"
    prefix = "https://example.org/"
    first = prefix + "a" * (1024 - len(prefix))
    second = prefix + "b" * (1024 - len(prefix))
    for url, last in [(second, "second = " + second), (second + "b", "short = " + prefix)]:
        path.write_text(_json(("sites", [("first", first), ("second", url), ("short", prefix)])), encoding="utf-8")
        assert read_reference_block(path) == HEADING + f"[sites]\nfirst = {first}\n" + last
    assert "2048 URL characters limit exceeded" in caplog.text


def test_oversized_first_occurrence_excludes_its_later_duplicate(tmp_path, caplog):
    path = tmp_path / "sites.json"
    url = "https://example.org/"
    path.write_text(_json(("large", [("x" * 4096, url)]), ("small", [("fits", url)])), encoding="utf-8")
    assert read_reference_block(path) == ""
    assert "4096 display characters limit exceeded at $.groups[0].references[0]" in caplog.text
    assert ".url" not in caplog.text


@pytest.mark.asyncio
async def test_render_budget_in_tools_list_counts_group_and_heading(tmp_path):
    path = tmp_path / "sites.json"
    url = "https://example.org/page"
    first = "[A]\nFirst = https://example.net/"
    remaining = 4096 - len(HEADING + first + "\n\n[B]\n = " + url)
    label = "甲" * remaining
    config = _config(tmp_path / "config.json", path.name)
    async with _session(_config(tmp_path / "base.json", None)) as (client, headers, _):
        base = (await _descriptions(client, headers))["web_search"]
    for key, expected in [(label, f"\n\n[B]\n{label} = {url}"), (label + "甲", "\n\n[C]\nx = https://example.com/")]:
        path.write_text(_json(("A", [("First", "https://example.net/")]), ("B", [(key, url)]),
                              ("C", [("x", "https://example.com/")])), encoding="utf-8")
        async with _session(config) as (client, headers, _):
            output = (await _descriptions(client, headers))["web_search"]
            assert output == base + HEADING + first + expected


def _config(path: Path, references_file: str | None):
    settings = {"provider": "auto"}
    if references_file is not None:
        settings["referencesFile"] = references_file
    raw = {
        "server": {
            "name": "vastarmorai-mcp-websearch", "host": "127.0.0.1", "preferredPort": 31813,
            "portSearchLimit": 1, "mcpPath": "/mcp", "healthPath": "/health", "allowedOrigins": [HEADERS["origin"]],
        },
        "protocolVersion": "2025-06-18", "websearch": settings,
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_config(path)


@asynccontextmanager
async def _session(config):
    app = create_app(config)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:31813",
    ) as client:
        response = await _rpc(client, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "references", "version": "1"},
        }, HEADERS)
        headers = HEADERS | {
            "mcp-session-id": response.headers["mcp-session-id"], "mcp-protocol-version": "2025-06-18",
        }
        await _rpc(client, "notifications/initialized", {}, headers, None)
        yield client, headers, response.json()["result"]["instructions"]
        (await client.delete("/mcp", headers=headers)).raise_for_status()


async def _descriptions(client, headers):
    listed = (await _rpc(client, "tools/list", {}, headers)).json()["result"]["tools"]
    return {tool["name"]: tool["description"] for tool in listed}


def _human_descriptions(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"title", "description"} and isinstance(value, str):
                yield value
            else:
                yield from _human_descriptions(value)
    elif isinstance(node, list):
        for item in node:
            yield from _human_descriptions(item)


@pytest.mark.asyncio
async def test_static_tool_and_parameter_descriptions_have_no_website_examples(tmp_path):
    config = _config(tmp_path / "config.json", None)
    async with _session(config) as (client, headers, instructions):
        tools = (await _rpc(client, "tools/list", {}, headers)).json()["result"]["tools"]
    # JSON Schema's $schema is a machine identifier, outside display copy.
    website = re.compile(r"https?://|(?<![\w.-])(?:[a-z0-9-]+\.)+[a-z]{2,}(?![\w-])", re.ASCII | re.I)
    for text in [instructions, *_human_descriptions(tools)]:
        assert not website.search(text), text


@pytest.mark.asyncio
async def test_tools_list_tracks_forty_rows_reordering_and_clearing_on_restart(tmp_path):
    async with _session(_config(tmp_path / "base.json", None)) as (client, headers, _):
        base = (await _descriptions(client, headers))["web_search"]
    path = tmp_path / "sites.json"
    config = _config(tmp_path / "service.json", path.name)
    rows = [(f"入口{i}", f"https://example.org/r/{i}") for i in range(1, 41)]
    forty = _json(("通用资料", rows), ("空组", []), indent=2)
    expected = HEADING + "[通用资料]\n" + "\n".join(f"{label} = {url}" for label, url in rows)
    assert len(forty.encode("utf-8")) <= 16 * 1024
    assert sum(len(url) for _, url in rows) <= 2048 and len(expected) <= 4096

    # Keep the expected output independent of the production reader, including its ordering and empty-group logic.
    reordered = _json(("末项优先", [rows[-1]]), ("空组", []), ("其余", [rows[1], rows[0]]))
    short = (HEADING + "[末项优先]\n入口40 = https://example.org/r/40\n\n"
             "[其余]\n入口2 = https://example.org/r/2\n入口1 = https://example.org/r/1")
    path.write_bytes(_json().encode("utf-8"))
    before = ""
    for updated, after in [(forty, expected), (reordered, short), (_json(("尾部空组", [])), "")]:
        async with _session(config) as (client, headers, _):
            assert (await _descriptions(client, headers))["web_search"] == base + before
            path.write_bytes(updated.encode("utf-8"))
            # Even a fresh connection to the same process sees its startup snapshot.
            reconnected = await _connect(client)
            assert (await _descriptions(client, reconnected))["web_search"] == base + before
            (await client.delete("/mcp", headers=reconnected)).raise_for_status()
        before = after
    async with _session(config) as (client, headers, _):
        assert (await _descriptions(client, headers))["web_search"] == base


@pytest.mark.asyncio
async def test_protocol_exposes_only_startup_references_and_preserves_search(monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "DEFAULT_AUTO_ORDER", ("fixture",))
    monkeypatch.setattr(engines, "ENGINE_CATALOG", {"fixture": {"scope": "general"}})
    config_path = tmp_path / "service.json"
    assert _config(config_path, None).references_file is None
    path = tmp_path / "references.json"
    config = _config(config_path, path.name)
    assert config.references_file == path
    first = "https://example.org/driver"
    second = "https://example.net/new"
    path.write_text(_json(("初始", [("查驱动", first)])), encoding="utf-8")
    queries = []

    async def candidates(name, args):
        queries.append((args["query"], args["domains"]))
        return [Candidate("https://other.net/first", "First", ""), Candidate(first, "Second", "")], []

    monkeypatch.setattr(engines, "search_variant", candidates)
    monkeypatch.setattr(search, "_INTERVAL", 0)
    async with _session(config) as (client, headers, instructions):
        descriptions = await _descriptions(client, headers)
        assert descriptions["web_search"].endswith(HEADING + "[初始]\n查驱动 = " + first)
        assert "资料" in instructions
        assert all(name in instructions for name in descriptions)
        assert "page_unavailable" in descriptions["web_open"] and "字面" in descriptions["web_find"]
        assert "busy" in descriptions["web_search_status"]
        metadata = "\n".join([instructions, *descriptions.values()])
        assert metadata.count(first) == 1 and str(path) not in metadata
        for arguments, expected in [
            ({"query": "ordinary topic"}, ["https://other.net/first", first]),
            ({"query": "chosen site", "domains": ["other.net"]}, ["https://other.net/first"]),
        ]:
            call = await _rpc(client, "tools/call", {"name": "web_search", "arguments": arguments}, headers)
            result = call.json()["result"]["structuredContent"]
            assert [row["url"] for row in result["results"]] == expected
        assert queries == [("ordinary topic", []), ("chosen site", ["other.net"])]
        path.write_text(_json(("新版", [("查帮助", second)])), encoding="utf-8-sig")
        assert await _descriptions(client, headers) == descriptions

    async with _session(config) as (client, headers, _):
        refreshed = await _descriptions(client, headers)
        assert refreshed["web_search"].endswith(HEADING + "[新版]\n查帮助 = " + second)
        assert first not in refreshed["web_search"]
        assert "查驱动" not in refreshed["web_search"]

    path.write_text(second, encoding="utf-8")
    async with _session(config) as (client, headers, _):
        assert second not in (await _descriptions(client, headers))["web_search"]
        assert (await client.get("/health")).json()["status"] == "ok"
        call = await _rpc(client, "tools/call", {"name": "web_search_status", "arguments": {}}, headers)
        assert call.json()["result"]["structuredContent"]["service"] == "ready"
        call = await _rpc(client, "tools/call", {"name": "web_search", "arguments": {"query": "ordinary topic"}}, headers)
        assert call.json()["result"]["structuredContent"]["results"][0]["url"] == "https://other.net/first"
        assert queries[-1] == ("ordinary topic", [])


@pytest.mark.asyncio
async def test_instances_with_identically_named_references_have_distinct_metadata(tmp_path):
    configs = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sites.json").write_text(_json((name, [("提示", f"https://example.org/{name}")])), encoding="utf-8")
        configs.append(_config(directory / "server.json", "sites.json"))
    async with _session(configs[0]) as left, _session(configs[1]) as right:
        for session, name, other in [(left, "first", "second"), (right, "second", "first")]:
            descriptions = await _descriptions(*session[:2])
            assert descriptions["web_search"].endswith(f"[{name}]\n提示 = https://example.org/{name}")
            assert "https://example.org/" + other not in descriptions["web_search"]
