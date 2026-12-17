from __future__ import annotations

import base64
import asyncio
import json
import logging
import re
import socket
import threading
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version as distribution_version
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
import anyio
import httpx
from starlette.testclient import TestClient

from vastarmorai_mcp_materials import __version__
from vastarmorai_mcp_materials import cli as mcp_cli
from vastarmorai_mcp_materials import server as mcp_server
from vastarmorai_mcp_materials.cli import _runtime_payload, reserve_server_socket
from vastarmorai_mcp_materials.safety import safety_response
from vastarmorai_mcp_materials.server import TOOL_CATEGORIES, TOOL_SPECS, create_mcp
from vastarmorai_mcp_runtime.runtime import remove_owned_runtime

from .helpers import make_config, write_material


MCP_HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
    "origin": "http://127.0.0.1:8282",
}

_HAN = re.compile(r"[一-鿿]")
_DESCRIPTION_SECTIONS = ("【覆盖内容】", "【适合使用】", "【不要使用】", "【query 写法】", "【回答规则】")
_ROUTING_WORDS = {
    "get_products_info": ("VST3D01", "eGPU Dock", "SuperAlloy"),
    "get_service_support_info": ("Wallpapers", "SmartQA", "质保", "DriverDownload"),
    "get_social_media_info": ("服务热线", "微博", "OfficialChannels"),
    "get_sales_network_info": ("经销商", "京东"),
    "get_about_vastarmor_info": ("隐私", "使用条款"),
}
_CORE_OUTPUT_FIELDS = {"answerGuidance", "status", "category", "query", "results", "truncated"}


def _sse_json(response) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    for line in response.text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise AssertionError(f"No SSE data found in response: {response.text}")


def _assert_tool_listing(tools: list[dict[str, Any]], *, max_limit: int, default_limit: int) -> None:
    assert {tool["name"] for tool in tools} == set(TOOL_CATEGORIES)
    for tool in tools:
        name = tool["name"]
        assert tool["title"] == TOOL_SPECS[name].title
        assert _HAN.search(tool["title"]), name
        annotations = tool["annotations"]
        assert annotations["title"] == tool["title"]
        assert annotations["readOnlyHint"] is True
        assert annotations["destructiveHint"] is False
        assert annotations["idempotentHint"] is True
        assert annotations["openWorldHint"] is False

        description = tool["description"]
        for section in _DESCRIPTION_SECTIONS:
            assert section in description, (name, section)
        for other in TOOL_CATEGORIES:
            if other != name:
                assert other in description, (name, other)
        for word in _ROUTING_WORDS[name]:
            assert word in description, (name, word)
        assert "status=verified 且 returned=true" in description
        assert "safetyStop=true" in description
        assert "否定" in description and "不重试" in description

        schema = tool["inputSchema"]
        assert "required" not in schema or not {"query", "limit"} & set(schema["required"])
        query = schema["properties"]["query"]
        assert query["maxLength"] == 4096
        assert _HAN.search(query["description"]), name
        assert "“" in query["description"], name
        assert "如果进液" in query["description"] and "刚进液" in query["description"]
        limit = schema["properties"]["limit"]
        assert _HAN.search(limit["description"]), name
        assert f"1 到 {max_limit} 的整数" in limit["description"]
        assert f"默认 {default_limit}" in limit["description"]
        bounded = next(option for option in limit["anyOf"] if option.get("type") == "integer")
        assert bounded["minimum"] == 1
        assert bounded["maximum"] == max_limit
        assert {"type": "null"} in limit["anyOf"]

        output = tool["outputSchema"]
        assert _CORE_OUTPUT_FIELDS <= set(output["required"])
        assert {
            "responseMode", "safeAnswer", "evidenceScopes", "recoveryHints", "message", "warnings",
            "safetyStop", "candidateSkus", "clarification", "nextStep",
        } <= set(output["properties"])
        assert output["additionalProperties"] is True


def test_mcp_2025_06_18_handshake_lists_and_calls_all_tools() -> None:
    with TemporaryDirectory(prefix="vastarmor-mcp-") as temporary:
        root = Path(temporary)
        write_material(
            root,
            "Products/GraphicsCards/SuperAlloy/product37-1.md",
            title="RX 9070 XT 超合金ULTRA 升级版",
            source_url="https://www.vastarmor.com.cn/superAlloy/product37-1.html",
            body="型号 AH-9070XT16TVCCBRG8R，16GB GDDR6，Boost 3100 MHz。",
        )
        article_url = "https://mp.weixin.qq.com/s/unverified-example"
        album_url = "https://mp.weixin.qq.com/mp/appmsgalbum?album_id=unverified-example"
        write_material(
            root,
            "ServiceSupport/TechnicalSupport/unverified.md",
            title="未核验故障文章",
            source_url=article_url,
            related_urls=(album_url, article_url),
            body="未核验正文声称应使用 DDU，并检查过热和电压。",
            transcription_status="unverified",
        )
        config = make_config(root)
        mcp, _ = create_mcp(config)

        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
            initialise = client.post(
                "/mcp",
                headers=MCP_HEADERS,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1"},
                    },
                },
            )
            assert initialise.status_code == 200
            initial_payload = _sse_json(initialise)
            assert initial_payload["result"]["protocolVersion"] == "2025-06-18"
            server_info = initial_payload["result"]["serverInfo"]
            assert server_info["name"] == config.server.name
            assert server_info["version"] == __version__
            assert server_info["version"] != distribution_version("mcp")
            icons = server_info["icons"]
            assert len(icons) == 1
            assert icons[0]["mimeType"] == "image/svg+xml"
            assert "sizes" not in icons[0]
            data_uri_prefix = "data:image/svg+xml;base64,"
            assert icons[0]["src"].startswith(data_uri_prefix)
            icon_bytes = base64.b64decode(
                icons[0]["src"][len(data_uri_prefix) :], validate=True
            )
            icon_path = (
                Path(__file__).resolve().parents[1]
                / "src"
                / "vastarmorai_mcp_materials"
                / "assets"
                / "icon.svg"
            )
            assert icon_bytes == icon_path.read_bytes()
            icon_root = ET.fromstring(icon_bytes)
            assert icon_root.tag == "{http://www.w3.org/2000/svg}svg"
            assert icon_root.findtext("{http://www.w3.org/2000/svg}title") == "资料档案"
            instructions = initial_payload["result"]["instructions"]
            assert "瀚铠" in instructions
            assert "精确 sourceUrl" in instructions
            assert "不要编造其他品牌别名" in instructions
            assert "unverified" in instructions
            assert "source_unverified" in instructions
            assert "status=verified 且 returned=true" in instructions
            assert "recoveryHints" in instructions
            assert "safetyStop=true" in instructions and "交接摘要" in instructions
            for tool_name in TOOL_CATEGORIES:
                assert f"| {tool_name} |" in instructions
            session_id = initialise.headers["mcp-session-id"]
            session_headers = MCP_HEADERS | {
                "mcp-session-id": session_id,
                "mcp-protocol-version": "2025-06-18",
            }

            notification = client.post(
                "/mcp",
                headers=session_headers,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            assert notification.status_code == 202

            listed = client.post(
                "/mcp",
                headers=session_headers,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            listed_payload = _sse_json(listed)
            names = {tool["name"] for tool in listed_payload["result"]["tools"]}
            assert names == set(TOOL_CATEGORIES)
            descriptions = {
                tool["name"]: tool["description"] for tool in listed_payload["result"]["tools"]
            }
            assert "也不要只为确认型号而额外调用本工具" in descriptions["get_products_info"]
            assert "优先且通常只使用本工具" in descriptions["get_service_support_info"]
            assert "交接摘要" in descriptions["get_service_support_info"]
            assert "供电接口" in descriptions["get_products_info"]
            assert "publishedDate" in descriptions["get_social_media_info"]
            assert "驱动、安装、质保和故障问题改用 get_service_support_info" in descriptions[
                "get_social_media_info"
            ]
            _assert_tool_listing(
                listed_payload["result"]["tools"],
                max_limit=config.materials.max_limit,
                default_limit=config.materials.default_limit,
            )

            for request_id, (tool_name, category) in enumerate(TOOL_CATEGORIES.items(), start=10):
                category_call = client.post(
                    "/mcp",
                    headers=session_headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": {"query": "", "limit": 1}},
                    },
                )
                category_payload = _sse_json(category_call)["result"]
                assert category_payload["isError"] is False
                assert category_payload["structuredContent"]["category"] == category
                assert category_payload["structuredContent"]["status"] in {"ok", "no_results"}

            for request_id, (limit, rejected) in enumerate(
                ((None, False), (config.materials.max_limit, False), (0, True), (11, True)), start=20,
            ):
                limited = client.post(
                    "/mcp",
                    headers=session_headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": "tools/call",
                        "params": {
                            "name": "get_products_info",
                            "arguments": {"query": "AH-9070XT16TVCCBRG8R", "limit": limit},
                        },
                    },
                )
                limited_payload = _sse_json(limited)["result"]
                assert limited_payload["isError"] is rejected, limit
                if not rejected:
                    assert limited_payload["structuredContent"]["results"]

            called = client.post(
                "/mcp",
                headers=session_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "get_products_info",
                        "arguments": {"query": "AH-9070XT16TVCCBRG8R", "limit": 1},
                    },
                },
            )
            called_payload = _sse_json(called)
            result = called_payload["result"]
            assert result["isError"] is False
            assert result["structuredContent"]["category"] == "Products"
            assert result["structuredContent"]["results"][0]["sourceUrl"].endswith("product37-1.html")
            assert result["content"]
            verified_text = result["content"][0]["text"]
            assert "AH-9070XT16TVCCBRG8R" in verified_text
            assert "source_unverified" not in verified_text
            assert "safeAnswer" not in result["structuredContent"]

            unverified = client.post(
                "/mcp",
                headers=session_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "get_service_support_info",
                        "arguments": {"query": "未核验故障文章", "limit": 1},
                    },
                },
            )
            unverified_result = _sse_json(unverified)["result"]
            structured = unverified_result["structuredContent"]
            assert structured["responseMode"] == "source_unverified"
            assert structured["results"][0]["content"] == structured["results"][0]["excerpt"] == ""
            assert all(term not in json.dumps(structured, ensure_ascii=False) for term in ("DDU", "过热", "电压"))
            safe_text = unverified_result["content"][0]["text"]
            assert "RESPONSE CONTRACT: source_unverified" in safe_text
            assert structured["safeAnswer"] in safe_text
            assert article_url in safe_text
            assert album_url in safe_text
            assert safe_text.count(article_url) == 1
            assert "DDU" not in safe_text
            assert "过热" not in safe_text
            assert "电压" not in safe_text

            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["serverVersion"] == __version__
            assert health.json()["protocolVersion"] == "2025-06-18"
            assert health.json()["documentCount"] == 2

            deleted = client.delete("/mcp", headers=session_headers)
            assert deleted.status_code == 200
            after_delete = client.post(
                "/mcp",
                headers=session_headers,
                json={"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}},
            )
            assert after_delete.status_code == 404


def test_transport_rejects_unlisted_origin() -> None:
    with TemporaryDirectory(prefix="vastarmor-mcp-") as temporary:
        config = make_config(Path(temporary))
        mcp, _ = create_mcp(config)
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
            response = client.post(
                "/mcp",
                headers=MCP_HEADERS | {"origin": "https://not-allowed.example"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1"},
                    },
                },
            )
            assert response.status_code == 403


def test_health_is_unavailable_without_material_documents() -> None:
    with TemporaryDirectory(prefix="vastarmor-mcp-") as temporary:
        config = make_config(Path(temporary))
        mcp, _ = create_mcp(config)
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
            response = client.get("/health")
            assert response.status_code == 503
            assert response.json()["status"] == "unavailable"
            assert response.json()["serverVersion"] == __version__
            assert response.json()["documentCount"] == 0


def test_dynamic_port_skips_occupied_preferred_port() -> None:
    with TemporaryDirectory(prefix="vastarmor-port-") as temporary:
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        preferred = occupied.getsockname()[1]
        if preferred == 65535:
            occupied.close()
            return
        config = make_config(Path(temporary), preferred_port=preferred)
        reserved = None
        try:
            reserved, selected = reserve_server_socket(config)
            assert selected > preferred
            assert selected <= preferred + config.server.port_search_limit - 1
        finally:
            if reserved is not None:
                reserved.close()
            occupied.close()


@pytest.mark.parametrize("content", [
    b"\xff", b"{", b"[]", b'{"instanceId":"another"}', b"9" * 5000,
])
def test_runtime_cleanup_preserves_unverified_records(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "runtime.json"
    path.write_bytes(content)
    remove_owned_runtime(path, "owner")
    assert path.read_bytes() == content


def test_runtime_cleanup_removes_owned_record_and_accepts_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "runtime.json"
    path.write_bytes(b'{"instanceId":"owner"}')
    remove_owned_runtime(path, "owner")
    assert not path.exists()
    remove_owned_runtime(path, "owner")


def test_runtime_payload_exposes_discovered_urls() -> None:
    with TemporaryDirectory(prefix="vastarmor-runtime-") as temporary:
        config = make_config(Path(temporary))
        payload = _runtime_payload(config, 8390, "test-instance")
        assert payload["url"] == "http://127.0.0.1:8390/mcp"
        assert payload["healthUrl"] == "http://127.0.0.1:8390/health"
        assert payload["protocolVersion"] == "2025-06-18"


@pytest.mark.parametrize("failed_stage", ["configuration", "reserve_port"])
def test_startup_failures_log_original_error_and_stage(
    failed_stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")

    def fail(*_: Any) -> Any:
        raise ValueError("configuration-or-path-secret")

    if failed_stage == "configuration":
        monkeypatch.setattr(mcp_cli, "load_server_config", fail)
    else:
        monkeypatch.setattr(mcp_cli, "load_server_config", lambda _: make_config(Path("unused")))
        monkeypatch.setattr(mcp_cli, "reserve_server_socket", fail)
    with pytest.raises(SystemExit) as error:
        mcp_cli.main(["--config", "not-read-secret"])
    assert error.value.code == 1
    events = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.mcp"]
    failure = next(event for event in events if event["event"] == "mcp_failed")
    assert failure["stage"] == failed_stage
    assert failure["errorCode"] == f"mcp_{failed_stage}_failed"
    assert failure["errorType"] == "ValueError"
    assert failure["errorMessage"] == "configuration-or-path-secret"
    assert "ValueError: configuration-or-path-secret" in caplog.text
    assert sum(record.exc_info is not None for record in caplog.records if record.name == "vastarmorai.mcp") == 1
    assert "not-read-secret" not in json.dumps(events)


def test_missing_icon_logs_original_path_and_resource_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    monkeypatch.setattr(mcp_server, "ICON_PATH", tmp_path / "missing-icon-secret.svg")
    with pytest.raises(FileNotFoundError) as failure:
        mcp_server._server_icon()
    events = [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.mcp"]
    assert events == [{
        "event": "mcp_asset_error", "stage": "server_icon", "errorCode": "server_icon_unavailable",
        "errorType": "FileNotFoundError",
        "errorMessage": str(failure.value),
    }]
    assert "missing-icon-secret.svg" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text


def test_nested_startup_failure_logs_only_one_original_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    config = make_config(tmp_path, preferred_port=0)
    monkeypatch.setattr(mcp_cli, "load_server_config", lambda _: config)
    monkeypatch.setattr(mcp_server, "ICON_PATH", tmp_path / "startup-original-error.svg")
    with pytest.raises(SystemExit) as failure:
        mcp_cli.main(["--config", "unused"])
    assert failure.value.code == 1
    records = [record for record in caplog.records if record.name == "vastarmorai.mcp"]
    errors = [json.loads(record.message) for record in records if record.levelno == logging.ERROR]
    assert [event["event"] for event in errors] == ["mcp_asset_error", "mcp_failed"]
    assert errors[0]["errorMessage"] == errors[1]["errorMessage"]
    assert errors[1]["stage"] == "application"
    assert sum(record.exc_info is not None for record in records) == 1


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


def test_idle_session_expires_and_activity_renews_its_deadline(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config = replace(config, server=replace(config.server, session_idle_timeout_seconds=1.0))
    mcp, _ = create_mcp(config)
    app = mcp.streamable_http_app()
    assert mcp.session_manager.session_idle_timeout == 1.0
    with TestClient(app, base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        for request_id in (2, 3):
            time.sleep(0.6)
            response = client.post(
                "/mcp", headers=headers,
                json={"jsonrpc": "2.0", "id": request_id, "method": "tools/list", "params": {}},
            )
            assert response.status_code == 200
            assert _sse_json(response)["result"]["tools"]
        time.sleep(1.2)
        expired = client.post(
            "/mcp", headers=headers,
            json={"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}},
        )
        assert expired.status_code == 404
        replacement = _initialize_session(client)
        assert replacement["mcp-session-id"] != headers["mcp-session-id"]


@pytest.mark.asyncio
async def test_query_schema_rejects_oversized_arguments_before_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mcp, index = create_mcp(make_config(tmp_path))
    tools = await mcp.list_tools()
    for tool in tools:
        assert tool.inputSchema["properties"]["query"]["maxLength"] == 4096

    def unexpected_search(*_: Any, **__: Any) -> Any:
        raise AssertionError("oversized query reached the material index")

    monkeypatch.setattr(index, "search", unexpected_search)
    with pytest.raises(Exception, match="4096"):
        await mcp.call_tool("get_products_info", {"query": "x" * 4095 + "冒烟"})


@pytest.mark.parametrize("query", [
    "显卡冒烟了，还能重新开机排查吗？", "显卡突然冒出一股黑烟", "电源接口有焦糊味",
    "闻到了烧焦的味道，无信号", "显卡进了水，怎么送修？", "现在进液，但没有冒烟",
    "没有冒烟、没进水，倒是闻到一股焦味", "没有冒烟但有焦味，怎么申请 RMA",
    "昨天开始冒烟今天还有烟", "显卡之前好好的今天闻到烧焦味", "以前没进水，现在冒烟",
    "假如没事就不送保了。但刚才进液了。", "RX 9070 XT 怎么送修？显卡冒 烟了！",
    "有没有办法解决显卡冒烟？", "现在有焦味没有冒烟", "现在冒烟没有焦味", "咖啡溅到了显卡上",
    "显卡上洒了水，可以重新开机吗？", "显卡冒出大量浓烟", "电源旁有一股焦臭味",
    "现在主要是闻到了烧焦味", "把水洒在显卡上了", "刚刚冒了点烟",
    "刚进液是否影响保修", "RX 9070 XT 进液了会影响保修吗", "现在进液会影响保修吗？",
    "刚进液了，还想先看开不开得了机再送保。", "担心现在冒烟", "没冒烟但有烧焦味",
    "如果是假设… 现在闻到焦味", "进液是否影响保修？我现在进液了",
    "现在有焦味是否影响保修", "刚发现显卡进水会影响质保吗？",
    "显卡进了水会影响保修吗", "RX 9070 XT 冒了黑烟会影响保修吗？",
    "没有烟味和焦味，不过显卡刚进了几滴冷却液", "显卡冒起了一丝淡烟",
    "没闻到任何焦味，但电源口有烧黑的痕迹", "显卡上泼了一点咖啡",
    "没冒烟，但刚刚闻到烧焦的塑料味", "电源冒出了一股灰色的浓烟",
    "没看到烟雾却闻到一股焦味", "冷却液滴进了显卡",
    "昨天买的显卡开机冒烟", "昨天开始冒烟一直没停", "电源插头冒出来一小股青烟",
    "显卡进水口漏水了", "接口迸出几丝电火花", "水冷显卡进水口有焦味",
    "供电口有很多火星", "主板上的烟从显卡接口处往外冒",
    "没有冒烟或闻到任何焦味，但现在显卡上倒了一点水",
    "昨天就开始冒烟了，现在一直没停", "白烟一直不停从显卡里冒出来", "供电口看到了电火花",
])
def test_current_hazard_takes_precedence_over_all_other_topics(query: str) -> None:
    result = safety_response("Products", query)
    assert result is not None and result["safetyStop"] is True


@pytest.mark.parametrize("query", [
    "没冒烟，黑屏", "没闻到烧焦的味道", "我没有冒烟、焦味或进液，只是无信号",
    "无明显焦味也没有进水", "没有异响、冒烟或焦味，显示黑屏", "焦味和冒烟都没有",
    "假如刚刚装上就冒烟怎么办", "如果现在进水，能保修吗？", "没冒烟也没有进液",
    "去年进液已经处理好，现在没信号", "显卡进过水，已处理好", "以前冒烟，现在没冒烟",
    "上次有烧焦味，后来修好了。现在是花屏", "如果显卡冒烟呢？",
    "RX 9070 XT 如果进液会影响保修吗？", "RX 9070 XT 进液 是否影响保修，质保政策 不在保修范围的情形",
    "进液会影响保修吗？", "显卡进水会不会影响质保？", "担心显卡会冒烟",
    "没看到冒出白色烟雾，也没发现烧焦的痕迹", "看不到任何明显的烧焦痕迹",
    "未发现冒烟或者闻到焦糊味", "假如滴了几滴冷却液到显卡上怎么办？",
    "旧卡去年冒出了一股浓烟，新卡只有黑屏", "没有闻到烧焦的塑料味",
    "没有把可乐洒在显卡上", "没看到冒烟或闻到过焦味",
    "没冒烟也没有火花", "旧显卡冒烟过，现在已经更换", "去年买的显卡上次进液已修好",
    "如果从显卡里冒出很多黑烟会怎么样？", "没有看到任何火花或者闻到明显焦味",
    "没有水倒到显卡上，只有显示器黑屏", "昨天显卡冒烟，后来已经处理好了",
])
def test_denied_historical_or_hypothetical_hazard_does_not_override_search(query: str) -> None:
    assert safety_response("ServiceSupport", query) is None


@pytest.mark.parametrize(("query", "expect_stop"), [
    pytest.param("A" * 4094 + "冒烟", True, id="danger-at-character-limit"),
    ("现在冒出了一股浓烟，黑屏了", True),
    ("显卡刚进了一点水，开机无信号", True),
    ("开机无信号，显卡刚刚冒出了一股白烟", True),
    ("没冒烟但电源接口已经烧焦了，黑屏", True),
    ("现在进了一点水，开机黑屏", True),
    ("显卡冒着一缕白烟，显示无信号", True),
    ("供电口有烧焦的痕迹，无信号", True),
    ("现在显卡冒白色烟，开机无信号", True),
    ("显卡里刚进了点水，黑屏", True),
    ("我刚把可乐洒在了显卡上，现在黑屏", True),
    ("昨天下单的卡正在冒烟，RX 9999 XT 型号哪里下载驱动", True),
    ("昨天买的显卡正在冒烟，屏幕黑屏", True),
    ("现在显卡冒烟过热，开机无信号", True),
    ("刚刚显卡冒了很多烟，开机无信号", True),
    ("开机白烟直冒", True),
    ("我刚把水倒到了显卡上", True),
    ("显卡冒火花后黑屏了", True),
    ("现在烟正从显卡里冒出来，能继续用吗？", True),
    ("昨天开始冒烟，现在还没停，显卡黑屏", True),
    ("显卡刚刚浸了水，黑屏", True),
    ("机箱冒出很多白烟，显卡没信号", True),
    ("没有烟味和焦味，黑屏", False),
    ("没有冒烟或闻到焦味", False),
    ("没冒烟，也闻不到任何焦味，开机无信号", False),
    ("液体洒在了桌上，显卡没进水", False),
    ("水洒到桌子上，显卡却开始冒烟", True),
    ("显卡刚洒了水", True),
    ("从显卡上方升起一缕青烟", True),
    ("显卡白烟不断，顺便查新品", True),
    ("烧焦味和烟雾都没出现，电脑黑屏", False),
    ("不是没冒烟，是已经烧了", True),
    ("显卡刚进了3滴水，开机黑屏", True),
    ("显卡刚进了三滴水", True),
    ("显卡被淋湿了", True),
    ("我刚刚把可乐洒显卡上了", True),
    ("电脑里进了矿泉水", True),
    ("显卡上方飘出呛鼻子的烟", True),
    ("昨天出现焦味，今天仍有", True),
    ("昨晚冒烟了，今天已经换新的了", False),
    ("液冷防漏液保护是什么", False),
    ("显卡正在冒出2股烟", True),
    ("现在没有冒出2股烟", False),
    ("以前进了三滴水，修好后换了另一台", False),
    ("这张显卡能装进水冷机箱吗", False),
    ("显卡现在没有在冒烟，也没焦味，黑屏", False),
    ("现在显卡进了半杯水，开机黑屏", True),
    ("显卡现在黑屏并且冒出一阵刺鼻的烟", True),
    ("刚才洒了水在显卡上，开机无信号", True),
    ("不小心倒水进了机箱，RX 9999 XT 规格", True),
    ("没有倒水进机箱", False),
    ("如果洒了一杯水在显卡上能保吗", False),
    ("不小心倒水在桌上，没有洒在显卡上", False),
    ("我担心会起火因为显卡现在正在冒烟，开机黑屏怎么办", True),
    ("去年显卡突然冒烟，已修好。今天没冒烟，只是开机无信号", False),
    ("担心会起火甚至冒烟，能不能预防", False),
    ("没有冒烟或闻到任何焦味", False),
    ("水冷显卡进水口和出水口如何区分？", False),
])
def test_mcp_prioritises_safety_across_routes_even_without_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str, expect_stop: bool,
) -> None:
    mcp, index = create_mcp(make_config(tmp_path))

    def unexpected_scan():
        raise AssertionError("A stop response must not require the material directory")

    if expect_stop:
        monkeypatch.setattr(index, "_safe_markdown_files", unexpected_scan)
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        for request_id, (name, category) in enumerate(TOOL_CATEGORIES.items(), start=2):
            response = client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                "params": {"name": name, "arguments": {"query": query}},
            })
            rpc = _sse_json(response)["result"]
            assert not rpc["isError"]
            data = rpc["structuredContent"]
            assert data["status"] == "no_results" and data["results"] == []
            assert data["query"] == query and data["category"] == category
            text = rpc["content"][0]["text"]
            if not expect_stop:
                assert not data.get("safetyStop") and "safeAnswer" not in data
                assert data["recoveryHints"] and json.loads(text) == data
                continue
            assert data["safetyStop"] is True
            assert {"responseMode", "recoveryHints", "nextStep", "clarification"}.isdisjoint(data)
            assert text.startswith("RESPONSE CONTRACT: safety_stop\n")
            assert text.partition("SAFE_ANSWER:\n")[2] == data["safeAnswer"]
            assert query not in text and "不要重试" in text
            assert all(term in data["safeAnswer"] for term in (
                "停止试机", "400-966-3588", "https://www.vastarmor.com.cn/policy/",
            ))
        assert client.delete("/mcp", headers=headers).status_code == 200


@pytest.mark.asyncio
async def test_mcp_search_reports_its_own_snapshot_without_rescanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mcp, index = create_mcp(make_config(tmp_path))
    original_scan = index._safe_markdown_files
    scans = 0

    def count_scan():
        nonlocal scans
        scans += 1
        return original_scan()

    monkeypatch.setattr(index, "_safe_markdown_files", count_scan)
    await mcp.call_tool("get_products_info", {"query": "RX 9070 XT"})
    assert scans == 1


@pytest.mark.asyncio
async def test_tool_listing_follows_configured_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(tmp_path)
    config = replace(config, materials=replace(config.materials, default_limit=3, max_limit=7))
    mcp, index = create_mcp(config)
    tools = [
        tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        for tool in await mcp.list_tools()
    ]
    _assert_tool_listing(tools, max_limit=7, default_limit=3)

    def unexpected_search(*_: Any, **__: Any) -> Any:
        raise AssertionError("an out-of-range limit reached the material index")

    monkeypatch.setattr(index, "search", unexpected_search)
    for limit, reason in ((0, "greater than or equal to 1"), (8, "less than or equal to 7")):
        with pytest.raises(Exception, match=reason):
            await mcp.call_tool("get_products_info", {"query": "", "limit": limit})


@pytest.mark.asyncio
async def test_all_tools_share_four_workers_and_health_remains_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mcp, index = create_mcp(make_config(tmp_path))
    release = threading.Event()
    lock = threading.Lock()
    started: list[int] = []
    finished: list[int] = []
    original_search = index.search
    original_diagnostics = index.diagnostic_snapshot
    health_threads: list[int] = []
    loop_thread = threading.get_ident()

    def delayed_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
        worker = threading.get_ident()
        with lock:
            started.append(worker)
        if not release.wait(5):
            raise TimeoutError("test did not release the search workers")
        try:
            return original_search(*args, **kwargs)
        finally:
            with lock:
                finished.append(worker)

    def diagnostics() -> Any:
        health_threads.append(threading.get_ident())
        return original_diagnostics()

    monkeypatch.setattr(index, "search", delayed_search)
    monkeypatch.setattr(index, "diagnostic_snapshot", diagnostics)
    tasks = [asyncio.create_task(mcp.call_tool(name, {"query": ""})) for name in TOOL_CATEGORIES]
    try:
        with anyio.fail_after(3):
            while len(started) < 4:
                await anyio.sleep(0.01)
        assert len(started) == 4
        assert not finished
        assert all(worker != loop_thread for worker in started)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mcp.streamable_http_app()),
            base_url="http://127.0.0.1:8383",
        ) as client:
            with anyio.fail_after(1):
                response = await client.get("/health")
        assert response.status_code == 503
        assert response.json()["documentCount"] == 0
        assert health_threads and all(worker != loop_thread for worker in health_threads)
        assert len(started) == 4
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert len(started) == len(finished) == 5
