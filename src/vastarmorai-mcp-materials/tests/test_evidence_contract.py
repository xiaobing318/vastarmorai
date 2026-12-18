"""Keep the model-visible MCP contract consistent with per-topic evidence."""
import json
import re
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from vastarmorai_mcp_materials.server import create_mcp

from .helpers import make_config, write_material
from .test_mcp_server import MCP_HEADERS, _initialize_session, _sse_json


def _call_support(
    client: TestClient, headers: dict[str, str], query: str, limit: int | None, request_id: int = 2,
) -> tuple[dict[str, Any], str]:
    arguments: dict[str, str | int] = {"query": query}
    if limit is not None:
        arguments["limit"] = limit
    response = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
        "params": {"name": "get_service_support_info", "arguments": arguments},
    })
    assert response.status_code == 200
    result = _sse_json(response)["result"]
    assert result["isError"] is False
    assert result["content"][0]["type"] == "text"
    return result["structuredContent"], result["content"][0]["text"]


def test_mcp_video_metadata_and_procedural_queries_remain_distinct(tmp_path: Path) -> None:
    tutorials = {
        "nvidia": ("卸载旧显卡驱动 - N卡篇", "2024-02-04"),
        "amd": ("卸载旧显卡驱动 - A卡篇", "2024-02-04"),
        "driver": ("AMD显卡驱动安装视频教程", "2024-02-04"),
        "card": ("显卡安装视频教程", "2024-07-31"),
    }
    for key, (title, date) in tutorials.items():
        page_details = "\n- 发布账号：示例公众号\n原文播放器标示的时长约为 1 分 15 秒。" if key == "driver" else ""
        write_material(
            tmp_path, f"ServiceSupport/tutorials/{key}.md", title=title,
            source_url=f"https://example.com/tutorials/{key}", body=f"- 发布日期：{date}{page_details}",
            page_type="technical_support_article", transcription_status="source_only",
            source_status="metadata_unchanged", image_transcription_status="not_required",
        )
    write_material(tmp_path, "ServiceSupport/docs/install.md", title="显卡使用说明",
                   source_url="https://example.com/manual", body="安装显卡与安装驱动。", page_type="user_manual")
    write_material(tmp_path, "ServiceSupport/docs/policy.md", title="显卡质保政策",
                   source_url="https://example.com/warranty", body="提供三年质保。", page_type="warranty_policy")
    write_material(tmp_path, "ServiceSupport/docs/display.md", title="花屏怎么办",
                   source_url="https://example.com/display", body="正文未转录。", transcription_status="unverified")
    mcp, _ = create_mcp(make_config(tmp_path))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        for request_id, (query, key) in enumerate((
            ("卸载旧显卡驱动 - N卡篇", "nvidia"), ("卸载旧显卡驱动 - A卡篇", "amd"),
            ("AMD显卡驱动安装视频教程说了什么", "driver"), ("显卡安装视频的链接", "card"),
            ("N卡旧驱动怎么卸载", "nvidia"),
        ), 2):
            title, published_date = tutorials[key]
            exact_url = f"https://example.com/tutorials/{key}"
            structured, text = _call_support(client, headers, query, 5, request_id)
            assert structured["responseMode"] == "metadata_only"
            assert "safeAnswer" not in structured
            assert text.startswith("RESPONSE CONTRACT: metadata_only\n")
            assert "不使用其他结果、通用说明或常识替代" in text
            assert json.loads(text.partition("\n\n")[2]) == structured
            result, = structured["results"]
            scope, = structured["evidenceScopes"]
            assert result["title"] == title
            assert result["bodyStatus"] == scope["status"] == "metadata_only"
            assert result["publishedDate"] == scope["publishedDate"] == published_date
            assert result["sourceUrl"] == scope["sourceUrl"] == exact_url
            assert scope["returned"] and result["content"] == result["excerpt"] == ""
            for item in (result, scope):
                if key == "driver":
                    assert item["publisher"] == "示例公众号" and item["durationSeconds"] == 75
                else:
                    assert "publisher" not in item and "durationSeconds" not in item

        verified, _ = _call_support(client, headers, "如何安装显卡驱动", 1, 7)
        assert "responseMode" not in verified
        assert verified["results"][0]["pageType"] == "user_manual"
        assert verified["results"][0]["content"]

        wrong_vendor, _ = _call_support(client, headers, "NVIDIA显卡驱动安装视频教程", 1, 8)
        assert wrong_vendor["status"] == "no_results" and not wrong_vendor["results"]
        assert "不要用通用手册或其他视频替代" in wrong_vendor["message"]

        mixed, text = _call_support(client, headers, "AMD显卡驱动安装视频教程，质保多久", 1, 9)
        assert mixed["responseMode"] == "partial_evidence"
        assert "metadata_only" in text.partition("\n\n")[0]
        video, warranty = mixed["evidenceScopes"]
        assert video["status"] == "metadata_only" and video["returned"] is False
        assert video["publishedDate"] == "2024-02-04"
        assert video["publisher"] == "示例公众号" and video["durationSeconds"] == 75
        assert warranty["status"] == "verified" and warranty["returned"] is True
        assert mixed["results"][0]["relativePath"] == warranty["relativePath"]
        restricted, text = _call_support(client, headers, "AMD显卡驱动安装视频教程几分钟，花屏怎么办", 1, 10)
        assert restricted["responseMode"] == "source_unverified"
        assert "示例公众号" in restricted["safeAnswer"] and "75 秒" in restricted["safeAnswer"]
        assert text.partition("SAFE_ANSWER:\n")[2] == restricted["safeAnswer"]
        assert client.delete("/mcp", headers=headers).status_code == 200


def test_named_video_duration_uses_player_metadata_and_omits_untranscribed_content(tmp_path: Path) -> None:
    source = "https://example.com/clip"
    path = write_material(
        tmp_path, "SocialMedia/example.md", title="RX 9070 XT 黑神话 FSR 4 测试", source_url=source,
        page_type="product_video_entry", transcription_status="source_only", source_status="metadata_unchanged",
        image_transcription_status="not_required",
        body="示例账号于 2026-03-31 发布《黑神话》。原文播放器标示的时长约为 35 秒。跑分约 9000。",
    )
    write_material(
        tmp_path, "SocialMedia/essay.md", title="RX 9070 XT 黑神话 FSR 4 图文测试", source_url="https://example.com/review",
        page_type="product_review_entry", body="黑神话 FSR 4测试视频多长？该评测运行 5 分钟，获得 95 FPS。",
    )
    query = "RX 9070 XT 黑神话 FSR 4测试视频多长？"
    for explicit, publisher, seconds in ((False, "示例账号", 35), (True, "原视频账号", 34)):
        if explicit:
            raw = path.read_text(encoding="utf-8")
            path.write_text(raw.replace("+++\n", '+++\npublisher = "原视频账号"\nduration_seconds = 34\n', 1), encoding="utf-8")
        mcp, _ = create_mcp(make_config(tmp_path))
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
            headers = _initialize_session(client)
            response = client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "get_social_media_info", "arguments": {"query": query}},
            })
            rpc = _sse_json(response)["result"]
            assert not rpc["isError"]
            text = rpc["content"][0]["text"]
            assert text.startswith("RESPONSE CONTRACT: metadata_only\n") and "durationSeconds" in text.partition("\n\n")[0]
            assert "9000" not in text and "95 FPS" not in text
            assert "内嵌播放器" in text and "微信视频号" in text
            result, = rpc["structuredContent"]["results"]
            assert result["sourceUrl"] == source and result["publisher"] == publisher
            assert result["durationSeconds"] == seconds and result["content"] == result["excerpt"] == ""
            assert client.delete("/mcp", headers=headers).status_code == 200


@pytest.mark.parametrize("limit,total_limit,fault_returned", [
    (1, 24000, False), (2, 24000, True), (5, 24000, True), (None, 24000, True),
    (None, 40, False),
])
def test_mcp_wire_contract_preserves_mixed_and_unverified_topics(
    tmp_path: Path, limit: int | None, total_limit: int, fault_returned: bool,
) -> None:
    artifact_url = "https://example.com/display-fault"
    black_url = "https://example.com/black-screen"
    for name, title, url in (
        ("display", "显卡故障排查--花屏篇", artifact_url),
        ("black", "黑屏怎么办", black_url),
    ):
        write_material(
            tmp_path, f"ServiceSupport/TechnicalSupport/{name}.md",
            title=title, source_url=url, body="正文无法读取。",
            transcription_status="unverified",
        )
    write_material(
        tmp_path, "ServiceSupport/WarrantyPolicy/index.md",
        title="显卡质保政策", source_url="https://example.com/warranty",
        body="显卡提供三年质保。\n\n" + "请按质保政策提供购买凭证。" * 10,
        transcription_status="verified",
    )
    mcp, _ = create_mcp(make_config(tmp_path, total_limit=total_limit))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        initialized = client.post("/mcp", headers=MCP_HEADERS, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "evidence-test", "version": "1"}},
        })
        assert initialized.status_code == 200
        instructions = _sse_json(initialized)["result"]["instructions"]
        assert "partial_evidence" in instructions
        assert "先简短回答" in instructions
        headers = MCP_HEADERS | {
            "mcp-session-id": initialized.headers["mcp-session-id"],
            "mcp-protocol-version": "2025-06-18",
        }
        client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "method": "notifications/initialized",
        })
        structured, text = _call_support(client, headers, "我的 9070 xt 出现花屏，怎么处理？质保多久", limit)
        assert structured["responseMode"] == "partial_evidence"
        assert "safeAnswer" not in structured and "SAFE_ANSWER" not in text
        guidance, _, payload = text.partition("\n\n")
        assert "RESPONSE CONTRACT: partial_evidence" in guidance
        assert "status=verified 且 returned=true" in guidance
        assert guidance.index("先简短回答") < guidance.index("说明限制")
        assert json.loads(payload) == structured
        assert "正文无法读取" not in text
        assert [entry["sourceUrl"] for entry in structured["results"]] == [
            "https://example.com/warranty", *([artifact_url] if fault_returned else []),
        ]
        assert "三年质保" in structured["results"][0]["content"]
        assert "三年质保" in payload
        assert sum(len(entry["content"]) for entry in structured["results"]) <= total_limit
        assert structured["truncated"] is (not fault_returned)
        fault, warranty = structured["evidenceScopes"]
        assert fault["topic"] == "artifacts" and fault["status"] == "unverified"
        assert fault["sourceUrl"] == artifact_url and fault["returned"] is fault_returned
        assert warranty["topic"] == "warranty" and warranty["status"] == "verified"
        assert warranty["returned"] is True

        structured, text = _call_support(client, headers, "花屏和黑屏怎么办", limit, request_id=3)
        assert structured["responseMode"] == "source_unverified"
        assert "RESPONSE CONTRACT: source_unverified" in text
        assert text.partition("SAFE_ANSWER:\n")[2] == structured["safeAnswer"]
        safe_answer = structured["safeAnswer"]
        for source_url in (artifact_url, black_url):
            assert safe_answer.index(f"]({source_url})") < safe_answer.index("尚未核验")
        assert {scope["status"] for scope in structured["evidenceScopes"]} == {"unverified"}
        assert "正文无法读取" not in text and "三年质保" not in text
        assert client.delete("/mcp", headers=headers).status_code == 200


def test_missing_driver_platform_ends_the_local_search() -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    mcp, _ = create_mcp(make_config(root))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        result, text = _call_support(client, headers, "RX 9060 XT LP Linux 驱动", 5)
        assert result["responseMode"] == "partial_evidence"
        scope, = result["evidenceScopes"]
        assert scope["topic"] == "driver" and scope["status"] == "verified" and not scope["returned"]
        _, _, payload = text.partition("\n\n")
        assert "请勿换词重复调用" in result["answerGuidance"]
        assert "没有联网工具时直接说明" in result["answerGuidance"]
        assert "web_search" in result["answerGuidance"] and "web_open" in result["answerGuidance"]
        assert json.loads(payload) == result
        matched, _ = _call_support(client, headers, "RX 9060 XT LP Win11 64 驱动", 5, request_id=3)
        assert "请勿换词重复调用" not in matched["answerGuidance"]
        for request_id, query in enumerate(("RX 9060 XT LP 驱动 25.1.1", "RX 9070 XT Linux 驱动"), 4):
            unclear, _ = _call_support(client, headers, query, 5, request_id=request_id)
            assert unclear["clarification"]
            assert "用户补充前请勿重复检索" in unclear["answerGuidance"]
            assert "结束回答" not in unclear["answerGuidance"]
        assert client.delete("/mcp", headers=headers).status_code == 200


def test_mcp_real_corpus_returns_actionable_references_for_screenshot_question() -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    mcp, _ = create_mcp(make_config(root))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        for request_id, limit in enumerate((1, 2, 5), 2):
            structured, text = _call_support(
                client, headers, "我的 9070 xt 出现花屏，怎么处理？", limit, request_id=request_id,
            )
            assert structured["status"] == "ok"
            article = structured["results"][0]
            assert article["pageType"] == "technical_support_article"
            assert article["transcriptionStatus"] in {"verified", "not_required"}
            assert article["sourceUrl"].startswith("https://")
            assert "responseMode" not in structured and "safeAnswer" not in structured
            assert "SAFE_ANSWER" not in text and json.loads(text) == structured
            assert "先简短回答" in structured["answerGuidance"]
            assert "精确 sourceUrl" in structured["answerGuidance"]
            assert re.search(r"(?:更换|替换|换用|换一)[^\n。]{0,36}(?:线|接口)|换线", article["content"])
            assert re.search(r"驱动[^\n。]{0,36}(?:回滚|回退)|(?:回滚|回退)[^\n。]{0,36}驱动", article["content"])
        assert client.delete("/mcp", headers=headers).status_code == 200


@pytest.mark.parametrize("source_url", ["https://example.com/display-fault", ""])
def test_mcp_wire_unavailable_body_is_never_replaced_by_a_manual(tmp_path: Path, source_url: str) -> None:
    write_material(
        tmp_path, "ServiceSupport/TechnicalSupport/display.md", title="显卡故障排查--花屏篇",
        source_url=source_url, body="旧正文保存了已经失效的排查步骤。", transcription_status="verified",
        source_status="unavailable",
    )
    manual_url = "https://example.com/manual"
    write_material(
        tmp_path, "ServiceSupport/UserManual/index.md", title="显卡使用说明",
        source_url=manual_url, body="已核验的通用安装说明提到花屏。", transcription_status="verified",
    )
    mcp, _ = create_mcp(make_config(tmp_path))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        headers = _initialize_session(client)
        structured, text = _call_support(client, headers, "我的 9070 xt 出现花屏，怎么处理？", None)
        assert structured["responseMode"] == "source_unverified"
        assert structured["results"][0]["sourceStatus"] == "unavailable"
        assert len(structured["evidenceScopes"]) == 1
        scope = structured["evidenceScopes"][0]
        assert scope["status"] == "unverified" and scope["returned"] is True
        assert scope["sourceUrl"] == source_url
        assert "RESPONSE CONTRACT: source_unverified" in text
        safe_answer = structured["safeAnswer"]
        assert text.partition("SAFE_ANSWER:\n")[2] == safe_answer
        if source_url:
            assert safe_answer.index(f"]({source_url})") < safe_answer.index("尚未核验")
        else:
            assert "暂无可用来源链接" in safe_answer
            assert "](" not in safe_answer and "https://" not in safe_answer
        assert "已经失效的排查步骤" not in text and manual_url not in text

        structured, text = _call_support(client, headers, "RX 5090 XT 驱动下载", None, request_id=3)
        assert structured["status"] == "no_results" and structured["results"] == []
        assert structured["message"] and structured["recoveryHints"]
        assert {"responseMode", "safeAnswer", "evidenceScopes"}.isdisjoint(structured)
        assert json.loads(text) == structured
        assert client.delete("/mcp", headers=headers).status_code == 200


@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_mcp_explicit_sku_field_keeps_one_product_identity(limit: int) -> None:
    root = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
    mcp, _ = create_mcp(make_config(root))
    cases = (
        ("get_products_info", "RX9070XT，产品编号AH-9070XT16TVCCBRG8R，长度是多少",
         "AH-9070XT16TVCCBRG8R"),
        ("get_service_support_info", "RX9070XT，产品编号AH-9070XT16TC5BRW7R，驱动下载",
         "AH-9070XT16TC5BRW7R"),
        ("get_products_info", "RX9070XT，产品编号AH-9070XT16TVCCBRG8Q，长度是多少", None),
        ("get_service_support_info", "RX9070XT，产品编号AH-9070XT16TVCCBRG8Q，驱动下载", None),
        ("get_products_info", "RX9060XT，产品编号AH-9070XT16TVCCBRG8R，长度是多少", None),
        ("get_service_support_info", "RX9060XT，产品编号AH-9070XT16TC5BRW7R，驱动下载", None),
        ("get_service_support_info", "RX9070XT，显存：16GB，产品编号：AH-9070XT16TC5BRW7R，驱动下载",
         "AH-9070XT16TC5BRW7R"),
        ("get_service_support_info", "RX9070XT，显存：16GB，产品编号：AH-9070XT16TVCCBRG8Q，驱动下载", None),
        ("get_products_info", "RX9060XT，显存：16GB，产品编号：AH-9070XT16TVCCBRG8R，参数", None),
    )
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        initialized = client.post("/mcp", headers=MCP_HEADERS, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "sku-test", "version": "1"}},
        })
        assert initialized.status_code == 200
        headers = MCP_HEADERS | {
            "mcp-session-id": initialized.headers["mcp-session-id"],
            "mcp-protocol-version": "2025-06-18",
        }
        client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "method": "notifications/initialized",
        })
        for request_id, (name, query, expected) in enumerate(cases, 2):
            response = client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                "params": {"name": name, "arguments": {"query": query, "limit": limit}},
            })
            assert response.status_code == 200
            payload = _sse_json(response)["result"]
            assert payload["isError"] is False
            structured = payload["structuredContent"]
            if expected is None:
                assert structured["status"] == "no_results", query
                assert structured["results"] == []
            else:
                leaf, = structured["results"]
                assert leaf["pageType"] == ("product_detail" if name == "get_products_info" else "driver_entry")
                assert expected in leaf["content"], query
        assert client.delete("/mcp", headers=headers).status_code == 200


@pytest.mark.parametrize("limit", [1, 2, 5])
@pytest.mark.parametrize("query,expected_mode,topics,count", [
    ("RX9070XT掉驱动怎么办，RX9070XT驱动下载，RX9060XT驱动下载",
     "partial_evidence", {"driver", "drop_driver"}, 3),
    ("RX9070XT驱动下载，RX9060XT驱动下载，RX9070XT掉驱动怎么办",
     "partial_evidence", {"driver", "drop_driver"}, 3),
    ("RX9070XT 掉驱动怎么办；另外一台电脑怎样安装显卡驱动",
     "partial_evidence", {"install", "drop_driver"}, 2),
    ("另外一台电脑怎样安装显卡驱动；RX9070XT 掉驱动怎么办",
     "partial_evidence", {"install", "drop_driver"}, 2),
    ("掉驱动怎么办；另一个问题：如何卸载旧显卡驱动",
     "partial_evidence", {"uninstall", "drop_driver"}, 2),
    ("如何卸载旧显卡驱动；另一个问题：掉驱动怎么办",
     "partial_evidence", {"uninstall", "drop_driver"}, 2),
    ("如何安装显卡；另一个问题：黑屏文章的链接是什么",
     "partial_evidence", {"install", "no_display"}, 2),
    ("RX9070XT的保修政策和驱动下载，RX9060XT掉驱动怎么办",
     "partial_evidence", {"warranty", "driver", "drop_driver"}, 3),
    ("RX9070XT掉驱动排查步骤清单",
     "source_unverified", {"drop_driver"}, 1),
])
def test_mcp_keeps_requested_topics_and_body_evidence_contract(
    tmp_path: Path, query: str, expected_mode: str, topics: set[str], count: int, limit: int,
) -> None:
    write_material(
        tmp_path, "ServiceSupport/TechnicalSupport/drop.md",
        title="掉驱动解决办法", source_url="https://example.com/drop",
        body="正文无法读取。", transcription_status="unverified",
    )
    write_material(
        tmp_path, "ServiceSupport/TechnicalSupport/index.md",
        title="技术支持目录", source_url="https://example.com/support",
        body="掉驱动解决办法文章入口。", page_type="catalog",
    )
    write_material(
        tmp_path, "ServiceSupport/TechnicalSupport/black.md",
        title="黑屏故障处理", source_url="https://example.com/black",
        body="正文无法读取。", transcription_status="unverified",
    )
    write_material(
        tmp_path, "ServiceSupport/WarrantyPolicy/index.md",
        title="显卡质保政策", source_url="https://example.com/warranty",
        body="已核验的显卡保修政策。", transcription_status="verified",
    )
    write_material(
        tmp_path, "ServiceSupport/UserManual/index.md",
        title="显卡使用说明", source_url="https://example.com/manual",
        body="安装和卸载显卡驱动的已核验说明。", transcription_status="verified",
    )
    for gpu in ("9070", "9060"):
        write_material(
            tmp_path, f"ServiceSupport/DriverDownload/{gpu}.md",
            title=f"RX {gpu} XT 驱动下载", source_url=f"https://example.com/driver/{gpu}",
            body=f"RX {gpu} XT 的驱动记录。", page_type="driver_entry",
        )
    mcp, _ = create_mcp(make_config(tmp_path))
    with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:8383") as client:
        initialized = client.post("/mcp", headers=MCP_HEADERS, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "topic-test", "version": "1"}},
        })
        assert initialized.status_code == 200
        headers = MCP_HEADERS | {
            "mcp-session-id": initialized.headers["mcp-session-id"],
            "mcp-protocol-version": "2025-06-18",
        }
        client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "method": "notifications/initialized",
        })
        response = client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "get_service_support_info",
                       "arguments": {"query": query, "limit": limit}},
        })
        assert response.status_code == 200
        result = _sse_json(response)["result"]
        assert result["isError"] is False
        structured = result["structuredContent"]
        assert structured["responseMode"] == expected_mode
        assert f"RESPONSE CONTRACT: {expected_mode}" in result["content"][0]["text"]
        scopes = structured["evidenceScopes"]
        assert len(scopes) == count
        assert {scope["topic"] for scope in scopes} == topics
        returned_paths = {entry["relativePath"] for entry in structured["results"]}
        for scope in scopes:
            assert scope["returned"] == (scope["relativePath"] in returned_paths)
            assert scope["status"] == ("unverified" if scope["topic"] in {"drop_driver", "no_display"} else "verified")
            if query.startswith("RX9070XT的保修政策") and scope["topic"] == "driver":
                assert scope["sourceUrl"] == "https://example.com/driver/9070"
        if query.startswith("RX9070XT的保修政策"):
            assert all(entry["sourceUrl"] == "https://example.com/driver/9070"
                       for entry in structured["results"] if entry["pageType"] == "driver_entry")
        if expected_mode == "partial_evidence":
            assert "safeAnswer" not in structured
            assert "status=verified 且 returned=true" in result["content"][0]["text"]
            if query.startswith("RX9070XT掉驱动怎么办，RX9070XT驱动下载"):
                assert [entry["sourceUrl"] for entry in structured["results"]] == [
                    "https://example.com/driver/9070", "https://example.com/driver/9060", "https://example.com/drop",
                ][:limit]
        else:
            assert "https://example.com/drop" in structured["safeAnswer"]
            assert all(entry["sourceUrl"] == "https://example.com/drop" for entry in structured["results"])
        assert client.delete("/mcp", headers=headers).status_code == 200
