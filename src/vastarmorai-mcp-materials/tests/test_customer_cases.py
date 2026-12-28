"""Exercise what the customer service tools can establish from the shipped corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from vastarmorai_mcp_materials.materials import MaterialIndex, _prepare_query

from .helpers import make_config


ROOT = Path(__file__).resolve().parents[2] / "vastarmorai-materials"


@pytest.fixture(scope="module")
def index() -> MaterialIndex:
    return MaterialIndex(make_config(ROOT).materials)


@pytest.mark.parametrize(("query", "facts"), [
    ("RX 9070 XT 怎么送修", ("个人送保流程", "随产品附上清单")),
    ("RX 9070 XT RMA", ("VARMARecord_edit", "邮件答复地址")),
    ("RX 9070 XT 送保", ("仅寄送显卡", "防静电措施")),
    ("AH-9060XTLP16TSSB3N 返修", ("保护包装", "故障描述")),
    ("工包卡保几年", ("工包卡为两年质保",)),
    ("大陆买的显卡保多久", ("中国大陆", "自销售日起三年", "正常使用")),
    ("显卡过保了还能保修吗", ("超出质保期",)),
    ("挖矿影响质保吗", ("非挖矿专用卡", "不提供任何质保服务")),
    ("显卡私自修改 BIOS 还能保修吗", ("私自修改 BIOS",)),
    ("防拆贴丢失影响保修吗", ("防拆贴破损、丢失",)),
    ("PCB 物理损伤能保修吗", ("PCB 板变形", "物理损伤")),
    ("换散热片后能否保修", ("更换组件器件", "造成无法复原")),
    ("运费谁出", ("寄来运费由消费者负责", "寄回由瀚铠负责")),
    ("送修期限多长", ("14 天内未到货", "需要重新申请")),
    ("送修审核要多久", ("工作日 24 小时内答复审核通知结果", "未在这里承诺维修完成时间")),
    ("送修外箱要标什么", ("外箱标示 RMA NO",)),
    ("送修时主板一起寄吗", ("只寄显卡", "不寄主板")),
    ("个人送保需要哪些凭证", ("产品序列条码特写", "有效购买凭证")),
    ("RMA 表单上传照片多大", ("2MB", "10MB", "实际校验")),
])
def test_warranty_and_rma(index: MaterialIndex, query: str, facts: tuple[str, ...]) -> None:
    response = index.search("ServiceSupport", query)
    assert response["status"] == "ok"
    first = response["results"][0]
    assert first["pageType"] == "warranty_policy"
    assert first["sourceUrl"].endswith("/policy/")
    for fact in facts:
        assert fact in first["content"]


def test_followups_keep_the_scope_of_the_evidence(index: MaterialIndex) -> None:
    driver = index.search("ServiceSupport", "RX 9060 XT LP 驱动下载")
    assert "操作系统" in driver["clarification"]
    assert "此前型号、新系统" in driver["answerGuidance"]
    assert "get_service_support_info" in driver["answerGuidance"]
    for platform in ("Win11 64", "Linux"):
        selected = index.search("ServiceSupport", f"RX 9060 XT LP {platform} 驱动")
        assert "此前型号、新系统" not in selected["answerGuidance"]
    fit = index.search("Products", "RX 9060 XT LP 挡片 安装 尺寸")
    assert "测量口径" in fit["answerGuidance"]
    warranty = index.search("ServiceSupport", "工包卡质保，私自修改BIOS是否保修")
    assert "实际认定由售后核实" in warranty["answerGuidance"]
    assert "原样保留数字、单位和限定语" in warranty["answerGuidance"]
    fault = index.search("ServiceSupport", "RX 9060 XT 游戏卡顿")
    assert "原症状和新反馈重新调用" in fault["answerGuidance"]
    assert "不能据此确诊或排除" in fault["answerGuidance"]


@pytest.mark.parametrize("query", ["审核通知需要几个工作日", "申请后多久收到审核通知？", "申请后14天能寄吗？"])
def test_time_units_follow_the_returned_policy_even_without_warranty_keywords(index: MaterialIndex, query: str) -> None:
    reply = index.search("ServiceSupport", query)
    assert reply["results"][0]["pageType"] == "warranty_policy"
    assert "原样保留数字、单位和限定语" in reply["answerGuidance"]


def test_driver_followup_preserves_the_requested_release(index: MaterialIndex) -> None:
    original = index.search("ServiceSupport", "RX 9060 XT LP 驱动 25.1.1")
    assert "操作系统" in original["clarification"]
    assert "保留用户已指定的驱动版本" in original["answerGuidance"]
    followup = index.search("ServiceSupport", "RX 9060 XT LP 驱动 Win11 64 25.1.1")
    assert followup["responseMode"] == "partial_evidence"
    assert not followup["evidenceScopes"][0]["returned"]
    assert "clarification" not in followup


@pytest.mark.parametrize("outcome", ["驱动回滚后症状消失", "回滚驱动后症状消失"])
def test_driver_rollback_feedback_is_not_a_download_request(index: MaterialIndex, outcome: str) -> None:
    query = f"RX 9060 XT LP 花屏，{outcome}"
    report = index.search("ServiceSupport", query)
    assert [row["pageType"] for row in report["results"]] == ["technical_support_article"]
    assert "操作系统" not in report.get("clarification", "")
    mixed = index.search("ServiceSupport", query + "，还要下载驱动")
    assert {row["pageType"] for row in mixed["results"]} >= {"technical_support_article", "driver_entry"}


@pytest.mark.parametrize("query", ["工包卡改过 BIOS 能保吗", "保修期内显卡有划痕一定能送保吗"])
def test_eligibility_guidance_separates_policy_from_case_decisions(index: MaterialIndex, query: str) -> None:
    response = index.search("ServiceSupport", query)
    assert response["results"][0]["pageType"] == "warranty_policy"
    guidance = response["answerGuidance"]
    assert "首句先说明个案的实际认定由售后核实" in guidance
    assert "全文不得直接判定个案" in guidance and "除外条件" in guidance


def test_repair_progress_needs_official_handoff(index: MaterialIndex) -> None:
    response = index.search("ServiceSupport", "维修进度怎么查")
    first = response["results"][0]
    assert first["pageType"] == "warranty_policy"
    assert "400-966-3588" in first["content"] and "09:30–17:30" in first["content"]
    assert "不承诺个案资格" in response["answerGuidance"]
    assert "无法代办" in response["nextStep"] and "交接摘要" in response["nextStep"]


@pytest.mark.parametrize("query", ["VST3D01 质保多久", "扩展坞能送保吗"])
def test_dock_warranty_needs_separate_confirmation(index: MaterialIndex, query: str) -> None:
    response = index.search("ServiceSupport", query)
    assert response["status"] == "no_results" and not response["results"]
    assert response["nextStep"] and "扩展坞" in response["message"]
    assert "web_search" in response["nextStep"] and "web_open" in response["nextStep"]


def test_only_uncovered_questions_use_web_fallback(index: MaterialIndex) -> None:
    missing = index.search("Products", "RX 9999 XT")
    assert "web_search" in missing["recoveryHints"][0]
    comparison = index.search("Products", "RX 9070 XT 和 RX 9999 XT 对比")
    assert "web_search" in comparison["answerGuidance"] and "web_open" in comparison["answerGuidance"]
    assert "web_search" not in index.search("ServiceSupport", "工包卡保几年")["answerGuidance"]
    assert "web_search" not in index.search("ServiceSupport", "Windows 11 驱动下载")["answerGuidance"]


@pytest.mark.parametrize(("query", "sku", "facts"), [
    ("RX 9060 XT LP 装小机箱尺寸", "AH-9060XTLP16TSSB3N", ("186*69.5*41mm", "不含挡片")),
    ("RX 9060 XT LP 供电接口", "AH-9060XTLP16TSSB3N", ("550W", "8 pin x 1")),
    ("RX 9060 XT LP 风扇不转", "AH-9060XTLP16TSSB3N", ("风扇温控启停 | YES",)),
    ("RX 9060 XT 8GB 合金白色", "AH-9060XT8DCBRW4N", ("235.9 mm",)),
    ("RX 9070 XT 星空电源", "AH-9070XT16TSPR5N", ("750W", "8 pin x 2")),
    ("RX 9070 XT 合金供电", "AH-9070XT16TC1BR7N", ("750W", "8 pin x 3")),
    ("RX 9070 XT 超合金PRO 红色", "AH-9070XT16TVCC5BR8NJ", ("800W", "8 pin x 3")),
    ("RX 9070 XT 超合金ULTRA 升级版", "AH-9070XT16TVCCBRG8R", ("800W", "8 pin x 3")),
    ("RX 9070 GRE 合金 PRO 白色", "AH-9070GRE12TCPRW3RJ", ("700W", "8 pin x 2")),
    ("RX 9070 超合金PRO 白色", "AH-907016TCPRW3R", ("650W",)),
    ("RX 7800 XT 合金白色", "AH-78XT16TCBRW", ("700W",)),
    ("RX 7900 XT 星空", "AH-79XT20TSBR", ("800W",)),
    ("VST3D01 接口", "VST3D01", ("USB-C", "TBT3/USB4")),
])
def test_board_specifications(index: MaterialIndex, query: str, sku: str, facts: tuple[str, ...]) -> None:
    first = index.search("Products", query)["results"][0]
    assert first["pageType"] == "product_detail"
    assert sku in first["content"]
    for fact in facts:
        assert fact in first["content"]


@pytest.mark.parametrize("query", [
    "RX 9070 XT AH-9060XTLP16TSSB3N 参数",
    "RX 9060 XT LP 8GB",
    "RX 9070 XT 32GB 合金",
])
def test_conflicting_identifiers_do_not_borrow_other_specs(index: MaterialIndex, query: str) -> None:
    response = index.search("Products", query)
    assert response["status"] == "no_results" and not response["results"]


def test_same_gpu_needs_board_identification(index: MaterialIndex) -> None:
    response = index.search("Products", "9070 XT 要多大电源")
    candidates = set(response["candidateSkus"])
    assert len(candidates) == 8
    assert {"AH-9070XT16TSPR5N", "AH-9070XT16TVCC5BR8NJ"} <= candidates
    assert "SKU" in response["clarification"]
    boards = [item["content"] for item in response["results"] if item["pageType"] == "product_detail"]
    assert any("750W" in board and "8 pin x 2" in board for board in boards)
    assert any("800W" in board and "8 pin x 3" in board for board in boards)


@pytest.mark.parametrize(("other", "limit", "status", "returned"), [
    ("RX 9999 XT", 5, "no_results", False),
    ("RX 9060 XT LP", 5, "verified", True),
    ("RX 9060 XT LP", 1, "verified", False),
])
def test_comparison_covers_each_target(
    index: MaterialIndex, other: str, limit: int, status: str, returned: bool,
) -> None:
    response = index.search("Products", f"RX 9070 XT 与 {other} 对比", limit=limit)
    first, second = response["evidenceScopes"]
    assert "9070" in first["query"] and other.split()[1] in second["query"]
    assert first["status"] == "verified" and first["returned"]
    assert second["status"] == status and second["returned"] is returned
    for scope in (first, second):
        if scope["returned"]:
            assert any(
                result["relativePath"] == scope["relativePath"] and result["content"]
                for result in response["results"]
            )
    if not returned:
        assert response["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("category", ["Products", "ServiceSupport"])
def test_shared_page_cut_between_two_skus(index: MaterialIndex, category: str) -> None:
    first, second = "AH-907016DC5BR4R", "AH-907016DC5PR4R"
    query = f"{first} vs {second}"
    shared, = index.search(category, query, limit=1)["results"]
    # The two numbers share a row. Leave room for the first and the truncation marker.
    cutoff = shared["content"].index(second)
    limited = MaterialIndex(make_config(ROOT, per_result_limit=cutoff).materials)
    response = limited.search(category, query, limit=1)
    item, = response["results"]
    assert first in item["content"] and second not in item["content"]
    assert response["truncated"] and response["responseMode"] == "partial_evidence"
    visible, omitted = response["evidenceScopes"]
    assert visible["relativePath"] == omitted["relativePath"] == shared["relativePath"]
    assert visible["status"] == omitted["status"] == "verified"
    assert visible["returned"] is True and omitted["returned"] is False


def test_product_news_sorted_by_publication_not_collection(index: MaterialIndex) -> None:
    response = index.search("SocialMedia", "最新发布了哪些显卡")
    assert all(item["pageType"] == "news_article" for item in response["results"])
    dates = [item["publishedDate"] for item in response["results"]]
    assert dates[:3] == ["2025-02-14", "2024-03-12", "2023-09-06"]
    assert dates == sorted(dates, reverse=True)
    assert "在售" in response["nextStep"] and "快照" in response["nextStep"]


@pytest.mark.parametrize(("query", "article", "fact"), [
    ("RX 9060 XT LP 无信号", "08", "输入源"),
    ("AH-9060XTLP16TSSB3N 开机无显示", "08", "独立显卡"),
    ("RX 9070 XT 点不亮", "08", "供电"),
    ("RX 7900 XT 开机黑屏", "08", "显示器"),
    ("RX 9060 XT 花屏", "10", "通用显卡排查"),
    ("RX 7800 XT 花屏", "10", "交叉验证"),
    ("RX 9070 XT 花屏", "10", "不要把它当成 RX 9070 XT"),
    ("RX 9060 XT 更新驱动后出现花屏", "10", "回滚"),
    ("RX 9070 XT 游戏中出现色块", "10", "花屏"),
    ("RX 9070 XT 掉驱动", "DropDriver", "掉驱动"),
    ("RX 7800 XT 游戏掉帧", "07", "掉帧"),
    ("RX 9060 XT 游戏中卡顿", "07", "卡顿"),
    ("RX 9070 XT ARGB 神光同步", "11", "ARGB"),
    ("RX 9060 XT LP 装好后没画面，显示器接在主板上", "08", "独立显卡"),
    ("RX 9070 XT 显卡支架怎么安装", "01", "橡胶垫"),
    ("RX 7800 XT 开机显示彩条后花屏", "10", "显示连接"),
    ("RX 9070 XT 4K 游戏掉帧，如何调整画质", "07", "阴影质量"),
    ("RX 9060 XT 玩游戏时掉驱动，可能是软件冲突吗", "DropDriver", "监控工具"),
])
def test_support_guides(index: MaterialIndex, query: str, article: str, fact: str) -> None:
    response = index.search("ServiceSupport", query)
    first = response["results"][0]
    assert first["relativePath"] == f"ServiceSupport/TechnicalSupport/{article}.md"
    assert fact in first["content"]
    if "RX 9060 XT LP" in query:
        assert "禁止按 LP" in response["answerGuidance"]


@pytest.mark.parametrize("system", ["Win10 64", "Win11 64"])
def test_driver_for_specific_os(index: MaterialIndex, system: str) -> None:
    response = index.search("ServiceSupport", f"RX 9060 XT LP {system} 驱动")
    assert "clarification" not in response
    assert "collectedAt" in response["answerGuidance"] and "快照" in response["answerGuidance"]
    first = response["results"][0]
    assert first["pageType"] == "driver_entry"
    assert "AH-9060XTLP16TSSB3N" in first["content"]
    assert f"| {system} |" in first["content"] and "https://www.amd.com/" in first["content"]


def test_installation_tutorial_is_metadata_only(index: MaterialIndex) -> None:
    response = index.search("ServiceSupport", "AMD 显卡驱动安装视频教程")
    assert response["responseMode"] == "metadata_only"
    first = response["results"][0]
    assert first["relativePath"].endswith("/05.md")
    assert first["content"] == first["excerpt"] == ""


@pytest.mark.parametrize(("section", "category", "term", "total"), [
    ("products", "Products", "规格", 68),
    ("drivers", "ServiceSupport", "驱动", 67),
])
def test_every_sku_returns_its_own_document_first(
    index: MaterialIndex, section: str, category: str, term: str, total: int,
) -> None:
    manifest = json.loads((ROOT / "_maintenance/source-manifest.json").read_text(encoding="utf-8"))
    expected = {
        sku.upper(): item["document_path"]
        for item in manifest[section]
        for sku in re.findall(r"\b(?:AH-[A-Z0-9]+(?:-[A-Z0-9]+)*|VST\d[A-Z0-9]+)\b", item["model"], re.I)
    }
    assert len(expected) == total
    for sku, document in expected.items():
        results = index.search(category, f"{sku} {term}")["results"]
        assert results and results[0]["relativePath"] == document, sku
        assert sku in results[0]["content"].upper(), sku


def test_query_character_budget() -> None:
    assert len(_prepare_query("A" * 4096).text) == 4096
    with pytest.raises(ValueError, match="4096"):
        _prepare_query("A" * 4097)


def test_query_distinct_token_budget() -> None:
    query = " ".join(map(str, range(1024)))
    assert len(_prepare_query(query).tokens) == 1024
    with pytest.raises(ValueError, match="1024"):
        _prepare_query(query + " 1024")


def test_query_clause_budget() -> None:
    query = "，".join(f"问题{i}" for i in range(16))
    prepared = _prepare_query(query)
    assert len(prepared.segments) == 16 and len(prepared.targets) == 1
    with pytest.raises(ValueError, match="16"):
        _prepare_query(query + "，问题16")


def test_query_model_budget_independent_of_clauses() -> None:
    query = "与".join(f"RX {5000 + i} XT" for i in range(16))
    prepared = _prepare_query(query)
    assert len(prepared.targets) == 16 and not prepared.segments and not prepared.support_scopes
    with pytest.raises(ValueError, match="16"):
        _prepare_query(query + "与RX 5016 XT")


def test_query_support_group_budget_independent_of_models() -> None:
    query = "，".join(f"RX {5000 + i} XT 花屏和黑屏" for i in range(8))
    prepared = _prepare_query(query)
    assert len(prepared.support_scopes) == 16 and len(prepared.targets) == len(prepared.segments) == 8
    with pytest.raises(ValueError, match="16"):
        _prepare_query(query + "，RX 5600 XT 花屏")


@pytest.fixture(scope="module")
def limited_index() -> MaterialIndex:
    return MaterialIndex(make_config(ROOT, per_result_limit=256, total_limit=1024).materials)


@pytest.mark.parametrize(("request_text", "field", "lp", "starry"), [
    ("流处理器数量", "流处理器", "2048", "4096"),
    ("游戏频率", "游戏频率", "Up to 2450MHZ", "Up to 2400MHZ"),
    ("基础频率", "基础频率", "Up to 1380MHZ", "Up to 1660MHZ"),
    ("双 BIOS", "是否支持双BIOS", "NO", "NO"),
    ("显存类型", "显存类型", "GDDR6", "GDDR6"),
    ("显存频率", "显存频率", "20 Gbps", "20 Gbps"),
    ("显存 频率", "显存频率", "20 Gbps", "20 Gbps"),
    ("Infinity Cache", "Infinity Cache", "32 MB", "64 MB"),
    ("总线标准", "总线标准", "PCI Express5.0", "PCI Express5.0"),
    ("DirectX", "DirectX", "12 Ultimate", "12 Ultimate"),
])
def test_truncated_comparison_includes_the_requested_rows(
    limited_index: MaterialIndex, request_text: str, field: str, lp: str, starry: str,
) -> None:
    response = limited_index.search("Products", f"RX 9060 XT LP 与 RX 9070 XT 星空 {request_text}对比")
    assert response["truncated"]
    content = {item["relativePath"]: item["content"] for item in response["results"]}
    for scope, value in zip(response["evidenceScopes"], (lp, starry), strict=True):
        passage = content[scope["relativePath"]]
        assert scope["returned"] and len(passage) <= 256
        assert f"| {field} | {value} |" in passage


@pytest.mark.parametrize(("other", "field"), [
    ("RX 550 探索", "游戏频率"),
    ("VST3D01", "流处理器数量"),
])
def test_missing_or_blank_specification_is_not_evidence(
    limited_index: MaterialIndex, other: str, field: str,
) -> None:
    response = limited_index.search("Products", f"{other} 与 RX 9060 XT LP {field}对比")
    assert response["responseMode"] == "partial_evidence"
    first, second = response["evidenceScopes"]
    assert not first["returned"] and second["returned"]


@pytest.mark.parametrize("topic", ["光追单元数量", "显存和风扇直径", "风扇尺寸", "显存延迟", "显存接口"])
def test_identity_alone_cannot_answer_unknown_fields(limited_index: MaterialIndex, topic: str) -> None:
    query = "RX 9060 XT LP 和 RX 9070 XT 星空"
    response = limited_index.search("Products", f"{query} {topic}对比")
    assert response["responseMode"] == "partial_evidence"
    assert [scope["returned"] for scope in response["evidenceScopes"]] == [False, False]


@pytest.mark.parametrize("limit", [500, 1200, 40000])
def test_connector_rates_need_their_own_evidence_even_when_both_related_fields_are_shown(limit: int) -> None:
    index = MaterialIndex(make_config(ROOT, per_result_limit=limit, total_limit=limit * 4).materials)
    first = "AH-R970032SVCSBR"
    second = "AH-69XTALCBR 的显卡尺寸"
    for field in (
        "显示接口带宽", "显示 接口的最大带宽", "输出接口速率", "DP 接口带宽", "HDMI 带宽",
        "显示接口支持的最大带宽", "DP 支持的带宽", "HDMI 能达到的理论带宽",
        "显示频率", "显示尺寸", "PCIe 读取带宽", "PCI Express 传输带宽", "总线带宽",
        "PCIe 5.0 ×16 的单向总吞吐量", "显示接口和 PCIe 带宽",
    ):
        question = f"{first} 的{field}"
        for query, expected in [(question, [False]), (question + "和 " + second, [False, True]),
                                (second + "，" + question, [True, False])]:
            result = index.search("Products", query)
            assert result["responseMode"] == "partial_evidence", query
            assert [s["returned"] for s in result["evidenceScopes"]] == expected, query
    for device, ports in [("AH-55XH4SSNR", ("DP", "HDMI", "DVI")),
                          ("VST3D01", ("USB-C", "USB4", "雷电3", "TBT3"))]:
        for port in ports:
            query = f"{device} 的 {port} 带宽，{second}"
            result = index.search("Products", query)
            assert [s["returned"] for s in result["evidenceScopes"]] == [False, True], query
    for field in ("显示接口", "显示接口和最大显存带宽", "最大显存带宽和显示接口", "总线标准与最大显存带宽",
                  "显示接口及显卡尺寸", "输出接口和游戏频率", "DP、最大显存带宽"):
        query = f"{first} 的{field}，{second}"
        result = index.search("Products", query)
        assert [s["returned"] for s in result["evidenceScopes"]] == [True, True], query


def test_general_comparison_still_has_identity_evidence(limited_index: MaterialIndex) -> None:
    response = limited_index.search("Products", "RX 9060 XT LP 和 RX 9070 XT 星空 有哪些区别")
    assert [scope["returned"] for scope in response["evidenceScopes"]] == [True, True]


@pytest.mark.parametrize(("query", "coverage"), [
    ("VST3D01 流处理器数量", [False]),
    ("RX 550 探索 游戏频率", [False]),
    ("VST3D01 和 RX 9060 XT LP 显存大小", [False, True]),
    ("RX 9060 XT LP 与 RX 550 探索 基础频率", [True, False]),
])
def test_default_budget_checks_actual_specifications(
    index: MaterialIndex, query: str, coverage: list[bool],
) -> None:
    response = index.search("Products", query)
    assert not response["truncated"] and response["responseMode"] == "partial_evidence"
    assert [scope["returned"] for scope in response["evidenceScopes"]] == coverage
    assert "web_search" in response["answerGuidance"] and "web_open" in response["answerGuidance"]


@pytest.mark.parametrize("query", [
    "RX 9060 XT LP 显存频率，VST3D01 材质",
    "RX 9060 XT LP 和 RX 9070 XT 星空 帮我分析一下有什么区别",
])
def test_complete_pages_keep_model_specific_questions(index: MaterialIndex, query: str) -> None:
    response = index.search("Products", query)
    assert [scope["returned"] for scope in response["evidenceScopes"]] == [True, True]
    assert "web_search" not in response["answerGuidance"]


@pytest.mark.parametrize("system", [
    "Linux", "FreeBSD", "Ubuntu24.04", "macOS", "Windows 7", "Windows 8.1", "Win 12", "Win11 32位", "Win10 32bit",
    "Debian 12", "Ubuntu", "Mac OS", "Win10 专业版 32位", "Win10 x86", "32位 Win10", "x86 Windows 10",
])
def test_windows_rows_cannot_substitute_for_missing_systems(index: MaterialIndex, system: str) -> None:
    response = index.search("ServiceSupport", f"RX 9060 XT LP {system} 驱动")
    scope, = response["evidenceScopes"]
    assert scope["status"] == "verified" and not scope["returned"]
    assert response["responseMode"] == "partial_evidence"
    assert "web_search" in response["answerGuidance"] and "web_open" in response["answerGuidance"]
    assert "clarification" not in response


@pytest.mark.parametrize("system", ["Win10 x64", "Win10 x86_64", "x86-64 Windows 10", "Windows 10 专业版 64位"])
def test_windows_64_bit_aliases_match_the_same_download(index: MaterialIndex, system: str) -> None:
    response = index.search("ServiceSupport", f"RX 9060 XT LP {system} 驱动")
    assert "responseMode" not in response and "clarification" not in response
    assert "| Win10 64 |" in response["results"][0]["content"]


@pytest.mark.parametrize(("query", "coverage"), [
    ("RX 9060 XT LP Windows 11 驱动，RX 9070 XT 星空 Ubuntu 驱动", [True, False]),
    ("RX 9060 XT LP 和 RX 9070 XT 星空 Linux 驱动", [False, False]),
    ("RX 550 探索和 RX 9060 XT LP Win7 64 驱动", [True, False]),
    ("RX 550 探索 Win7 64 驱动 22.6.1 和 RX 9060 XT LP Win10 x86 驱动", [True, False]),
])
def test_driver_system_coverage_per_board(index: MaterialIndex, query: str, coverage: list[bool]) -> None:
    response = index.search("ServiceSupport", query)
    assert [scope["returned"] for scope in response["evidenceScopes"]] == coverage
    assert "web_search" in response["answerGuidance"]


@pytest.mark.parametrize(("query", "coverage"), [
    ("RX 9060 XT LP 和 RX 550 探索两款卡都要 Win7 64 和 Win10 64 驱动", [False, True, True, True]),
    ("Win7 64 和 Win10 64 驱动，RX 550 探索和 RX 9060 XT LP", [True, True, False, True]),
    ("RX 550 探索和 RX 9060 XT LP 都要 Win7 64 驱动 22.6.1 和 Win10 64 驱动 23.5.2",
     [True, True, False, False]),
    ("RX 9060 XT LP Win7 64 和 Win10 64 驱动，RX 550 探索 Win7 64 驱动", [False, True, True]),
])
def test_driver_evidence_per_board_and_system(index: MaterialIndex, query: str, coverage: list[bool]) -> None:
    response = index.search("ServiceSupport", query)
    scopes = response["evidenceScopes"]
    assert [scope["returned"] for scope in scopes] == coverage
    assert all("win" in scope["query"] for scope in scopes)
    assert "web_search" in response["answerGuidance"]


@pytest.mark.parametrize(("query", "coverage"), [
    ("Win7 64 和 Win10 64 下，RX 550 探索和 RX 9060 XT LP 都能用 26.2.2 驱动吗", [False, False, False, True]),
    ("26.2.2 驱动，RX 9060 XT LP 和 RX 550 探索都能用 Win10 64 和 Win7 64 吗", [True, False, False, False]),
    ("Win7 64 下，RX 550 探索和 RX 9060 XT LP 都能用 26.2.2 驱动吗", [False, False]),
    ("Win7 64 和 Win10 64 下，RX 550 探索和 RX 9060 XT LP 驱动分别是 22.6.1 和 23.5.2 吗",
     [True, True, False, False]),
])
def test_shared_driver_constraints_surround_a_board_list(
    index: MaterialIndex, query: str, coverage: list[bool],
) -> None:
    response = index.search("ServiceSupport", query)
    assert [scope["returned"] for scope in response["evidenceScopes"]] == coverage
    assert "web_search" in response["answerGuidance"]


@pytest.mark.parametrize("other", ["Win7", "Win10"])
def test_missing_system_never_inherits_an_independent_boards_system(index: MaterialIndex, other: str) -> None:
    query = f"RX 9060 XT LP Windows 11 驱动，RX 550 探索 {other} 64 驱动，RX 9070 XT 星空驱动系统尚未确定"
    response = index.search("ServiceSupport", query)
    assert [scope["returned"] for scope in response["evidenceScopes"]] == [True, True, False]
    assert "9070" in response["clarification"] and "操作系统" in response["clarification"]
    assert "web_search" not in response["answerGuidance"]


def test_shared_driver_systems_count_towards_group_budget() -> None:
    models = "与".join(f"RX {5000 + i} XT" for i in range(8))
    suffix = " 都要 Win7 64 和 Win10 64 驱动"
    assert len(_prepare_query(models + suffix).support_scopes) == 16
    with pytest.raises(ValueError, match="16"):
        _prepare_query(models + "与RX 5016 XT" + suffix)
    prefix = "Win7 64 和 Win10 64 下，"
    assert len(_prepare_query(prefix + models + " 都能用 26.2.2 驱动吗").support_scopes) == 16
    with pytest.raises(ValueError, match="16"):
        _prepare_query(prefix + models + "与RX 5016 XT 都能用 26.2.2 驱动吗")
    for count, cards in ((8, models), (9, models + "与RX 5016 XT")):
        first = cards + " Win10 64 驱动"
        assert len(_prepare_query(first + "；" + first).support_scopes) == count
        different = first + "；" + cards + " Win7 64 驱动"
        if count == 8:
            assert len(_prepare_query(different).support_scopes) == 16
        else:
            with pytest.raises(ValueError, match="16"):
                _prepare_query(different)


@pytest.mark.parametrize(("first", "second", "coverage"), [
    ("Win10 64 驱动", "Win7 64 驱动", [True, True, False, True]),
    ("Win10 64", "Win7 64 驱动", [True, True, False, True]),
    ("Win10 64 驱动", "Win10 64 和 Win7 64 驱动", [True, True, False, True]),
    ("Win7 64 驱动", "Win10 64 驱动", [False, True, True, True]),
    ("Win10 64 驱动 26.2.2", "Win10 64 驱动 23.5.2", [True, False, False, True]),
    ("Win10 64 驱动", "Win10 64 驱动", [True, True]),
])
@pytest.mark.parametrize("separator", ["；", "，另外 "])
def test_repeated_lists_deduplicate_only_bound_requests(
    index: MaterialIndex, first: str, second: str, coverage: list[bool], separator: str,
) -> None:
    boards = "RX 9060 XT LP 和 RX 550 探索 "
    response = index.search("ServiceSupport", boards + first + separator + boards + second)
    scopes = response["evidenceScopes"]
    assert [scope["returned"] for scope in scopes] == coverage
    assert ("web_search" in response["answerGuidance"]) == (False in coverage)
    assert "clarification" not in response


@pytest.mark.parametrize(("query", "coverage", "warranties"), [
    ("RX 9060 XT LP 和 RX 550 探索都能用 Win7 64 驱动吗？保修几年？", [False, True], 2),
    ("RX 9060 XT LP 和 RX 550 探索保修几年？都能用 Win7 64 驱动吗？", [False, True], 2),
    ("Win7 64 RX 550 探索驱动和 Win10 64 RX 9060 XT LP 驱动", [True, True], 0),
    ("Win10 64 RX 550 探索驱动和 Win7 64 RX 9060 XT LP 驱动", [True, False], 0),
    ("RX 550 探索和 RX 9060 XT LP 都要 Win7 64 和 Win10 64 驱动，RX 9070 XT 星空只要 Win11 驱动",
     [True, True, False, True, True], 0),
    ("RX 9070 XT 星空花屏，RX 550 探索和 RX 9060 XT LP 都能用 Win7 64 驱动吗？", [True, False], 0),
    ("RX 9060 XT LP和星空 Win11 驱动对比", [True, True], 0),
    ("RX 9060 XT LP 和星空都要 Win10 64 和 Win11 64 驱动", [True, True, True, True], 0),
])
def test_driver_lists_preserve_independent_questions(
    index: MaterialIndex, query: str, coverage: list[bool], warranties: int,
) -> None:
    response = index.search("ServiceSupport", query)
    scopes = response["evidenceScopes"]
    assert [s["returned"] for s in scopes if s["topic"] == "driver"] == coverage
    assert sum(s["topic"] == "warranty" and s["returned"] for s in scopes) == warranties
    assert ("web_search" in response["answerGuidance"]) == (False in coverage)
    assert "操作系统" not in response.get("clarification", "")


def test_driver_version_must_match_the_same_system_row(index: MaterialIndex) -> None:
    missing = index.search("ServiceSupport", "RX 550 探索 Win7 64 驱动 23.5.2")
    assert not missing["evidenceScopes"][0]["returned"]
    assert "web_open" in missing["answerGuidance"]
    for system in ("Win7 64 驱动 22.6.1", "Windows 11 Pro 驱动 23.5.2"):
        found = index.search("ServiceSupport", f"RX 550 探索 {system}")
        assert found["status"] == "ok" and "responseMode" not in found
        assert "web_search" not in found["answerGuidance"]


@pytest.mark.parametrize("query", [
    "RX 550 探索的 Win7 64 驱动 22.6.1 和 Win10 64 驱动 23.5.2 是否都收录",
    "RX 550 探索的 Win7 64 和 Win10 64 驱动分别是 22.6.1、23.5.2 吗",
    "RX 550 探索 Win7 64 驱动 22.6.1 和 RX 9060 XT LP Win10 x64 驱动",
])
def test_driver_versions_stay_with_their_own_system_and_board(index: MaterialIndex, query: str) -> None:
    response = index.search("ServiceSupport", query)
    assert response["status"] == "ok" and "responseMode" not in response
    assert "web_search" not in response["answerGuidance"]


@pytest.mark.parametrize("query", [
    "RX 550 探索 Win7 64 驱动 23.5.2 和 Win10 64 驱动 22.6.1 是否都收录",
    "RX 550 探索 Win7 64 和 Win10 64 都能用 23.5.2 驱动吗",
])
def test_driver_versions_are_not_interchangeable(index: MaterialIndex, query: str) -> None:
    response = index.search("ServiceSupport", query)
    assert not response["evidenceScopes"][0]["returned"]
    assert "web_open" in response["answerGuidance"]
