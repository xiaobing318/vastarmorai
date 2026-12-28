"""Exercise a current parameter workbook alongside a missing product picture archive."""

from dataclasses import replace
import json

import pytest

from vastarmorai_mcp_materials import database, database_index
from vastarmorai_service_manager.materials_sync.repository import Repository

from .helpers import make_config, write_material
from .test_product_content_view import ARCHIVE, AUDIT, DOWNLOAD, MATCHING, ROW, SHARED_CLOCK, WEB_CLOCK


PAGE = "Products/cards/sample/test.md"
URL = "https://www.vastarmor.com.cn/cards/sample.html"
PICTURES = "https://www.vastarmor.com.cn/static/upload/other/photos.zip"
SHEET = DOWNLOAD.replace(".com/", ".com.cn/")
CHECKED = "2026-08-15T11:00:00+08:00"
WARNING = database.missing_assets_warning(1)
FACTS = {"skus": ["AH-SAMPLE1"], "downloads": [["产品图片", PICTURES], ["产品参数", SHEET]]}


def publish(tmp_path, *, changes=None, book=None, omit_archive=False, changed_bytes=False,
            restored=False, sections=(), revoked=False, verified_at="2026-08-15", audit=AUDIT, stale=()):
    seed = tmp_path / "seed"
    file = write_material(seed, PAGE, title="样卡", source_url=URL, page_type="product_detail",
                          transcription_status="verified", body="- 产品编号：AH-SAMPLE1", verified_at=verified_at)
    header = file.read_text(encoding="utf-8").partition("+++\n\n")[0] + 'section = "Products"\n'
    file.write_text(header + "+++\n\n# 样卡\n\n- 产品编号：AH-SAMPLE1", encoding="utf-8")
    repo = Repository(tmp_path / "user/materials.sqlite3")
    repo.initialize(seed)
    html = repo.put_blob(b"<html>product</html>")
    digest = repo.put_blob(b"workbook")
    archive = f"Products/_assets/parameters/{digest}.xlsx"
    body = "# 样卡\n\n" + audit.replace(ARCHIVE, "../../" + archive.removeprefix("Products/")).replace(
        f"- [产品参数]({DOWNLOAD})", f"- [产品图片]({PICTURES})\n- [产品参数]({SHEET})"
    )
    if sections:
        header += f'invalidated_sections = {json.dumps(sections, ensure_ascii=False)}\n'
    if stale:
        header += f'invalidated_fields = {json.dumps(stale, ensure_ascii=False)}\n'
    if revoked:
        header += """revoked_fields = ['{"scope":"AH-SAMPLE1","label":"TBP"}']\n"""
    raw = header + f'asset_urls = ["{PICTURES}", "{SHEET}"]\n+++\n\n' + body
    source = {
        "identityKey": "product_detail:AH-SAMPLE1", "url": URL, "finalUrl": URL,
        "officialText": body.partition("\n## 参数附件核验")[0].strip(),
        "htmlSha256": html, "checkedHtmlSha256": html, "checkedAt": CHECKED,
        "facts": FACTS,
        "missing": 0, "missingAssets": [] if restored else [{"url": PICTURES, "reason": "HTTP 502"}],
        "conflicts": [], "withdrawn": [],
    }
    if not restored:
        source["warning"] = WARNING
    source.update(changes or {})
    assets = {SHEET: {"sha256": repo.put_blob(b"changed") if changed_bytes else digest,
                      "finalUrl": SHEET, "checkedAt": CHECKED, "hashedAt": CHECKED, **(book or {})},
              PICTURES: {"sha256": repo.put_blob(b"previously cached pictures")}}
    if not omit_archive:
        assets[archive] = {"sha256": digest}
    version = repo.stage(1, {PAGE: raw}, sources={PAGE: source}, assets=assets, links={PAGE: list(assets)})
    repo.activate(version, 1)
    return repo, database_index.DatabaseIndex(replace(make_config(seed).materials, database=repo.path))


def test_unavailable_picture_zip_keeps_warning_but_does_not_hide_the_current_workbook(tmp_path):
    _, index = publish(tmp_path)
    response = index.search("Products", "AH-SAMPLE1 的参数表里TBP是多少？")
    assert ROW in response["results"][0]["content"]
    assert WARNING in response["results"][0]["coverageNotes"] and response["warnings"]
    assert "responseMode" not in response and "该型号的官网参数表" in response["answerGuidance"]
    assert "checkedParameters" not in str(response)


INTRO = ("介绍图片中的已核验知识", "官网首页介绍")


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("sections", [INTRO[:1], INTRO])
@pytest.mark.parametrize("field", ["基础频率", "是否支持风扇温控启停", "显卡尺寸"])
def test_expired_picture_measurement_does_not_block_rechecked_web_and_table_fields(
    tmp_path, restored, sections, field,
):
    value = {"显卡尺寸": "275 × 130 × 45 mm", "是否支持风扇温控启停": "支持"}.get(field)
    audit = MATCHING.replace("基础频率", field)
    if value:
        audit = audit.replace("Up to 1320 MHz", value).replace("Up to 1320MHz", value)
    _, index = publish(tmp_path, restored=restored, sections=sections, stale=["风扇直径"], audit=audit)
    result = index.search("Products", f"AH-SAMPLE1 参数表 {field}")
    assert "responseMode" not in result
    rows = [row for row in audit.splitlines() if row.startswith(f"| {field} |")]
    assert len(rows) == 2 and all(row in result["results"][0]["content"].splitlines() for row in rows)
    assert "checkedParameters" not in str(result)
    for request in ("风扇尺寸", "风扇有多大", "参数表 风扇直径", f"参数表 {field} 和风扇直径"):
        restricted = index.search("Products", "AH-SAMPLE1 " + request)
        assert restricted["responseMode"] in {"source_unverified", "partial_evidence"}


@pytest.mark.parametrize("options", [
    {"changed_bytes": True}, {"book": {"hashedAt": "2026-08-14T12:00:00+08:00"}},
    {"changes": {"retiredFields": [{"label": "基础频率"}]}}, {"revoked": True},
    {"changes": {"conflicts": ["规格不一致"]}}, {"changes": {"checkedHtmlSha256": "0" * 64}},
    {"sections": []}, {"sections": INTRO[1:]}, {"sections": [*INTRO, "参数附件核验"]},
    {"stale": ["基础频率"]}, {"stale": ["风扇直径", "游戏频率"]}, {"stale": ["未知字段"]},
    {"audit": MATCHING.replace("Up to 1320MHz", "Up to 1360MHz")},
])
def test_expired_picture_cannot_relax_other_parameter_guards(tmp_path, options):
    base = dict(restored=True, sections=INTRO, stale=["风扇直径"], audit=MATCHING)
    _, index = publish(tmp_path, **{**base, **options})
    result = index.search("Products", "AH-SAMPLE1 参数表 基础频率")
    assert result["responseMode"] in {"source_unverified", "partial_evidence"}


@pytest.mark.parametrize("request_text", ["热管", "基础频率 和 TBP", "基础频率与未知字段"])
def test_picture_exception_requires_an_independent_page_value_for_each_cell(tmp_path, request_text):
    _, index = publish(tmp_path, restored=True, sections=INTRO, stale=["风扇直径"], audit=MATCHING)
    result = index.search("Products", "AH-SAMPLE1 Excel " + request_text)
    assert result["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("field", ["风扇直径", "风扇尺寸"])
def test_repeated_measurement_is_not_a_replacement_for_a_withdrawn_picture(tmp_path, field):
    body = MATCHING.replace("基础频率", field).replace("Up to 1320 MHz", "95 mm").replace("Up to 1320MHz", "95mm")
    _, index = publish(tmp_path, restored=True, sections=INTRO, stale=["风扇直径"], audit=body)
    result = index.search("Products", f"AH-SAMPLE1 参数表 {field}")
    assert result["responseMode"] == "source_unverified"
    assert "95" not in result["results"][0]["content"]


@pytest.mark.parametrize("request_text", [
    "基础频率和风扇直径", "风扇尺寸与基础频率", "风扇直径、基础频率", "基础频率 风扇直径",
])
@pytest.mark.parametrize(("options", "usable"), [
    ({}, True),
    ({"changed_bytes": True}, False),
    ({"changes": {"checkedHtmlSha256": "0" * 64}}, False),
    ({"book": {"hashedAt": "2026-08-14T12:00:00+08:00"}}, False),
    ({"audit": MATCHING.replace(SHARED_CLOCK, "")}, False),
    ({"audit": MATCHING.replace("Up to 1320MHz", "1320MHz")}, False),
    ({"audit": MATCHING.replace("与网页一致（忽略空格和单位排版）", "网页与附件的限定词不同")}, False),
])
def test_split_topics_preserve_workbook_requirements(tmp_path, request_text, options, usable):
    base = dict(restored=True, sections=INTRO, stale=["风扇直径"], audit=MATCHING)
    _, index = publish(tmp_path, **{**base, **options})
    response = index.search("Products", "AH-SAMPLE1 参数表 " + request_text)
    assert response["responseMode"] == "partial_evidence"
    assert {(r["topic"], r["status"], r["returned"]) for r in response["evidenceScopes"]} == {
        ("基础频率", "verified", usable), ("风扇直径", "unverified", True),
    }


@pytest.mark.parametrize("request_text", [
    "基础频率和风扇直径及价格", "基础频率和风扇直径及热管", "风扇直径和基础频率及TBP",
])
def test_split_topics_do_not_drop_unresolved_terms(tmp_path, request_text):
    _, index = publish(tmp_path, restored=True, sections=INTRO, stale=["风扇直径"], audit=MATCHING)
    response = index.search("Products", "AH-SAMPLE1 Excel " + request_text)
    assert response["responseMode"] == "partial_evidence"
    assert not any(r["status"] == "verified" and r["returned"] for r in response["evidenceScopes"])


@pytest.mark.parametrize("options", [{}, {"restored": True, "sections": INTRO}])
@pytest.mark.parametrize("changed", [False, True])
def test_shared_field_needs_a_current_receipt_even_without_new_fields(tmp_path, options, changed):
    audit = MATCHING.partition(SHARED_CLOCK)[0] + SHARED_CLOCK + "\n"
    _, index = publish(tmp_path, audit=audit, changed_bytes=changed, **options)
    result = index.search("Products", "AH-SAMPLE1 Excel 基础频率")
    assert all(line in result["results"][0]["content"] for line in (WEB_CLOCK, SHARED_CLOCK))
    assert ("responseMode" in result) is changed
    assert "附件新增字段" not in result["answerGuidance"]


@pytest.mark.parametrize("omit_archive", [False, True])
@pytest.mark.parametrize("sections", [INTRO[:1], INTRO])
def test_missing_introduction_does_not_invalidate_an_independently_rechecked_sheet(
    tmp_path, omit_archive, sections,
):
    repo, index = publish(tmp_path, restored=True, omit_archive=omit_archive, sections=sections)
    query = "AH-SAMPLE1 的参数表里TBP是多少？"
    response = index.search("Products", query)
    assert "responseMode" not in response and "该型号的官网参数表" in response["answerGuidance"]
    assert ROW in response["results"][0]["content"]
    # The text revision can predate a complete check of unchanged originals.
    day = "2026-08-16T11:00:00+08:00"
    source = {**repo.sources()[PAGE], "checkedAt": day}
    book = {**repo.assets()[SHEET], "checkedAt": day, "hashedAt": day}
    repo.refresh(repo.head().active, sources={PAGE: source}, assets={SHEET: book})
    assert "responseMode" not in index.search("Products", query)
    # A later observation alone cannot refresh the evidence for the same day.
    repo.refresh(repo.head().active, sources={PAGE: {**source, "checkedAt": "2026-08-16T12:00:00+08:00"}}, assets={})
    assert index.search("Products", query)["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("options", [
    {"sections": ["参数附件核验"]},
    {"sections": [*INTRO, "产品资料下载"]},
    {"sections": ["其他栏目"]},
    {"changes": {"identityReview": True}},
    {"changes": {"warning": "其他来源未能核验。"}},
    {"changes": {"missingAssets": [{"url": SHEET}]}},
    {"changes": {"missingAssets": [{"url": URL + ".gif"}], "warning": WARNING}},
    {"changes": {"retiredFields": [{"label": "TBP"}]}},
    {"changes": {"conflicts": ["参数表存在冲突"]}},
    {"changes": {"checkedHtmlSha256": "0" * 64}},
    {"changes": {"lastAttemptAt": "2026-08-16T11:00:00+08:00"}},
    {"book": {"finalUrl": URL + ".xlsx"}},
    {"book": {"hashedAt": "2026-08-14T11:00:00+08:00"}},
    {"verified_at": "2026-08-16"},
    {"revoked": True},
    {"changed_bytes": True},
    {"changed_bytes": True, "omit_archive": True},
])
def test_missing_introduction_never_overrides_a_workbook_restriction(tmp_path, options):
    _, index = publish(tmp_path, restored=True, **{"sections": INTRO, **options})
    response = index.search("Products", "AH-SAMPLE1 的参数表里TBP是多少？")
    if options.get("changes", {}).get("identityReview") or options.get("revoked"):
        assert response["responseMode"] == "source_unverified"
        return
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]


@pytest.mark.parametrize("options", [
    {"changes": {"warning": "网页本轮未能复核。" + WARNING}},
    {"changes": {"warning": "其他来源未能核验。"}},
    {"changes": {"missingAssets": []}},
    {"changes": {"missingAssets": [{"url": SHEET, "reason": "HTTP 502"}]}},
    {"changes": {"missingAssets": [{"url": URL + ".zip", "reason": "HTTP 502"}]}},
    {"changes": {"withdrawn": [SHEET]}},
    {"changes": {"conflicts": ["附件与网页有冲突"]}},
    {"changes": {"checkedHtmlSha256": "f" * 64}},
    {"changes": {"lastAttemptAt": "2026-08-15T12:00:00+08:00"}},
    {"changes": {"officialText": "# 旧网页"}},
    {"changes": {"facts": {}}},
    {"changes": {"facts": {**FACTS, "skus": ["AH-SAMPLE2"]}}},
    {"changes": {"facts": {**FACTS, "drivers": [{"url": PICTURES + "#driver"}]}}},
    {"changes": {"pageAssets": [PICTURES]}},
    {"changes": {"finalUrl": URL + "/other"}},
    {"book": {"checkedAt": "2026-08-14T11:00:00+08:00"}},
    {"book": {"hashedAt": "2026-08-15T10:00:00+08:00"}},
    {"book": {"hashedAt": "2026-08-14T11:00:00+08:00"}},
    {"book": {"finalUrl": URL + ".xlsx"}},
    {"omit_archive": True},
    {"changed_bytes": True},
])
def test_unrelated_gap_requires_a_current_page_and_exact_archive_links(tmp_path, options):
    _, index = publish(tmp_path, **options)
    response = index.search("Products", "AH-SAMPLE1 的参数表里TBP是多少？")
    assert ROW in response["results"][0]["content"] and response["warnings"]
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    assert "该型号的官网参数表" not in response["answerGuidance"]


def test_same_day_refresh_changes_which_asset_failed_without_changing_warning_text(tmp_path):
    repo, index = publish(tmp_path)
    query = "AH-SAMPLE1 TBP 附件"
    assert "responseMode" not in index.search("Products", query)
    source = repo.sources()[PAGE]
    source.update(checkedAt="2026-08-15T12:00:00+08:00", missingAssets=[{"url": SHEET, "reason": "HTTP 502"}])
    repo.refresh(repo.head().active, sources={PAGE: source}, assets={})
    response = index.search("Products", query)
    assert WARNING in response["results"][0]["coverageNotes"]
    assert response["responseMode"] == "partial_evidence"
    assert not response["evidenceScopes"][0]["returned"]
    source.update(checkedAt="2026-08-15T13:00:00+08:00", missingAssets=[{"url": PICTURES, "reason": "HTTP 502"}])
    current = {**repo.assets()[SHEET], "checkedAt": source["checkedAt"], "hashedAt": source["checkedAt"]}
    repo.refresh(repo.head().active, sources={PAGE: source}, assets={SHEET: current})
    assert "responseMode" not in index.search("Products", query)


def test_unchanged_receipt_avoids_reload_but_changed_shared_asset_requires_one(tmp_path):
    repo, index = publish(tmp_path)
    query = "AH-SAMPLE1 参数表 热管"
    assert "responseMode" not in index.search("Products", query)
    head = repo.head()
    now = "2026-08-15T12:00:00+08:00"
    source = {**repo.sources()[PAGE], "checkedAt": now}
    current = {**repo.assets()[SHEET], "checkedAt": now, "hashedAt": now}
    repo.refresh(head.active, sources={PAGE: source}, assets={SHEET: current})
    assert repo.head().epoch == head.epoch
    assert "responseMode" not in index.search("Products", query)
    repo.refresh(head.active, sources={}, assets={SHEET: {**current, "checkedAt": "2026-08-15T14:00:00+08:00"}})
    assert repo.head().epoch == head.epoch + 1
    assert index.search("Products", query)["responseMode"] == "partial_evidence"


@pytest.mark.parametrize("flag", [{"retiredFields": [{"label": "TBP"}]}, {"identityReview": True}])
def test_new_review_restrictions_invalidate_a_cached_receipt(tmp_path, flag):
    repo, index = publish(tmp_path)
    query = "AH-SAMPLE1 参数表 TBP"
    assert "responseMode" not in index.search("Products", query)
    repo.refresh(repo.head().active, sources={PAGE: {**repo.sources()[PAGE], **flag}}, assets={})
    assert index.search("Products", query)["responseMode"] == "partial_evidence"
