"""A neighbouring chart series cannot explain away a contradictory blind reading."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.review_responses import official_draft, response
from tests.test_pipeline_review import chart, part, read
from vastarmorai_service_manager.materials_sync import knowledge_worker, official_understanding
from vastarmorai_service_manager.materials_sync.pipeline.native_records import objections


def series(field, names):
    doc = chart(2)
    for row, name, value in zip(doc["records"], names, (42, 99), strict=True):
        row.update(gpu="R9700", model="Falcon", quantization="fp16", concurrency=2,
                   minimum=value, median=value, maximum=value)
        row[field] = name
    return doc


async def _checked(monkeypatch, official, doc, blind):
    draft = part(doc, [], visual=True)
    infer = AsyncMock(side_effect=[blind, response((0, 0), (1, 1))])
    binding = "b" * 64
    if official:
        draft.update(url="https://example.invalid/chart.png", name="chart.png", sha256="c" * 64)
        copy = official_draft(monkeypatch, draft, doc, binding)
        await official_understanding._review(None, {}, "vision", infer, copy, lambda: None)
        draft, = copy["fragments"]
    else:
        draft["owner"] = "library-entry"
        await knowledge_worker._verify(draft, doc, "vision", infer, binding, None)
    return draft


@pytest.mark.parametrize("official", [False, True])
@pytest.mark.parametrize("as_text", [True, False])
async def test_legend_text_is_distinct_from_a_malformed_measurement(monkeypatch, official, as_text):
    source = series("gpu", ("Device A", "Device B"))
    legend = "Device A" if as_text else {"subject": "Device A", "condition": "Run 1"}
    reply = json.dumps({"blocked": False, "facts": [legend]})
    draft = await _checked(monkeypatch, official, source, reply)
    assert [p["decision"] for p in draft["proofs"]] == ["supported" if as_text else "uncertain", "supported"]


@pytest.mark.parametrize("official", [False, True])
@pytest.mark.parametrize("field,names,label", [
    ("model", ("ALPHA", "BETA"), "R9700 alpha"),
    ("model", ("ALPHA XL", "ALPHA"), "R9700 ALPHA XL"),
    ("gpu", ("蓝卡", "紫卡"), "蓝卡"),
    ("cards", (1, 2), "PRO R1 × 1"),
    ("cards", (1, 2), "1 × PRO R1"),
    ("cards", (1, 2), "PRO R1x1"),
    ("cards", (1, 2), "1xPRO R1"),
    ("cards", (1, 2), "PRO R1X1"),
    ("category", ("节能", "高性能"), "R9700 节能"),
])
async def test_only_the_named_series_is_vetoed(monkeypatch, official, field, names, label):
    doc = series(field, names)
    if field == "cards":
        for row in doc["records"]:
            row["gpu"] = "PRO R1"
    blind = json.dumps({"blocked": False, "facts": [
        dict(subject=label, condition="并发 2", metric="总吞吐量", value="99", unit="tokens/s"),
    ]})
    draft = await _checked(monkeypatch, official, doc, blind)
    assert [(p["index"], p["decision"]) for p in draft["proofs"]] == [(0, "conflict"), (1, "supported")]


def test_unnamed_series_and_substrings_do_not_create_false_conflicts():
    records = series("model", ("ALPHA", "BETA"))["records"]
    for label in ("R9700", "R9700 ALPHABET", "R9700 BETA"):
        assert objections(records, [label + " · 并发 2 · 总吞吐量: 99 tokens/s"]) == (set(), set())


@pytest.mark.parametrize("statistic,value,decision", [
    ("最大值", 99, "supported"), ("最大值", 42, "conflict"),
    ("最小值", 38, "supported"), ("最小值", 99, "conflict"),
    ("中位数", 42, "supported"), ("中位数", 38, "conflict"),
    (" max", 99, "supported"), (" minimum", 42, "conflict"),
    (" median", 38, "conflict"), ("", 42, "uncertain"), ("", 110, "conflict"),
])
async def test_blind_statistic_uses_the_requested_native_value(statistic, value, decision):
    doc = series("model", ("ALPHA", "BETA"))
    doc["records"][0].update(minimum=38, maximum=99, sample_count=3, rounds=3)
    blind = json.dumps({"blocked": False, "facts": [
        dict(subject="R9700 ALPHA", condition="并发 2", metric="总吞吐量" + statistic,
             value=str(value), unit="tokens/s"),
    ]})
    infer = AsyncMock(side_effect=[blind, response((0, 0), (1, 1))])
    draft = part(doc, [], visual=True)
    draft["owner"] = "library-entry"
    await knowledge_worker._verify(draft, doc, "vision", infer, "b" * 64, None)
    assert [p["decision"] for p in draft["proofs"]] == [decision, "supported"]


@pytest.mark.parametrize("description,conflict", [
    ("> 42", True), ("≥42", False), ("小于 42", True), ("小于等于42", False),
    ("< 50", False), ("不低于 43", True), ("<=42", False), (">=43", True),
])
def test_blind_ranges_retain_open_and_closed_boundaries(description, conflict):
    records = series("model", ("ALPHA", "BETA"))["records"]
    message = f"R9700 ALPHA 并发 2 总吞吐量最大值 {description} tokens/s"
    assert objections(records, [message]) == ({0} if conflict else set(), set())


@pytest.mark.parametrize("official", [False, True])
async def test_damaged_blind_measurement_holds_only_matching_rows(monkeypatch, official):
    doc = series("model", ("ALPHA", "BETA"))
    blind = json.dumps({"blocked": False, "facts": [
        dict(subject="R9700 ALPHA", condition="并发 2", metric="总吞吐量最大值",
             value="≥99", unit="tokens/s"),
    ]})
    draft = await _checked(monkeypatch, official, doc, blind)
    assert [(p["index"], p["decision"]) for p in draft["proofs"]] == [(0, "uncertain"), (1, "supported")]


def test_gpu_names_with_an_internal_multiplier_are_not_truncated():
    records = series("gpu", ("PRO R1", "PRO R1X1"))["records"]
    assert objections(records, ["PRO R1X1 · 并发 2 · 总吞吐量: 99 tokens/s"]) == (set(), set())


async def test_damaged_scope_survives_a_later_batch_restart():
    from vastarmorai_service_manager.materials_sync import evidence_review
    from vastarmorai_service_manager.materials_sync.vision import _Pause

    doc = chart(39)
    draft = part(doc, [], visual=True)
    saved, batches, blinded = {}, [], []

    async def generate(request):
        if request.purpose == "verify":
            blinded.append(True)
            return json.dumps({"blocked": False, "facts": [
                dict(subject="PRO R1", condition="并发 37", metric="总吞吐量", value="?", unit="tokens/s"),
            ]})
        indices = read(request)["原序号"]
        if len(batches) == 1:
            batches.append([])
            raise _Pause
        batches.append(indices)
        return response(*((i, i) for i in range(len(indices))))

    async def save(copy):
        saved.update(json.loads(json.dumps(copy)))

    with pytest.raises(_Pause):
        await evidence_review.verify_part(draft, doc, "vision", [], generate, checkpoint=save)
    resumed = json.loads(json.dumps(saved))
    await evidence_review.verify_part(resumed, doc, "vision", [], generate, checkpoint=save)
    assert blinded == [True] and [i for batch in batches for i in batch] == list(range(39))
    assert [p["index"] for p in resumed["proofs"] if p["decision"] != "supported"] == [36]
