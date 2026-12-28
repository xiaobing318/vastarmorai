"""Simulate the original and both direct responses without sockets, services or model files."""

import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import time

import httpx
import pytest

from tests import materials_controls as controls
from tests import materials_attribution as attribution, materials_gold as gold, validation_report
from tests.scenario_fixtures import Case, Fact
from tests.test_knowledge_understand import PNG, _fragment, _stream
from tests.test_materials_gold import _entry, _seal
from tests.test_materials_replay import _LIB, _NAME, stack
from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import knowledge_understand, reasoning_policy, vision_model


_KEY = "test-secret"
_HEAD = database.Head(1, None, None, 0, uuid=_LIB)


@pytest.fixture
def run(stack, tmp_path, monkeypatch):
    monkeypatch.setattr(validation_report, "_source", lambda: "offline")
    monkeypatch.setattr(database, "head", lambda _: _HEAD)
    with validation_report.Report(tmp_path, "S9", "isolated", model=_NAME).recording() as report:
        yield report


def _pin(stack, run):
    result = attribution.pin(stack.db, stack.gateway, _KEY, _NAME, run)
    assert result is not None
    return result


def _sample(*, count=False, prior=0, stage="understand"):
    label = f"PDF 第 {prior + 1} 页" if prior else "图片 总览"
    fact = Fact(label, "SAMPLE-91 / kHz\nMILD 30\nTURBO 64", "独立考题", "64 kHz", visual="右栏末行")
    if count:
        fact = Fact(label, "SAMPLE-91", "独立考题", "3 个", visual="正面可见 3 个旋钮")
    case = Case("new", "private.png", b"local-only", (fact,))
    views = [dict(_fragment(f"文字 {i}"), location=f"PDF 第 {i + 1} 页") for i in range(prior)]
    views.append(dict(_fragment(image=PNG), location=label))
    entry = _entry(case, views)
    for i, part in enumerate(entry["fragments"]):
        part.update(summary=f"私有摘要 {i}", actualByStage={"validity": "", stage: "high"})
    item = dict(_seal(entry), revision=_HEAD.revision)
    report = gold.evaluate(case, item, views)
    assert report["facts"][0]["status"] == "unconfirmed"
    return case, item, views, None, report


def _trace(stack, binding, sample, context=""):
    _, item, views, _, _ = sample
    part = item["fragments"][-1]
    stage, = part["actualByStage"].keys() & {"understand", "confirm"}
    wire = []

    def original(req):
        stack.original = req.content
        return httpx.Response(200, text=_stream(json.dumps({"summary": "原始说明", "blocked": False})))

    async def submit():
        async with httpx.AsyncClient(base_url="http://original.invalid", params={"model": _NAME},
                                     transport=httpx.MockTransport(original)) as client:
            with vision_model.reasoning("high", observe=lambda _: None, outbound=lambda _, d: wire.append(d)):
                await knowledge_understand.understand(client, 0, views[-1], context)

    asyncio.run(submit())
    execution = reasoning_policy.execution(binding.deployment.inputs, "high", purpose=stage)["visual"]
    position = attribution.replay.evidence.position_digest(part["inputDigest"])
    lane = f"wave={time.monotonic_ns()} request={time.monotonic_ns()} slot=0"
    path = stack.logs / "supervisor.log"
    path.write_text(
        f"materials-vision outbound model={_NAME} purpose={stage} reasoning=high "
        f"monotonic_ns={time.monotonic_ns()} {lane} field=present stage={stage} generation=3 "
        f"revision={_HEAD.revision} input={wire[0]} execution={execution} position={position} calibration=\n"
        f"materials-vision complete monotonic_ns={time.monotonic_ns()} purpose={stage} {lane} elapsedMs=1.0\n"
    )
    return path


def _response(value, *, count=False):
    if count:
        row = dict(subject="旋钮", relation="数量", value=value)
        return dict(summary="读出可见外观", blocked=False, observations=[row])
    row = dict(subject="SAMPLE-91", condition="TURBO", metric="", unit="kHz", value=value)
    return dict(summary="读出可见标签", blocked=False, facts=[row])


@pytest.mark.parametrize("source", ["SAMPLE-91 / TURBO\n64.00 kHz", "SAMPLE-91 / kHz\nMILD 30\nTURBO 64.00"])
def test_control_preserves_literal_value_only_under_unique_source_labels(source):
    fact = Fact("图片 总览", source, "独立考题", "64 kHz", visual="右栏末行")
    assert controls.labelled_reading(fact) == dict(subject="SAMPLE-91", condition="TURBO", value="64.00", unit="kHz")
    assert controls.labelled_reading(replace(fact, answer="64 Hz")) is None
    assert controls.labelled_reading(replace(fact, original="SAMPLE-91 / kHz\nMILD 64\nTURBO 64.00")) is None


@pytest.mark.parametrize("left,right", [("64.0", "64.00"), (64, 64.0), ("+64", "6.4e1")])
def test_equivalent_measurements_survive_both_direct_and_parsed_scoring(stack, run, left, right):
    binding = _pin(stack, run)
    sample = _sample()
    _trace(stack, binding, sample)
    stack.answers = [_response(left), _response(right)]
    assert attribution.probe(binding, run, *sample) == dict(targets=1, unresolved=1, directReplies=2)
    comparison = json.loads(run.path.read_text().splitlines()[-2])["metrics"]
    assert comparison["correct"] == comparison["parsed"] == 2
    assert comparison["parseDisagreements"] == 0


def test_exact_decimals_distinguish_close_values_without_float_rounding(stack, run):
    binding = _pin(stack, run)
    sample = _sample()
    _trace(stack, binding, sample)
    same = _response("64")
    same["facts"].append(dict(same["facts"][0], value="64.000"))
    # A JSON number must reach the scorer before rounding to a binary float.
    raw = json.dumps(_response("NUMBER")).replace('"NUMBER"', "64.00000000000000000000000000000000001")
    stack.answers = [same, raw]
    assert attribution.probe(binding, run, *sample) == dict(targets=1, unresolved=1, directReplies=2)
    comparison = json.loads(run.path.read_text().splitlines()[-2])["metrics"]
    assert comparison["correct"] == comparison["parsed"] == 1


@pytest.mark.parametrize("value", ["NaN", "Infinity", "64_0", True, None])
def test_invalid_measurement_is_not_a_negative_reading(value):
    control = attribution._Control(controls.labelled_reading(_sample()[0].facts[0]))
    with pytest.raises(ValueError):
        control.correct(_response(value))
    assert control.unclear


@pytest.mark.parametrize("value,size", [
    (3, 1), (3.0, 1), (True, 1), ("3.0", 1), ("03", 1), ("100", 1), ("3", 9), ("7", 9),
])
def test_invalid_observation_types_or_cardinality_cannot_establish_a_signal(stack, run, value, size):
    binding = _pin(stack, run)
    sample = _sample(count=True)
    _trace(stack, binding, sample)
    answer = _response(value, count=True)
    answer["observations"] *= size
    stack.answers = [answer, answer]
    counts = attribution.probe(binding, run, *sample)
    assert counts == dict(targets=1, insufficient=1, unclearReply=1, directReplies=0)
    assert stack.posts == [stack.original]


def test_single_wrong_count_followed_by_invalid_reply_is_insufficient(stack, run):
    binding = _pin(stack, run)
    sample = _sample(count=True)
    _trace(stack, binding, sample)
    first = _response("7", count=True)
    first["observations"] *= 8
    stack.answers = [first, _response(3, count=True)]
    assert attribution.probe(binding, run, *sample) == dict(targets=1, insufficient=1, unclearReply=1, directReplies=1)
    assert stack.posts == [stack.original] * 2


@pytest.mark.parametrize("count,prior,stage", [
    (False, 0, "understand"), (True, 0, "confirm"), (False, 3, "understand"),
])
def test_exact_body_fixed_control_and_redacted_events(stack, run, count, prior, stage):
    binding = _pin(stack, run)
    sample = _sample(count=count, prior=prior, stage=stage)
    before = deepcopy(sample)
    _trace(stack, binding, sample, "私有摘要 0\n私有摘要 2" if prior else "")
    stack.answers = [_response("7", count=count), _response("8", count=count)]
    result = attribution.probe(binding, run, *sample)
    assert result == dict(targets=1, model_signal=1, directReplies=2)
    assert stack.posts == [stack.original] * 2 and sample == before
    assert all(word not in stack.original.decode() for word in ("独立考题", "右栏末行", "SAMPLE-91"))
    log = run.path.read_text()
    assert all(word not in log for word in (_KEY, "私有", "旋钮", "SAMPLE-91", "kHz", sample[1]["id"],
                                           sample[0].name, _LIB, str(stack.db)))
    pin, comparison, summary = [json.loads(line) for line in log.splitlines()][-3:]
    assert pin["metrics"]["pinned"] and pin["metrics"]["seconds"] >= 0
    assert comparison["step"] == "gold.replay.model_signal" and comparison["metrics"]["fixedPassed"]
    assert summary["step"] == "attribution.probe" and summary["metrics"]["seconds"] >= 0


@pytest.mark.parametrize("fault,reason", [
    ("late", "unverifiedTrace"), ("missing", "unverifiedTrace"), ("duplicate", "unverifiedTrace"),
    ("foreign", "unverifiedTrace"), ("busy", "unverifiedReplay"), ("context", "wireMismatch"),
])
def test_trace_or_runtime_uncertainty_stops_before_post(stack, run, fault, reason):
    binding = _pin(stack, run)
    sample = _sample(prior=1)
    log = _trace(stack, binding, sample, "" if fault == "context" else "私有摘要 0")
    if fault == "late":
        binding = _pin(stack, run)
    elif fault == "missing":
        log.write_text(log.read_text().splitlines()[0])
    elif fault == "duplicate":
        log.write_text(log.read_text() * 2)
    elif fault == "foreign":
        stack.listener = "foreign"
    elif fault == "busy":
        stack.busy = True
    counts = attribution.probe(binding, run, *sample)
    assert counts[reason] == counts["insufficient"] == 1 and not stack.posts


def test_pin_checks_caller_before_contacting_the_model(stack, run):
    assert attribution.pin(stack.db, stack.gateway, _KEY, "another", run) is None
    assert attribution.pin(stack.db, stack.gateway, "", _NAME, run) is None
    (stack.root.parent / ".vastarmorai-test").write_text("{}")
    assert attribution.pin(stack.db, stack.gateway, _KEY, _NAME, run) is None
    assert not stack.calls
    assert attribution.probe(None, run, *_sample())["unbound"] == 1
    assert not json.loads(run.path.read_text().splitlines()[1])["metrics"]["pinned"]


@pytest.mark.parametrize("change,reason", [
    ("control", "noControl"), ("revision", "staleEntry"), ("report", "invalidEvidence"),
    ("forbidden", "invalidEvidence"), ("held", "restricted"), ("prior", "unknownContext"),
    ("stages", "ambiguousStage"), ("differentRun", "unbound"),
])
def test_only_reconstructible_permitted_occurrences_are_eligible(stack, run, change, reason):
    binding = _pin(stack, run)
    case, item, views, _, _ = _sample(prior=1)
    revision = item.pop("revision")
    if change == "control":
        case = replace(case, facts=(replace(case.facts[0], answer="other"),))
    elif change == "revision":
        revision += "0"
    elif change == "forbidden":
        case = replace(case, forbidden=("文字 0",))
    elif change == "held":
        item["restriction"] = "hold"
    elif change == "prior":
        item["fragments"][0]["safety"] = "blocked"
    elif change == "stages":
        item["fragments"][1]["actualByStage"]["confirm"] = "high"
    elif change == "differentRun":
        binding = replace(binding, report="other")
    restriction = item.pop("restriction", "")
    item = dict(_seal(item), revision=revision, restriction=restriction)
    report = gold.evaluate(case, item, views)
    if change == "held":  # A stale caller cannot override the current restriction.
        report["facts"][0]["status"] = "unconfirmed"
    if change == "report":
        report["facts"][0]["metrics"]["index"] = 0
    stack.calls.clear()
    assert attribution.probe(binding, run, case, item, views, None, report)[reason] == 1
    assert not stack.calls


@pytest.mark.parametrize("change", [
    "subject", "condition", "metric", "unit", "uncertain", "blocked", "missing-facts", "conflict", "excess",
])
def test_unscorable_replies_do_not_become_model_signals(stack, run, change):
    binding = _pin(stack, run)
    sample = _sample()
    _trace(stack, binding, sample)
    answer = _response("64")
    if change in ("subject", "condition", "metric", "unit"):
        answer["facts"][0][change] = "other"
    elif change == "excess":
        answer["facts"] *= 11
    elif change == "missing-facts":
        answer.pop("facts")
    elif change == "conflict":
        answer["facts"].append(dict(answer["facts"][0], value="62"))
    else:
        answer[change] = True
    stack.answers = [answer]
    counts = attribution.probe(binding, run, *sample)
    assert counts["insufficient"] == counts["unclearReply"] == 1 and len(stack.posts) == 1
    assert "model_signal" not in counts and "application_signal" not in counts


@pytest.mark.parametrize("value", ["64", "67"])
@pytest.mark.parametrize("summary", ["未知", "  ... ", "暂时\x00受限", pytest.param("示" * 4097, id="over-limit")])
def test_invalid_caption_alone_makes_either_reading_unscorable(stack, run, value, summary):
    binding = _pin(stack, run)
    sample = _sample()
    _trace(stack, binding, sample)
    answer = dict(_response(value), summary=summary)
    stack.answers = [answer, answer]
    counts = attribution.probe(binding, run, *sample)
    assert counts.get("insufficient") == counts.get("unclearReply") == 1
    assert len(stack.posts) == 1
    assert not counts.get("model_signal") and not counts.get("application_signal")


def test_caption_with_unknown_attribute_and_full_length_still_admits_a_real_measurement(stack, run):
    binding = _pin(stack, run)
    sample = _sample()
    _trace(stack, binding, sample)
    answer = dict(_response("64"), summary="型号未知，表内标有工作频率。".ljust(4096))
    stack.answers = [answer, answer]
    counts = attribution.probe(binding, run, *sample)
    assert counts == dict(targets=1, unresolved=1, directReplies=2)


@pytest.mark.parametrize("count", [True, False])
def test_dropped_fixed_reading_and_mixed_results_are_separate_from_model_signals(stack, run, monkeypatch, count):
    binding = _pin(stack, run)
    sample = _sample(count=count)
    _trace(stack, binding, sample)
    with monkeypatch.context() as patch:
        if count:
            patch.setattr(knowledge_understand, "observation_rows", lambda _: [])
        else:
            patch.setattr(knowledge_understand, "_candidate", lambda _: "")
        counts = attribution.probe(binding, run, *sample)
        assert counts == dict(targets=1, application_signal=1, directReplies=0) and not stack.posts
    stack.answers = [_response("3" if count else "64.00", count=count), _response("61", count=count)]
    assert attribution.probe(binding, run, *sample)["unresolved"] == 1


def test_visual_key_over_text_only_and_confirmed_occurrences_are_not_replayed(stack, run):
    binding = _pin(stack, run)
    stack.calls.clear()
    case, _, _, _, _ = _sample()
    fact = replace(case.facts[0], location="栏目 图表 1")
    case = replace(case, facts=(fact,))
    views = [dict(_fragment("chart text"), location=fact.location)]
    item = _entry(case, views)
    report = gold.evaluate(case, item, views)
    assert attribution.probe(binding, run, case, item, views, None, report)["noImage"] == 1
    report["facts"][0]["status"] = "covered"
    assert attribution.probe(binding, run, case, item, views, None, report) == {"targets": 0}
    assert not stack.calls


def test_original_display_position_must_match_the_measured_frame(stack, run):
    binding = _pin(stack, run)
    fact = Fact("第 3 帧", "SAMPLE-91 / TURBO\n64 kHz", "独立考题", "64 kHz",
                visual="左侧仪表", frame=3, start_ms=350, end_ms=600)
    case = Case("arbitrary", "motion.gif", b"local-only", (fact,), frame_ms=(100, 250, 250))
    frames = {f"图片 第 {i} 帧 总览": (i, ms) for i, ms in enumerate((0, 100, 350), 1)}
    views = [dict(_fragment(image=PNG), location=label) for label in frames]
    item = dict(_entry(case, views), revision=_HEAD.revision)
    report = gold.evaluate(case, item, views, frames=frames)
    sample = case, item, views, frames, report
    _trace(stack, binding, sample)
    changed = {**frames, views[-1]["location"]: (3, 360)}
    assert attribution.probe(binding, run, case, item, views, changed, report)["invalidEvidence"] == 1
    assert not stack.posts
    stack.answers = [_response("64"), _response("64")]
    assert attribution.probe(binding, run, *sample)["unresolved"] == 1
    assert stack.posts == [stack.original] * 2


def test_diagnostic_exceptions_are_counted_without_changing_scores_or_revealing_payloads(stack, run, monkeypatch):
    secret = "私密错误内容"

    async def fail(*args, **kwargs):
        raise RuntimeError(secret)

    binding = _pin(stack, run)
    sample = _sample()
    before = deepcopy(sample)
    monkeypatch.setattr(gold, "attribute", fail)
    assert attribution.probe(binding, run, *sample)["probeError"] == 1
    assert before == sample and not stack.posts
    monkeypatch.setattr(attribution.replay, "pin", fail)
    assert attribution.pin(stack.db, stack.gateway, _KEY, _NAME, run) is None
    text = run.path.read_text()
    assert secret not in text and _KEY not in text
    failed, unbound = [json.loads(line)["metrics"] for line in text.splitlines()[-2:]]
    assert failed["probeError"] == 1 and not unbound["pinned"]
    assert min(failed["seconds"], unbound["seconds"]) >= 0
