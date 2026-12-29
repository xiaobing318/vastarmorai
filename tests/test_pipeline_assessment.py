"""One original follows the same decision protocol through both storage adapters."""

from copy import deepcopy
import json

import pytest

from tests.test_knowledge_store import repo
from vastarmorai_service_manager.materials_sync import knowledge_understand, knowledge_worker
from vastarmorai_service_manager.materials_sync import official_understanding as official
from vastarmorai_service_manager.materials_sync.summary_policy import EmptyMaterial, MissingSummary
from vastarmorai_service_manager.materials_sync.vision import _Pause


class Requests:
    def __init__(self, *answers, effort="low", highest="high"):
        self.answers = iter(answers)
        self.calls = []
        self.levels = dict(validity="low" if effort else "", understand=effort, confirm=highest)

    def effort(self, purpose):
        return self.levels.get(purpose, "")

    async def __call__(self, operation):
        purpose = operation.purpose
        if purpose == "synthesize":
            return "说明"
        if purpose == "align":
            from tests.review_responses import supported

            return supported(operation)
        self.calls.append(purpose)
        reply = next(self.answers)
        if isinstance(reply, type) and issubclass(reply, Exception):
            raise reply
        if purpose == "validity":
            return reply
        return {**knowledge_understand.extract(operation.keywords["fragment"]),
                "summary": reply, "safety": "allowed"}


@pytest.fixture(params=["official", "manual"])
def read(repo, request):
    data = "适用于二号设备。".encode()
    checkpoints = []
    url = "https://www.vastarmor.com.cn/source.txt"
    record = dict(body="", title="设备", source={}, url=url, links={url: repo.put_blob(data)})
    item = dict(name="source.txt", data=data, related={})

    async def resume(generate, attempt=1):
        saved = json.loads(json.dumps(checkpoints[-1])) if checkpoints else None
        if request.param == "official":
            draft = saved or dict(fragments=[], overview="")
            return await official.interpret(repo, record, True, generate, draft,
                                            lambda: checkpoints.append(deepcopy(draft)), attempt=attempt)
        return await knowledge_worker.interpret(item, {}, saved, dict(visual="image", text="model"), generate,
                                                lambda value: checkpoints.append(deepcopy(value)),
                                                lambda: False, attempt=attempt)

    return resume


@pytest.mark.parametrize("outcome", ["suspicious", "uncertain", "bad"])
async def test_screen_only_routes_actual_read(read, outcome):
    generate = Requests(outcome, "高档确认有实质内容")
    result = await read(generate)
    assert generate.calls == ["validity", "confirm"]
    part, = result["fragments"]
    assert part["summary"] == "高档确认有实质内容"
    assert part["actualByStage"]["confirm"] == "high" and part["confirmReason"]


@pytest.mark.parametrize("level", ["", "only"])
async def test_default_or_single_level_still_needs_a_full_request(read, level):
    generate = Requests("valid", EmptyMaterial, effort=level, highest=level)
    with pytest.raises(EmptyMaterial):
        await read(generate)
    assert generate.calls == ["validity", "understand"]


async def test_low_empty_is_not_authority_and_restart_resumes_only_confirmation(read):
    generate = Requests("valid", EmptyMaterial, _Pause)
    with pytest.raises(_Pause):
        await read(generate)
    assert generate.calls == ["validity", "understand", "confirm"]
    restart = Requests("可用说明")
    result = await read(restart)
    assert restart.calls == ["confirm"]
    assert result["fragments"][0]["summary"] == "可用说明"


async def test_third_round_can_confirm_without_debiting_its_interrupted_predecessor(read):
    generate = Requests("valid", MissingSummary, EmptyMaterial, MissingSummary, EmptyMaterial, _Pause)
    for attempt in (1, 2):
        with pytest.raises(MissingSummary):
            await read(generate, attempt)
    with pytest.raises(_Pause):
        await read(generate, 3)
    assert generate.calls == ["validity", "understand", "understand", "confirm", "understand", "confirm"]
    restart = Requests("恢复浅色页面")
    result = await read(restart, 3)
    assert restart.calls == ["confirm"]
    assert result["fragments"][0]["summary"] == "恢复浅色页面"


async def test_explicitly_confirmed_blank_terminal_survives_transport_retry(read):
    generate = Requests("valid", EmptyMaterial, OSError)
    with pytest.raises(OSError):
        await read(generate)
    restart = Requests(EmptyMaterial)
    with pytest.raises(EmptyMaterial):
        await read(restart)
    assert restart.calls == ["confirm"]


def test_duplicate_native_table_rows_start_unapproved_and_keep_physical_numbers():
    fragment = dict(location="CSV 行 51–53", image=None, records=[], tableHeader="设备\t压力",
                    text="设备\t压力\n甲\t1 Pa\n甲\t1 Pa\n乙\t2 Pa")
    part = knowledge_understand.extract(fragment)
    assert not part["facts"]
    assert part["rows"] == [51, 52, 53]
    assert part["pending"] == part["candidates"] == ["设备\t压力\n甲\t1 Pa"] * 2 + ["设备\t压力\n乙\t2 Pa"]


@pytest.mark.parametrize("screen, purposes", [
    ('{"validity":"valid"}', ["validity", "understand", "confirm"]),
    ('{"validity":"suspicious"}', ["validity", "confirm"]),
    ('{"validity":"valid","validity":"suspicious"}', ["validity", "confirm"]),
    ("not json", ["validity", "confirm"]),
    ("", ["validity", "confirm"]),
])
async def test_normal_stream_replies_choose_actual_efforts_and_resend_original(screen, purposes):
    import httpx

    from tests.test_knowledge_understand import _stream
    from vastarmorai_service_manager.materials_sync import vision_model
    from vastarmorai_service_manager.materials_sync.pipeline import analysis, contracts

    text = "配电盘三号位"
    group = [dict(location="正文", image=None, records=[], text=text)]
    position = contracts.Position("knowledge", "a" * 64, 0, "manual")
    requests = []
    answers = {"low": screen, "medium": '{"noInformation":true,"summary":""}',
               "high": json.dumps({"summary": "给出了配电盘位置", "blocked": False})}
    levels = dict(validity="low", understand="medium", confirm="high")

    def respond(request):
        body = json.loads(request.content)
        content = body["messages"][0]["content"][0]["text"]
        assert text in content
        level = body["reasoning_effort"]
        return httpx.Response(200, text=_stream(answers[level]))

    draft = {}

    async def save():
        assert draft["_readings"]["0"]["input"] == position.fingerprint(group)

    async with httpx.AsyncClient(base_url="http://unit", params={"model": "test"},
                                 transport=httpx.MockTransport(respond)) as client:
        async def generate(operation):
            requests.append(operation.purpose)
            assert operation.location == position.fingerprint(group)
            with vision_model.reasoning(levels[operation.purpose]):
                return await operation(client, 0)

        generate.effort = levels.__getitem__
        part, = await analysis.read(position, group, True, generate, draft, save)
    assert requests == purposes
    assert part["actualByStage"] == {purpose: levels[purpose] for purpose in purposes}
    assert part["inputDigest"] == position.fingerprint(group)
    assert part["summary"] == "给出了配电盘位置"
    assert not draft


async def test_paired_chart_resumes_the_single_pending_confirmation():
    from vastarmorai_service_manager.materials_sync.pipeline import analysis, contracts

    views = [dict(location="图表 总览", image=b"chart", text="", records=[dict(x=1)]),
             dict(location="图表 局部", image=b"crop", text="", records=[])]
    position = contracts.Position("official", "b" * 64, 9, "产品资料包")
    calls, snapshots, draft = [], [], {}

    async def save():
        snapshots.append(deepcopy(draft))

    async def generate(operation):
        calls.append(operation.purpose)
        assert operation.keywords["detail"] is views[1]
        if operation.purpose == "validity":
            assert operation.keywords["fragment"] is views[0]
            return "valid"
        assert operation.keywords["overview"] is views[0]
        if operation.purpose == "understand":
            raise EmptyMaterial
        if calls.count("confirm") == 1:
            raise _Pause
        return [{"summary": view["location"]} for view in views]

    generate.effort = lambda purpose: "high" if purpose == "confirm" else "low"
    with pytest.raises(_Pause):
        await analysis.read(position, views, True, generate, draft, save)
    assert snapshots[-1]["_readings"]["9"]["confirm"]
    recovered = deepcopy(snapshots[-1])
    parts = await analysis.read(position, views, True, generate, recovered, save)
    assert [part["summary"] for part in parts] == [view["location"] for view in views]
    assert calls == ["validity", "understand", "confirm", "confirm"] and not recovered
    assert position.fingerprint(views) != contracts.Position(
        "knowledge", position.origin, position.number, position.member).fingerprint(views)


async def test_manual_decisions_on_duplicate_rows_survive_rereading_at_their_own_positions():
    from tests.review_responses import response
    from vastarmorai_mcp_materials import evidence_projection

    item = dict(id="meter", name="仪表.csv", data="工位,压力(Pa)\n甲,10\n甲,10\n乙,15".encode(), related={})
    windows = []

    async def generate(operation):
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose == "understand":
            return {**knowledge_understand.extract(operation.keywords["fragment"]),
                    "safety": "allowed", "summary": "工位压力表"}
        assert operation.purpose == "align"
        payload = json.loads(operation.keywords["prompt"].rsplit("\n", 1)[1])
        indices = payload["原序号"]
        windows.append(indices)
        assert payload["候选"] == payload["证据"]
        return response(*((i, -1 if index == 0 else i, "uncertain") for i, index in enumerate(indices)))

    async def process(previous):
        return await knowledge_worker.interpret(item, previous, {}, dict(text="m", visual="v"), generate,
                                                lambda value: None, lambda: False, reprocess=True)

    result = await process({})
    part, = result["fragments"]
    assert part["rows"] == [2, 3, 4] and len(part["pending"]) == 3
    assert part["candidates"][0] == part["candidates"][1]
    assert part["proofs"][1]["evidence"] == 1 and part["proofs"][1]["row"] == 3
    with pytest.raises(ValueError):
        knowledge_worker.review(result, dict(fragment=0, fact=0, kind="fact", action="approve"))
    misplaced = deepcopy(result)
    misplaced["fragments"][0]["proofs"][1]["evidence"] = 0
    with pytest.raises(ValueError):
        knowledge_worker.review(misplaced, dict(fragment=0, fact=1, kind="fact", action="approve"))
    assert not evidence_projection.approved(part, result["skipLayout"])
    for action, index in [("approve", 1), ("reject", 0)]:
        knowledge_worker.review(result, dict(fragment=0, fact=index, kind="fact", action=action))
    repeated = await process(result)
    part, = repeated["fragments"]
    assert windows == [[0, 1, 2], [2]]
    assert set(evidence_projection.approved(part, repeated["skipLayout"])) == {1}
    decisions = evidence_projection.decisions(part, repeated["skipLayout"])
    assert decisions[0]["manual"] == "rejected" and decisions[1]["manual"] == "approved"
    assert part["pending"] == [part["candidates"][2]] and not part["rejected"]


@pytest.mark.parametrize("changed", ["validity", "confirm", "verify", "public_review"])
async def test_save_on_decoder_thread_checks_only_the_stage_that_just_completed(changed):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from vastarmorai_service_manager.materials_sync.pipeline import contracts, progress, readers

    outdated = set()
    phase = "confirm"

    async def answer(probe, request, cancelled):
        assert request.purpose == phase
        return "ok"

    vision = SimpleNamespace(generate=answer, current=lambda purpose: purpose not in outdated)
    operation = contracts.request(phase, knowledge_understand.understand)
    assert await progress.dispatch(vision, None, operation, lambda: False) == "ok"
    outdated.add(changed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if changed == phase:
            with pytest.raises(_Pause):
                await readers.cpu(pool, progress.require_current, vision)
        else:
            await readers.cpu(pool, progress.require_current, vision)


async def test_superseded_blank_cannot_spend_a_round_or_hide_a_failed_release():
    from types import SimpleNamespace

    from vastarmorai_service_manager.materials_sync.pipeline import contracts, progress
    from vastarmorai_service_manager.materials_sync.vision import _Unreleased

    async def answer(probe, request, cancelled):
        vision.current = lambda purpose: False
        raise error

    operation = contracts.request("understand", knowledge_understand.understand)
    for error, expected in ((EmptyMaterial, _Pause), (MissingSummary, _Pause), (_Unreleased, _Unreleased)):
        vision = SimpleNamespace(generate=answer, current=lambda purpose: True)
        with pytest.raises(expected):
            await progress.dispatch(vision, None, operation, lambda: False)
