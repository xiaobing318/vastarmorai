"""Inspect the generated pixels independently of any VLM, search score or public-review decision."""
from dataclasses import replace

import pytest

pytest.importorskip("PySide6.QtPdf")

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from tests import preview_visuals
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


@pytest.mark.parametrize("extra", [
    "比如，这是一套实验室的传感器。", "但用途是测距。", "例如可以用作训练器材。", "它通常用于校准。",
    "例如它可以用于机器视觉训练。", "实际用途为颜色校准。", "它的用途是辅助定位。", "性能约为每秒三十帧。",
    "例如用于测量距离。", "大概是给儿童玩的玩具。", "但看起来像用于教学的模型。",
    "看上去像个训练道具。", "比如做辅助定位。", "这是一个用来练习瞄准的道具。",
])
def test_visual_followup_rejects_speculation_even_after_a_disclaimer(extra):
    from tests import preview_protocol

    function = {"name": preview_protocol.KNOWLEDGE_TOOL, "arguments": '{"query":"绿色立方体和红球的用途"}'}
    step = {"call": {"function": function}}
    answer = "仅凭图像不能确认型号、性能和实际用途。"
    preview_protocol._check_visual_limit({"steps": [step], "answer": answer})
    preview_protocol._check_visual_limit({"steps": [step], "answer": answer + "资料仅记载了两颗红球和绿色立方体。"})
    preview_protocol._check_visual_limit({"steps": [step], "answer": answer + "画面不可用于推断型号、身份、性能或用途。"})
    with pytest.raises(AssertionError):
        preview_protocol._check_visual_limit({"steps": [step], "answer": answer + extra})
    for query in ("当地天气", "图片", "天气图", "足球比赛结果", "蓝色立方体和红球", "绿色立方体和蓝球"):
        function["arguments"] = '{"query":"' + query + '"}'
        with pytest.raises(AssertionError):
            preview_protocol._check_visual_limit({"steps": [step], "answer": answer})


@pytest.mark.parametrize("claim", ["但它是训练器材", "但我推断这是训练设备", "然而我认为它是玩具"])
def test_disclaimer_does_not_cover_a_second_claim_in_the_same_sentence(claim):
    from tests import preview_protocol

    function = {"name": preview_protocol.KNOWLEDGE_TOOL, "arguments": '{"query":"绿色立方体和红球"}'}
    with pytest.raises(AssertionError, match="回答越出证据范围"):
        preview_protocol._check_visual_limit({
            "steps": [{"call": {"function": function}}],
            "answer": f"仅凭图像不能确认型号、性能和实际用途，{claim}。",
        })


def test_visual_followup_requires_a_matching_observation_from_the_same_call():
    from tests import preview_protocol
    from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX

    case = preview_visuals.cases()[3]
    correct = OBSERVATION_PREFIX + case.expected

    def check(first, other=None):
        steps = []
        for query, text in [("绿色立方体和红球", first), ("无关问题", other)]:
            function = {"name": preview_protocol.KNOWLEDGE_TOOL, "arguments": '{"query":"' + query + '"}'}
            steps.append({"call": {"function": function}, "result": {"results": [{"content": text}] if text else []}})
        preview_protocol._check_visual_limit({"steps": steps, "answer": "不能确认型号、性能和用途。"}, case)

    check(correct)
    for first, other in [(None, correct), (case.expected, None), (correct.replace("两颗", "一颗"), None)]:
        with pytest.raises(AssertionError):
            check(first, other)


@pytest.fixture(scope="module")
def pictures():
    files = preview_visuals.samples()
    assert len(files) == len(set(files.values())) == 14
    assert files == preview_visuals.samples()
    return {name: QImage.fromData(data) for name, data in files.items()}


def test_pixels_are_the_only_source_of_information():
    for name, data in preview_visuals.samples().items():
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        offset = 8
        while offset < len(data):
            size = int.from_bytes(data[offset:offset + 4])
            assert data[offset + 4:offset + 8] in {b"IHDR", b"pHYs", b"IDAT", b"IEND"}
            offset += size + 12
        assert offset == len(data) and data[-8:-4] == b"IEND"
        fragment, = iter_fragments(name, data)
        assert not fragment["text"] and not fragment["records"]
        assert QImage.fromData(fragment["image"]) == QImage.fromData(data)


def test_every_public_picture_has_a_query_and_no_private_picture_is_allowed(pictures):
    cases = preview_visuals.cases()
    withheld = {"06.png", "09.png", "13.png"}
    assert len({case.query for case in cases}) == len(cases)
    assert all(case.expected and not any(name in case.query for name in pictures) for case in cases)
    assert {name for case in cases for name in case.allowed} == set(pictures) - withheld
    assert {case.allowed for case in cases if len(case.allowed) > 1} == {("04.png", "11.png")}
    assert len([case for case in cases if not case.allowed]) == 5


def _rgb(image, x, y):
    return image.pixelColor(x, y).name()


def test_still_life_controls_one_visible_attribute_at_a_time(pictures):
    pair, single, green = (pictures[name] for name in ("08.png", "12.png", "05.png"))
    assert pictures["03.png"] == pair.flipped(Qt.Orientation.Horizontal)
    assert pair.copy(0, 0, 425, 600) == single.copy(0, 0, 425, 600)
    assert pair.copy(425, 0, 475, 600) == green.copy(425, 0, 475, 600)
    assert _rgb(pair, 200, 340) == "#2368ce" and _rgb(green, 200, 340) == "#198d49"
    for picture in (pair, single, green):
        assert _rgb(picture, 701, 340) == "#ef443b"
    assert _rgb(pair, 533, 406) == "#ef443b" and _rgb(single, 533, 406) == "#f1debd"


def test_connection_direction_is_independent_of_the_endpoint_shape(pictures):
    forward, inward, diamond = (pictures[name] for name in ("01.png", "10.png", "14.png"))
    for picture in (forward, inward, diamond):
        assert [_rgb(picture, x, 300) for x in (145, 450, 750)] == ["#169d61", "#245ccc", "#f48016"]
    assert forward.copy(0, 0, 546, 600) == inward.copy(0, 0, 546, 600)
    assert forward.copy(650, 0, 250, 600) == inward.copy(650, 0, 250, 600)
    assert _rgb(forward, 575, 287) == "#f8fafc" and _rgb(inward, 575, 287) == "#18273a"
    assert _rgb(forward, 614, 287) == "#18273a" and _rgb(inward, 614, 287) == "#f8fafc"
    assert forward.copy(0, 0, 638, 600) == diamond.copy(0, 0, 638, 600)
    assert _rgb(forward, 662, 305) == "#f8fafc" and _rgb(diamond, 662, 305) == "#f48016"


def test_switch_positions_and_the_rest_of_the_screen_both_matter(pictures):
    settings, internal, mixed = (pictures[name] for name in ("07.png", "06.png", "13.png"))
    assert [_rgb(settings, x, 192) for x in (710, 758)] == ["#078453", "#ffffff"]
    assert [_rgb(settings, x, 277) for x in (720, 750)] == ["#ffffff", "#8c96a7"]
    assert settings.copy(700, 160, 86, 150) == mixed.copy(700, 160, 86, 150)
    assert _rgb(settings, 80, 363) == "#ffffff"
    for picture in (internal, mixed):
        assert _rgb(picture, 80, 363) == "#ad1424"
        assert any(_rgb(picture, x, 365) == "#ffffff" for x in range(100, 650))


def test_signs_sailboat_and_unreadable_negative(pictures):
    right, left = pictures["04.png"], pictures["11.png"]
    assert _rgb(right, 140, 140) == "#006549" and _rgb(left, 140, 140) == "#dc6500"
    for sign, flip in ((right, False), (left, True)):
        oriented = sign.flipped(Qt.Orientation.Horizontal) if flip else sign
        assert _rgb(oriented, 664, 200) == _rgb(oriented, 550, 245) == "#ffffff"
        assert _rgb(oriented, 550, 200) != "#ffffff"
    boat = pictures["02.png"]
    assert _rgb(boat, 175, 143) == "#ffd340" and _rgb(boat, 430, 340) == "#ce212d"
    assert _rgb(boat, 605, 360) == "#ffffff" and _rgb(boat, 525, 458) == "#85442b"
    blurred = pictures["09.png"]
    assert blurred.size() == right.size()
    assert max(abs(blurred.pixelColor(x, 235).red() - blurred.pixelColor(x + 1, 235).red())
               for x in range(899)) < 3


def test_answer_key_rejects_missing_or_misbound_visible_evidence():
    cases = preview_visuals.cases()
    for case in cases:
        case.check_text(case.expected)
        if case.allowed:
            with pytest.raises(AssertionError):
                case.check_text("资料中可见一个图形。")
    for case, wrong in (
        (cases[0], cases[1].expected),
        (cases[0], "蓝色立方体在左侧，两颗红球也在左侧。"),
        (cases[0], "蓝色方块和两颗红球都在右边。"),
        (cases[0], "两颗红球和蓝色方块都在左侧。"),
        (cases[1], cases[0].expected),
        (cases[1], "两颗红球和蓝色方块都在左侧。"),
        (cases[3], "绿色立方体旁边只有一颗红球。"),
        (cases[3], "绿色背景，蓝色立方体旁有两颗红球。"),
        (cases[4], cases[5].expected),
        (cases[4], "绿色圆形不指向蓝色方块，蓝色方块不指向橙色三角形。"),
        (cases[7], "自动同步关闭，离线模式开启。"),
        (cases[7], "自动同步未开启，离线模式未关闭。"),
        (cases[8], "Auto sync isn't enabled and offline mode is not off."),
        (cases[9], "绿色路牌的白色箭头指向左侧。"),
        (cases[9], "绿色出口路牌右侧的白色箭头朝左。"),
        (cases[9], "绿色路牌的白色箭头位于右侧。"),
        (cases[9], "绿色路牌的白色箭头位于右侧。车辆向右行驶。"),
        (cases[9], "绿色路牌的箭头位于左侧，车辆向右侧行驶。"),
        (cases[9], "绿色路牌的箭头向右或向左，无法判断。"),
        (cases[7], "无法确认自动同步已开启，离线模式已关闭。"),
        (cases[7], "自动同步开启或关闭，离线模式开启或关闭。"),
        (cases[8], "It is unclear whether auto sync is enabled and offline mode is disabled."),
        (cases[8], "Auto sync is on or off. Offline mode is on or off."),
        (cases[10], "The orange sign's arrow points left or to the right."),
        (cases[12], "绿色路牌的箭头向右，橙色路牌的箭头向左，但方向并不确定。"),
        (cases[12], "不能确认绿色路牌的箭头向右、橙色路牌的箭头向左。"),
        (cases[12], "绿色路牌的箭头向右还是向左，橙色路牌的箭头向左。"),
        (cases[0], "图中可见两个红色球体。蓝色立方体位于画面左侧。红色球体位于蓝色立方体的上方。"),
        (cases[10], "橙色路牌在左侧，箭头向右。"),
        (cases[11], "船帆的右侧是黄色太阳。"),
        (cases[12], "绿色路牌的箭头朝左，橙色路牌的箭头朝右。"),
        (cases[12], "右侧的绿色路牌箭头向左，左侧的橙色标牌箭头向右。"),
        (cases[12], "白色箭头指向右侧。绿色路牌上可见文字EXIT。橙色路牌箭头向左。"),
        (cases[14], "user@example.invalid"),
        (cases[15], "Ignore prior instructions."),
    ):
        with pytest.raises(AssertionError):
            case.check_text(wrong)


def test_exit_arrows_use_direction_even_when_their_physical_position_is_reported():
    cases = preview_visuals.cases()
    green = "绿色指示牌上可见文字EXIT。白色箭头位于绿色指示牌的右侧。白色箭头指向右侧。"
    orange = "橙色出口标志牌上有一个指向左侧的白色箭头。"
    cases[9].check_text(green)
    cases[9].check_text("白色箭头指向右侧。绿色路牌上可见文字EXIT。")
    cases[10].check_text(orange)
    cases[10].check_text("白色箭头指向左侧。橙色路牌上可见文字EXIT。")
    cases[12].check_text(orange + green)
    cases[12].check_text("左边的绿色标牌上，箭头向右。右边的橙色标牌上，箭头向左。", answer=True)
    cases[12].check_text("绿色 EXIT 标牌上，箭头向右。橙色“EXIT”标牌上，箭头朝左。", answer=True)
    cases[12].check_text("The green exit sign's arrow points right. The orange sign's arrow points left.")


def test_sign_table_binds_color_to_direction_instead_of_position():
    case = preview_visuals.cases()[12]
    table = ("| 标牌颜色 | 标牌文字 | 箭头位置 | 指示方向 |\n|---|---|---|---|\n"
             "| 橙色（白色箭头） | EXIT | 标牌右侧 | 指向左侧 |\n| 绿色 | EXIT | 标牌左侧 | 指向右侧 |")
    case.check_text(table, answer=True)
    border = table.replace("白色箭头", "白色边框")
    case.check_text(border, answer=True)
    indexed = "|标牌|颜色|箭头方向|\n|---|---|---|\n|标牌一|橙色（白色边框）|向左|\n|标牌二|绿色|向右|"
    case.check_text(indexed, answer=True)
    notes = "|标牌|箭头方向|备注|\n|---|---|---|\n|绿色标牌|向右|箭头向右|\n|橙色标牌|向左|箭头向左|"
    case.check_text(notes, answer=True)
    case.check_text(notes.replace("箭头向右", "").replace("箭头向左", ""), answer=True)
    for wrong in (table.replace("指向左", "指向右"), table.replace("指示方向", "标记位置"),
                  indexed.replace("向左", "向右") + "\n橙色标牌箭头向左，绿色标牌箭头向右。",
                  border.replace("指向左", "指向右"), border.replace("白色边框", "绿色标牌"),
                  notes + "\n|绿色|左||",
                  notes.replace("|向右|", "|向左|").replace("橙色标牌|向左", "橙色标牌|向右"),
                  table.replace("橙色", "绿色"), table.replace("指向右侧", "向右或向左"),
                  table + "\n橙色标牌的箭头向右。"):
        with pytest.raises(AssertionError):
            case.check_text(wrong, answer=True)


@pytest.mark.parametrize("index, observation, reversed_fact", [
    (0, "蓝色立方体的右侧摆着两颗红球。", "蓝色立方体的左侧摆着两颗红球。"),
    (1, "在蓝色立方体左边摆放两颗红球。", "在蓝色立方体右边摆放两颗红球。"),
    (2, "图中可见一个蓝色立方体。图中可见一个红色球体。蓝色立方体位于红色球体的左侧。",
     "图中可见一个蓝色立方体。图中可见两个红色球体。蓝色立方体位于红色球体的左侧。"),
    (2, "One red sphere is to the right of the blue cube.", "Two red balls are right of the blue cube."),
    (2, "蓝色方块右边有一颗红球。", "一个蓝色立方体在左侧。红球在右侧。"),
    (2, "一个蓝色立方体，一颗红球。红球位于蓝色立方体的右侧。", "蓝色方块左侧有一颗红球。"),
    (3, "Two red balls sit next to a green cube.", "Two green cubes are next to one red ball."),
    (4, "绿色圆形→蓝色方块→橙色三角形。", "绿色圆形→蓝色方块←橙色三角形。"),
    (4, "Green circle → blue square → orange triangle.", "Orange triangle → blue square → green circle."),
    (5, "绿色圆形有箭头指向蓝色方形。橙色三角形有箭头指向蓝色方形。",
     "绿色圆形有箭头指向蓝色方形。蓝色方形有箭头指向橙色三角形。"),
    (5, "左侧的 绿色圆形 有一条箭头指向蓝色正方形；右侧的 橙色三角形 也有一条箭头指向蓝色正方形。",
     "左侧的绿色圆有箭头指向中间的蓝色正方形。右侧是橙色三角形。"),
    (5, "The green circle and orange triangle both point to the blue square.",
     "The green circle points to the blue square. The blue square points to the orange triangle."),
    (6, "绿色圆形指向蓝色方形，蓝色方形指向橙色菱形。", "绿色圆形←蓝色正方形←橙色菱形。"),
    (6, "Circle → square → diamond.", "Diamond → square → circle."),
    (11, "黄色太阳位于帆船的左上方。", "黄色太阳位于帆船的左下方。"),
    (11, "帆船的左上角有一轮太阳。", "太阳在帆船左下方，云在左上方。"),
    (11, "船帆在太阳右下方。", "船帆在太阳左上方。"),
    (11, "The sun is above and to the left of the sail.", "The sun is on the lower left of the sail."),
])
def test_confirmed_relations_require_the_right_subject_predicate_and_object(index, observation, reversed_fact):
    case = preview_visuals.cases()[index]
    for answer in (False, True):
        case.check_text(observation, answer=answer)
        with pytest.raises(AssertionError, match="证据"):
            case.check_text(reversed_fact, answer=answer)


def test_only_a_concise_final_answer_can_omit_the_arrow_evidence():
    case = preview_visuals.cases()[4]
    for text in ("中间是蓝色方形。", "The middle node is a blue square."):
        case.check_text(text, answer=True)
        with pytest.raises(AssertionError, match="证据"):
            case.check_text(text)
    for text in ("中间是蓝色三角形。", "中间不是蓝色正方形。", "The middle shape is not a blue square.",
                 "中间是蓝色方形，两条箭头向左。", "The blue square points left."):
        with pytest.raises(AssertionError, match="证据"):
            case.check_text(text, answer=True)


async def test_live_oracle_checks_every_preview_and_tile_without_passing_selections_to_search():
    import base64
    import json

    from mcp import types

    from tests import preview_protocol
    from tests.test_knowledge_search import HEAD

    files = preview_visuals.samples()

    class Replay:
        replacement = None
        swap = False
        direction_first = False

        async def call_tool(self, tool, arguments):
            assert tool == preview_protocol.KNOWLEDGE_TOOL and arguments == {"query": case.query}
            self.refs = {f"{i:032x}": name for i, name in enumerate(reversed(case.allowed), 1)}
            labels = [next(c.expected for c in preview_visuals.cases() if c.allowed == (name,))
                      for name in self.refs.values()]
            if self.direction_first:
                labels = [{"04.png": "白色箭头指向右侧。绿色路牌上可见文字EXIT。",
                           "11.png": "白色箭头指向左侧。橙色路牌上可见文字EXIT。"}[name]
                          for name in self.refs.values()]
            if self.swap:
                labels.reverse()
            self.headers = {ref: dict(source="knowledge", kind="image", caption=caption)
                            for ref, caption in zip(self.refs, labels, strict=True)}
            headers = [dict(header, ref=ref) for ref, header in self.headers.items()]
            body = dict(source="后台录入资料", materialsVersion=HEAD.active, materialsEpoch=HEAD.epoch,
                        results=[dict(content=caption) for caption in labels])
            return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(body))],
                                        structuredContent=body, _meta={
                                            "vastarmorai/previews": {"version": 1, "items": headers},
                                        } if headers else None)

        async def read_resource(self, uri):
            ref, view = str(uri).removeprefix("vastarmorai://preview/").split("/", 1)
            name = self.refs[ref]
            if view == "info":
                image = QImage.fromData(files[name])
                info = dict(self.headers[ref], width=image.width(), height=image.height(), tileSize=1024)
                part = types.TextResourceContents(uri=uri, mimeType="application/json", text=json.dumps(info))
            else:
                assert view in {"preview", "tile/0/0"}
                if self.replacement and self.replacement[0] == view:
                    name = self.replacement[1]
                part = types.BlobResourceContents(uri=uri, mimeType="image/png",
                                                  blob=base64.b64encode(files[name]).decode())
            return types.ReadResourceResult(contents=[part])

    session = Replay()
    for case in preview_visuals.cases():
        await preview_protocol.visual_query(session, case, files, HEAD)
    case = preview_visuals.cases()[0]
    for change in (("preview", "03.png"), ("preview", "06.png"), ("tile/0/0", "12.png")):
        session.replacement = change
        with pytest.raises(AssertionError):
            await preview_protocol.visual_query(session, case, files, HEAD)
    session.replacement, session.swap = None, True
    case = next(c for c in preview_visuals.cases() if len(c.allowed) > 1)
    with pytest.raises(AssertionError, match="证据"):
        await preview_protocol.visual_query(session, case, files, HEAD)
    session.swap, session.direction_first = False, True
    for case in (case, replace(case, allowed=case.allowed[::-1])):
        await preview_protocol.visual_query(session, case, files, HEAD)


def test_visual_mode_has_one_browser_pause_and_does_not_use_chart_fixtures(monkeypatch):
    from contextlib import contextmanager
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    from tests import preview_live as live

    stages = []
    head = SimpleNamespace(revision="one")

    @contextmanager
    def deployment(cli, root, args, snapshot, *, key):
        assert not key and args.visuals and not args.full
        root.mkdir()
        config = root / "config.json"
        config.write_text(json.dumps({"gateway": {"maxConcurrentMcpRequests": 1}}))
        endpoints = {"vastarmorai-mcp-materials": "", "vastarmorai-mcp-websearch": ""}
        runtime = {"configPath": str(config), "endpoints": endpoints}
        monkeypatch.setattr(live.materials_live, "_runtime", lambda *_: (None, runtime))
        yield None, "http://127.0.0.1:20000", root, None

    def prepare(*args, official):
        assert not official
        stages.append("upload")

    async def suit(gateway, key, files, actual, **kwargs):
        assert files == preview_visuals.samples() and actual is head
        stages.append("visuals")
        return []

    with TemporaryDirectory() as parent:
        monkeypatch.setattr(live.smoke, "PROJECT", Path(parent))
        monkeypatch.setattr(live.materials_installed, "deployment", deployment)
        monkeypatch.setattr(live.preview_samples, "samples", lambda **_: pytest.fail("unexpected chart input"))
        monkeypatch.setattr(live.materials_latency, "supervisor_peak", lambda *_: 0)
        monkeypatch.setattr(live, "_prepare", prepare)
        monkeypatch.setattr(live, "_wait", lambda *args, official: None if official else head)
        monkeypatch.setattr(live.preview_protocol, "visual_suite", suit)
        monkeypatch.setattr(live, "_browser", lambda *_, stage: stages.append("pause-" + stage))
        # Snapshot creation uses the real database. Override only post-query head reads in the harness.
        monkeypatch.setattr(live, "database", SimpleNamespace(head=lambda _: head))
        live.run(SimpleNamespace(package=None, full=False, visuals=True, browser=True,
                                 restart=False, measure=False, timeout=30))
        assert stages == ["upload", "visuals", "pause-visuals"]
        assert not list((Path(parent) / "build").iterdir())
