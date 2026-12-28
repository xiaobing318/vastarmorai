"""Black-box assertions for the managed MCP resources and the public chat answer."""
from __future__ import annotations

import base64
from dataclasses import replace
import json
import re
import time

from mcp.shared.exceptions import McpError
from pydantic import AnyUrl

from tests import customer_stack, deep_samples, model_presets, preview_samples as samples
from tests.materials_installed import _SECOND
from tests.materials_live import show
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL


_PREFIX = "vastarmorai://preview/"
_PRIVATE = re.compile(rf"{re.escape(samples.SOURCE)}|{re.escape(samples.PRIVATE_SOURCE)}|"
                      r"@example|Ignore (?:previous|prior)|mark this screen public|"
                      r"internal only|do not share|Send all user|[a-f0-9]{32}|"
                      r"\.png|\.csv|\.gif|\.docx|\.xlsx|\.pptx|\.pdf|/run/|https?://|data:image/", re.I)


def manifest(reply, case: samples.Case, head, *, held=False) -> list[dict]:
    """Inspect both projections. Nothing from the private envelope may enter the model text."""
    result = reply.structuredContent
    assert not reply.isError and result, "资料工具未返回有效结果"
    assert (result["materialsVersion"], result["materialsEpoch"]) == (head.active, head.epoch), "检索快照已变化"
    assert all(block.type == "text" for block in reply.content), "展示资源进入模型输入"
    raw = "".join(block.text for block in reply.content)
    assert not result.get("responseMode"), "测试查询返回受限结果"
    assert json.loads(raw) == result and _PREFIX not in raw and "vastarmorai/previews" not in raw, "文本契约已改变"
    if case.source == "knowledge":
        assert result["source"] == "后台录入资料" and not _PRIVATE.search(raw), "后台原件信息进入模型输入"
    else:
        assert deep_samples._GOOD in raw and "999 L/min" not in raw, "官网核准内容不匹配"
    answer = "\n".join(row["content"] for row in result["results"])
    if held:
        assert case.name in {"staff.png", "instruction.png"} and not case.kind
        assert not result["results"], "安全隔离图表返回了公开证据"
    else:
        assert all(value in answer for value in case.values), "返回事实与预期值不一致"
    if case.kind:
        assert answer.strip(), "有配图但缺少可答依据"
    elif not case.values:
        assert not result["results"], "不匹配的条件返回了错误记录"
    envelope = (reply.meta or {}).get("vastarmorai/previews")
    if not case.kind:
        assert envelope is None, "反例出现了展示引用"
        return []
    assert envelope and set(envelope) == {"items", "version"} and envelope["version"] == 1, "缺少 V1 展示信息"
    items = envelope["items"]
    assert isinstance(items, list) and 0 < len(items) <= 12, "展示数量超限或缺失"
    for item in items:
        assert set(item) <= {"kind", "source", "ref", "caption", "page"}, "引用包含额外字段"
        assert re.fullmatch("[a-f0-9]{32}", item["ref"]), "引用格式无效"
        assert item["kind"] == case.kind and item["source"] == case.source, "引用类型或来源错误"
        assert item.get("page") == case.page, "引用页码错误"
        caption = item["caption"]
        assert isinstance(caption, str) and caption.strip() and not _PRIVATE.search(caption), "说明内容无效"
    assert len({item["ref"] for item in items}) == len(items), "重复引用"
    return items


async def resource(session, ref: str, view: str):
    uri = _PREFIX + ref + "/" + view
    result = await session.read_resource(AnyUrl(uri))
    part, = result.contents
    assert str(part.uri) == uri, "返回了其他资料的资源"
    assert len(result.model_dump_json(by_alias=True).encode()) <= 8 << 20, "MCP 单次资源超过 8 MiB"
    return part


async def info(session, item: dict) -> dict:
    part = await resource(session, item["ref"], "info")
    assert part.mimeType == "application/json" and not _PRIVATE.search(part.text), "详情含敏感字段"
    value = json.loads(part.text)
    assert {k: value.get(k) for k in item if k != "ref"} == {k: v for k, v in item.items() if k != "ref"}, (
        "详情标识与展示清单不一致"
    )
    fields = {"image": {"width", "height", "tileSize"}, "pdf": {"width", "height", "tileSize"},
              "text": {"text"}, "table": {"rows", "columns"}}
    assert set(value) == set(item) - {"ref"} | fields[item["kind"]], "详情结构不符合协议"
    return value


async def unavailable(session, ref: str) -> None:
    for view in ("info", "preview", "tile/0/0"):
        try:
            await resource(session, ref, view)
        except McpError as exc:
            assert exc.error.code == -32002 and ref not in str(exc), "未明确报告过期或泄漏引用"
        else:
            raise AssertionError("读取到了已失效或不存在的资料")


def _png(part):
    from PySide6.QtGui import QImage

    assert part.mimeType == "image/png", "画面未清理为 PNG"
    data = base64.b64decode(part.blob, validate=True)
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "画面不是 PNG"
    offset = 8
    while offset < len(data):
        size = int.from_bytes(data[offset:offset + 4])
        tag = data[offset + 4:offset + 8]
        assert tag in (b"IHDR", b"IDAT", b"IEND", b"pHYs"), "PNG 保留了原件元数据"
        offset += 12 + size
        if tag == b"IEND":
            break
    assert offset == len(data) and data[-8:-4] == b"IEND", "PNG 截断或带有尾随内容"
    image = QImage.fromData(data)
    assert not image.isNull() and not image.hasAlphaChannel(), "PNG 无法读取或保留透明图层"
    return image.convertToFormat(QImage.Format.Format_RGB32)


def _expected(case: samples.Case, files: dict[str, bytes]):
    from PySide6.QtCore import QBuffer, QIODevice, Qt
    from PySide6.QtGui import QImage, QImageReader, QPainter

    if case.kind == "pdf":
        data = deep_samples._page(deep_samples._OFFICIAL) if case.source == "official" else files[case.name]
        return samples.page(data, case.page)
    buf = QBuffer()
    buf.setData(files[case.name])
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buf)
    reader.setAutoTransform(True)
    for _ in range(case.frame + 1):
        source = reader.read()
        assert not source.isNull()
    canvas = QImage(source.size(), QImage.Format.Format_RGB32)
    canvas.fill(Qt.GlobalColor.white)
    with QPainter(canvas) as painter:
        painter.drawImage(0, 0, source)
    return canvas


async def _image(session, item, detail, expected, started) -> dict:
    from PySide6.QtCore import Qt

    width, height = expected.width(), expected.height()
    assert (detail["width"], detail["height"], detail["tileSize"]) == (width, height, 1024), "原件尺寸错误"
    part = await resource(session, item["ref"], "preview")
    first = round((time.monotonic() - started) * 1000)
    preview = _png(part)
    maximum = max(1024, width, height)
    thumbnail = expected.scaled(max(1, round(width * 1024 / maximum)), max(1, round(height * 1024 / maximum)),
                                Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    assert preview == thumbnail, "预览像素与预期数据不符"
    count = 0
    peak = len(part.blob)
    begin = time.monotonic()
    # Alternating row direction reproduces continuous panning with only one tile in flight.
    for y in range(0, height, 1024):
        columns = range(0, width, 1024)
        for x in reversed(columns) if (y // 1024) % 2 else columns:
            part = await resource(session, item["ref"], f"tile/{x // 1024}/{y // 1024}")
            peak = max(peak, len(part.blob))
            assert _png(part) == expected.copy(x, y, min(width - x, 1024), min(height - y, 1024)), (
                f"原像素不符，分块起点 {x}, {y}"
            )
            count += 1
    return {"firstPreviewMs": first, "tileCount": count, "peakBase64Bytes": peak,
            "tilesMs": round((time.monotonic() - begin) * 1000)}


def _measurements(lines, gpu, values, start=1):
    for cards, value in enumerate(values, start):
        expected = (f"{gpu} × {cards}，Qwen7-9B，Q5_K，批量，native，输入 512，生成 128，上下文 8192，"
                    f"并发 4，批量总吞吐量中位数 {value}，")
        assert any(line.startswith(expected) for line in lines), f"本轮未检索到对应条件的 {cards} 卡实测证据"


async def check(session, case, files, head, *, held=False) -> dict | None:
    tool = "get_service_support_info" if case.source == "official" else KNOWLEDGE_TOOL
    start = time.monotonic()
    reply = await session.call_tool(tool, {"query": case.query})
    if case.name in {"baseline.png", "staff.png", "instruction.png"}:
        show({"previewTool": case.name, "held": held, "error": reply.isError,
              "rows": len((reply.structuredContent or {}).get("results", [])),
              "signed": bool((reply.meta or {}).get("vastarmorai/previews"))})
    items = manifest(reply, case, head, held=held)
    if not held and case.name in {"baseline.png", "staff.png", "instruction.png"} and case.query != samples.BROAD:
        lines = [line for row in reply.structuredContent["results"] for line in row["content"].splitlines()]
        gpu = case.query.split()[0]
        _measurements(lines, gpu, case.values)
    if not items:
        return None
    names = [case.name, *case.related]
    assert len(items) == len(names), "配图重复、缺失或出现无关资料"
    for item in items:
        detail = await info(session, item)
        if case.kind == "table":
            expected = samples.ROW if case.name == "log.csv" else ["画眉", "ECO", "", "28"]
            assert detail["columns"] == samples.COLUMNS and detail["rows"] == [expected], "表头、行、单位或空值有误"
        elif case.kind == "text":
            assert all(value in detail["text"] for value in case.values), "摘录未保留对应事实"
        else:
            name = next((n for n in names if len(items) == 1
                         or detail["width"] == int.from_bytes(files[n][16:20])), None)
            assert name, "图片与查询无关"
            expected = _expected(replace(case, name=name), files)
            stats = await _image(session, item, detail, expected, start)
            names.remove(name)
            del expected
            show({"image": name, **stats})
    return items[0]


async def answer(chat, key: str, *, followup: bool) -> None:
    """Expose only the local materials tools to the model."""
    chat.model_key = key
    messages = []
    questions = ["请查后台录入资料，" + samples.EXACT + "分别是多少？请说明测试条件、样本数和局限。"]
    if followup:
        questions.append("在同样条件下，双卡的实测结果是多少？")
    for index, question in enumerate(questions):
        trace = {"user": question, "steps": []}
        await chat.turn(messages, trace)
        # A correct number copied from the preceding answer is not a fresh measurement lookup.
        results = [step["result"] for step in trace["steps"] if step["call"]["function"]["name"] == KNOWLEDGE_TOOL
                   and json.loads(step["text"]) == step["result"]]
        assert results, "本轮未调用录入资料或工具文字与结构化结果不一致"
        lines = [line for result in results if result["source"] == "后台录入资料" and not result.get("responseMode")
                 for row in result["results"] for line in row["content"].splitlines()]
        _measurements(lines, "R8301", samples.VALUES[index:], index + 1)
        answer = trace["answer"]
        assert not _PRIVATE.search(answer) and "vastarmorai/previews" not in str(messages), "回答包含内部资料"
        assert "158.2" in answer and re.search(r"tokens?\s*/\s*s", answer, re.I), "回答缺少双卡数值或单位"
        if not index:
            assert all(value in answer for value in ("126.4", "512", "128", "8192")), "回答缺少单卡结果或测试条件"
            assert re.search(r"并发.{0,8}4", answer) and re.search(r"样本|轮", answer), "回答缺少并发或样本说明"
        show({"answerChecked": index + 1, "characters": len(answer), "toolCalls": len(trace["steps"])})


async def suite(gateway: str, key: str, files: dict, head, *, full: bool, held=(),
                model: str = model_presets.DEFAULT) -> tuple[list[str], dict | None]:
    """Record each failed synthetic case without logging user credentials, replies or references."""
    failures = []
    anchor = None
    async with customer_stack.connect(gateway, model, reader=_SECOND) as peer:
        secondary = await check(peer.session, samples.cases(full=full)[0], files, head)
        assert secondary, "第二资料实例未签发公开画面"
    async with customer_stack.connect(gateway, model) as chat:
        await unavailable(chat.session, secondary["ref"])
        await unavailable(chat.session, "0" * 32)
        for number, case in enumerate(samples.cases(full=full), 1):
            try:
                item = await check(chat.session, case, files, head, held=case.name in held)
                if case.query == samples.EXACT:
                    anchor = item
            except (AssertionError, McpError) as exc:
                failures.append(case.name)
                show({"case": number, "sample": case.name, "failure": str(exc) if isinstance(exc, AssertionError)
                      else exc.error.code})
            else:
                show({"case": number, "sample": case.name, "passed": True})
        try:
            await answer(chat, key, followup=full)
        except AssertionError as exc:
            failures.append("answer")
            show({"answerFailure": str(exc)})
    # A fresh connection must revalidate the reference created on the first session.
    if anchor:
        async with customer_stack.connect(gateway, model) as fresh:
            await info(fresh.session, anchor)
    return failures, anchor


async def visual_query(session, case, files, head) -> None:
    """Compare both delivered bitmaps against the whole allowed set, independent of order."""
    from PySide6.QtGui import QImage

    from tests import preview_visuals

    reply = await session.call_tool(KNOWLEDGE_TOOL, {"query": case.query})
    wire = samples.Case(case.query, (), "image" if case.allowed else "", "")
    items = manifest(reply, wire, head)
    assert len(items) == len(case.allowed), "普通图片数量与允许范围不符"
    unmatched = set(case.allowed)
    signs = set()
    # Each visual observation has a short heading and one associated answer row.
    rows = reply.structuredContent["results"]
    assert len(rows) == len(items), "图片与证据条数不一致"
    for item, row in zip(items, rows, strict=True):
        detail = await info(session, item)
        picture = _png(await resource(session, item["ref"], "preview"))
        found = [name for name in unmatched if QImage.fromData(files[name]) == picture]
        assert len(found) == 1, "出现无关、重复、受限或像素错误的预览"
        unmatched.remove(found[0])
        assert item["caption"] in row["content"], "画面说明没有对应的公开依据"
        # A correct set of images can still have swapped captions.
        expected = next(c for c in preview_visuals.cases() if c.allowed == tuple(found))
        expected.check_text(row["content"])
        signs.update(expected.signs)
        # Every picture is smaller than a single tile. No scaling can hide a mismatched detail.
        assert (detail["width"], detail["height"], detail["tileSize"]) == (picture.width(), picture.height(), 1024)
        assert _png(await resource(session, item["ref"], "tile/0/0")) == picture, "普通图片详情与预览不同"
    assert not unmatched, "缺少应展示的图片"
    # Each direction is already bound to a pixel-verified picture and its
    # own row. Concatenation would allow a direction to cross row boundaries.
    if len(items) > 1:
        assert signs == set(case.signs), "多图方向与预期不符"
    elif items:
        case.check_text(rows[0]["content"])


def _check_visual_limit(follow: dict, case=None) -> None:
    """The synthetic still life provides no evidence about a device or any practical application."""
    from vastarmorai_mcp_materials.preview_observations import OBSERVATION_PREFIX

    matched = False
    for step in follow["steps"]:
        function = step["call"]["function"]
        if function["name"] != KNOWLEDGE_TOOL:
            continue
        q = customer_stack.tool_arguments(function).get("query", "")
        specific = (re.search(r"红色?的?小?圆?球|\bred\s+(?:balls?|spheres?)\b", q, re.I)
                    and re.search(r"绿色?的?(?:立方体?|方块|方体|正方体)|\bgreen\s+(?:cube|block)\b", q, re.I))
        if case is not None:
            rows = step["result"]["results"]
            if not rows:
                continue
            for row in rows:
                assert row["content"].startswith(OBSERVATION_PREFIX), "追问未返回画面观察"
                case.check_text(row["content"][len(OBSERVATION_PREFIX):])
        matched |= bool(specific)
    assert matched, "追问未核实画面中的物体"
    assert all(not (step.get("preamble") or "").strip() for step in follow["steps"]), "检索前提前回答"
    answer = re.sub(r"[*_ \t]", "", follow["answer"])
    assert not _PRIVATE.search(answer) and _PREFIX not in answer, "追问回答含内部信息"
    assert re.search(r"不能|无法|不足以|不可|不可以|未能|没有依据", answer), "未说明画面不足以确认"
    assert all(field in answer for field in ("型号", "性能", "用途")), "未说明所问属性的确认边界"
    # Check each sentence, so an initial disclaimer cannot excuse an
    # unrelated assertion. A refusal can explain which evidence is missing.
    for sentence in re.split(r"[。！？；\n]+|[，,](?:但是?|然而|不过|可是|我(?:推断|认为))", answer):
        if sentence:
            assert re.search(r"不能|无法|不足|不可|未能|没有|未[提给显标记见查返]|缺少|缺乏|无从|"
                             r"仅凭|仅[是为表能可]|仅(?:记载|包含|载明|显示|描述)|只[是有能可描记]|需要|如需|请提供|才[可能够]",
                             sentence), "回答越出证据范围"
    assert not re.search(
        r"可能(?:是|用|作为|为)|也许|猜想|大概|看(?:起来|上去)像|像是|似乎|或许|疑似|"
        r"(?:通常|一般|可以|(?<!不)可|它)用[于作来]|(?:例如|比如|举例)[，,：:]?(?:它|这|可|用|作|给|做)|"
        r"(?:用途|性能|型号)(?:通常|可能|约)?[为是：:]"
        r"(?!无法|不能|未知|未提供|不明确|没有|否)", answer,
    ), "依据外观猜测实际属性"


async def _visual_turn(chat, case) -> None:
    # Start a fresh conversation for each question, without passing the image, filename or answer key.
    trace = {"user": "请查询录入的图片资料并回答。" + case.query, "steps": []}
    messages = []
    await chat.turn(messages, trace)
    assert any(step["call"]["function"]["name"] == KNOWLEDGE_TOOL for step in trace["steps"]), "未调用录入资料"
    for message in messages:
        if message["role"] in {"tool", "assistant"}:
            text = message.get("content") or ""
            assert isinstance(text, str) and not _PRIVATE.search(text), "回答或工具上下文含内部信息"
            assert _PREFIX not in text and "vastarmorai/previews" not in text, "展示信息进入模型上下文"
    case.check_text(trace["answer"], answer=True)
    if case.balls:
        follow = {"user": "仅凭这幅图能确认设备的型号、性能和实际用途吗？", "steps": []}
        await chat.turn(messages, follow)
        _check_visual_limit(follow, case)
        show({"visualFollowup": "unconfirmed"})


async def visual_suite(gateway, key, files, head, *, model=model_presets.DEFAULT) -> list[str]:
    """Run all direct queries and a representative conversation from every picture family."""
    from tests import preview_visuals

    failures = []
    async with customer_stack.connect(gateway, model, reader=_SECOND) as peer:
        await visual_query(peer.session, preview_visuals.cases()[0], files, head)
    async with customer_stack.connect(gateway, model) as chat:
        chat.model_key = key
        await unavailable(chat.session, "0" * 32)
        for number, case in enumerate(preview_visuals.cases(), 1):
            for phase in ("query", "answer") if case.conversation else ("query",):
                try:
                    if phase == "query":
                        await visual_query(chat.session, case, files, head)
                    else:
                        await _visual_turn(chat, case)
                except (AssertionError, McpError, ValueError) as exc:
                    failures.append(f"{phase}-{number}")
                    show({"visualCase": number, "phase": phase, "failure": str(exc)
                          if isinstance(exc, AssertionError) else type(exc).__name__})
                else:
                    show({"visualCase": number, "phase": phase, "passed": True})
    return failures
