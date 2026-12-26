"""Synthetic, text-free pictures through real retrieval, approval and loopback selection."""

import asyncio
import json

from mcp.shared.exceptions import McpError
import pytest

from tests.test_knowledge_search import CONFIG
from tests.test_knowledge_store import _ID, _OTHER, _publish, _request, _withdraw, repo
from tests.test_knowledge_verify import channel, manager
from vastarmorai_mcp_materials.config import load_server_config
from vastarmorai_mcp_materials.server import KNOWLEDGE_TOOL, create_mcp
from vastarmorai_service_manager.materials_sync import knowledge_images, knowledge_verify, preview_store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake


_SHARED = "图中可见蓝色圆形和红色方块"
_LEFT = "蓝色圆形位于红色方块的左侧"
_RIGHT = "蓝色圆形位于红色方块的右侧"
_ASK = "Show a blue disk on the left of a red square"


def _image(repo, owner, relation):
    gui = pytest.importorskip("PySide6.QtGui")
    image = gui.QImage(144, 72, gui.QImage.Format.Format_RGB32)
    image.fill(0xFFFFFF)
    circle, square = (8, 80) if relation == _LEFT else (80, 8)
    with gui.QPainter(image) as painter:
        painter.setBrush(gui.QColor("blue"))
        painter.drawEllipse(circle, 8, 56, 56)
        painter.fillRect(square, 8, 56, 56, gui.QColor("red"))
    item = _request(repo, identifier=owner, data=knowledge_images.png_bytes(image))
    item.update(name=f"private-{owner}.png", related={}, fragments=[{
        "location": "图片 总览", "visual": True, "text": "", "summary": "未核准的补充说明",
        "facts": [], "approved": [], "pending": [], "observations": [_SHARED, relation],
        "observationModel": "visual-model",
    }])
    return item


async def test_selected_observation_and_picture_share_permissions(repo, channel, manager):
    gui = pytest.importorskip("PySide6.QtGui")
    _publish(repo, _image(repo, _ID, _LEFT), _image(repo, _OTHER, _RIGHT))
    scheduler = manager.materials_sync
    scheduler.repository = repo
    scheduler.intake = queue = Intake(repo)
    scheduler.vision.identities = {"visual": "visual-model"}
    scheduler.vision.current = lambda purpose: purpose == "public_review"
    scheduler.vision._resident = knowledge_verify.model.resident.return_value
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))

    async def ask():
        reply = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": _ASK})
        assert json.loads(reply.content[0].text) == reply.structuredContent
        return reply

    pending = await ask()
    assert not pending.meta and not pending.structuredContent["results"]
    knowledge_verify.model.complete.assert_not_awaited()

    revision = repo.head().revision
    targets = preview_store.targets(queue, revision, "visual-model")
    assert len(targets) == 2
    for target in targets:
        preview_store.save_review(queue, revision, "visual-model", target, 1, "allowed")

    # The model is the only inference double. Its answer depends on the actual batch order.
    requests = []

    async def match(_client, _slot, prompt, image, **options):
        payload = json.loads(prompt.rsplit("\n", 1)[1])
        requests.append((payload, image))
        return json.dumps({"selected": [int(i) for i, line in payload["候选"].items() if _LEFT in line]})

    knowledge_verify.model.complete.side_effect = match
    reply = await ask()
    (payload, image), = requests
    assert image is None and payload["问题"] == _ASK
    assert set(payload["候选"].values()) == {f"{_SHARED}。{_LEFT}", f"{_SHARED}。{_RIGHT}"}
    heading, = reply.meta["vastarmorai/previews"]["items"]
    assert heading["source"] == "knowledge" and heading["kind"] == "image"
    answer = reply.content[0].text
    assert _LEFT in answer and not any(t in answer for t in (_RIGHT, "未核准", _ID, _OTHER, ".png", heading["ref"]))
    uri = f"vastarmorai://preview/{heading['ref']}/preview"
    preview, = await mcp.read_resource(uri)
    canvas = gui.QImage.fromData(preview.content)
    assert canvas.pixelColor(36, 36).name() == "#0000ff" and canvas.pixelColor(108, 36).name() == "#ff0000"

    knowledge_verify.model.complete.side_effect = None
    knowledge_verify.model.complete.return_value = '{"selected":[]}'
    none = await ask()
    assert not none.meta and not none.structuredContent["results"]

    async def withdraw(*args, **kwargs):
        selected = await match(*args, **kwargs)
        await asyncio.to_thread(_withdraw, repo)
        return selected

    knowledge_verify.model.complete.side_effect = withdraw
    revoked = await ask()
    assert len(requests) == 2
    assert not revoked.meta and not revoked.structuredContent["results"]
    with pytest.raises(McpError) as error:
        await mcp.read_resource(uri)
    assert error.value.error.code == -32002


@pytest.mark.parametrize("wanted,other,pixel", [(_LEFT, _RIGHT, "#0000ff"), (_RIGHT, _LEFT, "#ff0000")])
async def test_ordinary_image_with_a_text_hit_still_requires_model_selection(repo, channel, manager, wanted, other, pixel):
    fact = "展台实物展示"
    photos = [_image(repo, _ID, _LEFT), _image(repo, _OTHER, _RIGHT)]
    for photo in photos:
        photo["fragments"][0].update(facts=[fact], approved=[fact])
    _publish(repo, *photos)
    scheduler = manager.materials_sync
    scheduler.repository = repo
    scheduler.intake = queue = Intake(repo)
    scheduler.vision.identities = {"visual": "visual-model"}
    scheduler.vision.current = lambda purpose: purpose == "public_review"
    scheduler.vision._resident = knowledge_verify.model.resident.return_value
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    revision = repo.head().revision
    for target in preview_store.targets(queue, revision, "visual-model"):
        preview_store.save_review(queue, revision, "visual-model", target, 1, "allowed")

    async def ask():
        return await mcp.call_tool(KNOWLEDGE_TOOL, {"query": fact + "，" + wanted, "limit": 1})

    knowledge_verify.model.complete.return_value = '{"selected":[]}'
    abstained = await ask()
    assert not abstained.meta and fact in abstained.content[0].text
    knowledge_verify.model.complete.assert_awaited_once()
    payload = json.loads(knowledge_verify.model.complete.await_args.args[2].rsplit("\n", 1)[1])
    assert len(payload["候选"]) == 2
    assert any(fact in line for line in payload["候选"].values())
    selected, = [int(i) for i, line in payload["候选"].items() if wanted in line]
    knowledge_verify.model.complete.return_value = json.dumps({"selected": [selected]})
    reply = await ask()
    heading, = reply.meta["vastarmorai/previews"]["items"]
    assert heading["kind"] == "image"
    assert wanted in reply.content[0].text and other not in reply.content[0].text
    assert len(reply.structuredContent["results"]) == 1
    preview, = await mcp.read_resource(f"vastarmorai://preview/{heading['ref']}/preview")
    assert pytest.importorskip("PySide6.QtGui").QImage.fromData(preview.content).pixelColor(36, 36).name() == pixel


@pytest.mark.parametrize("variant", ["caption-only", "other-dataset", "substring"])
async def test_bind_picture_only_to_exact_retained_evidence(repo, channel, manager, variant):
    short = "展台实物展示"
    titles = ["蓝色" + short if variant == "substring" else short, short]
    photos = [_image(repo, _ID, _LEFT), _image(repo, _OTHER, _RIGHT)]
    for title, photo in zip(titles, photos, strict=True):
        part = photo["fragments"][0]
        part.update(facts=[title], approved=[title])
        if variant == "caption-only":
            part.pop("observations")
            part.pop("observationModel")
    if variant == "other-dataset":
        photos[1]["dataset"] = "第二组"
    _publish(repo, *photos)
    scheduler = manager.materials_sync
    scheduler.repository = repo
    scheduler.intake = queue = Intake(repo)
    scheduler.vision.identities = {"visual": "visual-model"}
    scheduler.vision.current = lambda purpose: purpose == "public_review"
    scheduler.vision._resident = knowledge_verify.model.resident.return_value
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    revision = repo.head().revision
    for target in preview_store.targets(queue, revision, "visual-model"):
        preview_store.save_review(queue, revision, "visual-model", target, 1, "allowed")

    async def ask():
        return await mcp.call_tool(KNOWLEDGE_TOOL, {"query": titles[0] + "，" + _RIGHT,
                                                    "limit": 2 if variant == "substring" else 1})

    knowledge_verify.model.complete.return_value = '{"selected":[]}'
    before = await ask()
    assert not before.meta
    choices = json.loads(knowledge_verify.model.complete.await_args.args[2].rsplit("\n", 1)[1])["候选"]
    assert len(choices) == 2
    if variant == "caption-only":
        assert list(choices.values()) == titles
        knowledge_verify.model.complete.return_value = '{"selected":[1]}'
        after = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": short, "limit": 1})
        heading, = after.meta["vastarmorai/previews"]["items"]
        assert set(heading) == {"caption", "source", "kind", "ref"}
        assert after.structuredContent["results"] == [{"content": short}]
    else:
        selected, = [int(i) for i, line in choices.items() if _RIGHT in line]
        knowledge_verify.model.complete.return_value = json.dumps({"selected": [selected]})
        after = await ask()
        if variant == "other-dataset":
            assert not after.meta and after.structuredContent == before.structuredContent
        else:
            first, second = after.structuredContent["results"]
            assert first["content"] == titles[0]
            assert second["content"].startswith(short + "\n") and _RIGHT in second["content"]
            assert after.meta


@pytest.mark.parametrize("reverse", [True, False])
async def test_all_retained_picture_facts_reach_selection_independent_of_caption_length(repo, channel, manager, reverse):
    photo = _image(repo, _ID, _LEFT)
    part = photo["fragments"][0]
    part.pop("observations")
    part.pop("observationModel")
    facts = ["展台实物展示" + "位置说明" * 29, "展台实物展示中蓝色圆形位于红色方块的左侧"]
    if reverse:
        facts.reverse()
    part.update(facts=facts, approved=facts)
    _publish(repo, photo)
    scheduler = manager.materials_sync
    scheduler.repository = repo
    scheduler.intake = queue = Intake(repo)
    scheduler.vision.identities = {"visual": "visual-model"}
    scheduler.vision.current = lambda purpose: purpose == "public_review"
    scheduler.vision._resident = knowledge_verify.model.resident.return_value
    mcp, _ = create_mcp(load_server_config(CONFIG, database=repo.path))
    revision = repo.head().revision
    target, = preview_store.targets(queue, revision, "visual-model")
    preview_store.save_review(queue, revision, "visual-model", target, 1, "allowed")
    knowledge_verify.model.complete.return_value = '{"selected":[0]}'
    answer = await mcp.call_tool(KNOWLEDGE_TOOL, {"query": "展台实物展示中蓝色圆形在什么位置"})
    choices = json.loads(knowledge_verify.model.complete.await_args.args[2].rsplit("\n", 1)[1])["候选"]
    assert choices.keys() == {"0"} and all(line in choices["0"] for line in facts)
    heading, = answer.meta["vastarmorai/previews"]["items"]
    assert len(heading["caption"]) <= 96 and set(heading) == {"ref", "kind", "caption", "source"}
    assert answer.structuredContent["results"] == [{"content": "\n".join(facts)}]
