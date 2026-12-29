"""Existing OCR decisions and supplementary publication attempts."""
import json

from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import _KEY
from tests.fixtures.website_previews import _search
from tests.fixtures.website_review import BRAND, IMAGE, KEY, MODEL, _body, _prepare
from tests.pipeline_responses import matching

from vastarmorai_service_manager.materials_sync import adapters, preview_store
from vastarmorai_service_manager.materials_sync.summary_policy import MissingSummary


_OCR = "MOONLATCH 工作压力上限为 12 Pa"
_EARLIER = "DRIFTARC 指示灯为蓝色"


def _install(repo):
    repo.vision_model = MODEL
    repo.restrict({_KEY: "仅测试官网图片"})
    page = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n独立可用的官网正文。",
                           "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                           asset_urls=(IMAGE,))
    _prepare(repo, [page], _picture())


def _answers(engine, monkeypatch, verdict, *, gaps=False, earlier=False):
    calls = []

    async def generate(probe, operation, cancelled):
        model = engine.vision.identities["visual"]
        if operation.purpose == "validity":
            return "valid"
        if operation.purpose in ("understand", "confirm"):
            view = operation.keywords["fragment"]
            if not view["image"]:
                return {"summary": "独立官网正文", "safety": "allowed"}
            calls.append((model, "read"))
            if gaps and (model == "B" or calls.count(("A", "read")) == 2):
                raise MissingSummary(view["location"], blocked=model == "B" and verdict == "blocked")
            if earlier and model == "A":
                return {"summary": "图示设备", "safety": "allowed", "pending": [_EARLIER]}
            return {"summary": "图示设备", "safety": verdict if model == "B" else "allowed"}
        if operation.purpose == "synthesize":
            return "官网概述"
        calls.append((model, operation.purpose))
        if operation.purpose == "verify":
            first = earlier and calls.count(("A", "verify")) == 1
            return json.dumps({"blocked": False, "facts": [_EARLIER if first else _OCR]})
        assert operation.purpose == "align"
        return matching(operation)

    monkeypatch.setattr(engine.vision, "generate", generate)
    return calls


def _check(repo, engine, verdict):
    allowed = verdict == "allowed"
    copy = repo.sources()[KEY]["understanding"]
    frame, = [p for p in copy["fragments"] if p["visual"]]
    assert "独立可用的官网正文" in _body(repo)
    candidates, results = _search(repo, "MOONLATCH")
    targets = preview_store.targets(engine.queue, repo.head().revision, "A")
    visible = dict(automatic=bool(frame.get("automatic")), body=_OCR in _body(repo),
                   search="MOONLATCH" in str(results["results"]), candidates=bool(candidates),
                   preview=any(t["owner"] == KEY for t in targets))
    assert visible == dict.fromkeys(visible, allowed)
    assert frame["safety"] == verdict
