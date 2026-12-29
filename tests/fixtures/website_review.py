"""A replayable official site, its archived originals and review actions."""
from copy import deepcopy
from pathlib import Path

import pytest

from tests.portable_materials import localize

from vastarmorai_mcp_materials.database_index import build_snapshot
from vastarmorai_service_manager.materials_sync import (
    adapters, backup, engine, official_store, official_understanding as worker, reviews, verification,
)
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.fetcher import Fetcher, Response
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


KEY = "AboutVASTARMOR/BrandVision/index.md"
BRAND = ORIGIN + "/brand/"
IMAGE = ORIGIN + "/static/upload/poster.png"
PNG = b"\x89PNG\r\n\x1a\nimage"
MODEL = "SmartXH-test"
TRANSCRIPT = "仅在原件出现的测试文字"
CURRENT = "当期官网品牌愿景"


def _brand():
    return f"""<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>{CURRENT}</p><img src="{IMAGE}"></div></html>""".encode()


def _run(repo, *, check=False):
    report = engine.run(repo, check=check, cancelled=lambda: False, progress=lambda value: None)
    if report["candidate"]:
        repo.activate(report["candidate"], repo.head().active)
    return report


@pytest.fixture
def site(tmp_path, monkeypatch):
    pages = {BRAND: _brand(), IMAGE: PNG}

    async def get(self, url, *, asset=False, conditional=None):
        data = pages[url]
        self.requests += 1
        self.bytes += len(data)
        return Response(url, 200, {}, data)

    monkeypatch.setattr(Fetcher, "get", get)
    monkeypatch.setattr(adapters, "SEEDS", (BRAND,))
    seed = tmp_path / "seed"
    (seed / KEY).parent.mkdir(parents=True)
    (seed / KEY).write_text(f'''+++
section = "AboutVASTARMOR"
title = "品牌愿景"
source_url = "{BRAND}"
page_type = "brand_vision"
source_status = "body_verified"
transcription_status = "not_required"
+++

# 品牌愿景

旧版
''', encoding="utf-8")
    repo = Repository(tmp_path / "live/materials.sqlite3")
    repo.initialize(seed)
    repo.vision_model = MODEL
    assert _run(repo)["candidate"] == 2
    return repo, pages


def _image(repo, text=TRANSCRIPT, *, error=""):
    item = reviews.next_image(repo, repo.vision_model)
    assert item["data"] == PNG and item["done"] < item["total"]
    reviews.submit_image(repo, item, repo.vision_model, text, error=error)
    return item


def _request(repo, action, *ids):
    head = repo.head()
    return {"version": head.active, "revision": head.revision, "ids": list(ids), "action": action}


def _publish(repo, request):
    reviews.validate(repo, **request)
    report = reviews.apply(repo, **request)
    candidate = report["candidate"]
    if candidate:
        repo.activate(candidate, repo.head().active)
    return candidate


def _legacy_publish(repo, request):
    """Recreate a pre-pipeline manual decision for rollback, retention and veto tests only."""
    from unittest.mock import patch
    assert request["action"] == "approve"
    check = reviews._approval_errors

    def legacy(db, head, eligibility, items, selected, failure):
        # Historical OCR and spreadsheet rows did not have modern review sheets.
        pending = [row for row in selected if row["method"] not in ("vision", "xlsx") or row.get("error")]
        return check(db, head, eligibility, items, pending, failure)

    with patch.object(reviews, "_approval_errors", legacy):
        return _publish(repo, request)


def _export(repo, tmp_path, version=None):
    dest = tmp_path / ("all" if version is None else str(version))
    dest.mkdir()
    copied = Repository(dest / "materials.sqlite3")
    backup.export_database(repo.path, copied.path, version=version)
    localize(copied.path)
    copied.initialize(Path("no-seed"))
    assert copied.head().uuid != repo.head().uuid
    return copied


def _body(repo, path=KEY):
    return next(doc.body for doc in build_snapshot(repo.snapshot()).documents if doc.relative_path == path)


def _prepare(repo, records, data):
    digest = repo.put_blob(data)
    changes, sources, links, assets = {}, {}, {}, {}
    for record in records:
        url, = record.asset_urls
        assets[url] = {"sha256": digest, "mime": "image/png" if url.endswith(".png") else "application/octet-stream"}
        source = {"identityKey": record.identity_key, "fingerprint": verification.fingerprint(record),
                  "finalUrl": record.source_url, "officialText": record.body, "facts": record.facts}
        base = verification.render(record.path, record, None, assets, "2026-12-17", [], "")
        result = reviews.merge(repo, record.path, base, {}, source, assets)
        changes[record.path] = result.raw
        sources[record.path] = source
        links[record.path] = [url]
    parent = repo.head().active
    repo.activate(repo.stage(parent, changes, sources=sources, assets=assets, links=links), parent)


def _witnesses(part):
    """Give each uncertain proposal an independently addressable synthetic observation."""
    from vastarmorai_mcp_materials.evidence_projection import digest

    for proof in part["proofs"]:
        if proof["kind"] == "fact" and proof["stage"] == "verify" and proof["evidence"] == -1:
            value = part["candidates"][proof["index"]]
            lines = part.setdefault("witnesses", {}).setdefault("fact", [])
            proof.update(evidence=len(lines), evidenceDigest=digest(value))
            if part.get("visual"):
                proof["blindInput"] = digest(["blind", part["location"]])
            lines.append(value)


def _copy(repo, *claims, path=KEY, url=IMAGE, processor="test-reader", witnessed=True, **fragment):
    from vastarmorai_mcp_materials import official_copies

    source = repo.sources()[path]
    raw = repo.snapshot().documents[path]
    links = {u: repo.assets()[u]["sha256"] for u in repo.links()[path]}
    source["understanding"] = {
        "processor": processor, "state": "ready", "overview": "仅用于检索",
        "binding": official_copies.binding(path, raw, source, links),
        "fragments": [{"url": url, "sha256": links[url], "name": "image.png", "location": "原件局部", "text": "",
                       "summary": "模型摘要不得直接回答", "visual": True, "uncertain": "",
                       "pending": list(claims), "safety": "allowed", **fragment}],
    }
    if claims and "proofs" not in fragment:
        from tests.evidence_fixtures import reviewed
        reviewed(source["understanding"], official=True)
        if witnessed:
            _witnesses(source["understanding"]["fragments"][0])
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={path: source["understanding"]}), parent)


@pytest.fixture
def gallery(site):
    repo, pages = site
    urls = [IMAGE, *(ORIGIN + f"/static/upload/sample-{i}.png" for i in range(3))]
    pages.update(dict.fromkeys(urls, PNG))
    pages[urls[-1]] += b"new"
    pictures = "".join(f'<img src="{url}">' for url in urls[1:])
    pages[BRAND] = _brand().replace(b"</div></html>", f"{pictures}</div></html>".encode())
    assert _run(repo)["candidate"]
    return repo, pages, urls


_PRIVATE = "未完成的官网候选不得迁入"


def _checkpoint(repo, *, verdict="unknown", parked=True):
    record = official_store.read(repo, KEY, repo.head().revision, review=True)
    copy = repo.sources()[KEY]["understanding"]
    part = dict(deepcopy(copy["fragments"][0]), safety=verdict if parked else "allowed", summary=_PRIVATE)
    draft = dict(binding=record["binding"], _origin=record["origin"], _layout=3,
                 _layoutKey=worker._layout_key(record), _round="", _gaps={}, _holds=[],
                 processor="reader-B", executionProcessor="reader-B",
                 _stamp=record["stamp"], _ready={"1": [part]}, fragments=[], overview=_PRIVATE)
    assert worker._valid_draft(draft, record)
    raw = worker._checkpoint(draft)
    if parked:
        raw = worker._park(raw, (record["origin"], record["binding"]))
        assert raw and _PRIVATE not in raw and worker._restore(raw)["_holds"][0]["safety"] == verdict
    return raw


def _save(repo, raw):
    queue = Intake(repo)
    with queue._db() as db:
        db.execute("CREATE TABLE IF NOT EXISTS official_drafts(path TEXT PRIMARY KEY,data TEXT) STRICT")
        db.execute("INSERT OR REPLACE INTO official_drafts VALUES(?,?)", (KEY, raw))
    return queue
