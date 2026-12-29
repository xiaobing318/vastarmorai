"""Paired evidence and retained restrictions for official sources."""
from hashlib import sha256

from tests.document_inputs import workbook
from tests.evidence_fixtures import reviewed
from tests.fixtures.website_previews import _site
from tests.fixtures.website_review import BRAND, IMAGE, KEY, _body, _prepare
from tests.fixtures.website_worker import Publisher

from vastarmorai_service_manager.materials_sync import adapters, official_store, review_official, reviews
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments
from vastarmorai_service_manager.materials_sync.pipeline import analysis


def _apply(repo, choices, *, cancelled=lambda: False):
    head = repo.head()
    return review_official.apply(repo, version=head.active, revision=head.revision, decisions=choices,
                                 cancelled=cancelled)


def _activate(repo, report):
    head = repo.head()
    assert report["revision"] == head.revision and head.pending == report["candidate"]
    if head.pending:
        repo.activate(head.pending, head.active)


def _guide(repo, choices):
    head = repo.head()
    return review_official.begin(repo, version=head.active, revision=head.revision, decisions=choices,
                                 cancelled=lambda: False)


def _automatic(repo, *values):
    _site(repo)
    head = repo.head()
    copy = repo.sources()[KEY]["understanding"]
    part, = copy["fragments"]
    part.update(facts=list(values), pending=list(values), automatic=list(values), candidates=list(values))
    reviewed(copy, official=True)
    part.pop("facts")
    record = official_store.read(repo, KEY, head.revision, review=True)
    ids = {row["id"] for _, _, row, *_ in reviews.proposals(record, copy)}
    official_store.publish(repo, Publisher(repo), head.revision, {KEY: copy}, lambda: False, proofs={KEY: ids})


_CLAIM = "图中名称为青岚系列"


def _read(repo, model, verdict="allowed", *, path=KEY, url=IMAGE, name="poster.png",
          location="图片 总览", coordinator=None):
    revision = repo.head().revision
    record = official_store.read(repo, path, revision, review=True)
    facts = [_CLAIM] if verdict == "allowed" else []
    part = dict(name=name, url=url, sha256=record["links"][url], location=location,
                text="", visual=True, uncertain="", safety=verdict, summary="", literalCount=0,
                facts=facts, automatic=facts, pending=facts, candidates=facts)
    copy = dict(processor=model, state="ready", overview="", binding=record["binding"], fragments=[part])
    reviewed(copy, official=True)
    part.pop("facts")
    verified = {row["id"] for _, _, row, *_ in reviews.proposals(record, copy)}
    official_store.publish(repo, coordinator or Publisher(repo), revision, {path: copy},
                           lambda: False, proofs={path: verified})


def _attachment(repo, data):
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n实际工作环境记录。",
                             "official:brand_vision", ".brand", facts={"description_images": [IMAGE]},
                             asset_urls=(IMAGE,))
    _prepare(repo, [record], data)


_PROSE = "独立的官网原文。"
_TEXT_CLAIM = "AH-01 采用涡轮散热"
_INPUT = "型号 AH-01，散热方式为涡轮散热。"


def _text_attachment(repo, kind, *, data=None, product=False):
    name = "card." + kind
    url = IMAGE.replace("poster.png", name)
    if data is None:
        if kind == "xlsx":
            data = workbook(("散热方案", [["型号", "散热方式"], ["AH-01", "涡轮散热"]]))
        elif kind == "csv":
            data = "型号,散热方式\nAH-01,涡轮散热\n".encode()
        else:
            data = _INPUT.encode()
    facts = {"downloads": [["产品参数", url]]}
    if product:
        record = adapters.Record("Products/AH-01.md", ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                                 "# 产品\n\n- 产品编号：AH-01", "product_detail:01", ".product",
                                 facts=dict(facts, skus=["AH-01"]), asset_urls=(url,))
    else:
        record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n" + _PROSE,
                                 "official:brand_vision", ".brand", facts=facts, asset_urls=(url,))
    _prepare(repo, [record], data)
    return record.path, url, name, data


def _interpret_text(repo, attachment, verdict="allowed", *, number=0, position=None):
    path, url, name, data = attachment
    revision = repo.head().revision
    record = official_store.read(repo, path, revision, review=True)
    fragment = list(iter_fragments(name, data))[number]
    assert not fragment["image"] and _TEXT_CLAIM not in fragment["text"]
    part = dict(name=name, url=url, sha256=sha256(data).hexdigest(), visual=False, uncertain="",
                safety=verdict, summary="", pending=[_TEXT_CLAIM])
    analysis.propose(part, fragment)
    if position:
        part["location"] = position
    assert part["candidates"].index(_TEXT_CLAIM) >= part["literalCount"]
    model = "reader-B" if verdict == "allowed" else "reader-A"
    copy = dict(processor=model, state="ready", overview="", binding=record["binding"], fragments=[part])
    part.update(facts=[_TEXT_CLAIM], automatic=[_TEXT_CLAIM])
    reviewed(copy, official=True)
    part.pop("facts")
    verified = {row["id"] for _, text, row, *_ in reviews.proposals(record, copy) if text == _TEXT_CLAIM}
    official_store.publish(repo, Publisher(repo), revision, {path: copy}, lambda: False, proofs={path: verified})
    source = repo.sources()[path]
    exposed = any(r["text"] == _TEXT_CLAIM and r["method"] == "understanding" and r.get("automatic")
                  for r in source.get("reviewedFacts", ()))
    assert exposed == (_TEXT_CLAIM in _body(repo, path))
    return exposed
