"""Exercise automatic publication with mixed evidence and independent blind readings."""

import json

import pytest

from tests.document_inputs import _page
from tests.evidence_fixtures import reviewed
from tests.review_responses import supported
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.manual_store import repo
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from tests.fixtures.website_review import _body, _copy, _prepare, _publish, _request, site
from tests.fixtures.worksheets import workbook
from tests.fixtures.website_worker import Publisher
from tests.fixtures.website_store import _MANUAL
from vastarmorai_service_manager.materials_sync import (
    adapters, knowledge_understand, official_store, official_understanding, reviews,
)
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


_PRODUCT = "Products/SKU-A.md"


def _manual(repo, name, data, claims):
    url = ORIGIN + "/static/upload/" + name
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(url,), source_only=True)
    _prepare(repo, [record], data)
    fragment, = iter_fragments(name, data)
    fields = {}
    if "tableHeader" in fragment:
        original = knowledge_understand.extract(fragment)
        assert original["candidates"] == claims
        fields["rows"] = original["rows"]
    _copy(repo, *claims, path=_MANUAL, url=url, name=name, location=fragment["location"],
          text=fragment["text"], visual=bool(fragment["image"]), **fields)


async def _review(repo, head, generate):
    record = official_store.read(repo, _MANUAL, head.revision, review=True)
    draft = repo.sources()[_MANUAL]["understanding"]
    await official_understanding._review(repo, record, True, generate, draft, lambda: None)
    assert repo.head() == head and not _body(repo, _MANUAL)
    return {k: v for k, v in draft.items() if not k.startswith("_")}, set(draft.get("_proofs", ()))


@pytest.mark.parametrize(("count", "code", "error"), [
    pytest.param(50, None, "压缩包或 XML 损坏", id="50-plus-corrupt-workbook"),
    pytest.param(51, "SKU-B", "未匹配官网完整产品编号", id="51-plus-wrong-sku"),
])
async def test_one_invalid_sheet_does_not_abort_other_candidates(repo, count, code, error):
    data = workbook(code=code, label="字段", value="文本") if code else b"broken"
    claims = [f"第 {i:02d} 条记录。" for i in range(count)]
    _manual(repo, "devices.csv", "\n".join(claims).encode(), claims)
    url = ORIGIN + "/static/upload/board.xlsx"
    product = adapters.Record(_PRODUCT, ORIGIN + "/Alloy/01.html", "产品", "product_detail",
                              "# 产品\n\n- 产品编号：SKU-A", "product_detail:01", ".product",
                              facts={"skus": ["SKU-A"], "downloads": [["产品参数", url]]}, asset_urls=(url,))
    _prepare(repo, [product], data)
    invalid = "字段：文本"
    _copy(repo, invalid, path=_PRODUCT, url=url, name="board.xlsx")
    head = repo.head()
    batches = []

    async def generate(operation):
        assert operation.purpose == "align" and operation.keywords.get("image") is None
        numbered = json.loads(operation.keywords["prompt"].splitlines()[-1])["候选"]
        batches.append(list(numbered.values()))
        return supported(operation)

    manual, proofs = await _review(repo, head, generate)
    assert len(batches) > 1 and [text for batch in batches for text in batch] == claims
    assert len(proofs) == count
    # Even a positive model decision cannot override an invalid archive or SKU.
    product = official_store.read(repo, _PRODUCT, head.revision, review=True)
    sheet = repo.sources()[_PRODUCT]["understanding"]
    (_, _, row, reason, date), = reviews.proposals(product, sheet)
    assert not reason and not date
    official_store.publish(repo, Publisher(repo), head.revision, {_PRODUCT: sheet, _MANUAL: manual},
                           lambda: False, proofs={_PRODUCT: {row["id"]}, _MANUAL: proofs})
    assert repo.head().active == head.active + 1 and repo.head().pending is None
    repo.initialize(repo.path.parent / "no-seed")
    part, = repo.sources()[_PRODUCT]["understanding"]["fragments"]
    assert error in part["deferred"][invalid] and not part.get("automatic")
    assert invalid not in _body(repo, _PRODUCT)
    approved = [item for item in reviews.listing(repo)["items"] if item["status"] == "approved"]
    assert {item["id"] for item in approved} == proofs
    assert all(item["automatic"] for item in approved)
    body = _body(repo, _MANUAL)
    assert all(text in body for text in claims)
    revoked = approved[-1]
    _publish(repo, _request(repo, "revoke", revoked["id"]))
    # Old proof IDs cannot bring an explicitly revoked excerpt back after a restart.
    repo.initialize(repo.path.parent / "no-seed")
    official_store.publish(repo, Publisher(repo), repo.head().revision, {_MANUAL: manual},
                           lambda: False, proofs={_MANUAL: proofs})
    statuses = {item["id"]: item["status"] for item in reviews.listing(repo)["items"]}
    assert statuses[revoked["id"]] == "revoked"
    assert all(statuses[key] == "approved" for key in proofs - {revoked["id"]})
    body = _body(repo, _MANUAL)
    assert revoked["text"] not in body
    assert all(text in body for text in claims if text != revoked["text"])


@pytest.mark.parametrize("mixed", [False, True])
async def test_conflicting_blind_readings_cannot_be_published(repo, mixed):
    if mixed:
        claims = ["Width: 2 mm"]
        _manual(repo, "labels.pdf", _page("Width: 1 mm"), claims)
    else:
        claims = ["宽度：1 mm", "宽度：2 mm"]
        _manual(repo, "labels.png", _picture(), claims)
    head = repo.head()
    calls = []

    async def generate(operation):
        if operation.purpose == "align":
            return supported(operation)
        assert operation.purpose == "verify" and operation.keywords["image"]
        assert all(text not in operation.keywords["prompt"] for text in claims)
        calls.append(json.loads(operation.keywords["prompt"].splitlines()[-1]))
        return json.dumps({"blocked": False, "facts": claims})

    manual, proofs = await _review(repo, head, generate)
    assert calls == [{}]
    assert not proofs
    official_store.publish(repo, Publisher(repo), head.revision, {_MANUAL: manual},
                           lambda: False, proofs={_MANUAL: proofs})
    source = repo.sources()[_MANUAL]
    part, = source["understanding"]["fragments"]
    assert all("冲突" in part["deferred"][text] for text in claims)
    assert not source.get("reviewedFacts") and not _body(repo, _MANUAL)


async def test_conflicts_across_pages_of_one_original_do_not_reach_the_publication(repo):
    from tests.fixtures.manual_inputs import _pdf

    data = _pdf()
    url = ORIGIN + "/static/upload/labels.pdf"
    record = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                             "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                             asset_urls=(url,), source_only=True)
    _prepare(repo, [record], data)
    first, second = iter_fragments("labels.pdf", data)
    a, b, c = "Column A width: 1 mm", "Column A width = 2 mm", "Column B width: 2 mm"
    _copy(repo, a, path=_MANUAL, url=url, name="labels.pdf", location=first["location"], text=first["text"])
    draft = repo.sources()[_MANUAL]["understanding"]
    part, = draft["fragments"]
    draft["fragments"].append({**part, "location": second["location"], "text": second["text"], "pending": [b, c]})
    parent = repo.head().active
    repo.activate(repo.stage(parent, {}, understandings={_MANUAL: draft}), parent)
    head = repo.head()
    rows = iter(([a], [b, c]))

    async def generate(operation):
        if operation.purpose == "align":
            payload = json.loads(operation.keywords["prompt"].splitlines()[-1])
            # With the text layer excluded, only blind observations can be selected here.
            assert payload["证据"] == payload["候选"]
            return supported(operation)
        assert operation.purpose == "verify" and operation.keywords["image"]
        return json.dumps({"blocked": False, "facts": next(rows)})

    manual, proofs = await _review(repo, head, generate)
    assert len(proofs) == 3
    official_store.publish(repo, Publisher(repo), head.revision, {_MANUAL: manual},
                           lambda: False, proofs={_MANUAL: proofs})
    source = repo.sources()[_MANUAL]
    left, right = source["understanding"]["fragments"]
    assert "冲突" in left["deferred"][a] and "冲突" in right["deferred"][b]
    assert right["automatic"] == [c] and not left.get("automatic")
    assert [entry["text"] for entry in source["reviewedFacts"]] == [c]
    body = _body(repo, _MANUAL)
    assert c in body and a not in body and b not in body


def test_existing_ocr_approval_takes_precedence_over_conflicting_reading(site):
    from tests.fixtures.website_review import KEY, _image

    repo, _ = site
    old, new, other = "Column A width: 1 mm", "Column A width: 2 mm", "Column B width: 2 mm"
    _image(repo, text=old)
    pending, = reviews.listing(repo)["items"]
    from tests.fixtures.website_review import _legacy_publish
    _legacy_publish(repo, _request(repo, "approve", pending["id"]))
    _copy(repo, new, other)
    head = repo.head()
    record = official_store.read(repo, KEY, head.revision, review=True)
    draft = repo.sources()[KEY]["understanding"]
    draft["fragments"][0].update(facts=[new, other], automatic=[new, other])
    reviewed(draft, official=True)
    proofs = {row["id"] for _, _, row, _, _ in reviews.proposals(record, draft)}
    assert len(proofs) == 2
    official_store.publish(repo, Publisher(repo), head.revision, {KEY: draft},
                           lambda: False, proofs={KEY: proofs})
    part, = repo.sources()[KEY]["understanding"]["fragments"]
    assert "冲突" in part["deferred"][new] and part["automatic"] == [other]
    body = _body(repo, KEY)
    assert old in body and other in body and new not in body


@pytest.mark.parametrize("method", ["vision", "xlsx"])
@pytest.mark.parametrize("field", ["scope", "condition", "sha256", "owner"])
def test_adding_an_unrelated_candidate_cannot_change_another_attachments_approval(method, field):
    original = {"owner": "manual", "sha256": "a", "scope": "device", "condition": "A"}
    prior = [{**original, "method": method, "text": "Width: 1 mm", "status": "approved"}]
    fact = "Width: 2 mm"
    same = ({}, fact, {**original, "id": "same"}, "", None)
    other = ({}, fact, {**original, field: "b", "id": "other"}, "", None)
    unrelated = ({}, "Another label", {**original, "id": "label"}, "", None)
    verified = {"same", "other", "label"}
    for batch in ([other], [other, unrelated]):
        assert not reviews._conflicting({"fragments": []}, batch, verified, prior)
        assert reviews._conflicting({"fragments": []}, [same, *batch], verified, prior) == {"same"}
