"""Official review fragments and their public preview references."""
from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_inputs import _picture
from tests.fixtures.website_review import BRAND, IMAGE, KEY, MODEL, _copy, _prepare, _publish, _request, _witnesses

from vastarmorai_mcp_materials import preview_candidates
from vastarmorai_mcp_materials.config import MaterialSettings
from vastarmorai_mcp_materials.database_index import DatabaseIndex
from vastarmorai_service_manager.materials_sync import adapters, reviews


def _site(repo, claim="北部站点流量测试为 47 L/min", url=IMAGE, name="poster.png", location="图片 总览", data=None):
    repo.vision_model = MODEL
    record = adapters.Record(KEY, BRAND, "品牌愿景", "brand_vision", "# 品牌愿景\n\n实际工作环境记录。",
                             "official:brand_vision", ".brand", facts={"description_images": [url]},
                             asset_urls=(url,))
    _prepare(repo, [record], data or _picture())
    _copy(repo, claim, name=name, url=url, location=location)


def _piece(copy, source, *claims, **fields):
    """Bind a pending assessment to the exact page, crop or archive member."""
    part = dict(source, pending=list(claims), candidates=list(claims), proofs=[], witnesses={}, **fields)
    reviewed({"binding": copy["binding"], "fragments": [part]}, official=True)
    _witnesses(part)
    return part


def _approve(repo):
    rows = [row for row in reviews.listing(repo)["items"] if row["method"] == "understanding"]
    assert rows and all(not row.get("error") and row["proof"]["stage"] == "verify" for row in rows)
    _publish(repo, _request(repo, "approve", *(r["id"] for r in rows)))
    return repo.sources()[KEY]["reviewedFacts"]


def _search(repo, query="北部站点流量测试", category="AboutVASTARMOR", limit=4096):
    index = DatabaseIndex(MaterialSettings(repo.path.parent, 5, 10, limit, limit, database=repo.path))
    with preview_candidates.capture() as items:
        result = index.search(category, query)
    assert index.search(category, query) == result
    return items, result
