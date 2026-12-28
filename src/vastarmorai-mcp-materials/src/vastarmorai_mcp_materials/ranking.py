"""Select and rank lexical matches while preserving explicit product constraints."""
from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import re

from .documents import SITE_PAGES, _evidence_status, _explicit_field_values, _is_catalog, _is_video_metadata
from .evidence import _requested_specs
from .query import (
    _VIDEO_PAGE_QUERY, _catalog_subject, _prepare_query, _release_request, _tutorial_scope, _tutorial_subject,
    _tutorial_vendor,
)
from .records import MaterialDocument, SearchHit, _ProductTarget, _Query
from .support import DOCK, DOCK_TITLE, FAULT_TERMS, card_policy_allowed, driver_systems, local_phone_only
from .terms import _CAPACITY, _CAPACITY_FIELD_LABELS, _COLOR_FIELD_LABELS, _search_text


_EVENT = re.compile(r"活动|体验日|体验会|线下体验|沙龙|见面会|发布会|巡展|展会|展览|报名|签到|会场|赛程|赛事")
_DISTRIBUTOR = re.compile(r"经销|代理商")
_PURCHASE = re.compile(r"(?:网购|电商|购物)平台|购买(?:入口|渠道|链接)|(?:在?哪[里儿]|在哪)(?:能|可以)?(?:购买|买|下单)")
_CHANNEL_WORDS = re.compile(
    r"瀚[铠鎧]|vastarmor|你们|贵司|官方|官网|合作|授权|正规|线上|在线|网上|显卡|板卡|产品|"
    r"请问|我想|想问|帮我|查询|列出|给出|提供|告诉我|哪些|哪个|哪家|什么|可以|购买|下单|"
    r"入口|链接|地址|[请想买到从在能有的呢吗]"
)


def _store_request(query: _Query) -> bool:
    """Only a generic channel question can bypass ordinary term matching."""
    if query.intents or not _PURCHASE.search(query.text):
        return False
    # Keep unknown products, brands and other qualifiers for normal retrieval.
    remainder = _CHANNEL_WORDS.sub(" ", _PURCHASE.sub(" ", query.text))
    return not re.search(r"\w", remainder)


def _event_query(query: _Query) -> bool:
    """A board name may identify an event. It never makes that notice a specification sheet."""
    return bool(
        _EVENT.search(query.text) and not query.intents and not query.video_requested
        and not re.search(r"参数|规格|驱动|质保|保修|说明书|售后|功率|风扇|显存|接口", query.text)
        and not any(_requested_specs(query.text))
    )


def tie_key(document: MaterialDocument) -> tuple[str, ...]:
    """Keep managed documents in the same order after a logical path change."""
    if document.managed:
        return document.title, document.source_url, document.body
    return document.title, document.relative_path


def _overview_order(item: MaterialDocument) -> tuple[bool, bool, tuple[str, ...]]:
    if item.managed:
        return item.metadata.get("page_type") != "catalog", not _is_catalog(item), tie_key(item)
    return (not (_is_catalog(item) and len(Path(item.relative_path).parts) == 2),
            not _is_catalog(item), (item.relative_path, item.title))


def _overview_branch(item: MaterialDocument) -> tuple[str, ...]:
    if item.managed:
        role = item.metadata.get("page_type", "")
        if role in SITE_PAGES:
            return "site_column", item.metadata.get("column") or item.title
        # Each series is a distinct catalog. Pair a topic's catalog with its
        # articles so a long list of drivers cannot crowd out other topics.
        if role in {"catalog", "product_series"}:
            return role, item.title
        return (role.removesuffix("_catalog").removesuffix("_entry").removesuffix("_article"),)
    parts = Path(item.relative_path).parts
    return parts[:3] if item.category == "Products" and len(parts) > 3 else parts[:2]


def _overview_hits(candidates: list[MaterialDocument]) -> list[SearchHit]:
    representatives: list[MaterialDocument] = []
    remainder: list[MaterialDocument] = []
    branches: set[tuple[str, ...]] = set()
    for document in sorted(candidates, key=_overview_order):
        branch = _overview_branch(document)
        if branch not in branches:
            representatives.append(document)
            branches.add(branch)
        else:
            remainder.append(document)
    return [SearchHit(document, 0.0) for document in [*representatives, *remainder]]


def _sort_hits(hits: list[SearchHit], *, releases: bool) -> None:
    hits.sort(key=lambda hit: (-hit.score, tie_key(hit.document)))
    if releases:
        hits.sort(key=lambda hit: hit.document.published_date or "", reverse=True)


def _wallpaper_hits(candidates: Sequence[MaterialDocument], query: _Query) -> list[SearchHit]:
    """Join official filter entries to download cards before lexical or semantic ranking."""
    filters: dict[tuple[str, str], list[MaterialDocument]] = {}
    cards = []
    catalogs = []
    for doc in candidates:
        kind = doc.metadata.get("page_type")
        if kind == "wallpaper":
            # A shipped title can be “合金壁纸 1” while the official entry is “合金1”.
            entry = re.search(r"官网条目名称[：:]\s*([^。\n]+)", doc.body)
            name = _search_text(entry[1] if entry else doc.normalised_title).replace("壁纸", "").replace(" ", "")
            cards.append((name, doc))
        elif kind == "wallpaper_catalog":
            catalogs.append(doc)
        elif kind == "wallpaper_filter_catalog":
            label = re.fullmatch(r"高清壁纸 (分类|日期) (.+) 第 \d+ 页", doc.normalised_title)
            if label:
                filters.setdefault((label[1], label[2]), []).append(doc)

    text = query.text.replace("vastarmor", "瀚铠")
    # Dimensions, aspect ratios, years and “4K” are not card numbers.
    text = re.sub(r"\d+\s*[*×x:：]\s*\d+|\d+\s*k(?![a-z0-9])", "", text)
    year_pattern = r"(?<!\d)(20\d{2})(?!\d)\s*年?"
    years = set(re.findall(year_pattern, text))
    text = re.sub(year_pattern + r"(?:\s*(?:以及|和|与|及|、|,|，)\s*(?=20\d{2}(?!\d)))?", "", text)
    numbers = {n.lstrip("0") for n in re.findall(r"(?<!\d)\d{1,3}(?!\d|\s*种)", text)}
    for ordinal in re.findall(r"第\s*([一二三四五六七八九十])\s*[张幅套款号]", text):
        numbers.add(str("一二三四五六七八九十".index(ordinal) + 1))
    labels = {label for field, label in filters if field == "分类"}
    if not labels:
        # Legacy collections have item names but no separate filter pages.
        labels = {re.sub(r"\d+$", "", name) for name, _ in cards}
    # 瀚铠 names both the site and one filter. Only a category or card reference
    # narrows a brand-wide question. Do not turn a missing category into this one.
    label_pattern = "|".join(map(re.escape, sorted(filter(None, labels), key=len, reverse=True)))
    topics = set(re.findall(label_pattern, text)) if label_pattern else set()
    if "瀚铠" in topics and not re.search(
        r"(?:分类|系列)\s*:?\s*瀚铠|瀚铠\s*(?:分类|系列|\d|壁纸\s*第?\s*(?:\d|[一二三四五六七八九十]张))", text,
    ):
        topics.discard("瀚铠")
    if any(variant not in topics for target in query.targets for variant in target.variants):
        return []
    if not topics:
        # An unknown series must not silently become an all-wallpapers search.
        subject = text.replace("瀚铠", "").replace("高清", "").replace("的", "")
        qualifier = re.search(r"([\w-]+)\s*壁纸", subject)
        if (qualifier and not qualifier[1].endswith(("官网", "官方", "哪些", "下载", "wallpapers"))
                or re.search(r"(?:分类|系列)\s*[:：]", text)):
            return []
    selected = []
    allowed = None
    for field, values in (("分类", topics), ("日期", years)):
        if not values:
            continue
        pages = [page for value in sorted(values) for page in filters.get((field, value), ())]
        if not pages and field == "分类":
            cards = [(name, doc) for name, doc in cards if re.sub(r"\d+$", "", name) in topics]
            continue
        selected.extend(pages)
        names = {_search_text(row).replace(" ", "") for page in pages if _evidence_status(page.metadata) == "verified"
                 for row in re.findall(r"^- (.+)$", page.body, re.M)}
        allowed = names if allowed is None else allowed & names
    # Two independent filter pages would expose the union instead of the requested intersection.
    if query.catalog_requested and not numbers and not (topics and years) and (selected or not (topics or years)):
        return [SearchHit(doc, 1.0) for doc in selected or catalogs]
    hits = []
    for name, doc in cards:
        if allowed is not None and name not in allowed:
            continue
        if numbers and (not (suffix := re.search(r"\d+$", name)) or suffix[0].lstrip("0") not in numbers):
            continue
        hits.append(SearchHit(doc, 1.0 if _evidence_status(doc.metadata) == "verified" else 0.5))
    _sort_hits(hits, releases=False)
    return hits


def _policy_candidates(candidates: Sequence[MaterialDocument], text: str) -> Sequence[MaterialDocument]:
    """Filter before ranking, including for split clauses and vector expansion."""
    if local_phone_only(text) and not re.search(r"微信|微博|二维码|公众号|社群", text):
        candidates = [doc for doc in candidates if doc.metadata.get("page_type") != "official_channels"]
    if card_policy_allowed(text):
        return candidates
    return [doc for doc in candidates if doc.category != "ServiceSupport" or (
        doc.metadata.get("applies_to") != "graphics_cards" and doc.metadata.get("page_type") != "warranty_policy"
    )]


def _topic_candidates(candidates: Sequence[MaterialDocument], query: _Query) -> Sequence[MaterialDocument]:
    """Shared lexical and vector gate. General columns never replace dedicated business evidence."""
    candidates = _policy_candidates(candidates, query.text)
    if not any(doc.metadata.get("page_type") in SITE_PAGES for doc in candidates):
        return candidates
    if _event_query(query):
        # A bare model mention in an unrelated article is not an event match.
        return [doc for doc in candidates if doc.metadata.get("page_type") not in SITE_PAGES
                or _EVENT.search(doc.searchable)]
    specs = _requested_specs(query.text)
    if (query.skus or query.gpus or query.capacities or query.intents or query.video_requested
            or driver_systems(query.text) or DOCK.search(query.text) or _release_request(query)
            or re.search(r"驱动|型号|规格|显卡参数|产品参数|经销商|代理商|官方店铺|旗舰店|隐私|使用条款"
                         r"|质保|三包|品牌愿景|品牌介绍|关于瀚铠|购买渠道|销售网络", query.text)
            or any(specs) and (frozenset() not in specs or re.search(r"显卡|产品|板卡|显存|风扇", query.text))):
        return [doc for doc in candidates if doc.metadata.get("page_type") not in SITE_PAGES]
    return candidates


def _primary_sources(category: str, query: _Query, hits: list[SearchHit]) -> list[SearchHit]:
    """Keep lower-priority copies out of a matched official topic, even after fusion."""
    if not hits or query.catalog_requested:
        return hits
    if _event_query(query):
        events = [hit for hit in hits if hit.document.metadata.get("page_type") in SITE_PAGES
                  and _EVENT.search(hit.document.searchable) and not _is_catalog(hit.document)]
        if events:
            return events
    if not hits[0].document.managed:
        return hits
    roles = set()
    if category == "Products" and (query.skus or query.gpus):
        roles.add("product_detail")
    elif category == "ServiceSupport" and not query.video_requested:
        for intent, role in (("warranty", "warranty_policy"), ("consultation_hours", "warranty_policy"),
                             ("driver", "driver_entry"), ("manual", "user_manual")):
            if query.intents == (intent,):
                roles.add(role)
    elif category == "SalesNetwork":
        if _DISTRIBUTOR.search(query.text):
            roles.add("distributor_contacts")
        if _store_request(query) or re.search(r"店铺|旗舰店|天猫|京东|拼多多|抖音", query.text):
            roles.add("partner_stores")
    elif category == "SocialMedia" and "新闻" in query.text and not re.search("评测|视频", query.text):
        roles.add("news_article")
    elif category == "AboutVASTARMOR" and re.search("隐私|条款", query.text):
        roles.add("website_terms")
    if not roles:
        return hits
    primary = [
        hit for hit in hits if hit.document.metadata.get("page_type") in roles
        and hit.document.source_url.startswith(("https://www.vastarmor.com.cn/", "https://www.vastarmor.com/"))
    ]
    # An outdated discussion cannot substitute for a missing policy or driver.
    if category == "ServiceSupport" and query.intents in (("warranty",), ("consultation_hours",), ("driver",)):
        return primary
    return primary or hits


def _candidate_skus(query: _Query, hits: list[SearchHit]) -> tuple[str, ...]:
    if query.skus or not (query.gpus or query.targets[0].variants):
        return ()
    skus = {
        sku.upper() for hit in hits
        if hit.document.metadata.get("page_type") in {"product_detail", "driver_entry"}
        and _evidence_status(hit.document.metadata) == "verified"
        for sku in hit.document.skus
    }
    return tuple(sorted(skus)) if len(skus) > 1 else ()


def _prioritise_power_differences(hits: list[SearchHit]) -> list[SearchHit]:
    """Expose distinct power and connector requirements before repeated variants."""
    seen = set()
    representatives = []
    remainder = []
    for hit in hits:
        fields = tuple(_explicit_field_values(hit.document.specification_fields, frozenset({"建议电源", "供电接口"})))
        if fields and fields not in seen and _evidence_status(hit.document.metadata) == "verified":
            seen.add(fields)
            representatives.append(hit)
        else:
            remainder.append(hit)
    return representatives + remainder


def _select_hits(
    hits: list[SearchHit], coverage: list[SearchHit], query: _Query, limit: int,
) -> list[SearchHit]:
    if not query.text:
        return hits[:limit]
    selected: list[SearchHit] = []
    seen_paths: set[str] = set()
    for hit in [*coverage, *hits]:
        if hit.document.relative_path in seen_paths:
            continue
        selected.append(hit)
        seen_paths.add(hit.document.relative_path)
        if len(selected) == limit:
            break
    return selected


def _matches_target(document: MaterialDocument, target: _ProductTarget) -> bool:
    if document.metadata.get("page_type") in SITE_PAGES:
        # A colour in a column article need not describe a graphics-card variant.
        return (target.skus <= document.skus and target.gpus <= document.gpus
                and target.capacities.issubset(_CAPACITY.findall(document.searchable)))
    if (target.skus and target.gpus or target.variants and (target.skus or target.gpus)) and _is_catalog(document):
        # A catalog lists independent identities. Their presence together does
        # not prove that a requested SKU belongs to the requested GPU family.
        return False
    if target.skus and not target.skus.intersection(document.skus):
        return False
    if target.gpus and not target.gpus.intersection(document.gpus):
        return False
    if document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        if not target.variants <= document.variants:
            return False
    if target.skus or target.gpus or document.category == "Products" or document.metadata.get("page_type") == "driver_entry":
        # For an exact SKU a stale modifier may only locate the source. It
        # must not select a card by that modifier in a broader model search.
        stale = document.metadata.get("invalidated_fields", ()) if target.skus else ()
        if target.capacities and not target.capacities.intersection(document.capacities):
            if not _CAPACITY_FIELD_LABELS.intersection(stale):
                return False
        if target.colors and not target.colors.intersection(document.colors):
            if not _COLOR_FIELD_LABELS.intersection(stale):
                return False
    return True


def _intent_matches(document: MaterialDocument, intent: str, *, catalog_requested: bool = False) -> bool:
    title = document.normalised_title
    page_type = document.metadata.get("page_type")
    legacy = document.legacy_sections
    is_manual = page_type == "user_manual" or "UserManual" in legacy
    if intent in FAULT_TERMS:
        return any(term in title for term in FAULT_TERMS[intent]) or (
            catalog_requested and _is_catalog(document)
            and (page_type == "technical_support_catalog" or "TechnicalSupport" in legacy)
            and any(term in document.normalised_body for term in FAULT_TERMS[intent])
        )
    if intent in {"warranty", "consultation_hours"}:
        return page_type == "warranty_policy" or "WarrantyPolicy" in legacy or "质保" in title or "三包" in title
    if intent == "manual":
        return is_manual or "使用说明" in title
    if intent == "bracket_install":
        return "支架" in title and "安装" in title
    if intent == "uninstall":
        return "卸载" in title or is_manual
    if intent == "install":
        return "安装" in title or is_manual or "使用说明" in title
    return page_type in {"driver_entry", "driver_catalog"} or "DriverDownload" in legacy or "驱动" in title and "下载" in title


def _score(document: MaterialDocument, query: _Query | str) -> float:
    prepared = _prepare_query(query) if isinstance(query, str) else query
    query = prepared.text
    title = document.normalised_title
    body = document.normalised_body
    models = document.normalised_models
    specifications = document.normalised_specifications
    intents = prepared.intents if document.category == "ServiceSupport" else ()
    if prepared.catalog_requested and not _is_catalog(document):
        return 0.0
    if document.category == "SocialMedia" and not prepared.catalog_requested and _VIDEO_PAGE_QUERY.search(query):
        if document.video_details is None and document.metadata.get("page_type") != "product_video_entry":
            return 0.0
    catalog_subject = _catalog_subject(query) if prepared.catalog_requested else ""
    catalog_title_match = bool(
        catalog_subject and len(catalog_subject) >= 2
        and (catalog_subject in title or title in catalog_subject)
    )
    if document.category == "ServiceSupport" and not prepared.catalog_requested:
        if prepared.video_requested and "视频" not in title and not _is_video_metadata(document.metadata):
            return 0.0
        subject, vendor = _tutorial_scope(prepared)
        if subject and _tutorial_subject(title) != subject:
            return 0.0
        if vendor and _tutorial_vendor(title) != vendor:
            return 0.0
    matching_intents = tuple(intent for intent in intents if _intent_matches(document, intent, catalog_requested=prepared.catalog_requested))
    if intents and not matching_intents:
        return 0.0
    # General manuals/policies/troubleshooting articles apply across models.
    # Product-specific sources still have to match the requested identity.
    generic_support = bool(matching_intents) and "driver" not in matching_intents and not document.skus and not document.gpus
    matched_targets = [target for target in prepared.targets if _matches_target(document, target)]
    if not matched_targets and not generic_support:
        return 0.0
    identity_match = any(target.skus or target.gpus for target in matched_targets)
    if (document.category == "Products" and not (prepared.skus or prepared.gpus or prepared.catalog_requested)
            and DOCK.search(query)):
        # A named dock is a product family even when the title is in English.
        if document.metadata.get("page_type") != "product_detail" or not DOCK_TITLE.search(title):
            return 0.0
        identity_match = True
    if (document.metadata.get("page_type") == "distributor_contacts"
            and (region := re.search(r"([\u4e00-\u9fff]{2,3})经销电话", query)) and region[1] in body):
        return 300.0
    if (document.category == "SalesNetwork" and document.metadata.get("page_type") == "partner_stores"
            and _store_request(prepared)):
        return 300.0
    score = 0.0
    if catalog_title_match:
        score += 900.0 if catalog_subject == title else 600.0
    if query == title or (document.metadata.get("page_type") == "site_column"
                          and query.removeprefix("官网").removesuffix("栏目").strip() == title):
        score += 900.0
    elif len(title) >= 6 and title in query:
        score += 700.0
    elif query in title:
        score += 60.0
    if query in document.searchable:
        score += 35.0
    if query in body:
        score += 20.0
    for model in models:
        if query == model:
            score += 220.0
        elif len(model) >= 3 and model in query:
            score += 140.0
        elif len(query) >= 3 and query in model:
            score += 100.0
    if query in specifications:
        score += 35.0

    if identity_match:
        score += 180.0 if prepared.skus else 90.0
    if matching_intents:
        score += 300.0 * len(matching_intents)
        if not _is_catalog(document) and document.metadata.get("transcription_status") in {"verified", "not_required"}:
            score += 90.0
        is_manual = document.metadata.get("page_type") == "user_manual" or "UserManual" in document.legacy_sections
        if is_manual and any(intent in matching_intents for intent in ("install", "uninstall", "manual")):
            score += 120.0
    if _is_catalog(document) and not prepared.catalog_requested:
        score -= 70.0
    tokens = prepared.tokens
    if not tokens:
        return score
    matched = 0
    for token in tokens:
        title_count = title.count(token)
        body_count = body.count(token)
        model_count = sum(model.count(token) for model in models)
        specification_count = specifications.count(token)
        if title_count or body_count:
            matched += 1
            score += min(title_count, 3) * 8.0
            score += min(model_count, 2) * 24.0
            score += min(specification_count, 3) * 5.5
            score += min(body_count, 8) * 1.5
    coverage = matched / len(tokens)
    if len(tokens) <= 12:
        minimum_coverage = 0.35
        minimum_matches = 1
    else:
        minimum_coverage = max(0.10, 3 / len(tokens))
        minimum_matches = 3
    if not (identity_match or matching_intents or catalog_title_match) and (matched < minimum_matches or coverage < minimum_coverage):
        return 0.0
    score += 25.0 * coverage
    return score + math.log1p(len(body)) * 0.01
