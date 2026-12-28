"""Bind extracted facts to visible official text, and reviewed transcripts to exact originals."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import re
from urllib.parse import urlsplit

from lxml import html

from vastarmorai_mcp_materials.documents import manual_image_evidence
from vastarmorai_mcp_materials.materials import MaterialDocument, invalidated_product_fields, parse_document

from .adapters import Record
from .adapters.contracts import ORIGIN

_PRODUCT_TRANSCRIPT = "介绍图片中的已核验知识"
_REVIEWED_SECTIONS = {
    "product_detail": ("外观颜色", _PRODUCT_TRANSCRIPT, "参数附件核验", "官网兼容范围的不同表述", "官网首页介绍"),
    "news_article": ("图片核验与知识转录",),
    "official_channels": ("官网页脚二维码",),
    "warranty_policy": ("申请单需要填写与准备的内容",),
    "partner_stores": ("来源差异与访问边界",),
}


def _compact(text: str) -> str:
    return "".join(text.split())


def visible(raw: bytes) -> str:
    # This second pass is independent of adapters' CSS classes and Markdown layout.
    root = html.fromstring(raw.decode("utf-8-sig"), parser=html.HTMLParser(no_network=True, remove_comments=True))
    for node in root.xpath("//script|//style|//template|//noscript|//*[@hidden]"):
        node.drop_tree()
    return _compact(root.text_content())


def verify(record: Record, text: str) -> None:
    if not record.title.strip() or not record.locator or not record.key:
        raise ValueError("资料缺少标题、定位信息或唯一标识")
    if record.source_only:
        return
    body = _compact(record.body)
    if not body or _compact(record.title) not in body:
        raise ValueError("资料正文未保留标题")
    if record.page_type in {"warranty_policy", "website_terms", "news_article", "brand_vision", "about"}:
        content = record.body.partition("\n")[2].split("## 官网正文\n")[-1]
        if record.page_type == "news_article":
            content = content.strip().partition("\n")[2]
        if not content.strip() or _compact(content) not in text:
            raise ValueError("连续正文与官网原文不匹配")
    facts = record.facts
    if record.page_type in {"site_column", "site_article"}:
        values = [facts.get("text", ""), facts.get("published_label") or facts.get("published_date", "")]
        if facts.get("column_kind") != "list":
            values.append(record.title)
        values.extend(entry["title"] for entry in facts.get("entries", ()))
        if any(_compact(value) not in text for value in values if value):
            raise ValueError("新增栏目标题、条目或正文与官网原文不匹配")
    if disclaimer := facts.get("disclaimer"):
        if (_compact(disclaimer) not in text or
                _compact(_section(record.body, "官网声明")) != "##官网声明" + _compact(disclaimer)):
            raise ValueError("产品官网声明与原文不匹配")
    for sku in facts.get("skus", ()):
        if sku not in text.upper() or sku not in body.upper():
            raise ValueError(f"原文或正文缺少产品编号 {sku}")
    for field in ("overview", "specifications"):
        for name, value in facts.get(field, ()):
            # Preserve all qualifiers, signs, units, empty cells and row associations.
            key, val = _compact(name), _compact(value)
            if (val not in text or f"|{key}|{val}|" not in body
                    or not any(key + sep + val in text for sep in ("", "：", ":"))):
                raise ValueError(f"{name} 的原文与资料表格不匹配")
    if record.page_type == "driver_entry":
        for row in facts["drivers"]:
            values = [_compact(row[k]) for k in ("system", "date", "description", "size")]
            if (not all(value in text for value in values)
                    or "|" + "|".join(values) + "|[官方入口](" + row["url"] + ")|" not in body):
                raise ValueError("驱动记录与官方原文不匹配")


def fingerprint(record: Record) -> str:
    """Ignore HTML indentation and carousel duplicates, never fold units or negative expressions."""
    data = [record.title, record.page_type, record.source_url, record.facts, record.source_only,
            record.related_urls, record.asset_urls, " ".join(record.body.split())]
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def same_fingerprint(previous: dict, record: Record, digest: str) -> bool:
    """Older archives hashed carousel clones. Verify their full original hash before ignoring clones."""
    stored = previous.get("fingerprint")
    if stored == digest:
        return True
    old = previous.get("facts", {}).get("banners", ())
    current = record.facts.get("banners", ())
    if not stored or not current or len(old) <= len(current):
        return False
    unique = list({(b["url"], tuple(b["images"])): b for b in old}.values())
    if unique != current:
        return False
    original = replace(record, facts={**record.facts, "banners": old})
    return fingerprint(original) == stored


def homepage_evidence(doc: MaterialDocument, source: dict) -> MaterialDocument:
    """Format 1 included decorative home-page icons alongside QR and banner images."""
    facts = source.get("facts", {})
    if not source.get("fingerprint") or not {"codes", "banners"} <= facts.keys():
        return doc
    images = list(dict.fromkeys([url for row in facts["banners"] for url in row["images"]]
                                + [url for _, url in facts["codes"] if url]))
    original = doc.metadata.get("asset_urls", [])
    if not set(images) <= set(original) or images == original:
        return doc
    if "pageAssets" not in source:
        record = Record(doc.relative_path, doc.source_url, doc.title, "official_channels",
                        source["officialText"], source["key"], source["locator"], facts,
                        tuple(source["relatedUrls"]), tuple(original))
        if fingerprint(record) != source["fingerprint"]:
            return doc
        source["fingerprint"] = fingerprint(replace(record, asset_urls=tuple(images)))
        source["pageAssets"] = [url for url in original if url not in images]
    return replace(doc, metadata={**doc.metadata, "asset_urls": images})


def _section(text: str, title: str) -> str:
    value = re.search(rf"^## {re.escape(title)}\n.*?(?=^## |\Z)", text, re.M | re.S)
    return value[0].strip() if value else ""


def _same_link(seed: str, current: str) -> bool:
    """Keep the complete path, case, query and fragment across the two official origins."""
    legacy = "https://www.vastarmor.com"
    return ((current.startswith(legacy + "/") and seed == current)
            or (current.startswith(ORIGIN + "/") and seed in (current, legacy + current[len(ORIGIN):])))


def _banner_targets(url: str) -> set[str]:
    targets = {url}
    if url.startswith(ORIGIN + "/superAlloy/"):
        # Two reviewed homepage links use this spelling. The specific target
        # must also match the original homepage citation before a transcript is used.
        targets.add(ORIGIN + "/SuperAlloy/" + url.rsplit("/", 1)[1])
    return targets


def _official_image(url: str) -> bool:
    return url.startswith((ORIGIN + "/static/", "https://www.vastarmor.com/static/"))


def reviewed_banner(doc: MaterialDocument) -> tuple[str, str, str] | None:
    """Read only the explicit product, image and digest of a reviewed homepage citation."""
    if (doc.metadata.get("page_type") != "product_detail"
            or doc.metadata.get("image_transcription_status") != "verified"):
        return None
    section = _section(doc.body, "官网首页介绍")
    home = re.search(r"\[官网首页\]\(([^)]+)\)", section)
    target = re.search(r"\[该产品页\]\(([^)]+)\)", section)
    hero = re.search(r"\[首页原图\]\(([^)]+)\)\s+原图 SHA-256：`([a-f0-9]{64})`", section)
    source = doc.source_url.replace("https://www.vastarmor.com/", ORIGIN + "/", 1)
    if (home and target and hero and _same_link(home[1], ORIGIN + "/")
            and any(_same_link(target[1], url) for url in _banner_targets(source))
            and _official_image(hero[1])):
        return target[1], hero[1], hero[2]
    return None


def reviewed_manual(doc: MaterialDocument) -> tuple[str, str] | None:
    """Seed channel notes explicitly cite a second set of QR codes in the manual."""
    if doc.metadata.get("page_type") != "official_channels":
        return None
    section = _section(doc.body, "说明书中的对应二维码")
    source = re.search(r"\[官网使用说明页面\]\(([^)]+)\)和\[说明书原图\]\(([^)]+)\)", section)
    digest = re.search(r"说明书原图 SHA-256：`([a-f0-9]{64})`", doc.body)
    if source and digest and _same_link(source[1], ORIGIN + "/Manual/") and _official_image(source[2]):
        return source[2], digest[1]
    return None


def cited_image_present(records: tuple[Record, ...], target: str | None, image: str) -> bool:
    """Check the exact reviewed relationship, independently of unrelated links and page formatting."""
    for record in records:
        if target and record.page_type == "official_channels":
            if any(_same_link(target, row["url"]) and any(_same_link(image, url) for url in row["images"])
                   for row in record.facts.get("banners", ())):
                return True
        elif not target and record.page_type == "user_manual":
            if any(_same_link(image, url) for url in record.facts.get("manual_images", ())):
                return True
    return False


def bind_banners(official: Record | None, product: Record) -> Record:
    """Join only the homepage anchors targeting this product, before hashing the record."""
    if (not official or official.page_type != "official_channels" or official.source_url != ORIGIN + "/"
            or product.page_type != "product_detail"):
        return product
    targets = _banner_targets(product.source_url)
    banners = [b for b in official.facts.get("banners", ()) if b["url"] in targets]
    if not banners:
        return product
    images = [u for b in banners for u in b["images"]]
    return replace(product, facts={**product.facts, "banners": banners},
                   related_urls=tuple(dict.fromkeys((*product.related_urls, official.source_url))),
                   asset_urls=tuple(dict.fromkeys((*product.asset_urls, *images))))


def _bound(url: str, digest: str, candidates: Iterable[str], record: Record, assets: dict[str, dict]) -> bool:
    for target in candidates:
        if _same_link(url, target) and target in record.asset_urls:
            original = assets.get(target, {})
            return original.get("sha256") == digest and _same_link(url, original.get("finalUrl", target))
    return False


def _reviewed_images(section: str, record: Record, assets: dict[str, dict]) -> bool:
    evidence = re.findall(
        r"\[官网原图\]\((https?://[^)\s]+)\)(?: · \[核验附件\]\([^)]+\))?"
        r"\s+(?:- |原图 )SHA-256：`([a-f0-9]{64})`", section)
    if (not evidence or len(evidence) != section.count("[官网原图]")
            or len(evidence) != len(re.findall(r"`[a-f0-9]{64}`", section))):
        return False
    # Galleries, other products and banners are not introduction evidence.
    images = record.facts.get("description_images", ()) if record.page_type == "product_detail" else record.asset_urls
    ordered = iter(images)
    return all(_bound(url, digest, ordered, record, assets) for url, digest in dict.fromkeys(evidence))


def _product_sections(record: Record, prior: MaterialDocument, assets: dict[str, dict]) -> list[str]:
    if (not record.facts.get("skus") or set(record.facts["skus"]) != {sku.upper() for sku in prior.skus}
            or _compact(record.title) != _compact(prior.title)):
        return []
    sections = []
    old_specs = _section(prior.body, "完整规格")
    same_specs = old_specs and _compact(old_specs) == _compact(_section(record.body, "完整规格"))
    table = _section(prior.body, "参数附件核验")
    attachment = re.search(r"/([a-f0-9]{64})\.xlsx\) · \[官网来源\]\(([^)]+)\)", table)
    downloads = [url for label, url in record.facts.get("downloads", ()) if label == "产品参数"]
    if (same_specs and attachment and _bound(attachment[2], attachment[1], downloads, record, assets)
            and _compact(_section(prior.body, "官网概览")) == _compact(_section(record.body, "官网概览"))):
        sections.append(table)

    color = _section(prior.body, "外观颜色")
    label = re.search(r"\| 外观颜色 \| (\S+?)（官网产品标题明确标注） \|", color)
    if label and label[1] in record.title:
        sections.append(color)
    if prior.metadata.get("image_transcription_status") != "verified":
        return sections
    image = re.search(r"\[介绍图 1\]\(([^)]+)\)，原图 SHA-256：`([a-f0-9]{64})`", color)
    if image and _bound(image[1], image[2], record.facts.get("description_images", ())[:1], record, assets):
        sections.append(color)

    if (banner := reviewed_banner(prior)) and ORIGIN + "/" in record.related_urls:
        target, image, digest = banner
        if any(_same_link(target, b["url"]) and _bound(image, digest, b["images"], record, assets)
               for b in record.facts.get("banners", ())):
            sections.append(_section(prior.body, "官网首页介绍"))
    intro = _section(prior.body, _PRODUCT_TRANSCRIPT)
    if _reviewed_images(intro, record, assets):
        sections.append(intro)
        note = _section(prior.body, "官网兼容范围的不同表述")
        if same_specs and note:
            sections.append(note)
    return sections


def _footer_codes(record: Record, seed: MaterialDocument | None, assets: dict[str, dict]) -> tuple[str, str]:
    """Bind a decoded destination to its own label, original and digest, never to OCR output."""
    codes = record.facts["codes"]
    labels = Counter(label for label, _ in codes)
    targets, hashes = [], []
    if (seed and seed.metadata.get("source_status") == "body_verified"
            and seed.metadata.get("image_transcription_status") == "verified"
            and seed.metadata.get("page_type") == "official_channels"
            and _same_link(seed.source_url, record.source_url)):
        section = _section(seed.body, "官网页脚二维码")
        targets = re.findall(
            r"^\| ([^|\n]+) \| \[二维码目标\]\((https?://[^)\s]+)\) \| \[原图\]\(([^)\s]+)\) \|",
            section, re.M,
        )
        hashes = re.findall(r"^- (.+二维码)原图 SHA-256：`([a-f0-9]{64})`", seed.body, re.M)
    verified, pending = [], []
    for label, url in codes:
        rows = [(target, original) for name, target, original in targets if name == label]
        digests = [digest for name, digest in hashes if name == label]
        if seed and labels[label] == len(rows) == len(digests) == 1:
            target, original = rows[0]
            if (target in seed.metadata.get("related_urls", ()) and original in seed.metadata.get("asset_urls", ())
                    and _bound(original, digests[0], (url,), record, assets)):
                verified.append(f"- {label}：[二维码目标]({target})，对应[原图]({url})，"
                                f"SHA-256：`{digests[0]}`")
                continue
        pending.append(f"- {label}的目标待核验，未确认解码结果。")
    if verified:
        verified.insert(0, "## 官网页脚二维码\n\n仅确认原图中已解码的地址，未核验目标页面正文和账号状态。")
    if pending:
        pending.insert(0, "## 待核验的页脚二维码")
    status = "partial" if verified and pending else "verified" if verified else "unverified"
    return "\n\n".join((*verified, *pending)), status


def _transcripts(record: Record, previous: MaterialDocument, assets: dict[str, dict]) -> list[str]:
    """Carry reviewed sections only while the exact linked bytes and their scope still agree."""
    sections = []
    if (previous.metadata.get("source_status") != "body_verified"
            or previous.metadata.get("page_type") != record.page_type
            or not _same_link(previous.source_url, record.source_url)
            or previous.metadata.get("applies_to") != record.facts.get("applies_to")):
        return []
    if record.page_type == "product_detail":
        return _product_sections(record, previous, assets)
    if record.page_type == "news_article":
        section = _section(previous.body, "图片核验与知识转录")
        if (previous.title == record.title and previous.published_date == record.facts.get("published_date")
                and previous.metadata.get("image_transcription_status") in {"verified", "partial", "no_knowledge"}
                and _reviewed_images(section, record, assets)):
            sections.append(section)
    if record.page_type == "user_manual" and record.source_only:
        hashes = re.findall(r"`([a-f0-9]{64})`", previous.body)
        links = re.findall(r"\[官网原图\]\(([^)]+)\)", previous.body)
        images = record.facts["manual_images"]
        if (images and len(images) == len(links) == len(hashes)
                and all(_bound(url, digest, (image,), record, assets)
                        for url, digest, image in zip(links, hashes, images))
                and previous.metadata.get("transcription_status") == "verified"):
            sections.append(manual_image_evidence(previous.body))
    if record.page_type in {"partner_stores", "warranty_policy"}:
        if not previous.metadata.get("verified_at") or not previous.metadata.get("related_urls"):
            return []
        marker = f"以下外部页面内容于 {previous.metadata['verified_at']} 人工核验，本轮仅核对官网入口。"
        if record.page_type == "partner_stores":
            # Short links cannot be re-verified offline. Retain the historical
            # observation only for the exact same platform, shop and target.
            stores = record.facts["stores"]
            original = previous.metadata["related_urls"]
            rows = []
            for platform, text in re.findall(r"^## ([^\n]+店铺)\n(.*?)(?=^## |\Z)", previous.body, re.M | re.S):
                rows.extend((platform, title or name, url or empty) for title, url, name, empty in re.findall(
                    r"^- \[([^\]]+)\]\(([^)]+)\)|^- ([^：\n]+)：官网链接[^\n]+`(https://[^`]+)`", text, re.M))
            if (rows and set(record.related_urls) == set(original)
                    and Counter(rows) == Counter((s["platform"], s["title"], s["url"]) for s in stores)):
                notes = previous.body.partition("\n")[2].strip()
                sections.append(f"{marker}\n\n{notes}")
        else:
            section = _section(previous.body, "申请单需要填写与准备的内容")
            if (section and record.related_urls and set(record.related_urls) == set(previous.metadata["related_urls"])
                    and all(f"]({url})" in section for url in record.related_urls)):
                sections.append(f"{marker}\n\n{section}")
    return sections


@dataclass(frozen=True)
class Rendered:
    raw: str
    body: str
    restricted: bool
    metadata: dict


def _withdrawn_links(withdrawn: frozenset[str]) -> set[str]:
    """An expired resource may also occur under its original host in reviewed Markdown."""
    links = set()
    for url in withdrawn:
        parts = urlsplit(url)
        links.add(url.partition("#")[0])
        if parts.hostname in {"www.vastarmor.com", "www.vastarmor.com.cn"}:
            for host in ("www.vastarmor.com", "www.vastarmor.com.cn"):
                links.add(parts._replace(netloc=host, fragment="").geturl())
    return links


_MARKDOWN_LINK = re.compile(r"!?\[([^\[\]\r\n]+)\]\((https?://(?:[^\s()]|\([^()\s]*\))+)\)")


def _without_withdrawn(record: Record, body: str, unavailable: set[str]) -> tuple[str, bool]:
    """Only a standalone download generated by the adapter can be removed as a line."""
    downloads = record.facts.get("downloads", ())
    rows = set()
    if record.page_type == "product_detail":
        rows = {f"- [{label}]({url})" for label, url in downloads
                if label in {"产品参数", "产品图片"} and url.partition("#")[0] in unavailable}
    elif record.page_type == "wallpaper":
        rows = {f"- [官网标注 {item['label']}]({item['url']})" for item in downloads
                if item.get("label") and item["url"].partition("#")[0] in unavailable}
    body = "\n".join(line for line in body.split("\n") if line not in rows)
    # Inline labels can be part of a condition or exception. Keep the exact
    # visible text and discard only the destination of the expired link.
    body = _MARKDOWN_LINK.sub(lambda m: m[1] if m[2].partition("#")[0] in unavailable else m[0], body)
    ambiguous = False
    for url in unavailable:
        if url in body:
            # A bare or malformed reference cannot safely be detached from
            # its context. Do not match the prefix of a different path or query.
            body, count = re.subn(re.escape(url) + r"(?![a-zA-Z0-9./?%&=+_~:@-])", "（原件已失效）", body)
            ambiguous |= bool(count)
    return body, ambiguous


def _invalid_sections(record: Record, seed: MaterialDocument | None, prior: MaterialDocument | None,
                      extra: list[str], unavailable: set[str]) -> list[str]:
    # Retain only the names of missing evidence. The seed supplies the original
    # citation and the prior publication carries restrictions between checks.
    earlier = prior or seed
    blocked = earlier.metadata.get("invalidated_sections", ()) if earlier else ()
    removed = []
    for name in _REVIEWED_SECTIONS.get(record.page_type, ()):
        known = name in blocked or any(doc and doc.metadata.get("source_status") == "body_verified"
                                      and _section(doc.body, name) for doc in (seed, prior))
        if known and not any(_section(part, name) for part in extra):
            removed.append(name)
    if record.page_type == "product_detail":
        urls = [url.partition("#")[0] for label, url in record.facts.get("downloads", ())
                if label == "产品参数" and url]
        if unavailable.intersection(urls) or ("产品资料下载" in blocked and not urls):
            removed.append("产品资料下载")
    return removed


def render(path: str, record: Record, previous: MaterialDocument | None, assets: dict[str, dict],
           date: str, conflicts: list[str], reason: str, *, prior: MaterialDocument | None = None,
           withdrawn: frozenset[str] = frozenset()) -> Rendered:
    unavailable = _withdrawn_links(withdrawn)
    if unavailable:
        # Keep the original record in the administrative audit trail. No invalid
        # attachment may establish evidence, even if a cached BLOB still exists.
        record = replace(record,
                         asset_urls=tuple(u for u in record.asset_urls if u.partition("#")[0] not in unavailable),
                         related_urls=tuple(u for u in record.related_urls if u.partition("#")[0] not in unavailable))
        if record.page_type == "wallpaper" and any(
                item["url"].partition("#")[0] in unavailable for item in record.facts.get("downloads", ())):
            reason = reason or "壁纸下载原件已失效，仅提供官网来源。"
    extra = _transcripts(record, previous, assets) if previous and not reason else []
    qr_status = None
    if record.page_type == "official_channels" and record.facts.get("codes") and not reason:
        section, qr_status = _footer_codes(record, previous, assets)
        extra.append(section)
    manual = record.page_type == "user_manual" and extra
    restricted = bool(reason or (record.source_only and not manual))
    body = extra[0] if manual else "\n\n".join([record.body.strip(), *extra])
    if conflicts and not restricted:
        body += "\n\n## 官方来源差异\n\n" + "\n\n".join(conflicts)
    if unavailable:
        body, ambiguous = _without_withdrawn(record, body, unavailable)
        if ambiguous:
            restricted = True
            reason = reason or "失效原件与正文限定条件无法安全分离，仅提供官网来源。"
    # The administrative copy contains the extracted evidence. The read-only
    # Materials server suppresses text and metadata when changed_unverified.
    note = (reason or "原件尚未完成正文核验，仅提供来源。" if restricted else
            "已核验官网可读正文。图片和附件仅使用摘要相符、范围一致的既有人工核验记录。")
    if unavailable and not restricted:
        note += "失效原件不再提供链接。"
    if qr_status in {"partial", "unverified"}:
        note += "待核验的二维码不提供目标地址。"
    metadata = {
        "title": record.title, "source_url": record.source_url, "section": record.path.partition("/")[0],
        "page_type": record.page_type, "collected_at": date, "language": "zh-CN",
        "related_urls": record.related_urls, "asset_urls": record.asset_urls, "coverage_notes": note,
        "verified_at": "unknown" if restricted else date, "last_checked_at": date,
        "source_status": "changed_unverified" if restricted else "body_verified",
        "transcription_status": "unverified" if restricted else "verified" if extra else "not_required",
    }
    if qr_status:
        metadata["image_transcription_status"] = qr_status
        if qr_status == "unverified" and not restricted:
            metadata["transcription_status"] = "not_required"
    if record.page_type == "news_article" and previous and extra and not restricted:
        # The retained transcript covers its original illustrations only.
        original = previous.metadata.get("asset_urls", ())
        same = len(original) == len(record.asset_urls) and all(
            _same_link(old, current) for old, current in zip(original, record.asset_urls)
        )
        metadata["image_transcription_status"] = previous.metadata["image_transcription_status"] if same else "partial"
    # An attachment, title color or banner cannot verify claims in the introduction images.
    if (record.page_type == "product_detail" and not restricted
            and any(section.startswith(f"## {_PRODUCT_TRANSCRIPT}\n") for section in extra)):
        metadata["image_transcription_status"] = "verified"
    if record.page_type == "site_column":
        metadata["column_kind"] = record.facts["column_kind"]
    for key in ("applies_to", "published_date", "column"):
        if record.facts.get(key):
            metadata[key] = record.facts[key]
    if sections := _invalid_sections(record, previous, prior, extra, unavailable):
        metadata["invalidated_sections"] = sections
    if record.page_type == "product_detail" and (prior or previous):
        if fields := invalidated_product_fields(prior or previous, body, metadata):
            metadata["invalidated_fields"] = fields
    front = "\n".join(f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in metadata.items())
    raw = f"+++\n{front}\n+++\n\n{body.strip()}\n"
    doc = parse_document(path, raw)
    if doc.body != body.strip() or doc.title != record.title or doc.source_url != record.source_url:
        raise ValueError("资料正文生成后复核失败")
    return Rendered(raw, doc.body, restricted, doc.metadata)
