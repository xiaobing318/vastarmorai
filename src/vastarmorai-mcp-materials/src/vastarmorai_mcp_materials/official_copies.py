"""Bind a derived interpretation only to its own public page and usable originals."""

from __future__ import annotations

from hashlib import sha256
import json
from urllib.parse import urlsplit

from . import evidence_projection
from .fragment_scope import frame_key, safety_blocks, serving_copy
from .documents import _REVIEW_SECTION, _evidence_status, _parse_front_matter

TABLE_READER = "table-v8"
MAX_TEXT = 4096


def layout_key(binding, reader=TABLE_READER, limit=MAX_TEXT) -> str:
    """Bind a supplemental image read to the parser and the ordered originals."""
    return evidence_projection.digest([binding, reader, limit, "layout-3"])


def _official(url: str) -> bool:
    parts = urlsplit(url)
    return (parts.scheme in ("http", "https") and parts.hostname in {"www.vastarmor.com.cn", "www.vastarmor.com"}
            and parts.username is None and parts.password is None)


def eligible(url: str, source: dict) -> bool:
    return (source.get("sourceKind") != "manual" and not source.get("identityReview")
            and not source.get("wechatIdentity") and _official(url)
            and all(not source.get(k) or _official(source[k]) for k in ("url", "finalUrl")))


def page(raw: str) -> tuple[dict, str]:
    """Keep original business dates in the body, never append a previous model's reviewed output."""
    metadata, body = _parse_front_matter(raw.replace("\r\n", "\n"))
    return metadata, body.partition(_REVIEW_SECTION)[0].strip()


def available(source: dict, links: dict[str, str]) -> dict[str, str]:
    """Exclude decorative or unconfirmed files even when a historical BLOB still exists."""
    excluded = [*source.get("pageAssets", ()), *source.get("withdrawn", ())]
    excluded.extend(a["url"] for a in source.get("missingAssets", ()) if isinstance(a, dict) and "url" in a)
    blocked = {u.partition("#")[0] for u in excluded}
    return {url: digest for url, digest in links.items() if url.partition("#")[0] not in blocked}


def blocked_attachment(copy: dict, row: dict) -> bool:
    """A direct OCR or workbook approval cannot isolate its source from a later safety hold."""
    return any(digest == row["sha256"] for _, _, digest, _ in safety_blocks(copy))


def dated_image_review(source: dict, row: dict) -> str:
    """Bind an existing manual transcript to its unchanged WeChat article and dated decision."""
    key = source.get("wechatIdentity")
    if (not key or source.get("identityKey") != f"wechat:{key}" or not source.get("fingerprint")
            or source.get("identityReview") or source.get("conflicts") or not row.get("sha256")
            or row.get("method") != "vision" or row.get("kind", "fact") != "fact" or row.get("automatic")
            or row.get("status") != "approved" or row.get("manual", "approved") != "approved" or not row.get("date")):
        return ""
    for copy in (source.get("understanding", {}), source.get("summaryDisposition", {})):
        if blocked_attachment(copy, row) or any(h.get("sha256") == row["sha256"] for h in copy.get("_holds", ())):
            return ""
    return evidence_projection.digest([key, source.get("url"), source.get("finalUrl"), source["fingerprint"],
                                       source.get("htmlSha256"), row])


def retained_transcript(path: str, source: dict, row: dict, digest: str | None) -> bool:
    """A temporary retry can preserve the published text alone. The image stays unavailable."""
    from .official_previews import _valid

    if not digest or not source.get("missingAssets") or not (receipt := dated_image_review(source, row)):
        return False
    url = row["url"]
    if not any(gap.get("url") == url and gap.get("datedReview") == receipt
               for gap in source["missingAssets"] if isinstance(gap, dict)):
        return False
    linked = available({**source, "missingAssets": []}, {url: digest})
    return (url in source.get("facts", {}).get("description_images", ())
            and _valid(row, {**source, "available": linked}, path))


def reviewable(meta: dict, source: dict, links: dict[str, str]) -> dict[str, str]:
    """Only the page's own archived files may be interpreted before a source-only page is approved."""
    kind = meta.get("page_type")
    if (not source.get("reviewableManual") or kind not in ("user_manual", "news_article")
            or not source.get("identityKey", "").startswith(kind + ":") or not source.get("fingerprint")
            or not eligible(meta.get("source_url", ""), source)
            or meta.get("source_status") != "changed_unverified"
            or meta.get("coverage_notes") != "原件尚未完成正文核验，仅提供来源。"):
        return {}
    return {url: digest for url, digest in available(source, links).items()
            if url in meta.get("asset_urls", ()) and url.startswith("https://") and _official(url)}


def binding(path: str, raw: str, source: dict, links: dict[str, str]) -> str:
    meta, body = page(raw)
    return _digest(path, meta, body, source, available(source, links))


def _digest(path: str, meta: dict, body: str, source: dict, links: dict[str, str]) -> str:
    # Reverification and manual approvals are not new primary evidence.
    scope = {k: meta.get(k) for k in ("source_url", "section", "title", "page_type", "column", "applies_to")}
    capture = {k: source.get(k) for k in ("url", "finalUrl", "identityKey", "fingerprint", "htmlSha256", "officialText")}
    value = [path, scope, body, capture, links]
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def current(path: str, raw: str, source: dict, links: dict[str, str], *, private: bool = False) -> dict:
    copy = source.get("understanding")
    if (not isinstance(copy, dict) or not isinstance(copy.get("processor"), str) or not copy["processor"]
            or copy.get("state") not in ("ready", "partial", "missing")
            or not isinstance(copy.get("overview"), str) or not isinstance(copy.get("fragments"), list)
            or not all(isinstance(f, dict) for f in copy["fragments"])):
        return {}
    meta, body = page(raw)
    if not eligible(meta.get("source_url", ""), source):
        return {}
    usable = available(source, links)
    if copy.get("binding") != _digest(path, meta, body, source, usable):
        return {}
    verified = _evidence_status(meta) == "verified"
    if not verified and (not private or not (usable := reviewable(meta, source, links))):
        return {}
    skipped = copy.get("skipped", [])
    if not isinstance(skipped, list) or not all(isinstance(part, dict) for part in skipped):
        return {}
    body_digest = sha256(body.encode()).hexdigest()
    for part in (*copy["fragments"], *skipped):
        if any(not isinstance(part.get(k), str) or not part[k].strip() for k in ("name", "location", "url", "sha256")):
            return {}
        if (verified and not part.get("visual") and part["name"] == "正文.md" and part["url"] == meta["source_url"]
                and part["sha256"] == body_digest):
            continue
        if usable.get(part["url"]) != part["sha256"]:
            return {}
    return copy


def describe(part: dict, kind: str, index: int, text: str, scope: str) -> dict:
    """Only reviewed, complete table rows may render their headers and empty values."""
    location = part["location"]
    row = dict(kind=kind, index=index, scope=scope, text=text, locator=location, condition="")
    if kind != "fact":
        name = "原生记录" if kind == "record" else "观察"
        row["locator"] = f"{location} {name} {index + 1}"
        return row
    addresses = part.get("rows", ())
    number = addresses[index] if 0 <= index < len(addresses) else 0
    if not number or type(number) is not int or number < 1:
        return row
    row.update(row=number, locator=f"{location} 原始行 {number}")
    cells = part.get("worksheet", ())
    if index < len(cells) and (field := cells[index]):
        if field["text"] == text and field["row"] == number:
            row.update(scope=field["scope"], text=field["field"], locator=field["locator"],
                       condition=field["condition"], fieldIndex=field["fieldIndex"])
    elif index in part.get("unconfirmedRows", ()) and "\t" in text:
        row["text"] = "，".join(f"第{i}列：{value or '（空）'}" for i, value in enumerate(text.split("\t"), 1))
    elif "\n" in text and "\r" not in text:
        lines = text.split("\n")
        if len(lines) == 2:
            headers, values = (line.split("\t") for line in lines)
            if len(headers) == len(values) and all(headers) and len(set(headers)) == len(headers):
                row["text"] = "，".join(f"{h}：{v or '（空）'}" for h, v in zip(headers, values, strict=True))
    return row


def _matching(part, row, accepted):
    kind, index = row.get("kind", "fact"), row.get("index")
    if (not isinstance(kind, str) or kind not in accepted or type(index) is not int or index not in accepted[kind]
            or accepted[kind][index] != row.get("proof")):
        return False
    value = evidence_projection.values(part, kind)[index]
    if kind == "record":
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    expected = describe(part, kind, index, value, row["scope"])
    for key in ("condition", "locator"):
        expected[key] = " ".join(expected[key].split())
    return all(row.get(k, "") == v for k, v in expected.items())


def _public_text(raw, source, approved):
    """Rebuild both the visible citation and its SKU fields after dropping an invalid proof."""
    from .official_previews import _published

    rows = [row for row in approved if row.get("kind", "fact") == "fact" and row["status"] == "approved"]
    metadata, body = page(raw)
    prior = metadata.copy()
    section = _REVIEW_SECTION + "\n".join(map(_published, rows)) if rows else ""
    _, original = _parse_front_matter(raw)
    if metadata.get("page_type") == "product_detail":
        if rows:
            metadata["reviewed_fields"] = [json.dumps({k: row[k] for k in ("scope", "condition", "text")
                                                      if row.get(k)}, ensure_ascii=False) for row in rows]
        else:
            metadata.pop("reviewed_fields", None)
    if not rows and source.get("reviewBase"):
        metadata.update(source["reviewBase"])
    if metadata == prior and original.strip() == body + section:
        return raw
    header = "\n".join(f"{name} = {json.dumps(value, ensure_ascii=False, default=str)}"
                       for name, value in metadata.items())
    return f"+++\n{header}\n+++\n\n{body}{section}\n"


def publication(path: str, raw: str, source: dict, links: dict[str, str]) -> tuple[str, dict]:
    """Revalidate the exact attachment occurrence before accepting its rendered excerpt."""
    from .official_previews import _part_key, _published, _valid

    copy = current(path, raw, source, links)
    rows = source.get("reviewedFacts", ())
    if not copy and not rows and _REVIEW_SECTION not in raw:
        return raw, {}
    source["available"] = available(source, links)
    parts = copy.get("fragments", ())
    denied = safety_blocks(copy)
    approved, origins, decisions, matched = [], {}, {}, {}
    for i, part in enumerate(parts):
        origins.setdefault((part["url"], part["sha256"]), []).append(i)
        origins.setdefault(evidence_projection.origin(part, copy["binding"]), []).append(i)
    section = "\n" + raw.partition(_REVIEW_SECTION)[2].strip() + "\n"
    for row in rows:
        revoked = row["status"] == "revoked"
        if revoked:
            approved.append(row)
        elif row.get("manual", "approved") != "approved":
            continue
        if (not _valid(row, source, path, status="revoked" if revoked else "approved")
                and not retained_transcript(path, source, row, links.get(row.get("url")))):
            continue
        if not revoked and row.get("kind", "fact") == "fact" and f"\n{_published(row)}\n" not in section:
            continue
        if row["method"] != "understanding":
            if (not revoked and row["method"] in ("vision", "xlsx") and not row.get("automatic")
                    and not blocked_attachment(copy, row)):
                approved.append(row)
            continue
        proof = row.get("proof")
        if proof is not None and (not isinstance(proof, dict) or not isinstance(proof.get("origin"), str)):
            continue
        key = proof["origin"] if proof is not None else (row["url"], row["sha256"])
        matches = []
        for i in origins.get(key, ()):
            part = parts[i]
            if (row["model"] != copy["processor"] or (row["url"], row["sha256"]) != (part["url"], part["sha256"])
                    or _part_key(path, copy, part, row) != row["input"] or frame_key(part) in denied):
                continue
            if proof is None:
                if not row.get("automatic") and "proofs" not in part and row["text"] in part.get("pending", ()):
                    matches.append(i)
                continue
            if i not in decisions:
                decisions[i] = {kind: evidence_projection.decisions(part, copy["binding"], kind)
                                for kind in ("fact", "record", "observation")}
            if (_matching(part, row, decisions[i]) and
                    (revoked and proof.get("manual") == "rejected" or
                     not revoked and part.get("safety") == "allowed" and evidence_projection.supported(proof))):
                matches.append(i)
        if len(matches) == 1:
            if not revoked:
                approved.append(row)
            matched.setdefault(matches[0], []).append(row)
    source["reviewedFacts"] = approved
    if rows or _REVIEW_SECTION in raw:
        raw = _public_text(raw, source, approved)
    if not copy:
        return raw, {}
    filtered = []
    for i, part in enumerate(parts):
        allowed = {(row.get("kind"), row.get("index")) for row in matched.get(i, ()) if row["status"] == "approved"}
        if "proofs" in part:
            # A completed model pass is not a publication. Counterevidence and
            # revocation can suppress the excerpt before the final cutover.
            supplied = part["proofs"] if isinstance(part["proofs"], list) else []
            proofs = [p for p in supplied if isinstance(p, dict) and isinstance(p.get("kind"), str)
                      and type(p.get("index")) is int and ((p["kind"], p["index"]) in allowed
                      or evidence_projection.opinion_only(p)
                      or not rows and p.get("manual") == "approved" and p["kind"] != "fact")]
            part = dict(part, proofs=proofs)
        filtered.append(part)
    ordered = evidence_projection.digest([copy["binding"], list(source["available"].items())])
    view = serving_copy(dict(copy, fragments=filtered), official=True, layout=layout_key(ordered))
    for i, matches in matched.items():
        view["fragments"][i]["reviewIds"] = [row["id"] for row in matches]
    return raw, view
