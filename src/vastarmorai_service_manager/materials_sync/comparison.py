"""Compare independent sources and generate a bounded, human-readable audit trail."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from difflib import unified_diff
import re
from urllib.parse import parse_qsl, urlsplit

from .adapters import Record
from .adapters.contracts import ORIGIN


def validate_listing(records: dict[str, Record], urls: set[str]) -> list[str]:
    """An intact page alone does not prove the entire catalogue was visited."""
    errors = []
    for name in ("wallpaper", "news"):
        pattern = re.compile(rf"{re.escape(ORIGIN)}/{name}(?:_([1-9][0-9]*))?/")
        pages = {m[1] or "1" for url in urls if (m := pattern.fullmatch(url))}
        if pages != {str(i) for i in range(1, len(pages) + 1)}:
            errors.append(f"{name} 目录分页不连续")
        if name == "news":
            listings = [record for record in records.values() if record.page_type == "news_catalog"]
            visited = {record.source_url for record in listings}
            if any({record.source_url, *(link for link in record.related_urls if pattern.fullmatch(link))}
                   != visited for record in listings):
                errors.append("新闻列表各分页未能互相印证")
    if index := records.get("catalog:products"):
        catalog = records.get("catalog:graphics_cards")
        series = [r for r in records.values() if r.page_type == "product_series"]
        leaves = {entry["url"] for r in series for entry in r.facts["entries"]}
        if (not catalog or set(index.facts["series"]) != {r.source_url for r in series}
                or leaves != {entry["url"] for entry in catalog.facts["entries"]}):
            errors.append("官网产品总览与系列目录未能互相印证")
    return errors


def seed_pages(manifest: dict) -> dict[str, str]:
    return {urlsplit(item["source_url"]).path: item["sha256"] for item in manifest.get("sources", ())
            if item.get("sha256") and urlsplit(item["source_url"]).netloc in
            {"www.vastarmor.com.cn", "www.vastarmor.com"}}


def same_entry(original: str, current: str) -> bool:
    """WeChat albums use volatile session and referral parameters outside their identity."""
    if original == current:
        return True
    album = "https://mp.weixin.qq.com/mp/appmsgalbum?"
    if not original.startswith(album) or not current.startswith(album):
        return False

    def identity(url: str):
        return sorted((key, value) for key, value in parse_qsl(urlsplit(url).query, keep_blank_values=True)
                      if key not in {"scene", "subscene", "sessionid", "enterid"})

    keys = identity(original)
    return {key for key, _ in keys} == {"__biz", "action", "album_id"} and keys == identity(current)


def _driver_text(rows: list[dict]) -> str:
    return "，".join(" ".join(row[field] for field in ("system", "date", "description", "size"))
                    for row in rows)


def citations(note: str) -> set[str]:
    return set(re.findall(r"\]\((https://[^)\s]+)\)", note))


def preserve_unavailable(notes: list[str], previous: list[str], unavailable: set[str]) -> list[str]:
    """Retain an unresolved citation in its original position. Outage is not agreement."""
    if not previous or not unavailable:
        return notes
    missing = {asset_key(url) for url in unavailable}
    kept = [note for note in previous if any(asset_key(url) in missing for url in citations(note))]
    if not kept:
        return notes
    combined = [note for note in previous if note in notes or note in kept]
    combined.extend(note for note in notes if note not in combined)
    return combined


def dependencies(source: dict) -> list[str]:
    """Whole-page dependencies are comparisons. Banners bind individual targets and images."""
    references = {url for note in source.get("conflicts", ()) for url in citations(note)}
    # The download page contains many independent driver rows. The row's
    # own source must not create an edge to its siblings.
    return sorted(_other_pages(source, references))


def _other_pages(source: dict, urls: Iterable[str]) -> list[str]:
    own = asset_key(source.get("finalUrl") or "")
    return [url for url in urls if asset_key(url) != own]


def with_endpoint(source: dict, document_url: str) -> dict:
    """Resolve legacy Markdown-only sources without rewriting archived metadata."""
    return source if source.get("finalUrl") else {**source, "finalUrl": document_url}


def reference_keys(source: dict) -> set[str]:
    keys = {asset_key(url) for url in _other_pages(source, source.get("dependencies") or ())}
    # Old product records added the entire homepage solely because a banner
    # targeted them. Keep the edge only for an independent comparison.
    if source.get("facts", {}).get("banners"):
        keys.discard("/")
    keys.update(asset_key(url) for url in dependencies(source))
    return keys


def dependents(*versions: dict[str, dict]) -> dict[str, set[str]]:
    """Reverse the citations of generated cross-page comparisons, including rollback data."""
    result = defaultdict(set)
    for sources in versions:
        owners = defaultdict(set)
        for path, source in sources.items():
            if url := source.get("finalUrl"):
                owners[asset_key(url)].add(path)
        for path, source in sources.items():
            for url in reference_keys(source):
                for parent in owners[url]:
                    result[parent].add(path)
    return result


def affected_paths(graph: dict[str, set[str]], initial: set[str]) -> set[str]:
    """Follow direct and transitive citations once, including cycles."""
    affected = initial.copy()
    pending = list(initial)
    while pending:
        for path in graph.get(pending.pop(), ()):
            if path not in affected:
                affected.add(path)
                pending.append(path)
    return affected


def conflicts(records: dict[str, Record]) -> dict[str, list[str]]:
    """Compare only the same product and field. Never choose a SKU by title alone."""
    by_url = {r.source_url: r for r in records.values() if r.page_type == "product_detail"}
    by_sku = {sku: r for r in records.values() if r.page_type == "driver_entry" for sku in r.facts["skus"]}
    result = defaultdict(list)
    for record in records.values():
        for message in record.facts.get("conflicts", ()):
            result[record.key].append(f"{message} [{record.title}]({record.source_url})")
        for entry in record.facts.get("entries", ()):
            if not isinstance(entry, dict) or not (detail := by_url.get(entry.get("url"))):
                continue
            for label in ("title", "model", "overview"):
                if label not in entry or entry[label] == detail.facts.get(label):
                    continue
                note = (f"{label} 以[产品详情]({detail.source_url})的 {detail.facts.get(label)} 为准。"
                        f"[目录]({record.source_url})记录为 {entry[label]}。")
                result[record.key].append(note)
                result[detail.key].append(note)
        if record.page_type != "product_detail" or not record.facts.get("drivers"):
            continue
        for sku in record.facts["skus"]:
            driver = by_sku.get(sku)
            if driver and record.facts["drivers"] != driver.facts["drivers"]:
                result[driver.key].append(
                    f"{sku} 驱动以[下载页]({driver.source_url})为准，记录为 {_driver_text(driver.facts['drivers'])}。"
                    f"[产品详情]({record.source_url})另载 {_driver_text(record.facts['drivers'])}。"
                )
    return dict(result)


def changed_from_seed(source: dict, record: Record) -> bool:
    """Compare the manually checked structured fields before a crawler fingerprint exists."""
    for item in source.get("seed", []):
        if item.get("model") and item["model"] != record.facts.get("model"):
            return True
        if record.page_type == "product_detail":
            rows = [[s["name"], " ".join(s["value"].split()).replace(" ）", "）")]
                    for s in item.get("specifications", ())]
            if rows != record.facts.get("specifications"):
                return True
        if record.page_type == "driver_entry":
            drivers = [{"system": row["os"], **{k: row[k] for k in ("description", "date", "size", "url")}}
                       for row in item.get("operating_systems", ())]
            if drivers != record.facts["drivers"]:
                return True
    return False


def changeset(before: str, after: str) -> str:
    diff = unified_diff(before.splitlines(), after.splitlines(), n=1, lineterm="")
    detail = ""
    for line in diff:
        if not line.startswith(("+++", "---", "@@")):
            detail += line + "\n"
        if len(detail) > 8000:
            return detail[:8000] + "\n…本条差异已截断，可在资料浏览中查看当前全文。"
    return detail.rstrip()


def asset_key(url: str) -> str:
    """Match only the two official historical hosts by path and query."""
    parsed = urlsplit(url)
    if parsed.hostname in {"www.vastarmor.com", "www.vastarmor.com.cn"}:
        return parsed.path + ("?" + parsed.query if parsed.query else "")
    return url


def seed_hashes(manifest: dict) -> dict[str, str]:
    """Verified originals can be matched across historical hosts by exact path and digest."""
    result = {}
    for item in manifest.get("image_evidence", {}).get("items", []):
        for url in item.get("source_urls", ()):
            result[asset_key(url)] = item["sha256"]
    for item in manifest.get("parameter_attachments", {}).get("items", []):
        result[asset_key(item["source_url"])] = item["sha256"]
    return result
