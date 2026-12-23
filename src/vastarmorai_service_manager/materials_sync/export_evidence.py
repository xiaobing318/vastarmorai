"""Restrict seed audit records to evidence reachable from a single exported edition."""

from __future__ import annotations

from collections import Counter
import json
import sqlite3

from vastarmorai_mcp_materials.materials import parse_document

from .comparison import asset_key
from .schema import encode


def _comparison_summary(rows: list[dict], original: dict) -> dict:
    def counts(key: str) -> dict:
        return dict(Counter(item["status"] for row in rows for item in row.get(key, ())))

    files = {r["sha256"] for r in rows if r.get("sha256")}
    # Columns and cells describe whole workbooks. No per-file breakdown was recorded.
    totals = {key: original[key] for key in ("workbook_columns", "worksheet_cells")
              if key in original and len(files) == original.get("unique_attachment_files")}
    return {**totals, "products": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
            "unique_attachment_files": len(files), "comparison_statuses": counts("comparisons"),
            "summary_comparison_statuses": counts("summary_comparisons"),
            "products_with_differences": sum(any(not x["status"].startswith("equivalent")
                                                 for x in r.get("comparisons", ())) for r in rows),
            "products_with_extra_fields": sum(bool(r.get("attachment_only_fields")) for r in rows)}


def _image_counts(images: dict, rows: list[dict]) -> None:
    original = images["items"]
    images["items"] = rows
    refs = [ref for item in rows for ref in item["references"]]
    kinds = Counter(r["kind"] for r in refs)
    saved = [r for r in rows if r.get("document_path")]
    images["counts"] = {
        "unique_downloaded_files": len(rows), "downloaded_urls": len({u for i in rows for u in i["source_urls"]}),
        "downloaded_bytes": sum(i["bytes"] for i in rows),
        "visually_inspected_files": sum(bool(i["inspected"]) for i in rows),
        "visual_statuses": dict(Counter(i["visual_status"] for i in rows)),
        "preserved_repository_files": len(saved), "preserved_repository_bytes": sum(i["bytes"] for i in saved),
    }
    scope = images["scope"]
    if original != rows:
        # Cropping the original batch invalidates its aggregate-only OCR and gallery statistics.
        for key in ("ocr_frames_or_tiles", "excluded_gallery_references", "excluded_gallery_unique_urls"):
            scope.pop(key, None)
    home = {u for i in rows if any(r["kind"] == "homepage_visual" for r in i["references"])
            for u in i["source_urls"]}
    scope.update(product_description_references=kinds["product_description"],
                 product_description_unique_contents=sum(any(r["kind"] == "product_description"
                                                              for r in i["references"]) for i in rows),
                 news_references=kinds["news_illustration"], manual_references=kinds["manual"],
                 extra_homepage_references=kinds["homepage_visual"], extra_homepage_urls=len(home),
                 ocr_unique_contents=sum(any(r["kind"] != "homepage_visual" for r in i["references"]) for i in rows))


class _Scope:
    def __init__(self, copy: sqlite3.Connection, reviewed: dict):
        self.pages = set()
        self.related = set()
        self.kinds = set()
        self.assets = {asset_key(url) for url, in copy.execute("SELECT url FROM assets WHERE url NOT GLOB 'knowledge:*'")}
        self.files = set(copy.execute("SELECT digest,url FROM assets WHERE instr(url,'://')=0 AND url NOT GLOB 'knowledge:*'"))
        for path, raw in copy.execute("SELECT path,raw FROM documents WHERE section<>'Knowledge'"):
            # An older transcription may cite the original page after an official URL move.
            for body in {raw, reviewed.get(path, raw)}:
                doc = parse_document(path, body)
                self.pages.add(asset_key(doc.source_url))
                kind = doc.metadata.get("page_type", "")
                self.kinds.add(kind)
                self.assets.update(map(asset_key, doc.metadata.get("asset_urls", ())))
                if "catalog" not in kind and kind != "product_series":
                    self.related.update(map(asset_key, doc.metadata.get("related_urls", ())))

    def images(self, items: list[dict]) -> list[dict]:
        retained = []
        for row in items:
            refs = [ref for ref in row["references"] if asset_key(ref["page_url"]) in self.pages]
            if not refs:
                continue
            # One image digest can have many URLs across unrelated products.
            # Legacy homepage references have no per-reference image_url.
            urls = {ref["image_url"] for ref in refs if "image_url" in ref}
            if any(ref["kind"] == "homepage_visual" for ref in refs):
                urls.update(row["source_urls"])
            row = {**row, "references": refs, "source_urls": [
                url for url in row["source_urls"] if url in urls or asset_key(url) in self.assets]}
            if (row["sha256"], row.get("document_path")) not in self.files:
                row.pop("document_path", None)
            retained.append(row)
        return retained

    def manifest(self, data: dict, paths: set[str], summary: dict | None) -> None:
        counts = data["counts"]
        for key in ("products", "drivers", "news"):
            data[key] = [row for row in data[key] if row["document_path"] in paths]
            counts[key] = len(data[key])
        wechat = data["wechat"]
        wechat["articles"] = [a for a in wechat["articles"] if a["document_path"] in paths]
        articles = {a["identity"] for a in wechat["articles"]}
        counts["distinct_wechat_articles"] = len(articles)
        for album in wechat["albums"]:
            album["entries"] = [e for e in album["entries"] if e["identity"] in articles]
            album["collected_count"] = size = len(album["entries"])
            album["complete"] = album["complete"] and size == album["expected_count"]
            counts[album["name"].removesuffix("s") + "_memberships"] = size
        wechat["albums"] = [a for a in wechat["albums"] if a["entries"]]
        data["wallpapers"] = [r for r in data["wallpapers"] if asset_key(r["preview"]) in self.assets]
        if "distributor_contacts" not in self.kinds:
            data["dealers"] = []
        if "partner_stores" not in self.kinds:
            data["shops"] = []
        counts.update(wallpapers=len(data["wallpapers"]), dealers=len(data["dealers"]),
                      wallpaper_resources=sum(len(i["downloads"]) for i in data["wallpapers"]),
                      shops=sum(len(i["entries"]) for i in data["shops"]))
        images = data["image_evidence"]
        _image_counts(images, self.images(images["items"]))
        parameters = data["parameter_attachments"]
        kept = []
        products_by_url = {r["source_url"] for r in data["products"]}
        for row in parameters["items"]:
            products = [p for p in row["products"] if p["url"] in products_by_url]
            if products:
                if (row["sha256"], row.get("document_path")) not in self.files:
                    row.pop("document_path", None)
                kept.append({**row, "products": products})
        sizes = {r["sha256"]: r["bytes"] for r in kept}
        parameters.update(items=kept, download_urls=len(kept), unique_files=len(sizes),
                          unique_file_bytes=sum(sizes.values()), summary=summary or {})
        self.assets.update(asset_key(r["source_url"]) for r in kept)
        self.assets.update(asset_key(u) for r in images["items"] for u in r["source_urls"])
        reachable = self.pages | self.assets | self.related
        data["sources"] = [r for r in data["sources"] if asset_key(r["source_url"]) in reachable]

    def references(self, items: list[dict], paths: set[str]) -> list[dict]:
        retained = []
        reachable = self.pages | self.related | self.assets
        for row in items:
            path = row.get("document_path") or row.get("previous_document")
            if path:
                if path in paths:
                    retained.append(row)
            elif "sources" in row:
                sources = self.images(row["sources"])
                if sources:
                    retained.append({**row, "sources": sources})
            elif "references" in row:
                retained.extend(self.images([row]))
            elif asset_key(row["source_url"]) in reachable:
                retained.append(row)
        return retained


def scoped_records(copy: sqlite3.Connection, records: dict[str, str]) -> dict[str, str]:
    """Filter before inserting any bytes into the export, including the seed's reviewed Markdown."""
    identities = dict(copy.execute("SELECT path,identity FROM identities"))
    paths = set(identities)
    if "revokedReviews" in records:
        aliases = {alias for alias, in copy.execute("SELECT alias FROM identities WHERE alias<>''")}
        aliases.update(alias for alias, in copy.execute("SELECT json_extract(source,'$.identityKey') FROM documents")
                       if alias)
        records["revokedReviews"] = encode({
            claim: owner for claim, owner in json.loads(records["revokedReviews"]).items() if owner in aliases
        })
    for name, keys in (("reviewed", paths), ("missing", set(identities.values()))):
        if name in records:
            values = json.loads(records[name])
            if not isinstance(values, dict):
                raise ValueError("资料核验记录格式无效")
            records[name] = encode({k: v for k, v in values.items() if k in keys})
    scope = _Scope(copy, json.loads(records.get("reviewed", "{}")))
    manifest = json.loads(records.get("source-manifest", "{}"))
    products = {r["source_url"] for r in manifest.get("products", ()) if r["document_path"] in paths}
    summary = None
    if "parameter-source-differences" in records:
        differences = json.loads(records["parameter-source-differences"])
        differences["products"] = [r for r in differences["products"] if r["url"] in products]
        summary = _comparison_summary(differences["products"], differences["summary"])
        differences["summary"] = summary
        records["parameter-source-differences"] = encode(differences)
    if manifest:
        scope.manifest(manifest, paths, summary)
        records["source-manifest"] = encode(manifest)
    for key in ("source-conflicts", "manual-downloads"):
        if key in records:
            report = json.loads(records[key])
            if key == "manual-downloads":
                articles = {a["identity"] for a in manifest.get("wechat", {}).get("articles", ())}
                report["items"] = [r for r in report["items"] if r["identity"] in articles]
                report["resources"] = scope.references(report["resources"], paths)
                report["counts"].update(total=len(report["items"]), other_resources=len(report["resources"]),
                                        new_or_changed=sum(i["priority"] == "new_or_changed" for i in report["items"]))
            else:
                report["items"] = scope.references(report["items"], paths)
            records[key] = encode(report)
    return records
