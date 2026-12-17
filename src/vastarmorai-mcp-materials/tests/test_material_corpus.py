from __future__ import annotations

import html
import hashlib
import json
import os
import re
import tomllib
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES, MaterialIndex

from .helpers import make_config

MATERIALS_ROOT = Path(__file__).resolve().parents[2] / "vastarmorai-materials"
REQUIRED_METADATA = {
    "title", "source_url", "section", "page_type", "collected_at", "verified_at", "language",
    "related_urls", "asset_urls", "transcription_status", "last_checked_at", "source_status", "coverage_notes",
}
SOURCE_STATUSES = {"body_verified", "metadata_unchanged", "unavailable", "changed_unverified"}
WECHAT_TEXT_PENDING = "完整文章正文"
WECHAT_IMAGE_PENDING = "正文中图片及其知识"
WECHAT_VIDEO_PENDING = "可获取的原视频或字幕（如文章包含视频）"
WECHAT_PENDING_COMPONENTS = {WECHAT_TEXT_PENDING, WECHAT_IMAGE_PENDING, WECHAT_VIDEO_PENDING}
SKU_PATTERN = re.compile(r"\b(?:AH-[A-Z0-9]+(?:-[A-Z0-9]+)*|VST\d[A-Z0-9]+)\b", re.I)
INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)")
REFERENCE_LINK = re.compile(r"^\s*\[[^\]\n]+\]:\s*(?:<([^>]+)>|(\S+))", re.M)
HTML_LINK = re.compile(r"\b(?:href|src)\s*=\s*['\"]([^'\"]+)['\"]", re.I)


def _read_document(path: Path) -> tuple[dict, str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines and lines[0] == "+++", f"{path}: missing TOML front matter"
    try:
        end = lines.index("+++", 1)
    except ValueError as exc:
        raise AssertionError(f"{path}: unterminated TOML front matter") from exc
    return tomllib.loads("\n".join(lines[1:end])), "\n".join(lines[end + 1:]).strip()


def _assert_http_url(value: object, label: str) -> None:
    assert isinstance(value, str) and value, f"{label}: URL must be a non-empty string"
    parsed = urlsplit(value)
    assert parsed.scheme in {"http", "https"} and parsed.netloc, f"{label}: URL must be absolute"


def _relative_file(value: str) -> Path:
    assert isinstance(value, str) and value, "missing material-relative path"
    assert not Path(value).is_absolute(), f"manifest path must be material-relative: {value}"
    path = (MATERIALS_ROOT / value).resolve()
    assert path.is_relative_to(MATERIALS_ROOT.resolve()), f"path escapes material root: {value}"
    assert path.is_file(), f"missing material file: {value}"
    return path


def _plain(value: str) -> str:
    return re.sub(r"\s+", "", html.unescape(value)).casefold()


def _table_rows(body: str) -> list[list[str]]:
    return [
        [cell.strip().replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        for line in body.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")
    ]


def _document_skus(body: str) -> set[str]:
    # A referenced attachment or comparison must not become this page's identity.
    values = re.findall(r"^\s*[-*]\s*(?:产品编号|产品型号|型号)\s*[：:]\s*(.+)$", body, re.M)
    values += [row[1] for row in _table_rows(body) if len(row) == 2 and row[0] in {"产品编号", "产品型号", "型号"}]
    return {match.upper() for value in values for match in SKU_PATTERN.findall(value)}


def _wechat_identity(url: str) -> str:
    query = parse_qs(urlsplit(html.unescape(url)).query)
    return "|".join(query.get(key, [""])[0] for key in ("__biz", "mid", "idx", "sn"))


@pytest.fixture(scope="module")
def manifest() -> dict:
    manifest = json.loads(_relative_file("_maintenance/source-manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    date.fromisoformat(manifest["checked_at"])
    return manifest


@pytest.fixture(scope="module")
def documents() -> dict[str, tuple[dict, str]]:
    return {
        path.relative_to(MATERIALS_ROOT).as_posix(): _read_document(path)
        for category in CATEGORY_DIRECTORIES.values()
        for path in sorted((MATERIALS_ROOT / category).rglob("*.md"))
    }


def test_material_tree_and_front_matter_are_maintainable(manifest: dict, documents: dict) -> None:
    assert documents, "material corpus is empty"
    assert {metadata["section"] for metadata, _ in documents.values()} == set(CATEGORY_DIRECTORIES)

    articles = {article["document_path"]: article for article in manifest["wechat"]["articles"]}
    identities: dict[tuple, str] = {}
    for relative, (metadata, body) in documents.items():
        missing = REQUIRED_METADATA - metadata.keys()
        assert not missing, f"{relative}: missing metadata {sorted(missing)}"
        article = articles.get(relative, {})
        if article.get("body_status") != "metadata_only" and metadata["transcription_status"] != "unverified":
            assert body, f"{relative}: empty body"
        assert metadata["section"] == relative.split("/")[0], f"{relative}: section does not match path"
        assert metadata["language"] == "zh-CN", f"{relative}: unexpected language"
        checked = date.fromisoformat(metadata["last_checked_at"])
        if "checked_at" in article:
            assert metadata["last_checked_at"] == article["checked_at"], relative
        assert date.fromisoformat(metadata["collected_at"]) <= checked, relative
        if metadata["verified_at"] == "unknown":
            assert metadata["transcription_status"] in {"unverified", "source_only"}, relative
        else:
            assert date.fromisoformat(metadata["verified_at"]) <= checked, relative
        assert metadata["source_status"] in SOURCE_STATUSES, relative
        assert metadata["transcription_status"] in {"not_required", "verified", "unverified", "source_only"}, relative
        assert metadata["coverage_notes"], f"{relative}: missing verification scope"
        if metadata["source_status"] == "body_verified":
            assert metadata["transcription_status"] != "unverified", relative
            assert metadata["verified_at"] == metadata["last_checked_at"], relative
        if metadata["source_status"] in {"changed_unverified", "unavailable"}:
            assert metadata["verified_at"] != metadata["last_checked_at"], f"{relative}: unavailable body marked newly verified"
        _assert_http_url(metadata["source_url"], f"{relative} source_url")
        assert metadata.get("content_source_url") == article.get("content_source_url"), relative
        if "content_source_url" in metadata:
            content_source = metadata["content_source_url"]
            _assert_http_url(content_source, f"{relative} content_source_url")
            assert urlsplit(content_source).scheme == "https", relative
            assert content_source != metadata["source_url"] and content_source in body, relative
            assert metadata["page_type"] == "product_review_entry" and article.get("body_status") == "body_verified", relative
        for key in ("related_urls", "asset_urls"):
            assert isinstance(metadata[key], list), f"{relative}: {key} must be an array"
            for value in metadata[key]:
                assert isinstance(value, str) and value, (relative, key)
                if key == "related_urls" or urlsplit(value).scheme:
                    _assert_http_url(value, f"{relative} {key}")
                else:
                    _assert_local_link(MATERIALS_ROOT / relative, value)
        title, page_type = metadata["title"], metadata["page_type"]
        assert isinstance(title, str) and title.strip(), f"{relative}: empty title"
        assert isinstance(page_type, str) and page_type.strip(), f"{relative}: empty page_type"
        identity = (metadata["source_url"], title.strip(), page_type, tuple(sorted(_document_skus(body))))
        assert identity not in identities, f"duplicate page: {relative} and {identities.get(identity)}"
        identities[identity] = relative


def _assert_local_link(origin: Path, target: str) -> None:
    parsed = urlsplit(html.unescape(target))
    if parsed.scheme or parsed.netloc or not parsed.path:
        return
    lexical_path = Path(os.path.abspath(origin.parent / unquote(parsed.path)))
    path = lexical_path.resolve()
    assert path.is_relative_to(MATERIALS_ROOT.resolve()), f"{origin}: local link escapes corpus: {target}"
    assert path.is_file(), f"{origin}: broken local link: {target}"
    # Windows accepts wrong-case filenames which would break a Linux deployment.
    current = MATERIALS_ROOT
    for part in lexical_path.relative_to(MATERIALS_ROOT.resolve()).parts:
        assert part in {child.name for child in current.iterdir()}, f"{origin}: wrong-case local link: {target}"
        current /= part


def test_all_local_markdown_links_and_attachments_exist() -> None:
    # Include maintenance documents and the root README, which are not indexed.
    for path in MATERIALS_ROOT.rglob("*.md"):
        body = path.read_text(encoding="utf-8-sig")
        body = re.sub(r"(?ms)^ *(\x60{3,}|~{3,}).*?^\s*\1\s*$", "", body)
        body = re.sub(r"(\x60+).*?\1", "", body)
        for pattern in (INLINE_LINK, REFERENCE_LINK):
            for match in pattern.finditer(body):
                _assert_local_link(path, next(value for value in match.groups() if value))
        for match in HTML_LINK.finditer(body):
            _assert_local_link(path, match.group(1))


def test_card_support_scope_does_not_extend_to_model_specific_pages(documents: dict) -> None:
    scoped = {path: metadata for path, (metadata, _) in documents.items() if "applies_to" in metadata}
    for path, metadata in scoped.items():
        assert metadata["applies_to"] == "graphics_cards", path
        assert metadata["page_type"] in {"technical_support_article", "user_manual", "warranty_policy"}, path
    for path in ("TechnicalSupport/07.md", "TechnicalSupport/08.md", "TechnicalSupport/10.md",
                 "TechnicalSupport/DropDriver.md", "UserManual/index.md", "WarrantyPolicy/index.md"):
        assert f"ServiceSupport/{path}" in scoped


def test_service_and_news_sources_keep_their_evidence_boundaries(manifest: dict, documents: dict) -> None:
    conflicts = json.loads(_relative_file("_maintenance/source-conflicts.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in conflicts["items"] if "id" in item}
    form = by_id["rma_upload_size"]
    policy, text = documents[form["document_path"]]
    assert form["source_url"] in policy["related_urls"] and form["source_url"] in text
    assert date.fromisoformat(form["hash_captured_at"]) <= date.fromisoformat(form["last_checked_at"])
    for limit in ("2MB", "10MB"):
        assert limit in text and any(limit in note for note in form["observed"])

    redirect = by_id["news_catalog_redirect"]
    current = redirect["current_url"]
    assert documents[redirect["document_path"]][0]["source_url"] == current != redirect["source_url"]
    assert current in documents["SocialMedia/index.md"][0]["related_urls"]
    for article in manifest["news"]:
        path = article["document_path"]
        metadata, body = documents[path]
        assert metadata["source_url"] == article["source_url"], path
        assert current in metadata["related_urls"], path
        assert f"发布日期：{date.fromisoformat(article['published_at'])}" in body.splitlines(), path


def test_manifest_product_coverage_identity_and_specifications(manifest: dict, documents: dict) -> None:
    products = manifest["products"]
    index = MaterialIndex(make_config(MATERIALS_ROOT).materials)
    product_views = {
        doc.relative_path: doc.content_body or doc.body
        for doc in index._current_snapshot().documents if doc.metadata.get("page_type") == "product_detail"
    }
    assert len(products) == manifest["counts"]["products"]
    paths = {item["document_path"] for item in products}
    assert len(paths) == len(products)
    assert paths == {path for path, (m, _) in documents.items() if m["page_type"] == "product_detail"}
    sources = {item["source_url"]: item for item in manifest["sources"]}
    owners: dict[str, str] = {}
    for product in products:
        path = product["document_path"]
        metadata, body = documents[path]
        assert metadata["source_url"] == product["source_url"], path
        assert metadata["title"] == product["title"], path
        assert metadata["source_status"] == product["source_status"] == "body_verified", path
        source = sources[product["source_url"]]
        assert source["http_status"] == 200 and source["content_status"] == "body_available", path
        assert re.fullmatch(r"[0-9a-f]{64}", product["html_sha256"]), path
        assert product["html_sha256"] == source["sha256"], path
        expected_skus = {value.upper() for value in SKU_PATTERN.findall(product["model"])}
        assert expected_skus and _document_skus(body) == expected_skus, path
        for sku in expected_skus:
            assert sku not in owners, f"SKU {sku} duplicated by {path} and {owners.get(sku)}"
            owners[sku] = path
        table_facts = {
            (_plain(row[0]), _plain(row[1])) for row in _table_rows(product_views[path]) if len(row) == 2
        }
        for field in product["specifications"]:
            assert (_plain(field["name"]), _plain(field["value"])) in table_facts, (path, field)
        for image_url in product["description_image_urls"]:
            assert image_url in metadata["asset_urls"] and image_url in body, (path, image_url)
        for download in product["downloads"]:
            # The dock's empty parameter href resolves back to its own page.
            # It is recorded as a missing attachment, not a downloadable asset.
            if download["url"] != product["source_url"]:
                assert download["url"] in metadata["asset_urls"], (path, download)
            assert download["url"] in body, (path, download)


def test_retained_evidence_files_match_recorded_size_and_hash(manifest: dict) -> None:
    fingerprints: dict[str, tuple[int, str]] = {}
    parameters = manifest["parameter_attachments"]
    assert parameters["status"] == "extracted_and_compared"
    assert len(parameters["items"]) == parameters["download_urls"]
    assert len({item["document_path"] for item in parameters["items"]}) == parameters["unique_files"]
    for group in (parameters, manifest["image_evidence"]):
        for item in group.get("items", []):
            # Unretained large originals keep remote provenance without claiming
            # to be local files. Retained evidence must match its byte-level record.
            relative = item.get("document_path")
            if not relative:
                continue
            path = _relative_file(relative)
            if relative not in fingerprints:
                with path.open("rb") as source:
                    fingerprints[relative] = (path.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest())
            assert fingerprints[relative] == (item["bytes"], item["sha256"]), relative
    parameter_paths = {item["document_path"] for item in parameters["items"]}
    assert sum(fingerprints[path][0] for path in parameter_paths) == parameters["unique_file_bytes"]


def test_driver_versions_remain_associated_with_sku_and_operating_system(manifest: dict, documents: dict) -> None:
    drivers = manifest["drivers"]
    assert len(drivers) == manifest["counts"]["drivers"]
    paths = {item["document_path"] for item in drivers}
    assert len(paths) == len(drivers)
    assert paths == {path for path, (m, _) in documents.items() if m["page_type"] == "driver_entry"}
    product_skus = {value.upper() for item in manifest["products"] for value in SKU_PATTERN.findall(item["model"])}
    driver_skus: set[str] = set()
    for driver in drivers:
        path = driver["document_path"]
        metadata, body = documents[path]
        expected_skus = {value.upper() for value in SKU_PATTERN.findall(driver["model"])}
        assert expected_skus and _document_skus(body) == expected_skus, path
        assert expected_skus <= product_skus, f"{path}: driver has no corresponding official product"
        assert not expected_skus & driver_skus, f"{path}: duplicate driver SKU"
        driver_skus.update(expected_skus)
        assert metadata["source_url"] == driver["source_url"], path
        rows = [row for row in _table_rows(body) if len(row) == 5 and row[0] not in {"操作系统", "---"}]
        records = driver["operating_systems"]
        assert len(rows) == len(records) == len(driver["downloads"]), path
        assert len({row[0] for row in rows}) == len(rows), f"{path}: duplicate operating system"
        for row, record, download in zip(rows, records, driver["downloads"], strict=True):
            assert row[:4] == [record["os"], record["date"], record["description"], record["size"]], (path, row)
            assert row[0] == download["os"] and record["url"] == download["url"], (path, row)
            links = [match.group(1) or match.group(2) for match in INLINE_LINK.finditer(row[4])]
            assert links == [download["url"]], (path, row)
        # Compare original website fields, not only the prepared per-OS records.
        # Copying a wrong prepared mapping into Markdown must not pass this check.
        fields = {field["name"]: field for field in driver["fields"]}
        assert {sku.upper() for sku in SKU_PATTERN.findall(fields["型号"]["value"])} == expected_skus, path
        assert [row[1] for row in rows] == fields["更新时间"]["value"].split("/"), path
        assert [row[3] for row in rows] == fields["文件大小"]["value"].split("/"), path
        assert _plain(" ".join(row[2] for row in rows)) == _plain(fields["软件描述"]["value"]), path


def _assert_wechat_capture(article: dict, metadata: dict, body: str, pending: dict | None) -> None:
    path = article["document_path"]
    verified = article["body_status"] == "body_verified"
    assert metadata["source_status"] == article["source_status"], path
    assert verified == (metadata["source_status"] == "body_verified"), path

    albums = {membership["album_name"] for membership in article.get("memberships", [])}
    if article["body_status"] == "metadata_only":
        page_type = metadata["page_type"]
        assert (
            (page_type == "product_video_entry" and "videos" in albums)
            or (page_type == "technical_support_article" and "technical" in albums)
            or (page_type == "product_review_entry" and {"reviews", "videos"} <= albums)
        ), f"{path}: metadata-only status is reserved for video articles"
        assert pending is None, f"{path}: metadata-only video must not remain in manual downloads"
        assert metadata["transcription_status"] == "source_only", path
        assert metadata["source_status"] == "metadata_unchanged", path
        assert metadata["image_transcription_status"] == "not_required", path
        assert metadata["source_url"] == article["source_url"], path
        date_line = re.search(r"^\s*[-*]\s+发布日期\s*[：:]\s*(\d{4}-\d{2}-\d{2})\b", body, re.M)
        published_date = metadata.get("published_date") or (date_line and date_line.group(1))
        assert published_date and str(published_date) in {
            entry["published_date"] for entry in article["memberships"]
        }, f"{path}: release date does not match the official album metadata"
        return

    missing = set()
    if pending is not None:
        assert pending["checked_at"] == metadata["last_checked_at"], f"{path}: outdated manual download entry"
        assert isinstance(pending["failure_reason"], str) and pending["failure_reason"].strip(), path
        assert _wechat_identity(pending["source_url"]) == article["identity"], path
        components = pending["missing"]
        assert isinstance(components, list) and components, f"{path}: manual download entry has no missing content"
        assert all(isinstance(component, str) and component in WECHAT_PENDING_COMPONENTS for component in components), path
        missing = set(components)
        assert len(missing) == len(components), f"{path}: duplicate missing component"

    if verified:
        assert any(line.strip() and not line.lstrip().startswith("#") for line in body.splitlines()), (
            f"{path}: verified body lacks content"
        )
        assert metadata["transcription_status"] in {"verified", "not_required"}, path
        if metadata.get("wechat_page_type") == "publisher_share":
            assert article.get("wechat_page_type") == "publisher_share", path
            assert metadata.get("content_source_url") and metadata["content_source_url"] in body, path
            assert WECHAT_TEXT_PENDING not in missing, f"{path}: share card has no separate WeChat body"
        elif metadata.get("content_source_url"):
            assert WECHAT_TEXT_PENDING in missing, f"{path}: external publisher does not verify the WeChat version"
        image_status = metadata.get("image_transcription_status")
        if image_status is not None:
            assert image_status in {"verified", "partial", "unverified", "not_required", "no_knowledge"}, path
            assert (WECHAT_IMAGE_PENDING in missing) == (image_status in {"partial", "unverified"}), (
                f"{path}: image coverage does not match manual downloads"
            )
        return

    assert metadata["transcription_status"] == "unverified", path
    assert pending is not None, f"{path}: inaccessible body missing from manual download list"
    previous_dates = {previous["verified_at"] for previous in pending["previous"]}
    if previous_dates:
        assert metadata["verified_at"] in previous_dates, f"{path}: unchecked verification date refreshed"
    else:
        assert metadata["verified_at"] == "unknown", f"{path}: new inaccessible body claims prior verification"
    if pending["priority"] == "new_or_changed":
        assert metadata["source_status"] == "changed_unverified", path


def test_wechat_membership_and_capture_are_explicit(manifest: dict, documents: dict) -> None:
    wechat = manifest["wechat"]
    articles = {item["identity"]: item for item in wechat["articles"]}
    assert len(articles) == len(wechat["articles"]) == manifest["counts"]["distinct_wechat_articles"]
    article_paths = {item["document_path"] for item in articles.values()}
    assert len(article_paths) == len(articles)
    assert article_paths == {
        path for path, (metadata, _) in documents.items()
        if urlsplit(metadata["source_url"]).hostname == "mp.weixin.qq.com"
        and urlsplit(metadata["source_url"]).path == "/s"
    }
    member_pairs: set[tuple[str, str]] = set()
    count_keys = {"reviews": "review_memberships", "videos": "video_memberships", "technical": "technical_memberships"}
    for album in wechat["albums"]:
        entries = album["entries"]
        assert album["complete"] is True
        assert len(entries) == album["collected_count"] == album["expected_count"], album["name"]
        assert len(entries) == manifest["counts"][count_keys[album["name"]]], album["name"]
        assert len({entry["identity"] for entry in entries}) == len(entries), album["name"]
        for entry in entries:
            assert entry["identity"] == _wechat_identity(entry["source_url"])
            article = articles[entry["identity"]]
            matches = [item for item in article["memberships"] if item["album_name"] == album["name"]]
            assert len(matches) == 1, entry
            assert matches[0]["title"] == entry["title"] and matches[0]["published_date"] == entry["published_date"], entry
            member_pairs.add((album["name"], entry["identity"]))
    assert member_pairs == {
        (membership["album_name"], identity)
        for identity, article in articles.items() for membership in article["memberships"]
    }
    pending = json.loads(_relative_file("_maintenance/manual-downloads.json").read_text(encoding="utf-8"))
    assert pending["checked_at"] == manifest["checked_at"]
    pending_bodies = {item["identity"]: item for item in pending["items"]}
    assert len(pending_bodies) == len(pending["items"]), "duplicate manual-download identity"
    assert pending_bodies.keys() <= articles.keys(), "manual download entry has no matching WeChat article"
    assert pending["counts"]["total"] == len(pending_bodies)
    assert pending["counts"]["new_or_changed"] == sum(item["priority"] == "new_or_changed" for item in pending_bodies.values())
    assert pending["counts"]["other_resources"] == len(pending["resources"])
    for identity, article in articles.items():
        path = article["document_path"]
        metadata, body = documents[path]
        assert metadata["title"] == article["title"], path
        assert identity == _wechat_identity(metadata["source_url"]) == _wechat_identity(article["source_url"]), path
        _assert_wechat_capture(article, metadata, body, pending_bodies.get(identity))


@pytest.mark.parametrize(
    ("image_status", "missing", "pending_checked_at", "error"),
    [
        ("partial", [WECHAT_TEXT_PENDING, WECHAT_IMAGE_PENDING, WECHAT_VIDEO_PENDING], "2026-11-19", None),
        ("verified", [WECHAT_VIDEO_PENDING], "2026-11-19", None),
        ("not_required", [], "2026-11-19", None),
        ("unverified", [], "2026-11-19", "image coverage"),
        ("verified", [WECHAT_IMAGE_PENDING], "2026-11-19", "image coverage"),
        ("partial", [WECHAT_IMAGE_PENDING], "2026-11-16", "outdated manual download"),
    ],
)
def test_wechat_video_with_written_content_keeps_only_unfilled_components_pending(
    image_status: str, missing: list[str], pending_checked_at: str, error: str | None,
) -> None:
    url = "https://mp.weixin.qq.com/s?__biz=example&mid=1&idx=1&sn=example"
    article = {"document_path": "example.md", "identity": _wechat_identity(url), "memberships": [{"album_name": "videos"}],
               "body_status": "body_verified", "source_status": "body_verified"}
    metadata = {"page_type": "product_video_entry", "source_status": "body_verified", "transcription_status": "verified",
                "image_transcription_status": image_status, "last_checked_at": "2026-11-19"}
    pending = {"checked_at": pending_checked_at, "failure_reason": "正文还有未覆盖部分",
               "source_url": url, "missing": missing} if missing else None

    if error is None:
        _assert_wechat_capture(article, metadata, "# 示例\n\n已核验并收录的内容。", pending)
    else:
        with pytest.raises(AssertionError, match=error):
            _assert_wechat_capture(article, metadata, "# 示例\n\n已核验并收录的内容。", pending)


@pytest.mark.parametrize(("album", "pending", "error"), [
    ("videos", None, None),
    ("videos", {}, "must not remain"),
    ("reviews", None, "reserved for video articles"),
])
def test_video_metadata_only_capture_does_not_require_body(
    album: str, pending: dict | None, error: str | None,
) -> None:
    url = "https://mp.weixin.qq.com/s?__biz=example&mid=1&idx=1&sn=example"
    article = {
        "document_path": "SocialMedia/ProductVideos/001.md", "body_status": "metadata_only",
        "source_status": "metadata_unchanged", "source_url": url,
        "memberships": [{"album_name": album, "published_date": "2024-02-04"}],
    }
    metadata = {
        "page_type": "product_video_entry", "source_status": "metadata_unchanged", "source_url": url,
        "transcription_status": "source_only", "image_transcription_status": "not_required",
        "published_date": "2024-02-04",
    }
    if error:
        with pytest.raises(AssertionError, match=error):
            _assert_wechat_capture(article, metadata, "", pending)
    else:
        _assert_wechat_capture(article, metadata, "", pending)


def test_other_source_groups_match_manifest(manifest: dict, documents: dict) -> None:
    page_types = Counter(metadata["page_type"] for metadata, _ in documents.values())
    news_sources = {metadata["source_url"] for metadata, _ in documents.values() if metadata["page_type"] == "news_article"}
    assert len(manifest["news"]) == manifest["counts"]["news"] == page_types["news_article"]
    assert news_sources == {entry["source_url"] for entry in manifest["news"]}
    wallpapers = [document for document in documents.values() if document[0]["page_type"] == "wallpaper"]
    assert len(wallpapers) == len(manifest["wallpapers"]) == manifest["counts"]["wallpapers"]
    assert sum(len(item["downloads"]) for item in manifest["wallpapers"]) == manifest["counts"]["wallpaper_resources"]
    for item in manifest["wallpapers"]:
        matches = [document for document in wallpapers if item["preview"] in document[0]["asset_urls"]]
        assert len(matches) == 1, item["title"]
        metadata, body = matches[0]
        for download in item["downloads"]:
            assert download["url"] in metadata["asset_urls"] and download["url"] in body, item["title"]
            assert _plain(download["resolution"].replace("*", "×")) in _plain(body), item["title"]
