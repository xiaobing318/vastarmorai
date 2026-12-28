"""Validate portable history and selected-version exports on a running private DEB."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import tomllib
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.materials_sync import ownership, portable, repository

API = API_PATH + "/materials-sync"


def status(client: httpx.Client) -> dict:
    result = client.get(API + "/status").raise_for_status().json()
    assert result["available"] and result["documentCount"] and result["assetCount"]
    return result


def catalog(client: httpx.Client) -> dict:
    current = status(client)
    result = client.get(API + "/versions").raise_for_status().json()
    for field in ("version", "versionName", "latestVersion", "latestVersionName", "revision"):
        assert current[field] == result[field]
    items = result["items"]
    order = [(datetime.fromisoformat(row["createdAt"]), row["version"]) for row in items]
    assert order == sorted(order, reverse=True)
    names = {row["version"]: row["versionName"] for row in items}
    assert len(names) == len(items)
    for created, version in order:
        assert names[version] == created.astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d-%H-%M-%S")
    assert items[0]["version"] == result["latestVersion"]
    assert names[current["version"]] == current["versionName"]
    assert names[current["latestVersion"]] == current["latestVersionName"]
    return result


def download(client: httpx.Client, target: Path, revision: str, *,
             version: int | None = None, asset: str | None = None) -> str:
    body = {"revision": revision}
    if version is not None:
        body["version"] = version
    if asset:
        assert version is not None
        body["sha256"] = asset
    request = client.post(API + ("/asset" if asset else "/export"), json=body)
    assert request.status_code == 202, request.text
    task = request.json()["taskId"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        ticket = client.get(API + "/tickets/" + task).raise_for_status().json()
        if ticket["status"] == "ready":
            break
        assert ticket["status"] == "pending", ticket["status"]
        time.sleep(0.2)
    else:
        raise TimeoutError("Waiting for materials download")
    path = ticket["url"]
    if not path.startswith(API + "/"):
        raise ValueError("Unexpected download origin")
    with (client.stream("GET", path) as response,
          open(target, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as file):
        response.raise_for_status()
        assert ticket["filename"] in response.headers["content-disposition"]
        for chunk in response.iter_bytes():
            file.write(chunk)
    assert client.get(path).status_code in (403, 404, 410)
    if asset:
        with target.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == asset
    return ticket["filename"]


def _selection_rows(client: httpx.Client, scope: dict, **filters: str) -> list[tuple[str, str]]:
    """Read a pinned revision, including the empty first page."""
    page, size, paths = 1, 100, []
    while True:
        params = {**scope, **filters, "page": page, "pageSize": size}
        result = client.get(API + "/documents", params=params).raise_for_status().json()
        assert all(result[key] == value for key, value in scope.items())
        if page == 1:
            total = result["total"]
            assert type(total) is int and total >= 0
        assert result["total"] == total and result["page"] == page and result["pageSize"] == size
        assert len(result["items"]) == min(size, total - len(paths))
        paths.extend((row["path"], row["section"]) for row in result["items"])
        if len(paths) == total:
            return paths
        page += 1


def _verify_product_search(client: httpx.Client, scope: dict, products: dict[str, tuple[str, str]], path: str) -> None:
    """Derive the expected results from archived titles and visible bodies, without the private headers."""
    # The attachment sample can be a title-only page. Pick search witnesses independently.
    preferred = dict.fromkeys((path, *products))
    queries = [(path, products[path][0][:512].strip())]
    for key in preferred:
        title, body = products[key]
        term = title[:512].strip()
        if term and term.encode().lower() not in body.encode().lower():
            queries[0] = key, term
            break
    for key in preferred:
        title, body = products[key]
        lines = (line.strip()[:512].strip() for line in body.splitlines())
        term = next((s for s in lines if s and not s.startswith("#")
                     and s.encode().lower() not in title.encode().lower()), None)
        if term:
            queries.append((key, term))
            break

    section = [(key, "Products") for key in products]
    assert _selection_rows(client, scope, section="Products") == section
    for witness, query in queries:
        # SQLite lower() folds ASCII. UTF-8 bytes leave all other characters intact.
        needle = query.encode().lower()
        expected = [(key, "Products") for key, fields in products.items()
                    if any(needle in text.encode().lower() for text in fields)]
        assert (witness, "Products") in expected
        assert _selection_rows(client, scope, section="Products", q=query) == expected
    assert _selection_rows(client, scope, section="Products", q=uuid4().hex) == []


def _verify_selection(client: httpx.Client, folder: Path, db: Path, revision: str, item: dict) -> None:
    from vastarmorai_mcp_materials.documents import split_front_matter

    version = item["version"]
    scope = {"version": version, "revision": revision}
    with database.reader(db) as connection:
        rows = connection.execute(
            "SELECT path,section FROM documents WHERE version=? ORDER BY path", (version,),
        ).fetchall()
        archive = connection.execute(
            "SELECT d.path,d.title,d.raw,d.url,"
            "(SELECT a.digest FROM links l JOIN assets a USING(version,url) "
            "WHERE l.version=d.version AND l.path=d.path ORDER BY l.position LIMIT 1) "
            "FROM documents d WHERE d.version=? AND d.section='Products' ORDER BY d.path", (version,),
        )
        products = {}
        sample = None
        for path, title, raw, url, digest in archive:
            header, body = split_front_matter(raw)
            products[path] = title.strip(), body.strip()
            if sample is None and title.strip() and url and digest:
                if tomllib.loads(header or "").get("page_type") == "product_detail":
                    sample = path, url, digest
    assert sample is not None, f"未在 {item['versionName']} 找到包含附件的产品详情页"

    # The public snapshot excludes unsearchable pairs. The admin list includes every submitted original.
    official = [row for row in rows if row[1] != "Knowledge"]
    manual = [row for row in rows if row[1] == "Knowledge"]
    assert len(rows) == item["documentCount"] and len(manual) == item["sections"].get("Knowledge", 0)
    assert _selection_rows(client, scope) == rows
    assert _selection_rows(client, scope, origin="official") == official
    assert _selection_rows(client, scope, origin="manual") == manual
    assert {key for key, _ in official} == set(database.snapshot(db, version).documents)

    path, url, digest = sample
    _verify_product_search(client, scope, products, path)
    params = {**scope, "path": path}
    detail = client.get(API + "/document", params=params).raise_for_status().json()
    assert all(detail[field] == value for field, value in params.items())
    assert detail["metadata"]["page_type"] == "product_detail" and detail["sourceUrl"] == url
    assert detail["body"] == products[path][1] and digest in {a["sha256"] for a in detail["assets"]}
    with TemporaryDirectory(dir=folder) as staging:
        download(client, Path(staging) / "original", **scope, asset=digest)


def _switch(client: httpx.Client, target: int) -> None:
    current = status(client)
    body = {"version": current["version"], "targetVersion": target, "revision": current["revision"]}
    response = client.post(API + "/rollback", json=body)
    assert response.status_code == 202, response.text
    task_id = response.json()["taskId"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        task = client.get(API + "/report", params={"id": task_id}).raise_for_status().json()
        if task["status"] != "running" and not status(client)["running"]:
            break
        time.sleep(0.2)
    else:
        raise TimeoutError("Waiting for version switch")
    assert task["status"] == "success", task
    after = status(client)
    assert after["version"] == target and after["latestVersion"] == current["latestVersion"]
    assert after["revision"] != current["revision"]
    stale = {"version": target, "revision": current["revision"]}
    assert client.get(API + "/documents", params=stale).status_code == 409
    assert client.post(API + "/export", json=stale).status_code == 409
    assert client.post(API + "/rollback", json=body).status_code == 409


def verify_admin(client: httpx.Client, folder: Path, db: Path) -> dict:
    before = catalog(client)
    print("资料版本", [row["versionName"] for row in before["items"]], flush=True)
    settings = API + "/settings"
    current = client.get(settings).raise_for_status().json()
    config = current["settings"]
    assert not config["enabled"] and config["dailyAt"] == "03:00"
    assert config["maxVersions"] == 3 and config["idleSeconds"] == 30
    edited = {"revision": current["revision"],
              "settings": {**config, "dailyAt": "05:27", "maxVersions": 1, "idleSeconds": 5}}
    saved = client.put(settings, json=edited).raise_for_status().json()
    assert saved["settings"] == edited["settings"] and client.put(settings, json=edited).status_code == 409
    assert catalog(client) == before
    client.put(settings, json={"settings": config, "revision": saved["revision"]}).raise_for_status()
    for item in before["items"]:
        _verify_selection(client, folder, db, before["revision"], item)
    assert catalog(client) == before
    if len(before["items"]) > 1:
        oldest = next(row for row in reversed(before["items"]) if row["version"] != before["version"])
        _switch(client, oldest["version"])
        assert status(client)["versionName"] == oldest["versionName"]
        _switch(client, before["version"])
        assert catalog(client)["items"] == before["items"]
        print(f"已切换至 {oldest['versionName']} 并恢复 {before['versionName']}，过期请求均已拒绝", flush=True)
    return status(client)


def _verify_audit_subset(notes: dict, copied: dict, paths: set[str]) -> None:
    """Compare independent evidence and aggregate invariants against the running source."""
    source = notes.pop("source-manifest")
    manifest = copied.pop("source-manifest")
    assert manifest["scope"] == source["scope"]
    for section in ("products", "drivers", "news"):
        rows = [r for r in source[section] if r["document_path"] in paths]
        assert manifest[section] == rows and manifest["counts"][section] == len(rows)
    articles = [r for r in source["wechat"]["articles"] if r["document_path"] in paths]
    assert manifest["wechat"]["articles"] == articles
    assert manifest["counts"]["distinct_wechat_articles"] == len(articles)
    pages = {item["source_url"] for item in manifest["products"]}
    assert all(item in source["sources"] for item in manifest["sources"])
    original = {r["sha256"]: r for r in source["image_evidence"]["items"]}
    images = manifest["image_evidence"]
    assert images["counts"]["unique_downloaded_files"] == len(images["items"])
    assert images["counts"]["downloaded_bytes"] == sum(row["bytes"] for row in images["items"])
    for row in images["items"]:
        evidence = original[row["sha256"]]
        assert row["verified_text"] == evidence["verified_text"]
        assert row["references"] and all(ref in evidence["references"] for ref in row["references"])
        assert set(row["source_urls"]) <= set(evidence["source_urls"])
    differences = copied.pop("parameter-source-differences")
    source_differences = notes.pop("parameter-source-differences")
    assert differences["products"] == [row for row in source_differences["products"] if row["url"] in pages]
    assert differences["summary"]["products"] == len(differences["products"])
    attachments = manifest["parameter_attachments"]
    assert attachments["summary"] == differences["summary"]
    assert attachments["unique_files"] == len({a["sha256"] for a in attachments["items"]})
    for item in attachments["items"]:
        assert item["products"] and all(p["url"] in pages for p in item["products"])
    for name in ("manual-downloads", "source-conflicts"):
        previous, current = notes.pop(name), copied.pop(name)
        assert len(current["items"]) <= len(previous["items"])
        for item in current["items"] + current.get("resources", []):
            if path := item.get("document_path") or item.get("previous_document"):
                assert path in paths
        if name == "manual-downloads":
            assert current["counts"]["other_resources"] == len(current["resources"])
            assert current["counts"]["total"] == len(current["items"])


def validate_export(source: Path, target: Path, selected: int | None = None) -> None:
    """Read every original and match links, evidence, tasks and all selected revisions."""
    from vastarmorai_service_manager.materials_sync import (
        export_history, export_projection, knowledge_retained, knowledge_transfer, veto,
    )

    transfer = portable.inspect_file(target)
    assert transfer.complete == (selected is None)
    with database.reader(source) as src, database.reader(target) as dst:
        live, copy = database.read_head(src), database.read_head(dst)
        assert copy.uuid and live.uuid != copy.uuid and copy.epoch == live.epoch
        assert copy.active == (selected or live.active)
        assert copy.previous == (live.previous if selected is None else None)
        assert copy.pending is None and copy.operation == 0
        assert dst.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
        assert not dst.execute("SELECT 1 FROM sqlite_schema WHERE name='vectors'").fetchone()
        ids = [row[0] for row in src.execute("SELECT id FROM versions WHERE confirmed=1 ORDER BY id")]
        expected = ids if selected is None else [selected]
        assert transfer.versions == tuple(expected) and transfer.active == copy.active
        assert [row[0] for row in dst.execute("SELECT id FROM versions ORDER BY id")] == expected
        stamps = {}
        for version in expected:
            original = database.snapshot(source, version)
            restored = database.snapshot(target, version)
            assert restored.head == copy and restored.version == version
            assert original.restrictions == restored.restrictions
            assert original.documents.keys() == restored.documents.keys()
            for path in original.documents.keys() - original.restrictions.keys():
                assert restored.documents[path] == original.documents[path]
            assert (original.checked_at, original.attempted_at, original.warnings) == (
                restored.checked_at, restored.attempted_at, restored.warnings)
            assert original.knowledge.keys() == restored.knowledge.keys()
            for left, right in ((original.knowledge, restored.knowledge), (original.official, restored.official)):
                for key in left.keys() | right.keys():
                    export_projection._check(left.get(key, {}), right.get(key, {}))
            for connection in (src, dst):
                repository._check_version(connection, version)
            editions = "SELECT id,created,confirmed FROM versions WHERE id=?"
            assert src.execute(editions, (version,)).fetchone() == dst.execute(editions, (version,)).fetchone()
            documents = "SELECT * FROM documents WHERE version=? ORDER BY path"
            for row, projected in zip(src.execute(documents, (version,)), dst.execute(documents, (version,)), strict=True):
                assert projected == export_projection.document(src, row, stamps)
            for table in ("assets", "links", "identities", "source_pages", "manual_frames"):
                query = f"SELECT * FROM {table} WHERE version=?"
                assert sorted(src.execute(query, (version,))) == sorted(dst.execute(query, (version,))), table
        # Check a positive export contract independently of the production allowlist.
        transferable = {"source-manifest", "source-conflicts", "manual-downloads", "parameter-source-differences",
                        "reviewed", "missing", "columnOrigins", "withdrawn", knowledge_transfer.RECORD,
                        knowledge_retained.RECORD}
        notes = {k: json.loads(v) for k, v in src.execute("SELECT name,content FROM maintenance") if k in transferable}
        extracted = {k: json.loads(v) for k, v in dst.execute("SELECT name,content FROM maintenance")}
        assert extracted.keys() <= transferable | {veto.RECORD, "revokedReviews"}
        expected_denials = veto.project(src, selected)
        veto.validate(dst, portable=True)
        assert extracted.pop(veto.RECORD, {}) == expected_denials
        revoked = {value for kind, _, value in expected_denials.values() if kind == "revoke"}
        assert extracted.pop("revokedReviews", {}).keys() == revoked
        issued_stamps = {r[0] for r in dst.execute(
            "SELECT json_extract(source,'$.knowledge.stamp') FROM documents WHERE section='Knowledge'")}
        inherited = notes.pop(knowledge_transfer.RECORD, {})
        dispositions = extracted.pop(knowledge_transfer.RECORD, {})
        assert dispositions.keys() <= issued_stamps and set(dispositions.values()) <= {"waiting", "retained"}
        for k in inherited.keys() & stamps.keys():
            assert dispositions[stamps[k][1]] in (inherited[k], "waiting")
        safety = extracted.pop(knowledge_retained.RECORD, {})
        known = knowledge_retained.scope(dst, json.dumps(notes.pop(knowledge_retained.RECORD, {})))
        assert safety.keys() <= known.keys()
        assert all(group.items() <= safety.get(key, {}).items() for key, group in known.items())
        assert all(group == knowledge_retained._checked(group) for group in safety.values())
        assert notes.keys() == extracted.keys()
        if selected is not None:
            ids = dict(src.execute("SELECT path,identity FROM identities WHERE version=?", (selected,)))
            for name, reachable in (("reviewed", ids.keys()), ("missing", set(ids.values()))):
                if name in notes:
                    notes[name] = {k: v for k, v in notes[name].items() if k in reachable}
            if "source-manifest" in notes:
                _verify_audit_subset(notes, extracted, set(ids))
        assert extracted == notes
        export_history.validate(dst)
        tasks = src.execute(
            "SELECT * FROM tasks WHERE finished IS NOT NULL AND status!='running' ORDER BY rowid"
        ).fetchall() if selected is None else []
        exported = dst.execute("SELECT * FROM tasks ORDER BY rowid").fetchall()
        assert {t[0] for t in tasks}.isdisjoint(t[0] for t in exported)
        for original_task, copied_task in zip(tasks, exported, strict=True):
            assert original_task[1:5] == copied_task[1:5]
            assert copied_task[5] == "{}"
            assert export_history.summary(json.loads(original_task[6])) == json.loads(copied_task[6])
        referenced = {row[0] for row in dst.execute(
            "SELECT digest FROM assets UNION SELECT digest FROM source_pages UNION SELECT digest FROM manual_frames")}
        for digest, data in dst.execute("SELECT sha256,data FROM blobs"):
            assert hashlib.sha256(data).hexdigest() == digest
            referenced.remove(digest)
        assert not referenced
    print(f"已验证导出文件，含 {len(expected)} 个版本，共 {target.stat().st_size} 字节", flush=True)


def _imported_head(before: database.Head, after: database.Head) -> None:
    if (before.uuid == after.uuid or before.revision == after.revision
            or after != replace(before, uuid=after.uuid, epoch=before.epoch + 1)):
        raise ValueError("迁入后资料库标识、修订号或生效版本不符")


def imported_snapshot(source: Path, target: Path) -> database.Snapshot:
    """Only the destination's revision can be used for subsequent MCP and admin operations."""
    original = database.snapshot(source)
    current = database.snapshot(target)
    _imported_head(original.head, current.head)
    if current != replace(original, head=current.head):
        raise ValueError("迁入后生效版本的资料与原件不符")
    return current


def validate_import(source: Path, target: Path, transfer: portable.Transfer) -> None:
    """Verify the entire localized database before the first reader or background job starts."""
    from tests.validation_report import digest_file

    marker = ownership.registration(target) or {}
    if (target.samefile(source) or not ownership.registered(target, marker)
            or marker.get("owned") is not False or digest_file(source) != transfer.sha256):
        raise ValueError("迁入后原件或新资料库登记不符")
    with database.reader(source) as src, database.reader(target) as dst:
        original, local = database.read_head(src), database.read_head(dst)
        _imported_head(original, local)
        if (original.uuid != transfer.uuid or marker.get("uuid") != local.uuid
                or dst.execute("SELECT 1 FROM transfer_manifest").fetchone()
                or dst.execute("SELECT 1 FROM review_operations").fetchone()):
            raise ValueError("迁入后的资料库身份或本机操作记录不符")
        # Full validation recomputes each edition seal, including all ordered links, source
        # pages and manual frames. It also hashes original bytes one blob at a time.
        repository._validate(dst, full=True)
        for query in (
            "SELECT * FROM versions ORDER BY id",
            "SELECT * FROM sqlite_sequence ORDER BY name",
            "SELECT * FROM tasks ORDER BY id",
            "SELECT * FROM maintenance ORDER BY name",
            "SELECT sha256 FROM blobs ORDER BY sha256",
        ):
            if src.execute(query).fetchall() != dst.execute(query).fetchall():
                raise ValueError("迁入后历史版本、审核限制、任务或原件不一致")


def save_snapshot(client: httpx.Client, source: Path, target: Path, *, selected: int | None = None) -> None:
    with TemporaryDirectory(dir=target.parent) as staging:
        snapshot = Path(staging) / "materials.sqlite3"
        library = catalog(client)
        name = download(client, snapshot, library["revision"], version=selected)
        if selected is None:
            assert name == f"materials-all-{library['latestVersionName']}.sqlite3"
        else:
            edition = next(row for row in library["items"] if row["version"] == selected)
            assert name == f"materials-{edition['versionName']}.sqlite3"
        validate_export(source, snapshot, selected)
        os.link(snapshot, target)
        print("Saved verified single-file export", target, flush=True)
