"""Read-only, revision-consistent views of the manager's portable materials database."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import posixpath
import re
import sqlite3
import time

from vastarmorai_mcp_runtime.paths import checked_path, ordinary_path

from . import official_copies
from .fragment_scope import serving_copy, searchable


APPLICATION_ID = 0x56414D53  # VAMS
FORMAT = 3


def missing_assets_warning(count: int) -> str:
    return f"{count} 个原件本轮未能复查，已失效的原件暂停引用。"


@dataclass(frozen=True, slots=True)
class Head:
    active: int
    previous: int | None
    pending: int | None
    epoch: int
    uuid: str = ""
    operation: int = 0

    @property
    def revision(self) -> str:
        """New on every confirmed cutover or safety change, including A → B → A."""
        return f"{self.uuid}:{self.active}:{self.epoch}"


@dataclass(frozen=True, slots=True)
class Snapshot:
    head: Head
    version: int
    documents: dict[str, str]
    restrictions: dict[str, str]
    warnings: dict[str, str]
    checked_at: dict[str, str] = field(default_factory=dict)
    attempted_at: dict[str, str] = field(default_factory=dict)
    # Only eligible pairs, never part of the five official document collections.
    knowledge: dict[str, dict] = field(default_factory=dict)
    official: dict[str, dict] = field(default_factory=dict)
    official_sources: dict[str, dict] = field(default_factory=dict, repr=False)


def attempt_date(checked: object, last_attempt: object) -> str:
    """A failed visit can advance the attempt date only."""
    dates = []
    for value in (checked, last_attempt):
        if isinstance(value, str):
            try:
                dates.append(datetime.fromisoformat(value).date().isoformat())
            except ValueError:
                continue
    return max(dates, default="")


def checked_file(path: Path) -> Path:
    path = checked_path(path.absolute())
    for suffix in ("-journal", "-shm", "-wal"):
        sidecar = checked_path(path.with_name(path.name + suffix))
        if suffix != "-journal" and sidecar.exists():
            raise ValueError("资料库不能包含 WAL 或共享内存文件")
    return path


def check_format(db: sqlite3.Connection) -> None:
    if (db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or db.execute("PRAGMA user_version").fetchone()[0] != FORMAT
            or db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"):
        raise ValueError("无法识别资料库或资料库版本不兼容")


@contextmanager
def reader(path: Path, *, timeout: float = 2.0) -> Iterator[sqlite3.Connection]:
    uri = ordinary_path(checked_file(path)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        check_format(db)
        yield db


def read_head(db: sqlite3.Connection) -> Head:
    row = db.execute("SELECT active,previous,pending,epoch,uuid,operation FROM publication WHERE id=1").fetchone()
    if row is None:
        raise ValueError("资料库缺少发布记录")
    return Head(*row)


def head(path: Path) -> Head:
    with reader(path, timeout=0.18) as db:
        return read_head(db)


def pair_stamp(item: dict) -> str:
    """Fingerprint the full pair, excluding its own verification field."""
    body = {k: v for k, v in item.items() if k != "stamp"}
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def serving_pair(entry: dict) -> dict:
    """Bind proofs and cached prompt keys to the view after checking the original sealed pair."""
    projected = serving_copy(entry)
    if projected is not entry or "stamp" not in projected:
        projected["stamp"] = pair_stamp(projected)
    return projected


def pair_raw(item: dict) -> str:
    """Canonical text for a manual document in a publication."""
    return _pair_raw(item, serving_pair(item))


def _pair_raw(item: dict, view: dict) -> str:
    rows = ["+++", 'source_kind = "manual"', f'id = "{item["id"]}"', f'digest = "{item["digest"]}"']
    if any("proofs" in part or "factRefs" in part for part in item["fragments"]):
        # Native measurements and visual observations have no body line of their own.
        rows.append(f'projection = "{view["stamp"]}"')
    rows.append("+++")
    for part in view["fragments"]:
        rows.extend(part.get("facts", ()))
    return "\n".join(rows)


def _private_pair(db: sqlite3.Connection, version: int, path: str, encoded: str) -> dict:
    """Verify the same owner, identity and original references in one snapshot."""
    entry = json.loads(encoded)
    owner, digest = entry["id"], entry["digest"]
    if (not re.fullmatch("[0-9a-f]{32}", owner) or not re.fullmatch("[0-9a-f]{64}", digest)
            or path != f"Knowledge/{owner}.md" or entry.get("stamp") != pair_stamp(entry)):
        raise ValueError("录入资料与理解副本的身份不一致")
    digests = [digest, *(asset["digest"] for asset in entry.get("relatedDigests", []))]
    rows = db.execute(
        "SELECT position,url,digest FROM links JOIN assets USING(version,url) "
        "WHERE version=? AND path=? ORDER BY position", (version, path),
    )
    if list(rows) != [(i, f"knowledge:{owner}:{i}", value) for i, value in enumerate(digests)]:
        raise ValueError("录入资料的原件引用与理解副本不一致")
    from . import manual_frames

    manual_frames.check(db, version, path, entry)
    return entry


def _checked_pair(entry: dict, raw: str) -> dict:
    view = serving_pair(entry)
    if raw != _pair_raw(entry, view):
        raise ValueError("录入资料与公开证据不一致")
    return view


def _read_pair(db: sqlite3.Connection, version: int, path: str, raw: str, encoded: str) -> dict:
    return _checked_pair(_private_pair(db, version, path, encoded), raw)


def link_digests(db: sqlite3.Connection, version: int, path: str) -> dict[str, str]:
    return dict(db.execute(
        "SELECT url,digest FROM links JOIN assets USING(version,url) "
        "WHERE version=? AND path=? ORDER BY position", (version, path),
    ))


def _checked_parameters(path: str, raw: str, source: dict, sheets: list) -> tuple[str, str, str] | None:
    """Bind a rehashed workbook independently of unrelated product pictures and introductions."""
    if len(sheets) not in (1, 2):
        return None
    try:
        gaps = source["missingAssets"]
        warning = source.get("warning", "")
        if (not isinstance(gaps, list) or warning != (missing_assets_warning(len(gaps)) if gaps else "")
                or (gaps and len(sheets) != 2) or source.get("listingConflict")
                or source.get("retiredFields") or source.get("reviewBase")
                or source["withdrawn"] != [] or source["missing"] != 0 or source["conflicts"] != []):
            return None
        facts = source["facts"]
        downloads = facts["downloads"]
        pictures = {item["url"] for item in gaps}
        # A URL shared with another download or driver is not exclusively a picture package.
        other = {uri for name, uri in downloads if name != "产品图片"}
        other.update(driver["url"] for driver in facts.get("drivers", ()))
        if any(not isinstance(uri, str) or uri.partition("#")[0] in pictures for uri in other):
            return None
        if len(pictures) != len(gaps) or any(
            not re.fullmatch(r"https://www\.vastarmor\.com(?:\.cn)?/[^?#\s]+\.zip", url)
            or ["产品图片", url] not in downloads or url in source.get("pageAssets", ()) for url in pictures
        ):
            return None
        sku, = facts["skus"]
        checked = source["checkedAt"]
        stamp = datetime.fromisoformat(checked)
        verified = stamp.date().isoformat()
        meta, body = official_copies.page(raw)
        invalid = set(meta.get("invalidated_sections", ()))
        # This receipt binds the original files only. Product evidence checks
        # the requested fields separately, including expired measurements.
        if (not (gaps or invalid) or invalid - {"介绍图片中的已核验知识", "官网首页介绍"}
                or meta.get("revoked_fields")):
            return None
        # Unchanged text can predate a successful recheck. A warning never advances its date.
        written = str(meta["verified_at"])
        if (date.fromisoformat(written).isoformat() != written or written > verified
                or (written != verified and (warning or source.get("verifiedDate") != verified))):
            return None
        official = source["officialText"]
        if (stamp.tzinfo is None or source["identityKey"] != f"product_detail:{sku}"
                or not meta["source_url"] == source["url"] == source["finalUrl"]
                or not official_copies.eligible(meta["source_url"], source)
                or source.get("lastAttemptAt", checked) != checked or source.get("verifiedDate", verified) != verified
                or meta.get("source_status") != "body_verified" or meta.get("transcription_status") != "verified"
                or not isinstance(official, str)
                or not body.startswith(official.strip() + "\n\n## 参数附件核验\n")
                or f"- 产品编号：{sku}" not in official.splitlines()
                or any(f"- [产品图片]({url})" not in official.splitlines() for url in pictures)
                or not re.fullmatch("[0-9a-f]{64}", source["htmlSha256"])
                or not source["htmlSha256"] == source["checkedHtmlSha256"] == sheets[0][3]):
            return None
        url, = (uri for label, uri in downloads if label == "产品参数")
        assets = {uri: (digest, json.loads(data)) for uri, digest, data, _ in sheets}
        digest, current = assets[url]
        archive = f"Products/_assets/parameters/{digest}.xlsx"
        # A restored download may have only its original URL. The caller also
        # checks the exact digest-addressed path printed in the published audit.
        if len(sheets) == 2:
            stored, local = assets[archive]
            if not digest == stored == local["sha256"]:
                return None
        if (not re.fullmatch("[0-9a-f]{64}", digest) or digest != current["sha256"]
                or current["finalUrl"] != url or not current["checkedAt"] == current["hashedAt"] == checked):
            return None
        return warning, url, posixpath.relpath(archive, posixpath.dirname(path))
    except (KeyError, TypeError, ValueError):
        return None


def parameter_receipts(db: sqlite3.Connection, version: int) -> dict[str, tuple[str, str, str]]:
    """Recheck flagged parameter tables using metadata from this revision."""
    receipts = {}
    rows = db.execute(
        "SELECT path,raw,source FROM documents WHERE version=? AND section='Products' AND restriction='' "
        "AND instr(raw,'## 参数附件核验') "
        "AND (json_extract(source,'$.warning') IS NOT NULL OR instr(raw,'invalidated_sections'))", (version,),
    )
    for path, raw, encoded in rows:
        sheets = db.execute(
            "SELECT url,assets.digest,metadata,source_pages.digest FROM links "
            "JOIN assets USING(version,url) JOIN source_pages USING(version,path) "
            "WHERE version=? AND path=? AND url LIKE '%.xlsx' LIMIT 3", (version, path),
        ).fetchall()
        if checked := _checked_parameters(path, raw, json.loads(encoded), sheets):
            receipts[path] = checked
    return receipts


def snapshot_rows[T](rows: Iterable[T]) -> Iterator[T]:
    """Share the interpreter with activity probes during CPU-heavy work after the read transaction."""
    start = time.monotonic()
    for row in rows:
        # A probe reacquires the GIL many times to check peer identities and sockets.
        # Yield between documents without delaying every row or changing process-wide scheduling.
        if time.monotonic() - start >= 0.001:
            time.sleep(0)
            start = time.monotonic()
        yield row


def snapshot(path: Path, version: int | None = None) -> Snapshot:
    """Read metadata and text in one short transaction. Never open a BLOB here."""
    documents, restrictions, warnings, checked_at, attempted_at = {}, {}, {}, {}, {}
    pairs, copies = [], {}
    has_pair = False
    with reader(path) as db:
        current = read_head(db)
        if version is None:
            version = current.active
        if version != current.pending and not db.execute(
            "SELECT 1 FROM versions WHERE id=? AND confirmed=1", (version,),
        ).fetchone():
            raise ValueError("资料版本不再可用")
        rows = db.execute(
            "SELECT path,raw,restriction,json_extract(source,'$.warning'),json_extract(source,'$.verifiedDate'),"
            "json_extract(source,'$.checkedAt'),json_extract(source,'$.lastAttemptAt'),"
            "json_extract(source,'$.albumFingerprint'),json_extract(source,'$.fingerprint'),"
            "section,json_extract(source,'$.sourceKind'),json_extract(source,'$.knowledge'),"
            "json_type(source,'$.understanding')='object' OR json_type(source,'$.reviewedFacts')='array',"
            "CASE WHEN section<>'Knowledge' AND restriction='' THEN source END "
            "FROM documents WHERE version=? ORDER BY path", (version,),
        )
        for (key, raw, restriction, warning, verified_date, checked, last_attempt, roster, visible,
             section, kind, pair, has_reviews, source) in rows:
            if kind == "manual" or section == "Knowledge" or key.startswith("Knowledge/"):
                if kind != "manual" or section != "Knowledge" or not pair:
                    raise ValueError("录入资料来源不一致")
                if not restriction:
                    pairs.append((_private_pair(db, version, key, pair), raw))
                    has_pair = True
                continue
            documents[key] = raw
            if restriction:
                restrictions[key] = restriction
            elif source:
                links = link_digests(db, version, key) if has_reviews else {}
                copies[key] = source, links
            if warning:
                warnings[key] = str(warning)
            elif roster and roster != visible:
                # Format 2 exports can predate explicit warnings for filtered album members.
                warnings[key] = "微信专辑目录不完整，无法确认最新一篇。"
            if verified_date and not restriction:
                checked_at[key] = verified_date
            if attempted := attempt_date(checked, last_attempt):
                attempted_at[key] = attempted
        receipts = parameter_receipts(db, version)
    if not documents and not has_pair:
        raise ValueError("资料库缺少文档")
    # Filtering and rehashing old copies need no database lock.
    knowledge = {}
    for entry, raw in snapshot_rows(pairs):
        view = _checked_pair(entry, raw)
        if searchable(view):
            knowledge[entry["id"]] = view
    official, sources = {}, {}
    for key, (encoded, links) in snapshot_rows(copies.items()):
        record = json.loads(encoded)
        documents[key], copy = official_copies.publication(key, documents[key], record, links)
        if copy:
            official[key] = copy
        # These fields stay private, outside the searchable interpretation and prompt.
        sources[key] = {name: record[name] for name in (
            "identityKey", "identityReview", "wechatIdentity", "url", "finalUrl", "conflicts",
            "reviewedFacts", "retiredFields", "fingerprint", "reviewBase",
        ) if name in record}
        if record.get("reviewedFacts"):
            sources[key]["available"] = official_copies.available(record, links)
        if key in receipts:
            sources[key]["checkedParameters"] = receipts[key]
    return Snapshot(current, version, documents, restrictions, warnings, checked_at, attempted_at, knowledge,
                    official, sources)
