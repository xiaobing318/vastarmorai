"""Negative decisions, scoped to published originals and independent of private proposals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
import json
import re
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_mcp_materials.fragment_scope import location

from . import catalog, knowledge_decisions, knowledge_retained, reading_conflicts, reviews_cache
from .schema import encode, writer


RECORD = "reviewDenials"
_MANUAL = {"manual", "position", "manualReading"}
_OFFICIAL = {"reject", "revoke", "officialReading"}
_IMAGES = {"image", "preview"}
_DIGEST = re.compile("[0-9a-f]{64}")
_INVALID = "资料否决记录与原件或审核范围不匹配"
REVIEW_RESTRICTION = "所引用的官网原件核验结果已被拒绝或撤销"


def _add(records, kind, anchor, value):
    row = [kind, anchor, value]
    records[proof.digest(row)] = row


def _checked(records):
    if not isinstance(records, dict):
        raise ValueError(_INVALID)
    for key, row in records.items():
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or row[0] not in _MANUAL | _OFFICIAL | _IMAGES or proof.digest(row) != key):
            raise ValueError(_INVALID)
        kind, anchor, value = row
        if kind.endswith("Reading"):
            if not isinstance(value, list) or not 3 <= len(value) <= 128:
                raise ValueError(_INVALID)
            values = value
        else:
            values = [value]
        if (any(not isinstance(v, str) or not _DIGEST.fullmatch(v) for v in (anchor, *values))
                or kind == "image" and value != anchor
                or kind.endswith("Reading") and value[2:] != sorted(set(value[2:]))):
            raise ValueError(_INVALID)
    return records


def _read(db, name=RECORD):
    row = db.execute("SELECT content FROM maintenance WHERE name=?", (name,)).fetchone()
    return json.loads(row[0]) if row else {}


def _official(owner, digest):
    return proof.digest(["website", owner, digest])


def _site(row, part=None):
    member = ""
    if urlsplit(row["url"]).path.lower().endswith(".zip"):
        member = part["name"] if part else row.get("member", "")
    return (row["scope"], row.get("condition", ""), member, row["locator"])


def _reading(anchor, position, text, *, query=False):
    """Apply the existing measurement comparison to hashes, never transfer a rejected string."""
    if any(c in text for c in "\r\n\t") or not (row := reading_conflicts._single(text)):
        return None
    number = row.number
    if isinstance(number, Decimal):
        # Remove insignificant zeroes without rounding or expanding large exponents.
        sign, digits, exponent = number.as_tuple()
        digits = "".join(map(str, digits))
        significant = digits.rstrip("0")
        number = [sign, significant, exponent + len(digits) - len(significant)] if significant else 0
    at = proof.digest([anchor, position, row.comparison, number])
    labels = {proof.digest([at, b, a, key] if query else [at, a, b, key])
              for a, b, key in row.veto_keys()}
    if labels:
        return [at, proof.digest([at, row.unit]), *sorted(labels)]


def _remember_reading(records, kind, anchor, position, text):
    if token := _reading(anchor, position, text):
        _add(records, kind, anchor, token)


@dataclass
class Index:
    manual: dict = field(default_factory=lambda: defaultdict(set))
    manual_keys: set = field(default_factory=set)
    readings: dict = field(default_factory=lambda: defaultdict(list))
    rejected: set = field(default_factory=set)
    revoked: set = field(default_factory=set)

    def scoped(self, original, holds, *, fresh=False):
        # Local registration keys predate the ordered attachment seal. Where a
        # matching durable decision exists, apply it only to that exact input.
        keys = self.manual.get(original, set())
        return (set(holds) - self.manual_keys) | (keys.intersection(holds) if fresh else keys)

    def overlaps(self, anchor, position, text):
        if self.readings and (token := _reading(anchor, position, text, query=True)):
            at, unit, *labels = token
            missing = proof.digest([at, ""])
            return any((prior == unit or missing in (prior, unit)) and not keys.isdisjoint(labels)
                       for prior, keys in self.readings.get(at, ()))
        return False

    def overlaps_official(self, row, part):
        return self.overlaps(_official(row["owner"], row["sha256"]), _site(row, part), row["text"])


def index(db):
    result = Index()
    for kind, anchor, value in _checked(_read(db)).values():
        if kind in ("manual", "position"):
            result.manual[anchor].add(value)
            result.manual_keys.add(value)
        elif kind.endswith("Reading"):
            at, unit, *labels = value
            result.readings[at].append((unit, frozenset(labels)))
        elif kind == "reject":
            result.rejected.add(value)
        elif kind == "revoke":
            result.revoked.add(value)
    return result


def rejected(db):
    return frozenset(value for kind, _, value in _checked(_read(db)).values() if kind == "reject")


def previews(db):
    banned, holds = set(), set()
    for kind, anchor, key in _checked(_read(db)).values():
        if kind == "image":
            banned.add(anchor)
        elif kind == "preview":
            holds.add(key)
    return banned, frozenset(holds)


def _manual_preview(records, item, label):
    from .knowledge_store import preview_keys

    for digest, scope in [(item["digest"], location(label)), *((a["digest"], "") for a in item["relatedDigests"])]:
        for key in preview_keys(digest, scope):
            _add(records, "preview", digest, key)


def _manual(records, item):
    from .knowledge_store import _claims

    original = knowledge_retained._original(item)
    for label, positions in item.get("reviewPositions", {}).items():
        for key in positions:
            _add(records, "position", original, key)
        _manual_preview(records, item, label)
    for row in knowledge_decisions.rows(item):
        label = row["location"]
        _manual_preview(records, item, label)
        for text in row["rejected"]:
            for key in _claims(item, label, text):
                _add(records, "manual", original, key)
            _remember_reading(records, "manualReading", original, label, text)
    for part in item["fragments"]:
        for decision in part.get("proofs", ()):
            if decision.get("manual") == "rejected":
                _add(records, "position", original, knowledge_decisions._position(item, decision))
                _manual_preview(records, item, part["location"])


def _reviews(rows, *, revoke):
    from .preview_store import _revocation_keys

    records = {}
    for row in rows:
        digest = row["sha256"]
        anchor = _official(row["owner"], digest)
        for token in reviews_cache.veto_claims(row):
            _add(records, "revoke" if revoke else "reject", anchor, token)
        if row["method"] == "understanding" and row.get("kind", "fact") == "fact":
            _remember_reading(records, "officialReading", anchor, _site(row), row["text"])
        if revoke:
            for key in _revocation_keys([row]):
                _add(records, "preview", digest, key)
        else:
            _add(records, "image", digest, digest)
    return records


def _scope(db, version=None):
    anchors = {}
    owners = {}
    for digest, in db.execute(
        """SELECT DISTINCT assets.digest FROM assets JOIN versions ON assets.version=versions.id
           WHERE confirmed=1 AND (? IS NULL OR assets.version=?)""",
        (version, version),
    ):
        anchors[digest] = _IMAGES
    for owner, digest in db.execute(
        """SELECT DISTINCT json_extract(d.source,'$.identityKey'),a.digest FROM documents d
           JOIN versions v ON v.id=d.version JOIN links l ON l.version=d.version AND l.path=d.path
           JOIN assets a ON a.version=l.version AND a.url=l.url
           WHERE v.confirmed=1 AND d.section<>'Knowledge' AND (? IS NULL OR d.version=?)""", (version, version),
    ):
        if owner:
            key = _official(owner, digest)
            anchors[key] = _OFFICIAL
            owners[key] = owner
    for uid, dataset, name, digest, links in db.execute(
        """SELECT DISTINCT json_extract(d.source,'$.knowledge.id'),json_extract(d.source,'$.knowledge.dataset'),
                  json_extract(d.source,'$.knowledge.name'),json_extract(d.source,'$.knowledge.digest'),
                  json_extract(d.source,'$.knowledge.relatedDigests')
           FROM documents d JOIN versions v ON d.version=v.id
           WHERE v.confirmed=1 AND d.section='Knowledge' AND (? IS NULL OR d.version=?)""", (version, version),
    ):
        item = dict(id=uid, dataset=dataset, name=name, digest=digest, relatedDigests=json.loads(links))
        anchors[knowledge_retained._original(item)] = _MANUAL
    return anchors, owners


def _scoped(records, scope):
    anchors, owners = scope
    kept = {k: r for k, r in records.items() if r[0] in anchors.get(r[1], ())}
    revoked = {value: owners[anchor] for kind, anchor, value in kept.values() if kind == "revoke"}
    return kept, revoked


def project(db, version=None, *, target=False):
    """Read the original sealed decisions before any draft fields or historical spellings are dropped."""
    records = _checked(_read(db))
    for item in knowledge_decisions.confirmed(db, denials=True):
        _manual(records, item)
    # A withdrawn original must not regain a preview under another owner of the same bytes.
    for raw, in db.execute(
        """SELECT d.source FROM documents d JOIN versions v ON d.version=v.id
           WHERE v.confirmed=1 AND d.section='Knowledge' AND d.restriction<>''"""
    ):
        _manual_preview(records, json.loads(raw)["knowledge"], "")
    revoked = _read(db, "revokedReviews")
    found = {value for kind, _, value in records.values() if kind == "revoke"}
    if missing := {k: v for k, v in revoked.items() if k not in found}:
        records.update(_reviews(reviews_cache.revocation_origins(db, missing), revoke=True))
    scoped, withdrawn = _scoped(records, _scope(db, version)) if records else ({}, {})
    if target:
        from .veto_merge import limits

        if records != scoped or revoked != withdrawn:
            raise ValueError(_INVALID)
        return limits(db, records)
    return scoped


def write(db, records):
    """Insert only reachable denials, before sealing the new database's maintenance state."""
    records = _checked(records)
    if not records:
        return
    kept, revoked = _scoped(records, _scope(db))
    if kept != records:
        raise ValueError(_INVALID)
    for name, values in ((RECORD, kept), ("revokedReviews", revoked)):
        if values:
            db.execute("INSERT INTO maintenance VALUES(?,?)", (name, encode(values)))


def validate(db, *, portable=False):
    records = _checked(_read(db))
    if portable:
        revoked = _read(db, "revokedReviews")
        if (records or revoked) and _scoped(records, _scope(db)) != (records, revoked):
            raise ValueError(_INVALID)


def reconcile(db, target):
    from .veto_merge import merge

    validate(db, portable=True)
    merge(db, target)


def remember_manual(db, decisions):
    from .knowledge_store import preview_hold
    from .repository import _update_observations

    records = {}
    for item in decisions:
        _manual(records, item)
    # The text decision binds the ordered attachments. An HTML image ordinal alone
    # cannot identify which retained attachment a previously issued ticket shows.
    originals = {(item["id"], item["digest"]) for item in decisions if item["relatedDigests"]}
    previews = set()
    if originals:
        for item in knowledge_decisions.confirmed(db, {uid for uid, _ in originals}):
            if (item["id"], item["digest"]) in originals:
                for asset in item["relatedDigests"]:
                    digest = asset["digest"]
                    key = preview_hold(digest, "")
                    _add(records, "preview", digest, key)
                    previews.add(key)
    _update_observations(db, RECORD, _checked(records))
    return previews


def record_official(repository, revision, rows, *, revoke):
    from .repository import _revoke_reviews, _update_observations

    records = _reviews(rows, revoke=revoke)
    with writer(repository.path) as db:
        head, _ = catalog.selection(db, None, revision)
        if head.pending is not None:
            raise catalog.StaleRevision("资料正在发布，请重新核对审核范围")
        kept, withdrawn = _scoped(_checked(records), _scope(db))
        if kept != records:
            raise ValueError(_INVALID)
        _update_observations(db, RECORD, records)
        _revoke_reviews(db, withdrawn)
        return database.read_head(db).revision


def disable_image(repository, revision, digest):
    from .repository import _update_observations

    with writer(repository.path) as db:
        head, _ = catalog.selection(db, None, revision)
        if head.pending is not None:
            raise catalog.StaleRevision("资料正在发布，请重新核对原件")
        records = {}
        _add(records, "image", digest, digest)
        _update_observations(db, RECORD, records)
        if db.total_changes:
            db.execute("UPDATE publication SET epoch=epoch+1")


def _manual_hit(item, limits):
    from .knowledge_store import _claims

    original = knowledge_retained._original(item)
    keys = limits.manual.get(original, ())
    for part in item["fragments"]:
        for fact in part.get("facts", ()):
            if (not _claims(item, part["location"], fact).isdisjoint(keys)
                    or fact in part.get("automatic", ()) and limits.overlaps(original, part["location"], fact)):
                return True
        for decision in part.get("proofs", ()):
            if (proof.supported(decision) and knowledge_decisions._position(item, decision) in keys
                    and (decision["kind"] != "fact" or part["candidates"][decision["index"]] in part.get("facts", ()))):
                return True
    return False


def denied(row, source, limits):
    """An exact veto follows every matching claim. Only machine decisions defer on overlap."""
    keys = reviews_cache.prior_claims(row)
    keys.add(row["id"])
    if not keys.isdisjoint(limits.rejected) or not keys.isdisjoint(limits.revoked):
        return True
    if (not limits.readings or not row.get("automatic") or row.get("method") != "understanding"
            or row.get("kind", "fact") != "fact"):
        return False
    if not urlsplit(row["url"]).path.lower().endswith(".zip"):
        return limits.overlaps_official(row, None)
    # Archive members can have identical page labels under a single attachment.
    copy = source.get("understanding", {})
    for part in copy.get("fragments", ()):
        if (part["url"], part["sha256"]) != (row["url"], row["sha256"]):
            continue
        token = reviews_cache._reading_token(row["path"], row["owner"], copy["binding"], copy["processor"], part,
                                            row["scope"], row["text"])
        if token == row["input"] and limits.overlaps_official(row, part):
            return True
    return False


def _official_hit(source, limits):
    return any(row["status"] == "approved" and denied(row, source, limits)
               for row in source.get("reviewedFacts", ()))


def restrictions(db, limits, *, include_restricted=False):
    from . import comparison

    affected = {}
    for version in catalog.confirmed(db):
        sources, denied = {}, set()
        for path, raw, url, restriction in db.execute(
            "SELECT path,source,url,restriction FROM documents WHERE version=? AND section<>'Knowledge'", (version,),
        ):
            source = sources[path] = comparison.with_endpoint(json.loads(raw), url)
            if (include_restricted or not restriction) and _official_hit(source, limits):
                denied.add(path)
        if denied:
            affected[version] = dict.fromkeys(comparison.affected_paths(comparison.dependents(sources), denied),
                                              REVIEW_RESTRICTION)
    return affected


def check(db, version):
    """Direct staging, startup, activation and rollback must never bypass the normal review path."""
    limits = index(db)
    if not (limits.manual or limits.rejected or limits.revoked):
        return
    for section, raw in db.execute(
        """SELECT section,source FROM documents WHERE version=? AND restriction=''
           AND (section='Knowledge' OR json_array_length(source,'$.reviewedFacts')>0)""", (version,),
    ):
        source = json.loads(raw)
        if (_manual_hit(source["knowledge"], limits) if section == "Knowledge" else _official_hit(source, limits)):
            raise ValueError("资料仍引用已撤销或拒绝的核准事实")
