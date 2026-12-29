"""Negative decisions, scoped to published originals and independent of private proposals.

Manual opinions and sealed occurrences keep four digests in reviewDenials.
These identify the exact occurrence, its original layout, its physical
source with that occurrence, and the source locator with the claim's kind,
row, value and role. The last digest can only remove matching opinions.
A change of layout still requires a unique match on the sealed evidence.

Official opinions retain a proof digest, the numbered occurrence on the
attachment and its unnumbered scope. The latter two survive changes to
unrelated page text. None of these digests can authorize an excerpt.

An independent manual safety decision keeps the original and physical
position hashes even if the last interpretation has been pruned.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal
from functools import partial
import json
import re
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, evidence_projection as proof, manual_frames, official_copies
from vastarmorai_mcp_materials.documents import _evidence_status
from vastarmorai_mcp_materials.fragment_scope import frame_key, location, veto_scope

from . import catalog, knowledge_decisions, knowledge_retained, reading_conflicts, review_safety, reviews_cache
from .pipeline import markdown_history
from .schema import encode, fingerprint, writer


RECORD = "reviewDenials"
_OCCURRENCES = {"position", "manualOpinion"}
_SAFETY_KIND = {"blocked": "manualBlocked", "unknown": "manualUnknown"}
_SAFETY = {kind: verdict for verdict, kind in _SAFETY_KIND.items()}
_MANUAL = {"manual", "manualReading", *_OCCURRENCES, *_SAFETY}
_OFFICIAL = {"reject", "revoke", "officialReading", "opinion"}
_UNSAFE_KIND = {"blocked": "unsafe", "unknown": "unsafeUnknown"}
_UNSAFE = frozenset(_UNSAFE_KIND.values())
_ARTICLE_KIND = {"blocked": "articleBlocked", "unknown": "articleUnknown"}
_ARTICLE = {kind: verdict for verdict, kind in _ARTICLE_KIND.items()}
_PREVIEWS = {"image", "preview"}
_IMAGES = _PREVIEWS | _UNSAFE
_DIGEST = re.compile("[0-9a-f]{64}")
_INVALID = "资料否决记录与原件或审核范围不匹配"
REVIEW_RESTRICTION = "所引用的官网原件核验结果已被拒绝或撤销"


def _add(records, kind, anchor, value):
    row = [kind, anchor, value]
    records[proof.digest(row)] = row


def add_safety(records, original, site, verdict):
    _add(records, _SAFETY_KIND[verdict], original, site)


def collect_safety(records, item, denied, positions):
    """Record only the negative locations verified during the activation scan."""
    sites = knowledge_retained.sites(item, load_original=None, positions=positions)
    if denied.keys() - sites.keys():
        raise ValueError(_INVALID)
    original = knowledge_retained._original(item)
    for frame, verdict in denied.items():
        add_safety(records, original, sites[frame][1], verdict)


def safety_holds(item, denied, sites, load_original):
    """Resolve each restriction independently. Equal prose alone cannot identify an occurrence."""
    holds = {key: denied[site] for key, (_, site) in sites.items() if site in denied}
    missing = denied.keys() - {site for _, site in sites.values()}
    if missing and sites and load_original and markdown_history.applicable(item):
        data = load_original(item["digest"])
        layout = item.get("skipLayout") or markdown_history.edition(item, data, legacy=False)[0]
        mapped = {}
        extra = markdown_history.restrictions(item, layout, data, (), denied, mapped=mapped)
        # A range spanning several new cuts is resolved only when all of them
        # are present in this layout, including explicitly skipped locations.
        missing.difference_update(token for token, frames in mapped.items() if frames <= sites.keys())
        holds = review_safety.frames(extra.get("_holds", ()), holds)
    return holds, missing


def _occurrences(records, item, kind, tokens):
    """A positive proof still binds every page. A denial also remembers its own rendering."""
    from .veto_merge import _positions

    if not tokens:
        return
    anchor = knowledge_retained._original(item)
    bindings = {key: [key, item["skipLayout"], identity, scope]
                for key, identity, scope, _ in _positions(item) if identity and key in tokens}
    # A portable explicit withdrawal can have a sparse position only.
    # Its sealed decision must already exist, never mint a weaker record.
    if missing := tokens - bindings.keys():
        known = {value[0] for k, a, value in records.values()
                 if k == kind and a == anchor and isinstance(value, list)}
        if (item.get("frameSet") or kind == "manualOpinion") and not missing <= known:
            raise ValueError(_INVALID)
        tokens = tokens - (missing & known)
    for token in tokens:
        _add(records, kind, anchor, bindings.get(token, token))


def _checked(records):
    if not isinstance(records, dict):
        raise ValueError(_INVALID)
    for key, row in records.items():
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or row[0] not in _MANUAL | _OFFICIAL | _IMAGES | _ARTICLE.keys() or proof.digest(row) != key):
            raise ValueError(_INVALID)
        kind, anchor, value = row
        if kind.endswith("Reading"):
            if not isinstance(value, list) or not 3 <= len(value) <= 128:
                raise ValueError(_INVALID)
            values = value
        elif kind == "opinion":
            if not isinstance(value, list) or len(value) != 3:
                raise ValueError(_INVALID)
            values = value
        elif kind == "manualOpinion" or kind == "position" and isinstance(value, list):
            # All fields are digests. Only historical denials can use the fourth
            # (source page, channel, row, value and inference role) without the raster.
            if not isinstance(value, list) or len(value) != 4:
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


def _opinion(owner, digest, decision):
    """Bind the model's specific occurrence. Its physical frame has a separate safety policy."""
    return proof.digest(["opinion", owner, digest, decision["origin"], decision["kind"],
                         decision["index"], decision["digest"]])


def _official_position(anchor, part, point):
    """Keep the exact URL, member and fragment independently of the surrounding document."""
    scope = proof.digest([anchor, proof.origin(part, ""), point["kind"], point.get("row", 0), point["digest"]])
    return proof.digest([scope, point["index"]]), scope


def _present(part, point, scope):
    """A sparse refusal still distinguishes coincident values at other ordinals."""
    kind = point["kind"]
    placeholders = part.get("opinionVetoes", {}).get(kind, {})
    for i, value in enumerate(proof.values(part, kind)):
        if not proof.is_inference(part, kind, i):
            continue
        digest = proof.digest(value) if value is not None else placeholders.get(str(i))
        if digest == point["digest"]:
            yield proof.digest([scope, i])


def official_scope(part):
    """A whole frame and its crops share a hold, separate members of one archive do not."""
    scope = location(part["location"])
    if scope and urlsplit(part["url"]).path.lower().endswith(".zip"):
        scope = part["name"] + scope
    return scope


def _safety_scope(part):
    """Never grant preview eligibility from a text label. Keep adjacent segments distinct."""
    scope = official_scope(part)
    if scope or part.get("visual") or not part.get("location"):
        return scope
    return proof.digest(["website-text", part["location"]])


def attachment_holds(source, url):
    # The separately verified website body never contributes attachment proposals.
    holds = review_safety.restrictions(source.get("understanding", {}), source.get("summaryDisposition", {}))
    return {k: verdict for k, verdict in holds.items() if k[:2] != (url, "正文.md")}


def article_sites(origin, url, body):
    """Reopen the same ordered Markdown positions used by the website worker."""
    from . import official_wait
    from .knowledge_files import iter_fragments

    if not body:
        return {}
    data = body.encode()
    digest, layout = fingerprint(data), official_wait.layout_key(origin)
    sites = {}
    for part in iter_fragments("正文.md", data, outline=True):
        key = (url, "正文.md", digest, part["location"])
        sites[key] = proof.digest([layout, key])
    return sites


def _article(db, version, path, raw, url, source):
    """Independent website text stays available. A refusal governs only its interpretation."""
    from . import official_wait

    meta, body = official_copies.page(raw)
    if (not body or source.get("reviewBase") or _evidence_status(meta) != "verified"
            or meta.get("source_url") != url or not official_copies.eligible(url, source)):
        return None, ""
    links = database.link_digests(db, version, path)
    if url in official_copies.available(source, links):
        return None, ""
    return official_wait.origin(path, raw, source, links), body


def _article_parts(copy, url):
    """Website text has no proposals. An attachment-style freeform claim is not a body reading."""
    for field in ("fragments", "skipped"):
        for part in copy.get(field, ()):
            if (part.get("url") == url and part.get("name") == "正文.md"
                    and not part.get("candidates") and not part.get("pending")):
                yield part, field == "skipped"


def _completed_articles(db, version, path, raw, url, source, origin, body, sites):
    """Verify a completed reading or a terminal gap against the original, including its ordinal."""
    from . import official_understanding, official_wait
    from .knowledge_files import iter_fragments
    from .pipeline.contracts import Position

    copy = source.get("understanding", {})
    denied = [(p, gap) for p, gap in _article_parts(copy, url) if review_safety.held(p)]
    if not denied:
        return {}
    if (not origin or copy.get("skipOrigin") != official_wait.layout_key(origin)
            or copy.get("state") not in ("ready", "partial")
            or not official_copies.current(path, raw, source, database.link_digests(db, version, path))):
        raise ValueError(_INVALID)
    remaining = {frame_key(p): (p, gap) for p, gap in denied}
    if len(remaining) != len(denied) or remaining.keys() - sites.keys():
        raise ValueError(_INVALID)
    issued = {}
    for number, (key, view) in enumerate(zip(sites, iter_fragments("正文.md", body.encode()), strict=True)):
        if key not in remaining:
            continue
        part, gap = remaining[key]
        if (part["location"] != view["location"] or part.get("visual")
                or type(part.get("position", number)) is not int or part.get("position", number) != number
                or part["safety"] not in _ARTICLE_KIND):
            raise ValueError(_INVALID)
        if gap:
            if (not official_understanding._valid_gap(part)
                    or part["reason"] not in ("empty", "missing")
                    or part["reason"] == "missing" and part["attempts"] != official_understanding.MAX_ATTEMPTS):
                raise ValueError(_INVALID)
        else:
            member = encode({k: part[k] for k in ("url", "sha256", "name")})
            position = Position("official", copy["binding"], number, member)
            channels = {"text": bool(view["text"]), "image": False, "records": False}
            if (view["text"] != part.get("text") or part.get("channels", channels) != channels
                    or "inputDigest" in part and part["inputDigest"] != position.fingerprint([view])):
                raise ValueError(_INVALID)
        issued[sites[key]] = part["safety"]
    return issued


def _published_articles(origin, source, sites):
    """A published suspension retains its position independently of an earlier usable copy."""
    from . import official_wait

    marker = official_wait.disposition(source, origin)
    if not marker or marker.get("skipOrigin") != official_wait.layout_key(origin):
        return {}
    holds = review_safety.restrictions({"_holds": marker.get("_holds")})
    return {sites[key]: verdict for key, verdict in holds.items() if key in sites}


def _article_limits(*groups):
    articles = defaultdict(dict)
    for records in groups:
        for kind, origin, token in (records or {}).values():
            if kind in _ARTICLE:
                knowledge_retained._merge(articles[origin], token, _ARTICLE[kind])
    return articles


def _article_scope(db, version, records, require_articles):
    """Reconstruct a ledger position only on its exact document and ordered source."""
    articles = _article_limits(records)
    if not articles:
        return
    known = index(db).articles if require_articles else {}
    # Sort only identifiers. The first matching edition usually supplies all positions.
    for edition, in db.execute(
        """SELECT id FROM versions WHERE confirmed=1 AND (? IS NULL OR id=?)
           ORDER BY (id=(SELECT active FROM publication)) DESC,id DESC""", (version, version),
    ):
        for path, raw, url, encoded in db.execute(
            "SELECT path,raw,url,source FROM documents WHERE version=? AND section<>'Knowledge'", (edition,),
        ):
            source = json.loads(encoded)
            origin, body = _article(db, edition, path, raw, url, source)
            if origin not in articles:
                continue
            sites = article_sites(origin, url, body)
            needed = articles.pop(origin)
            if needed.keys() - set(sites.values()):
                raise ValueError(_INVALID)
            if require_articles:
                # A private checkpoint proves a refusal, never its publication.
                issued = _published_articles(origin, source, sites)
                completed = _completed_articles(db, edition, path, raw, url, source, origin, body, sites)
                for token, verdict in needed.items():
                    if (issued.get(token) not in (verdict, "blocked")
                            and completed.get(token) not in (verdict, "blocked")
                            and known.get(origin, {}).get(token) not in (verdict, "blocked")):
                        raise ValueError("官网正文安全限制无法对应到已发布的结论")
            yield origin
            if not articles:
                return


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
    opinions: dict = field(default_factory=lambda: defaultdict(set))
    bindings: dict = field(default_factory=lambda: defaultdict(list))
    unframed: set = field(default_factory=set)
    official_opinions: dict = field(default_factory=lambda: defaultdict(dict))
    official_sites: dict = field(default_factory=lambda: defaultdict(set))
    unsafe: dict = field(default_factory=lambda: defaultdict(set))
    unsafe_blocked: dict = field(default_factory=lambda: defaultdict(set))
    safety: dict = field(default_factory=lambda: defaultdict(dict))
    articles: dict = field(default_factory=lambda: defaultdict(dict))
    article_paths: set = field(default_factory=set)
    inline: tuple = ()

    def on_page(self, db, version, path, source):
        """An attachment can be byte-identical to the verified article on the same page."""
        if not self.unsafe or not any(
            p.get("name") == "正文.md" and p.get("sha256") in self.unsafe
            for field in ("fragments", "skipped") for p in source.get("understanding", {}).get(field, ())
        ):
            return self
        raw, url = db.execute("SELECT raw,url FROM documents WHERE version=? AND path=?", (version, path)).fetchone()
        _, body = _article(db, version, path, raw, url, source)
        return replace(self, inline=(url, "正文.md", fingerprint(body.encode()))) if body else self

    def article_holds(self, origin, url, body):
        if not (denied := self.articles.get(origin)):
            return {}
        sites = article_sites(origin, url, body)
        result = {key: denied[token] for key, token in sites.items() if token in denied}
        if len(result) != len(denied):
            raise ValueError(_INVALID)
        return result

    def missing_safety(self, item, load_original, *, strict=False):
        if not self.safety or not (denied := self.safety.get(knowledge_retained._original(item))):
            return {}
        sites = knowledge_retained.sites(item, load_original=load_original, reopen=strict)
        holds, missing = safety_holds(item, denied, sites, load_original)
        if strict and missing:
            raise ValueError("资料安全限制无法对应到原件位置")
        for part in (*item["fragments"], *item.get("skipDetails", ())):
            verdict = holds.get(frame_key(part))
            if verdict and part.get("safety") not in ("blocked", verdict):
                return {"_holds": review_safety.pack(holds)}
        return {}

    def bind(self, item, *, strict=False):
        """Apply a denial to a re-rendered copy, even if the old edition has been pruned."""
        if not self.bindings and not self.unframed:
            return self
        anchor = knowledge_retained._original(item)
        if anchor in self.unframed and item.get("frameSet"):
            raise ValueError(_INVALID)
        bindings = self.bindings.get(anchor)
        if not bindings or not (item.get("skipLayout") or item["fragments"]):
            return self
        from .veto_merge import _historical, _matches, _positions, _resolve

        matches = issued = None
        aliases = defaultdict(set)
        history = {}
        for kind, (token, layout, identity, scope) in bindings:
            if item.get("skipLayout") == layout:
                if issued is None:
                    issued = {key: (physical, site) for key, physical, site, _ in _positions(item)}
                if token in issued:
                    if issued[token] != (identity, scope):
                        raise ValueError(_INVALID)
                    continue
                if strict:
                    continue
            if not strict:
                if layout not in history:
                    history[layout] = _historical(item, layout)
                exact, related = history[layout]
                bound = exact.get((token, scope)) or related.get(scope, ())
            else:
                if matches is None:
                    matches = _matches(item)
                bound = (_resolve(matches, identity),)
            if bound:
                aliases[kind].update(bound)
        # Different readings of the same layout can move a candidate between
        # ordinals. Never reuse that inferred mapping for a sibling edition.
        if not aliases:
            return self
        current = replace(self)
        if manual := aliases["position"]:
            current.manual = self.manual | {anchor: self.manual[anchor] | manual}
            current.manual_keys = self.manual_keys | manual
        if opinions := aliases["manualOpinion"]:
            current.opinions = self.opinions | {anchor: self.opinions[anchor] | opinions}
        return current

    def opinion(self, row, part=None, *, source=None):
        point = row.get("proof") or row.get("_viewpoint")
        if not self.official_opinions or row.get("method") != "understanding" or not point:
            return False
        owner, digest = row["owner"], row["sha256"]
        anchor = _official(owner, digest)
        if not (opinions := self.official_opinions.get(anchor)):
            return False
        token = _opinion(owner, digest, point)
        if part is None and source:
            copy = source.get("understanding", {})
            part = next((p for p in copy.get("fragments", ()) if p.get("sha256") == digest
                         and proof.origin(p, copy.get("binding")) == point["origin"]), None)
        if part is None:
            return token in opinions
        if not proof.is_inference(part, point["kind"], point["index"]):
            return False
        occurrence, scope = _official_position(anchor, part, point)
        if token in opinions and opinions[token] != (occurrence, scope):
            raise ValueError(_INVALID)
        refused = self.official_sites.get((anchor, scope))
        if not refused:
            return False
        return occurrence in refused or not refused.issubset(_present(part, point, scope))

    def hold_attachment(self, digest, key, kind):
        self.unsafe[digest].add(key)
        if kind == _UNSAFE_KIND["blocked"]:
            self.unsafe_blocked[digest].add(key)

    def unsafe_judgment(self, part):
        from .knowledge_store import preview_blocked

        digest = part.get("sha256")
        if digest not in self.unsafe or (not part.get("visual") and frame_key(part)[:3] == self.inline):
            return ""
        scope = _safety_scope(part)
        if preview_blocked(self.unsafe_blocked.get(digest, frozenset()), digest, scope):
            return "blocked"
        return "unknown" if preview_blocked(self.unsafe[digest], digest, scope) else ""

    def unsafe_part(self, part):
        return bool(self.unsafe_judgment(part))

    def unsafe_row(self, row, source):
        if not self.unsafe:
            return False
        digest = row["sha256"]
        if digest not in self.unsafe:
            return False
        point = row.get("proof", {})
        copy = source.get("understanding", {})
        if row["method"] == "understanding" and point.get("origin"):
            for part in copy.get("fragments", ()):
                if (part.get("sha256") == digest
                        and proof.origin(part, copy["binding"]) == point["origin"]):
                    return self.unsafe_part(part)
        # An unlocated transcript cannot exclude the blocked frame.
        return True

    def seal_unsafe(self, copy):
        if not self.unsafe:
            return False
        denied = {frame_key(p): verdict for name in ("fragments", "skipped")
                  for p in copy.get(name, ()) if (verdict := self.unsafe_judgment(p))}
        if denied:
            review_safety.seal(copy, {"_holds": review_safety.pack(denied)})
        return bool(denied)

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
        if kind in _OCCURRENCES:
            if isinstance(value, list):
                result.bindings[anchor].append((kind, value))
                value = value[0]
            else:
                result.unframed.add(anchor)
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
        elif kind == "manualOpinion":
            result.opinions[anchor].add(value)
        elif kind == "opinion":
            token, occurrence, scope = value
            if token in result.official_opinions[anchor]:
                # Equal records already share one key. A second binding for
                # the same decision would make the result depend on row order.
                raise ValueError(_INVALID)
            result.official_opinions[anchor][token] = occurrence, scope
            result.official_sites[anchor, scope].add(occurrence)
        elif kind in _UNSAFE:
            result.hold_attachment(anchor, value, kind)
        elif kind in _SAFETY:
            knowledge_retained._merge(result.safety[anchor], value, _SAFETY[kind])
        elif kind in _ARTICLE:
            knowledge_retained._merge(result.articles[anchor], value, _ARTICLE[kind])
    return result


def rejected(db):
    return frozenset(value for kind, _, value in _checked(_read(db)).values() if kind == "reject")


def previews(db):
    banned, holds = set(), set()
    for kind, anchor, key in _checked(_read(db)).values():
        if kind == "image":
            banned.add(anchor)
        elif kind == "preview" or kind in _UNSAFE:
            holds.add(key)
    return banned, frozenset(holds)


def _manual_preview(records, item, label):
    from .knowledge_store import preview_keys

    for digest, scope in [(item["digest"], veto_scope(label)), *((a["digest"], "") for a in item["relatedDigests"])]:
        for key in preview_keys(digest, scope):
            _add(records, "preview", digest, key)


def _manual(records, item):
    from .knowledge_store import _claims

    original = knowledge_retained._original(item)
    keys = set()
    for label, positions in item.get("reviewPositions", {}).items():
        keys.update(positions)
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
                keys.add(knowledge_decisions._position(item, decision))
                _manual_preview(records, item, part["location"])
    _occurrences(records, item, "position", keys)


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


def _scope(db, version=None, *, records=None, require_articles=False):
    anchors = {}
    owners = {}
    framed = set()
    for digest, in db.execute(
        """SELECT DISTINCT assets.digest FROM assets JOIN versions ON assets.version=versions.id
           WHERE confirmed=1 AND (? IS NULL OR assets.version=?)""",
        (version, version),
    ):
        anchors[digest] = _PREVIEWS
    for owner, digest in db.execute(
        """SELECT DISTINCT json_extract(d.source,'$.identityKey'),a.digest FROM documents d
           JOIN versions v ON v.id=d.version JOIN links l ON l.version=d.version AND l.path=d.path
           JOIN assets a ON a.version=l.version AND a.url=l.url
           WHERE v.confirmed=1 AND d.section<>'Knowledge' AND (? IS NULL OR d.version=?)""", (version, version),
    ):
        # A byte-identical intake file shares preview restrictions but cannot
        # prove the physical position of a website attachment.
        anchors[digest] = _IMAGES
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
        anchor = knowledge_retained._original(item)
        anchors[anchor] = _MANUAL
        if manual_frames.required(item):
            framed.add(anchor)
    for origin in _article_scope(db, version, records, require_articles):
        anchors[origin] = _ARTICLE.keys()
    return anchors, owners, framed


def _scoped(records, scope):
    anchors, owners, framed = scope
    kept = {k: r for k, r in records.items() if r[0] in anchors.get(r[1], ())}
    if any(anchor in framed and not isinstance(value, list)
           for kind, anchor, value in kept.values() if kind in _OCCURRENCES):
        raise ValueError(_INVALID)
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
    scope = _scope(db, version, records=records) if records else ({}, {}, set())
    scoped, withdrawn = _scoped(records, scope)
    if target:
        from .veto_merge import limits

        # A durable safety decision can outlive the last copy of the original.
        # Only these physical restrictions can be proved on the incoming original.
        detached = records.keys() - scoped.keys()
        if revoked != withdrawn or {records[k][0] for k in detached} - _SAFETY.keys() - _UNSAFE - _ARTICLE.keys():
            raise ValueError(_INVALID)
        return limits(db, records)
    anchors, _, _ = scope
    for kind, digest, value in records.values():
        if kind in _UNSAFE and anchors.get(digest) == _PREVIEWS:
            _add(scoped, "preview", digest, value)
    return scoped


def write(db, records):
    """Insert only reachable denials, before sealing the new database's maintenance state."""
    records = _checked(records)
    if not records:
        return
    kept, revoked = _scoped(records, _scope(db, records=records))
    if kept != records:
        raise ValueError(_INVALID)
    for name, values in ((RECORD, kept), ("revokedReviews", revoked)):
        if values:
            db.execute("INSERT INTO maintenance VALUES(?,?)", (name, encode(values)))


def validate(db, *, portable=False):
    records = _checked(_read(db))
    if portable:
        revoked = _read(db, "revokedReviews")
        if (records or revoked) and _scoped(records, _scope(db, records=records)) != (records, revoked):
            raise ValueError(_INVALID)
        limits = index(db)
        _check_opinions(db, limits)
        if limits.safety:
            _check_safety_sites(db, limits)


def _check_safety_sites(db, limits):
    """A portable restriction must refer to a real position, even on a pending-only export."""
    missing = {key: set(rows) for key, rows in limits.safety.items()}
    load_original = partial(reviews_cache.original, db)
    pending = []
    for item in knowledge_decisions.confirmed(db):
        original = knowledge_retained._original(item)
        if remaining := missing.get(original):
            if knowledge_retained.original_only(item):
                pending.append((original, item))
                continue
            sites = knowledge_retained.sites(item, load_original=load_original)
            _, unresolved = safety_holds(item, limits.safety[original], sites, load_original)
            remaining.intersection_update(unresolved)
    # Prefer a confirmed layout. Only reopen original bytes for a restriction
    # that could not be located in any interpretation of those exact inputs.
    for original, item in pending:
        if remaining := missing[original]:
            sites = knowledge_retained.sites(item, load_original=load_original, reopen=True)
            _, unresolved = safety_holds(item, limits.safety[original], sites, load_original)
            remaining.intersection_update(unresolved)
    if any(missing.values()):
        raise ValueError("资料安全限制无法对应到原件位置")


def reconcile(db, target):
    from .veto_merge import merge

    validate(db, portable=True)
    merge(db, target)


def remember_manual(db, decisions, keys):
    from .knowledge_store import _preview_veto, preview_hold
    from .repository import _update_observations

    records = _checked(_read(db)) if any(p.get("reviewPositions") for p in decisions) else {}
    for item in decisions:
        _manual(records, item)
        if isinstance(item, knowledge_decisions.SafetyVeto):
            # Carry the exact preview keys issued by this decision, including
            # the alias guard. Other held pages may have different origins.
            sites = knowledge_retained.sites(item, load_original=partial(reviews_cache.original, db))
            original = knowledge_retained._original(item)
            for part in item["fragments"]:
                if review_safety.held(part) and _preview_veto(item, part["location"]) <= keys:
                    _manual_preview(records, item, part["location"])
                    add_safety(records, original, sites[frame_key(part)][1], part["safety"])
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


def remember_opinions(db, item, proofs):
    """Store only the manual viewpoints. The caller owns the transaction and safety epoch."""
    from .repository import _update_observations

    records = {}
    _occurrences(records, item, "manualOpinion", {knowledge_decisions._position(item, row) for row in proofs})
    before = db.total_changes
    _update_observations(db, RECORD, _checked(records))
    return db.total_changes != before


def remember_official_opinions(db, rows):
    """Commit under the same writer that rechecked the current attachment and proposal."""
    from .repository import _revoke_reviews, _update_observations

    records = {}
    for part, row in rows:
        owner, digest = row["owner"], row["sha256"]
        point = row.get("proof") or row["_viewpoint"]
        anchor = _official(owner, digest)
        _add(records, "opinion", anchor, [_opinion(owner, digest, point), *_official_position(anchor, part, point)])
    if records:
        _update_observations(db, RECORD, _checked(records))
        _revoke_reviews(db, {})


def add_unsafe(records, part, limits=None):
    from .knowledge_store import preview_keys

    digest = part["sha256"]
    kind = _UNSAFE_KIND[part["safety"]]
    for key in preview_keys(digest, _safety_scope(part)):
        _add(records, kind, digest, key)
        if limits is not None:
            limits.hold_attachment(digest, key, kind)


def seal_article(db, version, path, raw, url, source, limits):
    """Apply a later refusal to the same reading, without changing the verified page."""
    from . import official_wait

    if not limits.articles or not (copy := source.get("understanding")):
        return False
    origin, body = _article(db, version, path, raw, url, source)
    if not (denied := limits.article_holds(origin, url, body)):
        return False
    if not any(part.get("safety") not in ("blocked", denied[key])
               for part, _ in _article_parts(copy, url) if (key := frame_key(part)) in denied):
        return False
    review_safety.seal(copy, {"_holds": review_safety.pack(denied)})
    copy["skipOrigin"] = official_wait.layout_key(origin)
    return True


def _seal_website(db, version, limits, *, candidate):
    """One pass per edition, including dependents of an earlier approved excerpt."""
    from vastarmorai_mcp_materials.documents import parse_document

    from . import comparison, reviews
    from .repository import _check_version, _fields, _seal

    updates, removed = [], set()
    digests = sorted(limits.unsafe)
    # Dated transcripts can outlive a temporarily missing link. Recheck those too.
    for path, raw, url, encoded in db.execute(
        """SELECT path,raw,url,source FROM documents WHERE version=? AND section<>'Knowledge'
           AND ((? AND instr(source,'"comparison"')>0) OR path IN (SELECT value FROM json_each(?))
                OR instr(source,'"reviewedFacts"')>0 OR path IN (
               SELECT path FROM assets JOIN links USING(version,url)
               WHERE version=? AND digest IN (SELECT value FROM json_each(?))))""",
        (version, bool(limits.articles), encode(sorted(limits.article_paths)), version, encode(digests)),
    ):
        source = json.loads(encoded)
        scoped = limits.on_page(db, version, path, source)
        matched = scoped.seal_unsafe(source["understanding"]) if source.get("understanding") else False
        if path in limits.article_paths:
            matched |= seal_article(db, version, path, raw, url, source, limits)
        # A retained comparison may reference a restricted original on a different path.
        if limits.articles and (copy := source.get("understanding")) and (window := copy.get("comparison")):
            if any(not window.get(key) or window[key] in limits.articles for key in ("origin", "previousOrigin")):
                copy.pop("difference", None)
                copy.pop("comparison", None)
                matched = True
        rows = [row for row in source.get("reviewedFacts", ()) if row["status"] == "approved"
                and limits.unsafe_row(row, source)]
        if rows:
            raw = reviews.remove_excerpts(parse_document(path, raw), source, rows)
            removed.add(path)
        if rows or matched:
            updated = encode(source)
            if updated != encoded:
                fields = _fields(path, parse_document(path, raw))
                updates.append((raw, updated, *fields, version, path))
    if not updates:
        return
    if not candidate:
        _check_version(db, version)
    db.executemany("UPDATE documents SET raw=?,source=?,section=?,title=?,url=?,status=?,verified=? "
                   "WHERE version=? AND path=?", updates)
    if removed:
        refs = db.execute(
            """SELECT path,url,json_remove(source,'$.understanding','$.reviewedFacts','$.officialText')
               FROM documents WHERE version=? AND section<>'Knowledge'""", (version,),
        )
        graph = comparison.dependents({path: comparison.with_endpoint(json.loads(raw), url)
                                        for path, url, raw in refs})
        affected = comparison.affected_paths(graph, {p for path in removed for p in graph.get(path, ())})
        db.executemany("UPDATE documents SET restriction=? WHERE version=? AND path=? AND restriction=''",
                       ((REVIEW_RESTRICTION, version, path) for path in affected))
    if not candidate:
        _seal(db, version)


def _capture_article(db, version, parent, path, url, source, records, known):
    marker = source.get("summaryDisposition", {})
    article = {key: decision for key, decision in review_safety.restrictions(marker).items()
               if key[:2] == (url, "正文.md")}
    copy = source.get("understanding", {})
    completed = any(review_safety.held(p) for p, _ in _article_parts(copy, url))
    if not article and not completed:
        return
    raw, = db.execute("SELECT raw FROM documents WHERE version=? AND path=?", (version, path)).fetchone()
    origin, body = _article(db, version, path, raw, url, source)
    if completed:
        sites = article_sites(origin, url, body)
        issued = _completed_articles(db, version, path, raw, url, source, origin, body, sites)
        for token, decision in issued.items():
            _add(records, _ARTICLE_KIND[decision], origin, token)
    if not article:
        return
    inherited = marker.get("binding") != origin
    if inherited:
        # A source-only refresh can carry a previous suspension verbatim. It
        # remains with its original capture, never the replacement evidence.
        previous = db.execute(
            "SELECT json_extract(source,'$.summaryDisposition'),raw FROM documents "
            "WHERE version=? AND path=? AND url=?", (parent, path, url),
        ).fetchone()
        if not previous or not previous[0] or marker != json.loads(previous[0]):
            raise ValueError(_INVALID)
        origin, body = marker.get("binding"), official_copies.page(previous[1])[1]
    if not origin:
        raise ValueError(_INVALID)
    sites = article_sites(origin, url, body)
    issued = _published_articles(origin, source, sites)
    if any(issued.get(sites.get(key)) != decision for key, decision in article.items()):
        raise ValueError(_INVALID)
    for token, decision in issued.items():
        row = [_ARTICLE_KIND[decision], origin, token]
        if inherited:
            if known.get(proof.digest(row)) != row:
                raise ValueError(_INVALID)
        else:
            _add(records, *row)


def website_safety(db, version, parent, *, candidate):
    """Prepare the candidate before preload. Only activation may change the ledger or history."""
    from .repository import _update_observations
    from .veto_merge import check_official_frames

    known = _read(db)
    held = {digest for kind, digest, _ in known.values() if kind in _UNSAFE}
    prior_articles = candidate and any(kind in _ARTICLE for kind, _, _ in known.values())
    records, limits = {}, Index()
    verified = set()
    for path, url, raw in db.execute(
        f"""SELECT path,url,source FROM documents AS d WHERE version=? AND section<>'Knowledge'
            AND (? OR {knowledge_decisions.SAFETY_FILTER})
            AND source IS NOT (SELECT p.source FROM documents AS p WHERE p.version=? AND p.path=d.path)""",
        (version, candidate and bool(held) or prior_articles, parent),
    ):
        source = json.loads(raw)
        before = len(records)
        _capture_article(db, version, parent, path, url, source, records, known)
        if len(records) > before or prior_articles and source.get("understanding"):
            limits.article_paths.add(path)
        frames = attachment_holds(source, url)
        if candidate:
            fragments = source.get("understanding", {}).get("fragments", ())
            checked = frames.keys() | {frame_key(p) for p in fragments if p.get("sha256") in held
                                        and (p.get("url"), p.get("name")) != (url, "正文.md")}
            if checked:
                check_official_frames(db, version, path, checked, fragments, verified=verified)
        for part in review_safety.pack(frames):
            add_unsafe(records, part, limits)
    if not records.keys() - known.keys() and not (prior_articles and limits.article_paths):
        return
    if limits.article_paths:
        limits.articles = _article_limits(known, records)
    if candidate:
        _seal_website(db, version, limits, candidate=True)
    else:
        _update_observations(db, RECORD, _checked(records))
        return limits


def seal_website_history(db, version, limits):
    for historical in catalog.confirmed(db):
        if historical != version:
            _seal_website(db, historical, limits, candidate=False)


def remember_unsafe(db, part, verdict):
    """Record the physical ban and strengthen matching copies before the epoch advances."""
    from .repository import _check_version, _revoke_reviews, _seal, _update_observations

    digest = part["sha256"]
    records = {}
    limits = Index()
    add_unsafe(records, {**part, "safety": verdict}, limits)
    _update_observations(db, RECORD, _checked(records))
    for version in catalog.confirmed(db):
        changed = False
        for path, encoded in db.execute(
            """SELECT path,source FROM documents WHERE version=? AND section<>'Knowledge'
               AND json_extract(source,'$.understanding') IS NOT NULL AND instr(source,?)>0""",
            (version, digest),
        ):
            source = json.loads(encoded)
            if not limits.on_page(db, version, path, source).seal_unsafe(source["understanding"]):
                continue
            if not changed:
                _check_version(db, version)
            db.execute("UPDATE documents SET source=? WHERE version=? AND path=?", (encode(source), version, path))
            changed = True
        if changed:
            _seal(db, version)
    _revoke_reviews(db, {})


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


def _manual_hit(item, limits, *, load_original=None):
    from .knowledge_store import _claims

    limits = limits.bind(item)
    if limits.missing_safety(item, load_original):
        return True
    original = knowledge_retained._original(item)
    keys = limits.manual.get(original, ())
    opinions = limits.opinions.get(original, ())
    for part in item["fragments"]:
        for fact in part.get("facts", ()):
            if (not _claims(item, part["location"], fact).isdisjoint(keys)
                    or fact in part.get("automatic", ()) and limits.overlaps(original, part["location"], fact)):
                return True
        for decision in part.get("proofs", ()):
            if not proof.supported(decision):
                continue
            position = knowledge_decisions._position(item, decision)
            if (position in opinions or position in keys and (decision["kind"] != "fact"
                    or part["candidates"][decision["index"]] in part.get("facts", ()))):
                return True
    return False


def denied(row, source, limits):
    """An exact veto follows every matching claim. Only machine decisions defer on overlap."""
    if limits.opinion(row, source=source) or limits.unsafe_row(row, source):
        return True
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
    if limits.unsafe and any(limits.unsafe_part(part) and not review_safety.held(part)
                             for part in source.get("understanding", {}).get("fragments", ())):
        return True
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
            if ((include_restricted or not restriction)
                    and _official_hit(source, limits.on_page(db, version, path, source))):
                denied.add(path)
        if denied:
            affected[version] = dict.fromkeys(comparison.affected_paths(comparison.dependents(sources), denied),
                                              REVIEW_RESTRICTION)
    return affected


def _opinion_slots(part, binding):
    """Verify both a private decision and its portable, digest-only placeholder."""
    saved = part.get("opinionVetoes", {})
    marked = [p for p in part.get("proofs", ()) if isinstance(p, dict) and "opinionOnly" in p]
    if not marked and "opinionVetoes" not in part:
        return
    if not proof.valid_inputs(part):
        raise ValueError(_INVALID)
    decisions = {kind: proof.decisions(part, binding, kind) for kind in ("fact", "observation")}
    for row in marked:
        if (not proof.opinion_only(row) or type(row.get("index")) is not int
                or decisions[row["kind"]].get(row["index"]) != row):
            raise ValueError(_INVALID)
        yield row
    for kind, omitted in saved.items():
        for ordinal, digest in omitted.items():
            yield dict(origin=proof.origin(part, binding), kind=kind, index=int(ordinal), digest=digest)


def _check_opinions(db, limits, version=None):
    """The frame exemption is valid only for an exact committed refusal of this inference."""
    for raw, in db.execute(
        """SELECT source FROM documents WHERE (? IS NULL OR version=?)
           AND (instr(source,'"opinionOnly"')>0 OR instr(source,'"opinionVetoes"')>0)""", (version, version),
    ):
        source = json.loads(raw)
        manual = source.get("knowledge")
        item = manual or source.get("understanding", {})
        bound = limits.bind(manual) if manual else limits
        binding = item.get("skipLayout" if manual else "binding")
        for part in item.get("fragments", ()):
            for row in _opinion_slots(part, binding):
                if manual:
                    keys = bound.opinions.get(knowledge_retained._original(item), ())
                    if knowledge_decisions._position(item, row) not in keys:
                        raise ValueError(_INVALID)
                elif not limits.opinion(dict(method="understanding", owner=source.get("identityKey"),
                                              sha256=part.get("sha256"), proof=row), part):
                    raise ValueError(_INVALID)


def check(db, version):
    """Direct staging, startup, activation and rollback must never bypass the normal review path."""
    limits = index(db)
    _check_opinions(db, limits, version)
    if not (limits.manual or limits.rejected or limits.revoked or limits.opinions
            or limits.official_opinions or limits.unsafe or limits.safety):
        return
    for path, section, raw in db.execute(
        """SELECT path,section,source FROM documents WHERE version=? AND restriction=''
           AND (section='Knowledge' OR json_array_length(source,'$.reviewedFacts')>0
                OR (? AND json_extract(source,'$.understanding') IS NOT NULL))""", (version, bool(limits.unsafe)),
    ):
        source = json.loads(raw)
        if (_manual_hit(source["knowledge"], limits, load_original=partial(reviews_cache.original, db))
                if section == "Knowledge" else _official_hit(source, limits.on_page(db, version, path, source))):
            raise ValueError("资料仍引用已撤销或拒绝的核准事实")
