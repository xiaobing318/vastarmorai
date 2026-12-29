"""Merge only restrictions from an existing destination into an isolated, verified replacement."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import database, evidence_projection as proof, official_copies
from vastarmorai_mcp_materials.documents import parse_document
from vastarmorai_mcp_materials.fragment_scope import frame_key, location, veto_scope

from . import (
    catalog, comparison, export_projection, knowledge_decisions, knowledge_retained as retained,
    knowledge_store, knowledge_transfer, ownership, review_safety, reviews_cache, veto, website_drafts,
)
from .schema import encode


_UNMAPPED = "目标资料库的安全限制无法对应到迁入原件，请保留原库"


def _documents(db):
    return db.execute(
        """SELECT d.version,d.path,d.url,d.raw,d.source,d.restriction FROM documents d
           JOIN versions v ON d.version=v.id WHERE v.confirmed=1 ORDER BY d.version,d.path"""
    )


def _original(db, version, path, url, raw, source):
    if "knowledge" in source:
        return retained._original(source["knowledge"])
    owner = source.get("identityKey") or path
    digest = source.get("htmlSha256") or source.get("fingerprint") or proof.digest(raw)
    return proof.digest([owner, url, digest, list(database.link_digests(db, version, path).items())])


def _collect_safety(db, item, key, denied, published, pending):
    """Resolve a retained hash only in a confirmed pair with the same ordered original."""
    saved = pending.get(key, {})
    if not (denied or saved):
        return
    sites = retained.sites(item, load_original=partial(reviews_cache.original, db), reopen=True)
    if denied.keys() - sites.keys():
        raise ValueError(_UNMAPPED)
    for frame, (token, site) in sites.items():
        if frame in denied:
            retained._merge(published[key], site, denied[frame])
        if token in saved:
            retained._merge(published[key], site, saved.pop(token))


def _positions(item, *, prior=None):
    """Relate a layout-bound occurrence to its sealed page and its negative-only scope.

    A new rendering must match the complete sealed page. For withdrawing an
    already issued opinion, the ordered source page and value also identify
    the possible copies even when the raster or the candidate order changed.
    Neither the scope nor the reconstructed token can approve new evidence.
    """
    layout = item.get("skipLayout")
    if not layout:
        return
    manifest = item.get("frameSet", {})
    frames = {f["location"]: f for f in manifest.get("frames", ())}
    anchor = retained._original(item)
    for part in item["fragments"]:
        frame = frames.get(veto_scope(part["location"]))
        # A page, embedded object and crop can share a raster. Each negative
        # still belongs to the exact source fragment, including the archive member.
        locator = proof.origin(dict(part, owner=item["id"]), "")
        physical = None
        if frame:
            physical = proof.digest([manifest["policy"], frame, locator, part.get("visual"),
                                     part.get("channels"), part.get("text", ""), part.get("records", [])])
            page = proof.digest([anchor, locator, {k: v for k, v in frame.items() if k != "digest"}])
        elif not manifest:
            page = physical = proof.digest([anchor, locator])
        decisions = []
        for kind in ("fact", "record", "observation"):
            verified = proof.decisions(part, layout, kind)
            decisions.extend(verified.values())
            # A model proposal can be refused even when it has no independent assessment.
            if physical and kind != "record":
                for i, value in enumerate(proof.values(part, kind)):
                    if value and i not in verified and proof.is_inference(part, kind, i):
                        decisions.append(dict(proof.reference(part, kind, i), kind=kind,
                                              origin=proof.origin(part, layout)))
        if part.get("opinionVetoes"):
            decisions.extend(d for d in veto._opinion_slots(part, layout) if "stage" not in d)
        for decision in decisions:
            token = knowledge_decisions._position(item, decision)
            role = [decision["kind"], decision.get("row", 0), decision["digest"],
                    proof.is_inference(part, decision["kind"], decision["index"])]
            # Preserve the original ordinal even for equal readings on the same page.
            identity = scope = None
            if physical and (frame or role[-1]):
                identity = proof.digest([physical, role[0], decision["index"], *role[1:]])
                scope = proof.digest([page, *role])
            prior_token = None
            if prior:
                prior_token = knowledge_decisions._position(item, dict(decision, origin=proof.origin(part, prior)))
            yield token, identity, scope, prior_token


def _historical(item, prior):
    """Only suppress existing copies. Prefer an exact ordinal over coincident values."""
    exact, related = defaultdict(set), defaultdict(set)
    for token, _, scope, previous in _positions(item, prior=prior):
        if scope:
            exact[previous, scope].add(token)
            related[scope].add(token)
    return exact, related


def _bind(item, requested):
    """Recover a destination denial from a private proof or its exported sparse marker."""
    if not requested or not (layout := item.get("skipLayout")):
        return
    for token, identity, _, _ in _positions(item):
        if token in requested:
            if requested[token] not in (None, (layout, None), (layout, identity)):
                raise ValueError(_UNMAPPED)
            requested[token] = layout, identity
    for tokens in item.get("reviewPositions", {}).values():
        for token in tokens:
            if token in requested and not requested[token]:
                requested[token] = layout, None


def _matches(item):
    matches = defaultdict(list)
    for key, position, _, _ in _positions(item):
        if position:
            matches[position].append(key)
    return matches


def _resolve(matches, identity):
    if len(matches.get(identity, ())) != 1:
        raise ValueError(_UNMAPPED)
    return matches[identity][0]


def _mapped(db, records, positions):
    """Rebind denials before removing approvals, including each confirmed rollback layout."""
    if not positions:
        return records
    result, grouped = {}, defaultdict(list)
    for key, (kind, anchor, token) in records.items():
        if kind in veto._OCCURRENCES:
            grouped[anchor].append((kind, token[0], token[3]) if isinstance(token, list) else (kind, token, None))
        else:
            result[key] = records[key]
    remaining = set(grouped)
    for item in knowledge_decisions.confirmed(db):
        anchor = retained._original(item)
        # The first issue can hold just the original bytes, with no interpretation yet.
        if anchor not in grouped or not (item.get("skipLayout") or item["fragments"]):
            continue
        remaining.discard(anchor)
        incoming = None
        for kind, token, scope in grouped[anchor]:
            binding = positions[anchor][token]
            if not binding:
                raise ValueError(_UNMAPPED)
            layout, identity = binding
            if ((item.get("frameSet") or kind == "manualOpinion") and not scope
                    or bool(identity) != bool(scope)):
                raise ValueError(_UNMAPPED)
            if layout != item.get("skipLayout"):
                if not identity:
                    raise ValueError(_UNMAPPED)
                if incoming is None:
                    incoming = _matches(item)
                token = _resolve(incoming, identity)
            value = [token, item["skipLayout"], identity, scope] if identity else token
            veto._add(result, kind, anchor, value)
    if remaining:
        raise ValueError(_UNMAPPED)
    return result


def _check_queue(path, uid, records):
    """Refuse a replacement that would discard an interrupted negative decision."""
    from . import import_idle, preview_continuity, preview_store
    from .knowledge_intake import _queue

    queue = _queue(path, uid)
    if not queue.exists():
        if preview_continuity.path(queue).exists():
            raise ValueError(_UNMAPPED)
        return website_drafts.Snapshot()
    with import_idle.queue_reader(queue, uid) as history:
        snapshot = website_drafts.read(history)
        if not preview_continuity.verify(history, queue):
            return snapshot
        covered = {value for kind, _, value in records.values() if kind == "preview"}
        images = {value for kind, _, value in records.values() if kind == "image"}
        rejected = {value for kind, _, value in records.values() if kind == "reject"}
        pending = dict(history.execute("SELECT key,digest FROM preview_rejections"))
        disabled = {digest for digest, in history.execute("SELECT digest FROM preview_disabled")}
        bound = {pending[k] for k in rejected & pending.keys()}
        if (not preview_store._holds(history) <= covered or not disabled <= images
                or not set(pending.values()) <= bound & images):
            raise ValueError(_UNMAPPED)
        return snapshot


def limits(db, records):
    """Capture the stopped destination. An unresolved negative must never silently disappear."""
    head = database.read_head(db)
    if head.pending is not None:
        raise ValueError(_UNMAPPED)
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    parked = website_drafts.capture(db, _check_queue(path, head.uuid, records), records)
    holds = knowledge_store.local_holds(db, ownership.registration(path) or {})
    if not knowledge_store._indexed(holds) or knowledge_store.preview_scope_unknown(holds):
        raise ValueError(_UNMAPPED)
    unresolved = set(holds) - {knowledge_store._PREVIEW_INDEX}
    unresolved.difference_update(value[0] if isinstance(value, list) else value
                                 for kind, _, value in records.values() if kind in ("manual", "position", "preview"))
    # A private reading can outlive every edition of its original, even if it
    # never produced a public decision. Keep every hash for _collect_safety to
    # prove on the stopped library or on an exact incoming original.
    inherited = veto._read(db, retained.RECORD)
    if not isinstance(inherited, dict) or not all(inherited.values()):
        raise ValueError(_UNMAPPED)
    safety = {key: retained._checked(values) for key, values in inherited.items()}
    knowledge_transfer._project(path, head.uuid, {}, {}, safety, all_originals=True)
    restricted = set()
    positions = defaultdict(dict)
    for kind, anchor, token in records.values():
        if kind in veto._OCCURRENCES:
            if isinstance(token, list):
                positions[anchor][token[0]] = tuple(token[1:3])
            else:
                positions[anchor].setdefault(token, None)
    indexed = veto.index(db)
    published, official = indexed.safety, defaultdict(dict)
    claimed = veto.restrictions(db, indexed, include_restricted=True)
    verified = set()
    for version, name, url, raw, encoded, reason in _documents(db):
        source = json.loads(encoded)
        if reason and reason != claimed.get(version, {}).get(name):
            restricted.add(_original(db, version, name, url, raw, source))
        if item := source.get("knowledge"):
            if positions:
                _bind(item, positions.get(retained._original(item)))
            if reason:
                unresolved.discard(knowledge_store._hash(item["id"]))
                unresolved.difference_update(knowledge_store._preview_veto(item, ""))
            _collect_safety(db, item, retained._original(item), review_safety.restrictions(item), published, safety)
        elif denied := veto.attachment_holds(source, url):
            key = _original(db, version, name, url, raw, source)
            check_official_frames(db, version, name, denied,
                                  source.get("understanding", {}).get("fragments", ()), verified=verified)
            # Still require this original in the replacement. Only a verified
            # ledger entry can carry the restriction across a missing fragment.
            explicit = official[key]
            for part in review_safety.pack(denied):
                decision = part["safety"]
                if indexed.unsafe_judgment(part) not in ("blocked", decision):
                    frame = frame_key(part)
                    if explicit.get(frame) != "blocked":
                        explicit[frame] = decision
    withdrawn = veto._read(db, "withdrawn")
    if unresolved or not isinstance(withdrawn, dict) or any(not url or v is not True for url, v in withdrawn.items()):
        raise ValueError(_UNMAPPED)
    return dict(records=records, restricted=restricted, withdrawn=withdrawn, published=published, official=official,
                positions=positions, safety={k: v for k, v in safety.items() if v}, parked=parked)


def _manual(item, key, published, evidence, safety):
    knowledge_store._remove(item, set(), evidence)
    if denied := published.get(key):
        # A first edition has no facts to rewrite. The independent ledger
        # remains mandatory and its physical locations are checked in validate.
        if retained.original_only(item):
            return False
        sites = retained.sites(item, load_original=evidence.safety.load_original)
        holds, missing = veto.safety_holds(item, denied, sites, evidence.safety.load_original)
        if missing:
            raise ValueError(_UNMAPPED)
        # Persist only hashes of the incoming layouts. Obsolete layout hashes
        # would prevent a later replacement from proving the same restriction.
        applied = review_safety.restrictions(item)
        for frame, verdict in holds.items():
            if applied.get(frame) not in ("blocked", verdict):
                raise ValueError(_UNMAPPED)
            retained._merge(safety.setdefault(key, {}), sites[frame][0], applied[frame])
    return item["stamp"] != database.pair_stamp(item)


def _attachment_members(db, filename, digest):
    from .product_images import iter_product_images

    data = reviews_cache.original(db, digest)
    return iter_product_images(data) if filename.lower().endswith(".zip") else [(filename, data)]


def check_official_frames(db, version, path, frames, fragments=(), *, verified=None):
    """Resolve physical locations against the supplied edition, never a sibling's copy."""
    from .knowledge_files import iter_fragments

    invalid = "官网附件安全限制无法对应到原件位置"
    links = database.link_digests(db, version, path)
    required = defaultdict(set)
    for url, name, digest, label in frames:
        if not url or not name or not digest or links.get(url) != digest or not label:
            raise ValueError(invalid)
        required[url].add((name, label))
    paragraphs = defaultdict(set)
    for part in fragments:
        key = frame_key(part)
        if key in frames and not location(key[-1]):
            if part.get("visual"):
                raise ValueError(invalid)
            if part.get("text") or not review_safety.held(part):
                paragraphs[key].add(part.get("text"))
    for url, missing in required.items():
        digest = links[url]
        filename = PurePosixPath(urlsplit(url).path).name
        # The owner and link above are always checked. Only reuse a successful
        # visual layout proof within this one candidate's write transaction.
        stamp = None
        if verified is not None and not paragraphs and all(location(label) for _, label in missing):
            stamp = proof.digest([version, digest, filename, sorted(missing)])
            if stamp in verified:
                continue
        for name, contents in _attachment_members(db, filename, digest):
            if not any(member == name for member, _ in missing):
                continue
            for part in iter_fragments(name, contents, outline=True, outline_text=bool(paragraphs)):
                frame = location(part["location"])
                label = frame or part["location"]
                if (name, label) not in missing or frame and not part["visual"]:
                    continue
                text = paragraphs.get((url, name, digest, label))
                if text and text != {part.get("text")}:
                    raise ValueError(invalid)
                missing.remove((name, label))
        if missing:
            raise ValueError(invalid)
        if stamp is not None and len(verified) < 512:
            verified.add(stamp)


def _pending_official(db, official, records):
    """Prove missing copies before computing restrictions for all retained editions."""
    pending = set()
    if any(official.values()):
        for version, path, url, raw, encoded, _ in _documents(db):
            source = json.loads(encoded)
            if "knowledge" in source or "understanding" in source:
                continue
            key = _original(db, version, path, url, raw, source)
            if official.get(key) and key not in pending:
                check_official_frames(db, version, path, official[key])
                for part in review_safety.pack(official[key]):
                    veto.add_unsafe(records, part)
                pending.add(key)
    return pending


def _unread_attachment(db, url, digest, required, names, recorded):
    """Resolve unseen pages of a confirmed member or a wholly unread attachment."""
    from .knowledge_files import iter_fragments

    filename = PurePosixPath(urlsplit(url).path).name
    missing = required.copy()
    for name, contents in _attachment_members(db, filename, digest):
        present = names is None or name in names
        if not present and missing.isdisjoint(recorded):
            continue
        for part in iter_fragments(name, contents, outline=True):
            scope = veto._safety_scope(dict(part, url=url, name=name))
            if scope and (not location(part["location"]) or part["visual"]):
                token = knowledge_store.preview_hold(digest, scope)
                if present or token in recorded:
                    missing.discard(token)
    if missing:
        raise ValueError(_UNMAPPED)


def _website_evidence(db, groups):
    """Prove the ledger against linked originals and verify each sparse copy's own positions."""
    local, restricted = veto.Index(), veto.Index()
    if not groups:
        return local, restricted
    required = defaultdict(set)
    for (_, digest), keys in groups.items():
        alias = knowledge_store.preview_hold(digest, None)
        # An alias guard has no position of its own. Neither a lone guard
        # nor a whole-asset ban can be interpreted as a physical location.
        if alias not in keys or len(keys) == 1 or knowledge_store.preview_hold(digest, "") in keys:
            raise ValueError(_UNMAPPED)
        required[digest].update(keys - {alias})
    proved, names = defaultdict(set), defaultdict(set)
    unlocated, verified = set(), set()
    for version, path, raw, links in db.execute(
        """WITH affected AS (
               SELECT version,path,json_group_object(url,digest) AS assets FROM assets JOIN links USING(version,url)
               WHERE digest IN (SELECT value FROM json_each(?)) GROUP BY version,path)
           SELECT d.version,d.path,d.source,a.assets FROM documents d
           JOIN versions v ON v.id=d.version LEFT JOIN affected a ON a.version=d.version AND a.path=d.path
           WHERE v.confirmed=1 AND d.section<>'Knowledge'
             AND (a.assets IS NOT NULL OR instr(d.source,'"reviewedFacts"')>0)""", (encode(sorted(required)),),
    ):
        source = json.loads(raw)
        copy = source.get("understanding", {})
        origins = {proof.origin(p, copy["binding"]) for p in copy.get("fragments", ())
                   if p.get("sha256") in required}
        # An unlocated or manually approved transcript still requires the
        # normal whole-document restriction if it depends on this attachment.
        for row in source.get("reviewedFacts", ()):
            if (row["status"] == "approved" and row["sha256"] in required
                    and not (row.get("automatic") and row.get("method") == "understanding"
                             and row.get("proof", {}).get("origin") in origins)):
                unlocated.add(row["sha256"])
        for url, digest in official_copies.available(source, json.loads(links or "{}")).items():
            # The copy can cover only the body or another linked attachment.
            # Its own verified URL and bytes must then prove the missing hold.
            tokens = proved[url, digest]
            parts = [p for field in ("fragments", "skipped") for p in copy.get(field, ())
                     if p.get("sha256") == digest and p.get("url") == url]
            if not parts:
                continue
            frames = {frame_key(p) for p in parts}
            check_official_frames(db, version, path, frames, copy["fragments"], verified=verified)
            tokens.update(knowledge_store.preview_hold(digest, veto._safety_scope(p)) for p in parts)
            names[url, digest].update(p["name"] for p in parts)
    incoming = None
    for (url, digest), tokens in proved.items():
        if missing := required[digest] - tokens:
            members = names.get((url, digest))
            recorded = set()
            if members and urlsplit(url).path.lower().endswith(".zip"):
                # A sibling cannot identify an omitted archive member. A
                # single-edition export can still carry its exact denial.
                if incoming is None:
                    incoming = defaultdict(set)
                    for kind, anchor, key in veto._checked(veto._read(db)).values():
                        if kind in veto._UNSAFE:
                            incoming[kind, anchor].add(key)
                for kind in veto._UNSAFE:
                    keys = incoming[kind, digest]
                    if knowledge_store.preview_hold(digest, None) in keys:
                        recorded.update(keys)
            _unread_attachment(db, url, digest, missing, members, recorded)
    if required.keys() - {digest for _, digest in proved}:
        raise ValueError(_UNMAPPED)
    for (kind, digest), keys in groups.items():
        limits = restricted if digest in unlocated else local
        for key in keys:
            limits.hold_attachment(digest, key, kind)
    return local, restricted


def _official(source, denied):
    # Require the same physical member and position. A different interpretation
    # with no corresponding frame cannot safely inherit an old exception.
    copy = source.get("understanding", {})
    existing = review_safety.restrictions(copy, source.get("summaryDisposition", {}))
    if all(existing.get(frame) in (value, "blocked") for frame, value in denied.items()):
        return False
    frames = {frame_key(p) for name in ("fragments", "skipped") for p in copy.get(name, ())}
    if denied.keys() - frames:
        raise ValueError(_UNMAPPED)
    review_safety.seal(copy, {"_holds": review_safety.pack(denied)})
    return True


def _transfer_stamps(db, changes):
    from .repository import _update_observations

    inherited = knowledge_transfer._checked(veto._read(db, knowledge_transfer.RECORD))
    if not changes or not inherited:
        return
    moved = {before: False for before, (_, after) in changes.items() if before != after and before in inherited}
    for before, (_, after) in changes.items():
        if (before != after and before in inherited and inherited.get(after) != "waiting"
                and moved.get(after) != "waiting"):
            moved[after] = inherited[before]
    _update_observations(db, knowledge_transfer.RECORD, moved)


def merge(db, target):
    """Only the incoming scratch copy is writable. The caller rolls it back on any mismatch."""
    from .repository import _check_version, _fields, _restrict_versions, _seal, _update_observations

    if not target:
        return
    incoming = database.read_head(db)
    if incoming.pending is not None:
        raise ValueError(_UNMAPPED)
    required = target["records"] | website_drafts.require(db, target["parked"])
    records, revoked = veto._scoped(required, veto._scope(db, records=required, require_articles=True))
    if records != required:
        raise ValueError(_UNMAPPED)
    records = _mapped(db, records, target["positions"])
    website = defaultdict(set)
    for kind, anchor, token in records.values():
        if kind in veto._UNSAFE:
            website[kind, anchor].add(token)
    physical, page_holds = _website_evidence(db, website)
    published = target["published"]
    if target["safety"]:
        # A private checkpoint can name a layout present only in the incoming
        # library. Prove it before applying the constraint to any rollback copy.
        published = defaultdict(dict, {k: v.copy() for k, v in published.items()})
        pending = {k: v.copy() for k, v in target["safety"].items()}
        for item in knowledge_decisions.confirmed(db):
            _collect_safety(db, item, retained._original(item), {}, published, pending)
        if any(pending.values()):
            raise ValueError(_UNMAPPED)
    matches = target["restricted"] | target["official"].keys() | published.keys()
    records = records.copy()
    pending_official = _pending_official(db, target["official"], records)
    for original, rows in published.items():
        for site, verdict in rows.items():
            veto.add_safety(records, original, site, verdict)
    safety = veto._read(db, retained.RECORD)
    before = db.total_changes
    _update_observations(db, veto.RECORD, records)
    _update_observations(db, "revokedReviews", revoked)
    if physical.unsafe:
        for version in catalog.confirmed(db):
            veto._seal_website(db, version, physical, candidate=False)
    evidence = knowledge_decisions.history(db)
    restrictions = veto.restrictions(db, evidence.denials)
    stamps, dirty, sources = {}, set(), defaultdict(dict)
    urls = target["withdrawn"].keys() - veto._read(db, "withdrawn").keys()
    assets = defaultdict(set)
    if urls:
        for version, path, url in db.execute("SELECT version,path,url FROM links"):
            if url in urls:
                assets[version, path].add(url)
    for version, name, url, raw, encoded, reason in _documents(db):
        source = json.loads(encoded)
        key = _original(db, version, name, url, raw, source)
        matches.discard(key)
        deny = key in target["restricted"]
        if url in target["withdrawn"] or assets[version, name]:
            urls.discard(url)
            urls.difference_update(assets[version, name])
            deny = True
        if item := source.get("knowledge"):
            if _manual(item, key, published, evidence, safety):
                if version not in dirty:
                    _check_version(db, version)
                dirty.add(version)
                raw, projected, fields = export_projection._manual(name, item, stamps)
                db.execute("UPDATE documents SET raw=?,source=?,status=? WHERE version=? AND path=?",
                           (raw, encode(projected), fields[3], version, name))
        else:
            sources[version][name] = comparison.with_endpoint(source, url)
            frames = target["official"].get(key)
            pending = key in pending_official and "understanding" not in source
            stronger = bool(frames) and not pending and _official(source, frames)
            deny |= stronger
            copy = source.get("understanding")
            scoped = evidence.denials.on_page(db, version, name, source)
            located = physical.on_page(db, version, name, source)
            resealed = copy and (page_holds.on_page(db, version, name, source).seal_unsafe(copy)
                                 or located.unsafe and any(located.unsafe_part(p) for p in copy["fragments"]))
            if copy and veto.seal_article(db, version, name, raw, url, source, evidence.denials):
                resealed = True
            if stronger or resealed or veto._official_hit(source, scoped):
                # An incoming approval becomes private under the destination's decision.
                # Remove the original excerpt and obsolete proof even from rollback copies.
                updated, projected = export_projection._official(
                    db, version, name, raw, source, veto.REVIEW_RESTRICTION)
                result = encode(projected)
                if updated != raw or result != encoded:
                    if version not in dirty:
                        _check_version(db, version)
                    dirty.add(version)
                    fields = _fields(name, parse_document(name, updated))
                    db.execute("UPDATE documents SET raw=?,source=?,section=?,title=?,url=?,status=?,verified=? "
                               "WHERE version=? AND path=?", (updated, result, *fields, version, name))
        if deny and not reason:
            restrictions.setdefault(version, {})[name] = "已保留目标资料库的使用限制"
    if matches or urls:
        raise ValueError(_UNMAPPED)
    _update_observations(db, retained.RECORD, safety)
    for version in dirty:
        _seal(db, version)
    _transfer_stamps(db, stamps)
    for version, paths in restrictions.items():
        for name in comparison.affected_paths(comparison.dependents(sources[version]), set(paths)):
            paths.setdefault(name, "已保留目标资料库的关联资料限制")
    if restrictions or target["withdrawn"] or db.total_changes != before:
        _restrict_versions(db, restrictions, target["withdrawn"])
    veto.validate(db, portable=True)
    for version in catalog.confirmed(db):
        veto.check(db, version)
