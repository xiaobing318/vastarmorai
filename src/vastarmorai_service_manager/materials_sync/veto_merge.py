"""Merge only restrictions from an existing destination into an isolated, verified replacement."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_mcp_materials.documents import parse_document
from vastarmorai_mcp_materials.fragment_scope import frame_key, veto_scope

from . import (
    catalog, comparison, export_projection, knowledge_decisions, knowledge_retained as retained,
    knowledge_store, knowledge_transfer, ownership, review_safety, veto,
)
from .schema import encode


_UNMAPPED = "目标资料库的安全限制无法对应到迁入原件，请保留原库"


def _documents(db):
    for row in db.execute(
        """SELECT d.version,d.path,d.url,d.raw,d.source,d.restriction FROM documents d
           JOIN versions v ON d.version=v.id WHERE v.confirmed=1 ORDER BY d.version,d.path"""
    ):
        version, path, url, raw, source, restriction = row
        yield version, path, url, raw, json.loads(source), restriction


def _original(db, version, path, url, raw, source):
    if "knowledge" in source:
        return retained._original(source["knowledge"])
    owner = source.get("identityKey") or path
    digest = source.get("htmlSha256") or source.get("fingerprint") or proof.digest(raw)
    return proof.digest([owner, url, digest, list(database.link_digests(db, version, path).items())])


def _sites(item):
    """Bind the layout-specific hash to a verified physical location of this original."""
    if not (layout := item.get("skipLayout")):
        return {}
    sealed = {}
    for frame, position in knowledge_decisions._sealed_positions(item):
        if sealed.setdefault(frame, position) != position:
            raise ValueError(_UNMAPPED)
    frames = {frame_key(p) for p in (*item["fragments"], *item.get("skipDetails", ()))}
    result = {}
    for frame in frames:
        token = retained._frame(layout, frame)
        # Plain text and unsealed fragments require an exact layout match.
        site = proof.digest(["sealed", sealed[frame]]) if frame in sealed else token
        result[frame] = token, site
    if len({site for _, site in result.values()}) != len(result):
        raise ValueError(_UNMAPPED)
    return result


def _collect_safety(item, key, denied, published, pending):
    """Resolve a retained hash only in a confirmed pair with the same ordered original."""
    saved = pending.get(key, {})
    if not (denied or saved):
        return
    sites = _sites(item)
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
    from . import preview_continuity, preview_store
    from .knowledge_intake import _queue

    queue = _queue(path, uid)
    if not queue.exists():
        if preview_continuity.path(queue).exists():
            raise ValueError(_UNMAPPED)
        return
    with preview_store.history(queue, uid) as history:
        if history is None:
            return
        covered = {value for kind, _, value in records.values() if kind == "preview"}
        images = {value for kind, _, value in records.values() if kind == "image"}
        rejected = {value for kind, _, value in records.values() if kind == "reject"}
        pending = dict(history.execute("SELECT key,digest FROM preview_rejections"))
        disabled = {digest for digest, in history.execute("SELECT digest FROM preview_disabled")}
        bound = {pending[k] for k in rejected & pending.keys()}
        if (not preview_store._holds(history) <= covered or not disabled <= images
                or not set(pending.values()) <= bound & images):
            raise ValueError(_UNMAPPED)


def limits(db, records):
    """Capture the stopped destination. An unresolved negative must never silently disappear."""
    head = database.read_head(db)
    if head.pending is not None:
        raise ValueError(_UNMAPPED)
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    _check_queue(path, head.uuid, records)
    holds = knowledge_store.local_holds(db, ownership.registration(path) or {})
    if not knowledge_store._indexed(holds) or knowledge_store.preview_scope_unknown(holds):
        raise ValueError(_UNMAPPED)
    unresolved = set(holds) - {knowledge_store._PREVIEW_INDEX}
    unresolved.difference_update(value[0] if isinstance(value, list) else value
                                 for kind, _, value in records.values() if kind in ("manual", "position", "preview"))
    inherited = veto._read(db, retained.RECORD)
    safety = retained.scope(db, encode(inherited))
    if set(inherited) - safety.keys():
        raise ValueError(_UNMAPPED)
    # Read the exact queue identity and only verified negative frame outcomes.
    knowledge_transfer._project(path, head.uuid, {}, {}, safety)
    restricted = set()
    positions = defaultdict(dict)
    for kind, anchor, token in records.values():
        if kind in veto._OCCURRENCES:
            if isinstance(token, list):
                positions[anchor][token[0]] = tuple(token[1:3])
            else:
                positions[anchor].setdefault(token, None)
    published, official = defaultdict(dict), defaultdict(dict)
    claimed = veto.restrictions(db, veto.index(db), include_restricted=True)
    for version, name, url, raw, source, reason in _documents(db):
        if reason and reason != claimed.get(version, {}).get(name):
            restricted.add(_original(db, version, name, url, raw, source))
        if item := source.get("knowledge"):
            if positions:
                _bind(item, positions.get(retained._original(item)))
            if reason:
                unresolved.discard(knowledge_store._hash(item["id"]))
                unresolved.difference_update(knowledge_store._preview_veto(item, ""))
            _collect_safety(item, retained._original(item), review_safety.restrictions(item), published, safety)
        elif denied := review_safety.restrictions(source.get("understanding", {}), source.get("summaryDisposition", {})):
            key = _original(db, version, name, url, raw, source)
            for frame, decision in denied.items():
                retained._merge(official[key], proof.digest(frame), decision)
    withdrawn = veto._read(db, "withdrawn")
    if unresolved or not isinstance(withdrawn, dict) or any(not url or v is not True for url, v in withdrawn.items()):
        raise ValueError(_UNMAPPED)
    return dict(records=records, restricted=restricted, withdrawn=withdrawn, published=published, official=official,
                positions=positions, safety={k: v for k, v in safety.items() if v})


def _manual(item, key, published, evidence, safety):
    if denied := published.get(key):
        sites = _sites(item)
        if denied.keys() - {site for _, site in sites.values()}:
            raise ValueError(_UNMAPPED)
        holds = {frame: denied[site] for frame, (_, site) in sites.items() if site in denied}
        review_safety.seal(item, {"_holds": review_safety.pack(holds)}, manual=True)
        # Persist only hashes of the incoming layouts. Obsolete layout hashes
        # would prevent a later replacement from proving the same restriction.
        applied = review_safety.restrictions(item)
        for frame, verdict in holds.items():
            if applied.get(frame) not in ("blocked", verdict):
                raise ValueError(_UNMAPPED)
            retained._merge(safety.setdefault(key, {}), sites[frame][0], applied[frame])
    knowledge_store._remove(item, set(), evidence)
    return item["stamp"] != database.pair_stamp(item)


def _official(source, denied):
    # Require the same physical member and position. A different interpretation
    # with no corresponding frame cannot safely inherit an old exception.
    copy = source.get("understanding", {})
    existing = review_safety.restrictions(copy, source.get("summaryDisposition", {}))
    present = {proof.digest(frame): value for frame, value in existing.items()}
    if all(present.get(frame) in (value, "blocked") for frame, value in denied.items()):
        return False
    frames = {proof.digest(frame_key(p)): frame_key(p)
              for name in ("fragments", "skipped") for p in copy.get(name, ())}
    if denied.keys() - frames.keys():
        raise ValueError(_UNMAPPED)
    review_safety.seal(copy, {"_holds": review_safety.pack({frames[k]: v for k, v in denied.items()})})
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
    records, revoked = veto._scoped(target["records"], veto._scope(db))
    if records != target["records"]:
        raise ValueError(_UNMAPPED)
    records = _mapped(db, records, target["positions"])
    published = target["published"]
    if target["safety"]:
        # A private checkpoint can name a layout present only in the incoming
        # library. Prove it before applying the constraint to any rollback copy.
        published = defaultdict(dict, {k: v.copy() for k, v in published.items()})
        pending = {k: v.copy() for k, v in target["safety"].items()}
        for item in knowledge_decisions.confirmed(db):
            _collect_safety(item, retained._original(item), {}, published, pending)
        if any(pending.values()):
            raise ValueError(_UNMAPPED)
    matches = target["restricted"] | target["official"].keys() | published.keys()
    safety = veto._read(db, retained.RECORD)
    before = db.total_changes
    _update_observations(db, veto.RECORD, records)
    _update_observations(db, "revokedReviews", revoked)
    evidence = knowledge_decisions.history(db)
    restrictions = veto.restrictions(db, evidence.denials)
    stamps, dirty, sources = {}, set(), defaultdict(dict)
    urls = target["withdrawn"].keys() - veto._read(db, "withdrawn").keys()
    assets = defaultdict(set)
    if urls:
        for version, path, url in db.execute("SELECT version,path,url FROM links"):
            if url in urls:
                assets[version, path].add(url)
    for version, name, url, raw, source, reason in _documents(db):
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
            stronger = bool(frames) and _official(source, frames)
            deny |= stronger
            if stronger or veto._official_hit(source, evidence.denials):
                # An incoming approval becomes private under the destination's decision.
                # Remove the original excerpt and obsolete proof even from rollback copies.
                if version not in dirty:
                    _check_version(db, version)
                dirty.add(version)
                raw, projected = export_projection._official(db, version, name, raw, source, veto.REVIEW_RESTRICTION)
                fields = _fields(name, parse_document(name, raw))
                db.execute("UPDATE documents SET raw=?,source=?,section=?,title=?,url=?,status=?,verified=? "
                           "WHERE version=? AND path=?", (raw, encode(projected), *fields, version, name))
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
