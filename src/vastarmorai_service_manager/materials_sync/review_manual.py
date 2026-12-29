"""Review model opinions in one sealed, manually supplied original."""

from collections import Counter
from concurrent.futures import CancelledError
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from hashlib import sha256
import json
import re
import sqlite3

from vastarmorai_mcp_materials import database, database_index, evidence_projection as proof
from vastarmorai_mcp_materials import knowledge, knowledge_conflicts, knowledge_metrics, knowledge_previews
from vastarmorai_mcp_materials import official_previews, preview_observations
from vastarmorai_mcp_materials.fragment_scope import frame_key, unavailable_frames

from . import catalog, knowledge_decisions, knowledge_files, knowledge_frames, knowledge_projection
from . import knowledge_retained, knowledge_store as store, knowledge_transfer, review_overlap, review_safety, veto
from . import preview_continuity, preview_policy, preview_raster, preview_store
from .knowledge_images import chart_pair
from .knowledge_intake import Intake
from .pipeline import constraints, contracts
from .pipeline.decisions import project_facts, proof_for_action
from .schema import writer


_STALE = "录入资料版本、意见或可用操作已变化，请刷新后核对"


@dataclass(frozen=True)
class _Point:
    item: dict
    fragment: int
    kind: str
    index: int
    text: str
    decision: dict

    @property
    def part(self):
        return self.item["fragments"][self.fragment]

    @cached_property
    def witness(self):
        # Conflict checks, eligibility and display read the same detached proof.
        # Every read and every replacement proof gets a new point.
        return _witness(self)

    @property
    def position(self):
        return knowledge_decisions._position(self.item, self.decision)

    @property
    def key(self):
        return proof.digest(["manual", knowledge_retained._original(self.item), self.position])

    def location(self):
        return dict(document=self.item["id"], fragment=self.fragment, location=self.part["location"],
                    kind=self.kind, index=self.index, digest=self.decision["digest"])


def _points(item):
    """Keep source indices, even across repeated values and sparse portable copies."""
    layout = item.get("skipLayout")
    if not layout:
        return
    for number, part in enumerate(item["fragments"]):
        if "proofs" not in part:
            continue
        for kind in ("fact", "observation"):
            verified = proof.decisions(part, layout, kind)
            for index, text in enumerate(proof.values(part, kind)):
                if not text or not proof.is_inference(part, kind, index):
                    continue
                decision = verified.get(index)
                if decision is None:
                    # A missing assessment identifies a candidate but grants no approval.
                    decision = dict(proof.reference(part, kind, index), kind=kind,
                                    origin=proof.origin(part, layout), location=part["location"])
                yield _Point(item, number, kind, index, text, decision)


def _observations(part, layout):
    values = proof.values(part, "observation")
    decisions = proof.decisions(part, layout, "observation")
    remaining = {v for i, v in enumerate(values) if v and not proof.opinion_only(decisions.get(i))}
    allowed = [v for v in part.get("observations", ()) if v in remaining]
    if allowed:
        part["observations"] = allowed
    else:
        part.pop("observations", None)
        part.pop("observationModel", None)
    if remaining - set(allowed):
        part["unconfirmedObservations"] = True
    else:
        part.pop("unconfirmedObservations", None)


def _limits(part):
    return {key: set(part.get(key, ())) for key in ("facts", "approved", "automatic")}


def _retain(part, limits):
    # Rebuilding the lists from proofs may rediscover an older, separately withheld
    # literal. A decision about an opinion must never restore that other occurrence.
    for key, allowed in limits.items():
        if key in part:
            part[key] = [value for value in part[key] if value in allowed]


def suppress(item, denials):
    """Apply the durable veto to each edition, without issuing a veto on its pixels."""
    positions = denials.opinions.get(knowledge_retained._original(item))
    if not positions:
        return False
    layout = item.get("skipLayout")
    changed = set()
    for point in _points(item):
        part, decision = point.part, point.decision
        if (point.position not in positions or proof.opinion_only(decision)
                or decision.get("manual") == "rejected"):
            continue
        if point.kind == "observation":
            part.setdefault("observationCandidates", list(proof.values(part, point.kind)))
        if "stage" not in decision:
            decision = proof.manual(part, layout, point.kind, point.index, "rejected")
            part["proofs"].append(decision)
        decision.pop("manual", None)
        decision.update(opinionOnly=True, withheld=True)
        changed.add((point.fragment, point.kind))
    for number, kind in sorted(changed):
        part = item["fragments"][number]
        if kind == "fact":
            allowed = _limits(part)
            project_facts(part, layout, part.get("deferred", {}))
            _retain(part, allowed)
        else:
            _observations(part, layout)
    return bool(changed)


def _witness(point):
    """An uncertain alignment needs an independently located witness, too."""
    decision = point.decision
    if decision.get("stage") != "verify" or decision.get("withheld"):
        return ""
    index = decision["evidence"]
    witnesses = point.part.get("witnesses", {}).get(point.kind)
    if not isinstance(witnesses, list) or not 0 <= index < len(witnesses):
        return ""
    value = witnesses[index]
    if (not isinstance(value, str) or not knowledge._public(value) or review_safety.FORGED.search(value)
            or proof.digest(value) != decision.get("evidenceDigest")
            or point.part.get("visual") and not decision.get("blindInput")
            or constraints.inconsistent(point.text, value)):
        return ""
    return value


def _permitted(point, excluded):
    item, part = point.item, point.part
    return (item.get("state") == "ready" and not item.get("restriction")
            and part.get("safety") == "allowed" and frame_key(part) not in excluded
            and part.get("owner", item["id"]) == item["id"]
            and proof.complete_inputs(item, part, official=False, layout=item["skipLayout"], position=point.fragment)
            and knowledge._public(point.text) and not review_safety.FORGED.search(point.text)
            and (point.kind == "fact" or preview_observations.valid(point.text)))


def _guideable(point):
    part, item, n = point.part, point.item, point.fragment
    return (part.get("visual") and not part.get("records") and not part.get("chart") and item.get("model")
            and part.get("channels", {}).get("image") and isinstance(part.get("inputDigest"), str)
            and re.fullmatch("[0-9a-f]{64}", part["inputDigest"])
            and len(item.get("skipped", ())) == len(item.get("skipDetails", ()))
            and not (n and chart_pair(item["fragments"][n - 1], part)))


def _status(point, permitted, conflicts):
    """Return the decision, actions, explanation and workbench queue independently."""
    item, part, decision = point.item, point.part, point.decision
    if item.get("restriction"):
        return "revoked", [], "原件已撤下", None
    if proof.opinion_only(decision):
        return "rejected", [], "已保留原件并拒绝此观点", None
    if (decision.get("manual") == "rejected"
            or point.kind == "fact" and any(knowledge_metrics.veto_key(t) == knowledge_metrics.veto_key(point.text)
                                            for t in part.get("rejected", ()))):
        return "revoked", [], "此位置已有明确否决", None
    if not permitted:
        return "blocked", [], "原件不完整或受限", "restricted"
    choices = ["original", "guide"] if _guideable(point) else ["original"]
    reason = part.get("deferred", {}).get(point.text, "")
    if (decision.get("decision") == "conflict" or "冲突" in reason
            or (item["id"], point.fragment, decision["digest"]) in conflicts):
        return "blocked", [], "现有证据互相冲突", "conflict"
    if "stage" in decision and proof.supported(decision):
        return "approved", choices, "", None if "manual" in decision else "automatic"
    queue = "pending" if reason == review_overlap.REASON else "deferred"
    if (decision.get("decision") != "uncertain" or not point.witness
            or point.kind == "fact" and (proof.needs_heading(part, point.index) or part.get("worksheet"))):
        return "blocked", choices, reason if queue == "pending" else "缺少可独立核对的原件依据", queue
    return "pending", ["accept", *choices], reason if queue == "pending" else "请对照原件与独立复核依据", queue


def _head(db, version, revision):
    head, _ = catalog.selection(db, version, revision)
    if (type(version) is not int or head.active != version or head.revision != revision
            or head.pending is not None):
        raise catalog.StaleRevision(_STALE)
    return head


def _candidates(repository, version, revision, *, document=None, conflicts=None):
    """Check pending proposals against the same dataset before offering or accepting them."""
    points, views = [], {}
    with database.reader(repository.path) as db:
        _head(db, version, revision)
        query = "SELECT source,restriction FROM documents WHERE version=? AND section='Knowledge'"
        args = (version,)
        if document is not None:
            query += " AND path=?"
            args += (store._path(document),)
        for source, restriction in db.execute(query + " ORDER BY title,path", args):
            item = json.loads(source)["knowledge"]
            if item["stamp"] != database.pair_stamp(item) or document is not None and item["id"] != document:
                raise catalog.StaleRevision(_STALE)
            item["restriction"] = restriction
            if document is None:
                view = views[item["id"]] = database.serving_pair(item)
            excluded = unavailable_frames(item)
            for point in _points(item):
                permitted = _permitted(point, excluded)
                points.append((point, permitted))
                if (document is None and permitted and point.kind == "fact"
                        and point.decision.get("decision") == "uncertain"
                        and "manual" not in point.decision and point.witness):
                    view["fragments"][point.fragment].setdefault("facts", []).append(point.text)
    if document is None:
        if conflicts is None:
            conflicts = set()
        conflicts.update((owner, number, proof.digest(value))
                         for (owner, number), values in knowledge_conflicts.disputes(views).items()
                         for value in values)
    for point, permitted in points:
        yield point, permitted, _status(point, permitted, conflicts)


def _positions(candidates):
    """Remove only this administrative pending-opinion gate, never a physical image veto."""
    requested, excluded = {}, set()
    for point, permitted, (_, choices, _, _) in candidates:
        pos = point.item["id"], point.fragment
        if proof.opinion_only(point.decision):
            continue
        if (not permitted or not choices or point.part.get("rejected")
                or any((d.get("manual") == "rejected" or d.get("decision") == "conflict")
                       and not proof.opinion_only(d) for d in point.part.get("proofs", ()))):
            excluded.add(pos)
        elif _guideable(point):
            requested[pos] = point
    return requested, excluded


def _name(item):
    return item["name"].split("?", 1)[0].rsplit("/", 1)[-1][:256] or "网页资料"


@dataclass(frozen=True)
class _Index:
    counts: Counter
    conflicts: frozenset
    requested: frozenset
    excluded: frozenset


@lru_cache(maxsize=4)
def _index(repository, version, revision):
    """Keep counts, disputes and physical positions. Never cache unpublished text or grants."""
    conflicts, counts = set(), Counter()
    candidates = list(_candidates(repository, version, revision, conflicts=conflicts))
    for point, _, (_, _, _, queue) in candidates:
        counts[point.item["id"], _name(point.item), queue] += 1
    requested, excluded = _positions(candidates)
    return _Index(counts, frozenset(conflicts), frozenset(requested), frozenset(excluded))


def summaries(repository, head):
    return _index(repository, head.active, head.revision).counts


def _document(repository, head, document):
    index = _index(repository, head.active, head.revision) if document is not None else None
    candidates = list(_candidates(repository, head.active, head.revision, document=document,
                                  conflicts=index.conflicts if index else None))
    requested, excluded = _positions(candidates)
    model = next(iter(requested.values())).item["model"] if requested else None
    if index:
        excluded.update(index.excluded)
    try:
        previews = preview_access(repository, head, requested, excluded, model,
                                  eligible=index.requested if index else None)
    except (OSError, ValueError, sqlite3.Error):
        previews = {}
    return candidates, previews


@lru_cache(maxsize=2)
def _intake(repository, uid):
    # preview_store.view rechecks the queue, barriers, local denials and policy on each call.
    intake = Intake(repository)
    if intake.uid != uid:
        raise catalog.StaleRevision(_STALE)
    return intake


@lru_cache(maxsize=2)
def _uninitialized(intake, revision, model, official):
    source = database.snapshot(intake.repository.path)
    if source.head.revision != revision or source.head.pending is not None:
        raise catalog.StaleRevision(_STALE)
    snapshot = database_index.build_snapshot(source)
    frames = preview_store._frames(intake, snapshot, model)
    limits = (official_previews.blocked(snapshot, set()) if official
              else knowledge_previews.blocked(snapshot.knowledge))
    limits.update(pos for pos, frame in frames.items() if frame.official != official)
    return frames, limits


def preview_access(repository, head, requested, excluded, model, *, official=False, eligible=None):
    """Administrative previews share physical holds and veto aliases across both intake routes."""
    if not requested:
        return {}
    excluded = set(excluded)
    intake = _intake(repository, head.uuid)
    policy = None
    if intake.path.exists():
        with preview_store.history(intake.path, intake.uid) as db:
            if db is not None:
                policy = preview_policy.read(db)
    elif preview_continuity.path(intake.path).exists():
        return {}
    if policy:
        state = preview_store.view(intake, head.revision, policy.model or model, read_only=True)
        if state.unknown or state.policy != policy or official and state.rejected is None:
            return {}
        frames, banned, holds = state.frames, state.banned, state.holds
        limits = state.exclusions
    else:
        # A newly imported library can precede the first private preview queue.
        # Do not create it on a read or ignore portable denials in that interval.
        with database.reader(repository.path) as db:
            _head(db, head.active, head.revision)
            banned, holds = veto.previews(db)
        holds |= store.preview_holds(repository.path, head.uuid)
        frames, limits = _uninitialized(intake, head.revision, model, official)
    excluded.update(limits - (eligible if eligible is not None else requested.keys()))
    blocked = preview_store._blocked_frames(intake, head.revision, frames, excluded, banned, holds)
    return {pos: p for pos, p in requested.items()
            if pos in frames and frames[pos].official == official and frames[pos].key not in blocked}


def rows(repository, *, document=None):
    """Return bounded administrator views. Never embed an original or a private draft."""
    head = repository.head()
    candidates, previews = _document(repository, head, document)
    catalog.ensure(repository.path, revision=head.revision)
    for point, permitted, (status, choices, reason, queue) in candidates:
        part, item = point.part, point.item
        name = _name(item)
        original = dict(name=name, sha256=item["digest"], visual=bool(part.get("visual")))
        row = dict(itemId=point.key, document=item["id"], title=name, location=part["location"],
                   text=point.text[:1600] if permitted else "受限内容", status=status, choices=choices,
                   reason=reason, original=original, queue=queue)
        if queue == "automatic":
            row["state"] = "automatic"
        if permitted:
            if choices and (item["id"], point.fragment) in previews:
                row["previewIndex"] = point.fragment
            if (text := part.get("text")) and knowledge._public(text):
                original["text"] = text[:1600]
            if records := part.get("records"):
                original["records"] = [r for r in records[:4] if knowledge_metrics.valid_record(r)]
            if witness := point.witness:
                row["basis"] = witness[:600]
        yield row


def _select(repository, version, revision, decisions):
    if (type(version) is not int or not isinstance(revision, str) or not decisions
            or any(not isinstance(uid, str) for uid in decisions)):
        raise ValueError("请按当前版本选择模型观点")
    found = {}
    for point, _, (_, choices, _, _) in _candidates(repository, version, revision):
        uid = point.key
        if uid not in decisions:
            continue
        if uid in found or decisions[uid] not in choices:
            raise catalog.StaleRevision(_STALE)
        if decisions[uid] == "accept":
            proof_for_action(point.part, "approve", point.kind, point.index, point.item["skipLayout"])
        found[uid] = point
    if found.keys() != decisions.keys():
        raise catalog.StaleRevision(_STALE)
    if len({p.item["id"] for p in found.values()}) != 1:
        raise ValueError("每次只能审核同一份录入原件")
    catalog.ensure(repository.path, revision=revision)
    return found


def locate(repository, *, version, revision, ids: list[str]) -> dict[str, dict]:
    """Bind guidance to existing positions. No instruction text enters a review decision."""
    if not isinstance(ids, list) or not all(isinstance(uid, str) for uid in ids) or len(ids) != len(set(ids)):
        raise ValueError("请选择不重复的指导位置")
    selected = _select(repository, version, revision, dict.fromkeys(ids, "guide"))
    return {uid: selected[uid].location() for uid in ids}


def _refuse(repository, item, version, revision, opinions):
    """Revoke every retained occurrence before taking the first preload snapshot."""
    from .repository import _local_state

    with writer(repository.path) as db:
        head = _head(db, version, revision)
        current = store._entry(db, head, item["id"])
        if current["stamp"] != item["stamp"] or current["restriction"]:
            raise catalog.StaleRevision(_STALE)
        holds = store.local_holds(db, _local_state(repository.path, db))
        veto.remember_opinions(db, current, opinions)
        store.apply_holds(db, holds)
        if database.read_head(db).epoch == head.epoch:
            db.execute("UPDATE publication SET epoch=epoch+1")
        return database.read_head(db).revision


@dataclass(frozen=True)
class _Plan:
    version: int
    revision: str
    document: str
    stamp: str
    transcription: str
    decisions: tuple
    numbers: tuple
    positions: dict = field(repr=False)


def _position(point, revision, numbers):
    """The original model input number includes skipped positions."""
    item, part = point.item, point.part
    return dict(point.location(), owner=item["id"], source=item["skipLayout"], sha256=item["digest"],
                origin=point.decision["origin"], model=item["model"], inputDigest=part.get("inputDigest"),
                number=numbers[point.fragment], member=item["id"], channelSource="knowledge",
                pixelsOnly="pixelDigest" in part,
                hasVisual=item.get("hasVisual", any(p.get("visual") for p in item["fragments"])),
                row=0, value=point.text, guideRevision=revision)


def _plan(repository, version, revision, item, identity, decisions, guides):
    # A published gap records its label and reason, not its ordinal in the original.
    if guides and item.get("skipped"):
        _, _, _, numbers = _source(repository, dict(item, version=version, revision=revision))
    else:
        numbers = tuple(range(len(item["fragments"])))
    positions = {uid: _position(p, revision, numbers) for uid, p in guides.items()}
    return _Plan(version, revision, item["id"], item["stamp"], identity, tuple(decisions.items()), numbers, positions)


def begin(repository, *, version, revision, decisions: dict[str, str], cancelled):
    """Validate the complete sheet before persisting any refusal. Guidance never vetoes an opinion."""
    if not isinstance(decisions, dict) or any(action not in ("accept", "original", "guide")
                                              for action in decisions.values()):
        raise ValueError("未知的审核操作")
    if cancelled():
        raise CancelledError
    identity = repository.vision_model
    decisions = decisions.copy()
    selected = _select(repository, version, revision, decisions)
    item = next(iter(selected.values())).item
    refused = [p.decision for uid, p in selected.items() if decisions[uid] == "original"]
    if cancelled():
        raise CancelledError
    if refused:
        revision = _refuse(repository, item, version, revision, refused)
        item = store.entry(repository, item["id"], revision=revision)
    guides = {uid: p for uid, p in selected.items() if decisions[uid] == "guide"}
    return revision, _plan(repository, version, revision, item, identity, decisions, guides)


def _check(repository, plan):
    if not isinstance(plan, _Plan) or repository.vision_model != plan.transcription:
        raise catalog.StaleRevision(_STALE)
    with database.reader(repository.path) as db:
        head = _head(db, plan.version, plan.revision)
        item = store._entry(db, head, plan.document)
    sealed = {k: v for k, v in item.items() if k not in ("restriction", "version", "revision")}
    if item["restriction"] or item["stamp"] != plan.stamp or database.pair_stamp(sealed) != plan.stamp:
        raise catalog.StaleRevision(_STALE)
    return item


def _target(repository, plan, item_id):
    item = _check(repository, plan)
    position = plan.positions.get(item_id)
    if not position or (item_id, "guide") not in plan.decisions:
        raise catalog.StaleRevision(_STALE)
    point = next((p for p in _points(item) if p.key == item_id), None)
    if (not point or _position(point, plan.revision, plan.numbers) != dict(position, guideRevision=plan.revision)
            or "guide" not in _status(point, _permitted(point, unavailable_frames(item)), {})[1]):
        raise catalog.StaleRevision(_STALE)
    return point


def unsafe(repository, plan, item_id, verdict, *, intake=None):
    """Record the independent safety veto even when the proposed correction cannot be published."""
    from . import knowledge_receipt

    if verdict not in ("blocked", "unknown"):
        raise ValueError("无法识别画面安全限制")

    def record(point, keys, denials=()):
        review_safety.restrict(point.part, verdict)
        return store._record(repository, plan.revision, keys, decisions=[knowledge_decisions.SafetyVeto(point.item)],
                             denials=denials)

    point = _target(repository, plan, item_id)
    keys = store._preview_veto(point.item, point.part["location"])
    if intake is not None:
        try:
            if denials := knowledge_receipt.denials(intake, point.item, keys):
                return record(point, keys, denials)
        except (ValueError, RuntimeError, OSError, sqlite3.Error):
            # An unrelated command or receipt failure cannot discard a verified hold.
            # Reopen the untouched pair. Recovery retires any unacknowledged intents.
            point = _target(repository, plan, item_id)
            keys = store._preview_veto(point.item, point.part["location"])
    return record(point, keys)


def _source(repository, item):
    data, related = store.original(repository, item["id"], revision=item["revision"])
    assets = [dict(name=k, digest=sha256(v).hexdigest()) for k, v in related.items()]
    if sha256(data).hexdigest() != item["digest"] or assets != item["relatedDigests"]:
        raise catalog.StaleRevision(_STALE)
    frames = knowledge_frames.open_reader(repository, item)
    source = (item["name"], data, related)
    layout = list(knowledge_files.iter_fragments(*source, outline=True, outline_text=True,
                                                  manual=True, frames=frames))
    skipped = set(item.get("skipped", ()))
    labels = [v["location"] for v in layout]
    numbers = tuple(i for i, label in enumerate(labels) if label not in skipped)
    if (knowledge_projection.layout_id(item["digest"], assets, layout, frames) != item["skipLayout"]
            or len(set(labels)) != len(labels) or not skipped.issubset(labels)
            or [labels[i] for i in numbers] != [p["location"] for p in item["fragments"]]):
        raise catalog.StaleRevision(_STALE)
    return source, frames, layout, numbers


def fragment(repository, plan, item_id):
    """Reopen unmodified source bytes on every read, including the independent blind verification."""
    point = _target(repository, plan, item_id)
    item, position = point.item, plan.positions[item_id]
    source, frames, layout, numbers = _source(repository, item)
    n = position["number"]
    if numbers != plan.numbers or n != numbers[point.fragment]:
        raise catalog.StaleRevision(_STALE)
    if (n and chart_pair(layout[n - 1], layout[n])) or (n + 1 < len(layout) and chart_pair(layout[n], layout[n + 1])):
        raise catalog.StaleRevision(_STALE)
    with closing(knowledge_files.iter_fragments(*source, completed=n, resume_at=layout[n]["location"],
                                               product_columns=bool(item.get("columnReader")),
                                               manual=True, frames=frames)) as stream:
        view = next(stream, None)
    if not view or view["location"] != layout[n]["location"] or view["location"] != point.part["location"]:
        raise catalog.StaleRevision(_STALE)
    part = point.part
    if position["pixelsOnly"]:
        view = knowledge_projection.verified_pixels(item, part, view, source[1], source[2], frames=frames)
    fingerprint = contracts.Position("knowledge", item["skipLayout"], n, item["id"]).fingerprint([view])
    if (fingerprint != position["inputDigest"] or part["text"] != view["text"]
            or part.get("records", []) != view["records"] or part.get("worksheet") != view.get("productCells")
            or part.get("channels") != {k: bool(view[k]) for k in ("image", "text", "records")}):
        raise catalog.StaleRevision(_STALE)
    _check(repository, plan)
    return dict(view, owner=item["id"])


def preview(repository, revision, document, index):
    """Reproduce only the selected administrative input, with no original metadata or public grant."""
    head = repository.head()
    if (head.revision != revision or head.pending is not None or type(index) is not int or index < 0
            or not isinstance(document, str)):
        raise catalog.StaleRevision(_STALE)

    def target():
        _, allowed = _document(repository, head, document)
        if (document, index) not in allowed:
            raise catalog.StaleRevision(_STALE)
        return allowed[document, index]

    point = target()
    plan = _plan(repository, head.active, revision, point.item, repository.vision_model,
                 {point.key: "guide"}, {point.key: point})
    view = fragment(repository, plan, point.key)
    image = preview_raster.overview(knowledge_frames.image(view["image"]))
    if target().key != point.key or repository.head() != head:
        raise catalog.StaleRevision(_STALE)
    return image


def _merge(item, point, position, suggestion):
    """Replace one inference. All pre-existing witnesses retain their original indices."""
    from . import review_guidance

    review_guidance.check(position, suggestion)
    kind, index = point.kind, point.index
    part = item["fragments"][point.fragment]
    value, decision = suggestion["value"], suggestion["proof"].copy()
    aligned = suggestion["witnesses"].get(kind, [])
    if (suggestion["model"] != item["model"] or suggestion["guideRevision"] != position["guideRevision"]
            or not isinstance(value, str) or not knowledge._public(value) or review_safety.FORGED.search(value)
            or kind == "observation" and not preview_observations.valid(value)
            or not proof.is_inference(part, kind, index) or decision.get("kind") != kind
            or decision.get("index") != index or decision.get("origin") != position["origin"]
            or decision.get("stage") != "verify" or "manual" in decision or not proof.supported(decision)
            or decision.get("effort") != suggestion["actualByStage"].get("verify")
            or len(aligned) != 1 or decision["evidence"] != 0):
        raise ValueError("指导建议未取得同一原件位置的独立支持")
    if kind == "observation":
        part.setdefault("observationCandidates", list(proof.values(part, kind)))
    values = proof.values(part, kind)
    if value != point.text and value in values:
        raise ValueError("指导建议与现有原件位置重复")
    values[index] = value
    witnesses = part.setdefault("witnesses", {}).setdefault(kind, [])
    decision["evidence"] = len(witnesses)
    witnesses.extend(aligned)
    part["proofs"] = [d for d in part["proofs"] if (d["kind"], d["index"]) != (kind, index)]
    part["proofs"].append(decision)
    if (proof.approved(part, item["skipLayout"], kind).get(index) != decision
            or not _witness(_Point(item, point.fragment, kind, index, value, decision))):
        raise ValueError("指导建议与独立复核依据不符")
    if kind == "fact":
        project_facts(part, item["skipLayout"], part.get("deferred", {}))
    else:
        keep = set(part.get("observations", ())) | {value}
        permitted = proof.approved(part, item["skipLayout"], kind)
        part.update(observations=[v for i, v in enumerate(values) if i in permitted and v in keep],
                    observationModel=item["model"])
    return value


def _validate(repository, plan, item, selected):
    """Check the actual post-veto copy and reject newly conflicting proposals before preload."""
    views = {item["id"]: database.serving_pair(item)}
    with database.reader(repository.path) as db:
        _head(db, plan.version, plan.revision)
        for source, in db.execute(
            "SELECT source FROM documents WHERE version=? AND section='Knowledge' AND restriction='' "
            "AND json_extract(source,'$.knowledge.dataset')=? AND path<>?",
            (plan.version, item["dataset"], store._path(item["id"])),
        ):
            other = json.loads(source)["knowledge"]
            views[other["id"]] = database.serving_pair(other)
    conflicts = knowledge_conflicts.disputes(views)
    for point in selected.values():
        part = item["fragments"][point.fragment]
        value = proof.values(part, point.kind)[point.index]
        if (point.index not in proof.approved(part, item["skipLayout"], point.kind)
                or value in conflicts.get((item["id"], point.fragment), ())
                or point.kind == "fact" and value not in part["facts"]):
            raise catalog.StaleRevision(_STALE)


def transition(plan, sources):
    path = store._path(plan.document)
    if set(sources) != {path}:
        raise catalog.StaleRevision(_STALE)
    return knowledge_transfer.Transition(plan.document, plan.stamp, sources[path]["knowledge"]["stamp"])


def finish(repository, publisher, *, plan, guided, cancelled, intent=None, task=None):
    """Apply a single validated sheet using one publication and receipt."""
    from .knowledge_worker import review

    if cancelled():
        raise CancelledError
    item = _check(repository, plan)
    revision = plan.revision
    decisions = {uid: action for uid, action in plan.decisions if action != "original"}
    selected = _select(repository, plan.version, revision, decisions) if decisions else {}
    guides = {uid for uid, action in decisions.items() if action == "guide"}
    if not isinstance(guided, dict) or guided.keys() != guides or plan.positions.keys() != guides:
        raise ValueError("指导意见与所选位置不符")
    limits, observations = {}, set()
    for uid, point in selected.items():
        if cancelled():
            raise CancelledError
        if point.kind == "fact":
            if point.fragment not in limits:
                limits[point.fragment] = _limits(item["fragments"][point.fragment])
        else:
            observations.add(point.fragment)
        if decisions[uid] == "accept":
            review(item, dict(action="approve", fragment=point.fragment, kind=point.kind, fact=point.index))
            value = point.text
        else:
            fragment(repository, plan, uid)
            value = _merge(item, point, plan.positions[uid], guided[uid])
            if point.kind == "fact":
                limits[point.fragment]["automatic"].add(value)
        if point.kind == "fact":
            for key in ("facts", "approved"):
                limits[point.fragment][key].add(value)
    for number, allowed in limits.items():
        _retain(item["fragments"][number], allowed)
    for number in observations:
        _observations(item["fragments"][number], item["skipLayout"])
    item.update(expected=item["digest"], expectedStamp=item["stamp"], baseRevision=revision)

    def stop():
        if repository.vision_model != plan.transcription:
            raise catalog.StaleRevision(_STALE)
        return cancelled()

    def checked(sources, current, stop):
        if current != revision:
            raise catalog.StaleRevision(_STALE)
        _validate(repository, plan, sources[store._path(plan.document)]["knowledge"], selected)
        return intent(sources, current, stop) if intent else nullcontext

    return store.publish(repository, publisher, [item], stop, task=task, intent=checked,
                         expected_revision=revision)


def apply(repository, publisher, *, version, revision, decisions: dict[str, str], cancelled,
          intent=None, task=None) -> dict:
    if not isinstance(decisions, dict) or "guide" in decisions.values():
        raise ValueError("指导需先重新理解")
    _, plan = begin(repository, version=version, revision=revision, decisions=decisions, cancelled=cancelled)
    return finish(repository, publisher, plan=plan, guided={}, cancelled=cancelled, task=task, intent=intent)
