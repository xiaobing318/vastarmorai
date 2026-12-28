"""Keep human vetoes with a sealed manual pair even when a new reading omits the page."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_mcp_materials.knowledge_metrics import veto_key

from . import review_safety
from .pipeline import markdown, markdown_history
from .reading_conflicts import same_reading_overlap

if TYPE_CHECKING:
    from .veto import Index


def _binding(item):
    links = tuple((asset["name"], asset["digest"]) for asset in item["relatedDigests"])
    return item["id"], item["dataset"], item["name"], item["digest"], links, item.get("skipLayout")


def same(item, previous):
    return bool(previous and _binding(item) == _binding(previous))


def rows(item):
    yield from (p for p in item["fragments"] if p.get("rejected"))
    yield from item.get("reviewVetoes", ())


def valid(item):
    """Only an omitted location can carry a separate decision. No text layer or approval is copied."""
    if "reviewPositions" in item:
        positions = item["reviewPositions"]
        if not isinstance(positions, dict) or not positions or not item.get("skipLayout"):
            return False
        labels = {p["location"] for p in item["fragments"]} | set(item.get("skipped", ()))
        if any(label not in labels or not isinstance(keys, list) or not keys
               or not all(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key) for key in keys)
               or keys != sorted(set(keys)) for label, keys in positions.items()):
            return False
    if "reviewVetoes" not in item:
        return True
    saved = item["reviewVetoes"]
    if not saved or not isinstance(saved, list) or not item.get("skipLayout"):
        return False
    omitted = set(item.get("skipped", ()))
    for row in saved:
        if (not isinstance(row, dict) or set(row) - {"pixelDigest"} != {"location", "visual", "records", "rejected"}
                or row["location"] not in omitted or type(row["visual"]) is not bool
                or type(row["records"]) is not bool or not isinstance(row["rejected"], list)
                or not row["rejected"] or not all(isinstance(s, str) and s for s in row["rejected"])
                or "pixelDigest" in row and (not row["visual"] or row["records"]
                                             or not re.fullmatch("[a-f0-9]{64}", row["pixelDigest"]))):
            return False
        omitted.remove(row["location"])
    return True


def _position(item, decision):
    return proof.digest(["occurrence", item["id"], decision["origin"], decision["kind"],
                         decision["index"], decision.get("row", 0), decision["digest"]])


def markdown_source(item, previous):
    if (not previous or not previous.get("skipLayout") or not item.get("id")
            or not markdown_history.applicable(item) or previous.get("id") != item["id"]):
        return None
    current = dict(item, relatedDigests=markdown_history.links(item))
    return previous if _binding(current)[:-1] == _binding(previous)[:-1] else None


def reread_markdown(item, previous, layout, parts):
    from .knowledge_store import _remove

    if (layout == previous["skipLayout"] and not previous.get("reviewPositions")
            and not any(p.get("manual") == "rejected" for row in previous["fragments"] for p in row.get("proofs", ()))):
        return
    target = dict(item, fragments=parts, skipLayout=layout, relatedDigests=markdown_history.links(item))
    prior = _Evidence(None)
    prior.add(previous)
    _remove(target, set(), prior)


def _withdrawn_passages(item, seal, views, holds, local, labels=None):
    from .knowledge_store import _claims

    for offset, _, view in markdown_history.intervals(views):
        label = view["location"]
        if labels is not None and label not in labels:
            continue
        scopes = [proof.origin({**view, **owner}, seal) for owner in ({"owner": item["id"]}, {})]
        for part, i, start, stop, _ in markdown_history.spans(view, offset):
            ref = proof.reference(part, "fact", i)
            keys = [_position(item, dict(ref, kind="fact", origin=scope)) for scope in scopes]
            matches = [key for key in keys if key in local or key in holds]
            claims = _claims(item, label, part["candidates"][i])
            if matches or not claims.isdisjoint(holds) or not claims.isdisjoint(local):
                yield start, stop, matches[0] if matches else keys[0]


def markdown_vetoes(item, holds, evidence, data):
    """Recover exact original positions, even when only the local veto hashes survived."""
    from .knowledge_store import _claims

    original = item.get("skipLayout")
    positions = item.get("reviewPositions", {})
    archive = evidence and (evidence.positions or evidence.owners)
    if not original or not (holds or positions or archive):
        return {}, False
    if data is None:
        data = item.get("data")
    if data is None and evidence and evidence.path:
        data = markdown_history.read(item, evidence.path)
    # A skipped table can have moved the boundary of a still-visible prose passage.
    if data is None or b"|" not in data:
        return {}, False
    old, plain = markdown_history.edition(item, data, legacy=True)
    new, tables = markdown_history.edition(item, data, legacy=False)
    if original not in (old, new):
        return {}, False
    if original == new and (new != old or any(any(p.get("rows", ())) for p in item["fragments"])):
        alternate, source, target = old, plain, tables
    else:
        alternate, source, target = new, tables, plain
    local = set().union(*positions.values())
    changed = False
    if archive and alternate != original:
        key = (*_binding(item)[:-1], alternate)
        # A fully skipped sibling can be the last surviving copy of an exact original position.
        portable = set().union(*evidence.positions.get(key, {}).values())
        if portable:
            changed = apply_positions(item, portable, None)
            positions = item.get("reviewPositions", {})
            local.update(portable)
        for (label, _, _, _), values in evidence.owners.get(key, {}).items():
            for value in values:
                local.update(_claims(item, label, value))
    skipped = set(item.get("skipped", ()))
    denied = list(_withdrawn_passages(item, alternate, source, holds, local))
    if skipped:
        # Without a retained proof there is no row number to distinguish two coincident layouts.
        denied.extend(_withdrawn_passages(item, original, target, holds, local, skipped))
    if not denied:
        return {}, changed
    parts = {p["location"]: p for p in item["fragments"]}
    translated = {}
    updated = {label: set(keys) for label, keys in positions.items()}
    for offset, end, view in markdown_history.intervals(target):
        label = view["location"]
        limits = [(a, b, key) for a, b, key in denied if a < end and b > offset]
        if not limits:
            continue
        if label in skipped:
            updated.setdefault(label, set()).update(key for _, _, key in limits)
            continue
        part = parts.get(label)
        if not part or part["text"] != view["text"]:
            continue
        for extracted, i, start, stop, title in markdown_history.spans(view, offset):
            if not markdown.same_literal(part, i, extracted["candidates"][i], extracted["rows"][i]):
                continue
            hits = [key for a, b, key in limits if a < stop and (start < b or title and title[0] < b <= title[1])]
            if hits:
                updated.setdefault(label, set()).update(hits)
                translated.setdefault(label, {})[i] = proof.digest(sorted(hits))
    if updated:
        item["reviewPositions"] = {label: sorted(keys) for label, keys in updated.items()}
    return translated, changed or positions != item.get("reviewPositions", {})


def revoke_keys(item, row):
    """A text match alone must never withdraw every identical row."""
    from .knowledge_store import _claims

    parts = [p for p in item["fragments"] if p["location"] == row["location"]]
    if len(parts) != 1 or row["kind"] not in ("fact", "record", "observation") or type(row["index"]) is not int:
        raise ValueError("撤销位置无效")
    decision = proof.decisions(parts[0], item.get("skipLayout"), row["kind"]).get(row["index"])
    if not decision or decision.get("manual") != "rejected" or row.get("digest") != decision["digest"]:
        raise ValueError("撤销位置或原件证据已变化")
    keys = {_position(item, decision)}
    if row["kind"] == "fact" and (not decision.get("row") or markdown_history.applicable(item)):
        candidates = parts[0]["candidates"]
        text = candidates[row["index"]]
        # A legacy Markdown fragment omits the file's leading blank lines. Its row offsets may
        # differ, but the complete heading and body still identify a unique occurrence.
        if sum(veto_key(value) == veto_key(text) for value in candidates if value is not None) == 1:
            keys.update(_claims(item, row["location"], text))
    return keys


def apply_positions(item, holds, evidence):
    """Keep portable denials even if the re-read skipped a location or proposed fewer candidates."""
    if not item.get("skipLayout"):
        return False
    previous = item.get("reviewPositions", {})
    positions = {label: set(keys) for label, keys in previous.items()}
    if evidence:
        for label, keys in evidence.positions.get(_binding(item), {}).items():
            positions.setdefault(label, set()).update(keys)
    if not positions and not holds:
        return False
    changed = False
    original = item["skipLayout"]
    for part in item["fragments"]:
        label = part["location"]
        for kind in ("fact", "record", "observation"):
            modified = False
            for decision in proof.decisions(part, original, kind).values():
                key = _position(item, decision)
                if key in holds:
                    positions.setdefault(label, set()).add(key)
                if key in positions.get(label, ()) and decision.get("manual") != "rejected":
                    # An explicit withdrawal from another edition also vetoes the original frame.
                    decision.pop("opinionOnly", None)
                    decision["manual"] = "rejected"
                    changed = modified = True
            if modified and kind == "fact":
                from .pipeline.decisions import project_facts

                project_facts(part, original, part.get("deferred", {}))
            if modified and kind == "observation":
                values = proof.values(part, kind)
                part.setdefault("observationCandidates", list(values))
                part["unconfirmedObservations"] = True
                allowed = proof.approved(part, original, kind)
                if allowed and not review_safety.held(part):
                    part["observations"] = [values[i] for i in sorted(allowed)]
                else:
                    part.pop("observations", None)
                    part.pop("observationModel", None)
    if positions:
        item["reviewPositions"] = {label: sorted(keys) for label, keys in positions.items()}
    return changed or previous != item.get("reviewPositions", {})


class SafetyVeto(dict):
    """An explicit safety refusal for the confirmed original rechecked by review_manual."""


_SLIDE_TEXT = re.compile(
    r"幻灯片 [1-9][0-9]*(?: 表 [1-9][0-9]*(?: 后| 行 [1-9][0-9]*–[1-9][0-9]*)?| 图表 [1-9][0-9]*)?"
    r"(?: 第 [1-9][0-9]* 段)?"
)


def _slide_gaps(item, load_original):
    """Recover only hashes for missing slide text. A gap itself carries no text or role."""
    from .knowledge_retained import _outline

    needed = {p["location"] for p in item.get("skipDetails", ()) if _SLIDE_TEXT.fullmatch(p["location"])}
    if not needed:
        return {}
    if load_original is None or not needed.issubset(item.get("skipped", ())):
        raise ValueError("无法核验演示文稿的缺失位置")
    seal, layout = _outline(item, load_original)
    if seal != item["skipLayout"]:
        raise ValueError("演示文稿缺失位置的原件布局已变化")
    recovered = {}
    for part in layout:
        label = part["location"]
        if label in needed:
            if label in recovered or part["visual"] or part["records"]:
                raise ValueError("演示文稿缺失位置的原件角色不符")
            recovered[label] = proof.digest(part["text"])
    if recovered.keys() != needed:
        raise ValueError("演示文稿缺失位置与原件不符")
    return recovered


def _sealed_positions(item, *, load_original=None):
    """Match physical pages, timed frames and slide XML occurrences across renderings."""
    from vastarmorai_mcp_materials import manual_frames
    from vastarmorai_mcp_materials.fragment_scope import frame_key, location, veto_scope

    if "frameSet" not in item:
        return
    manual_frames.references(item)
    manifest = item["frameSet"]
    pages = {}
    for frame in manifest["frames"]:
        position = (manifest["policy"], frame.get("page"), frame.get("frame"), frame.get("atUs"))
        pages[frame["location"]] = position
        yield frame_key(frame), position
    if manual_frames.suffix(item["name"]) != ".pptx":
        return
    gaps = _slide_gaps(item, load_original)
    # The sealed page locates the parent. XML occurrences distinguish repeated
    # pictures and chart caches even when their contents match.
    for part in (*item.get("fragments", ()), *item.get("skipDetails", ())):
        key = frame_key(part)
        if key[:3] != (None, None, None) or part.get("owner", item.get("id")) != item.get("id"):
            continue
        label = key[-1]
        parent = veto_scope(label)
        if parent == label or parent not in pages:
            continue
        if location(label):
            yield key, (*pages[parent], label)
        elif label in gaps:
            yield key, (*pages[parent], label, gaps[label])
        elif (part.get("visual") is False and _SLIDE_TEXT.fullmatch(label)
              and isinstance(text := part.get("text"), str) and text):
            yield key, (*pages[parent], label, proof.digest(text))


class PublishedSafety:
    """Only confirmed manual pairs may supply a cross-version restriction."""

    def __init__(self, path, *, db=None):
        self.path = path
        self.db = db
        self._denied = {}
        self._positions = {}

    def load_original(self, digest):
        from .reviews_cache import original

        if self.db is not None:
            return original(self.db, digest)
        if self.path is None:
            raise ValueError("无法核验录入原件")
        with database.reader(self.path) as db:
            return original(db, digest)

    def loader(self, item, data):
        if data is None:
            return self.load_original
        return lambda digest: data if digest == item["digest"] else self.load_original(digest)

    def __bool__(self):
        return bool(self._denied)

    def add(self, item, *, records=None):
        # A title or the same fragment number alone does not prove the physical location.
        if not item.get("skipLayout") or not (denied := review_safety.restrictions(item)):
            return False
        sealed = tuple(_sealed_positions(item, load_original=self.load_original))
        if records is not None:
            from . import veto

            veto.collect_safety(records, item, denied, sealed)
        key = _binding(item)
        limits = self._denied.setdefault(key[:-1], {}).setdefault(key[-1], {})
        for frame, verdict in denied.items():
            if limits.get(frame) != "blocked":
                limits[frame] = verdict
        for frame, position in sealed:
            if frame in denied:
                positions = self._positions.setdefault(key[:-1], {})
                if positions.get(position) != "blocked":
                    positions[position] = denied[frame]
        return True

    def missing(self, item, data=None):
        """Return physical constraints to apply, without mutating a staged or preloaded pair."""
        from vastarmorai_mcp_materials.fragment_scope import frame_key, worksheet_holds

        if not self._denied:
            return {}
        key = _binding(item)
        layout = key[-1]
        if not layout or not (layouts := self._denied.get(key[:-1])):
            return {}
        denied = dict(layouts.get(layout, {}))
        # Only a restriction can outlive the rendering of this exact original.
        # Neither another page's identical pixels nor an old approval may follow it.
        if positions := self._positions.get(key[:-1]):
            for frame, position in _sealed_positions(item, load_original=self.loader(item, data)):
                if position in positions and denied.get(frame) != "blocked":
                    denied[frame] = positions[position]
        if markdown_history.applicable(item) and layouts.keys() - {layout}:
            sources = [{"skipLayout": seal, "_holds": review_safety.pack(rows)}
                       for seal, rows in layouts.items() if seal != layout]
            if data is None:
                data = self.load_original(item["digest"])
            mapped = markdown_history.restrictions(item, layout, data, sources)
            denied = review_safety.frames(mapped.get("_holds", ()), denied)
        if not denied:
            return {}
        denied.update(worksheet_holds(item["fragments"], denied))
        for part in (*item["fragments"], *item.get("skipDetails", ())):
            verdict = denied.get(frame_key(part))
            if verdict and part.get("safety") not in ("blocked", verdict):
                return {"_holds": review_safety.pack(denied)}
        return {}

    def apply(self, item, data=None):
        if not (extra := self.missing(item, data)):
            return False
        review_safety.seal(item, extra, manual=True)
        return True


# This prefilter only avoids decoding unrelated sources. The parsed pair is authoritative.
SAFETY_FILTER = """(instr(source,'"blocked"')>0 OR instr(source,'"unknown"')>0)"""


@dataclass
class _Evidence:
    path: Path | None
    safety: PublishedSafety = field(init=False)
    owners: dict = field(default_factory=dict)
    positions: dict = field(default_factory=dict)
    denials: "Index | None" = None

    def __post_init__(self):
        self.safety = PublishedSafety(self.path)

    def add(self, item, fresh=()):
        from .knowledge_retained import _original
        from .knowledge_store import _claims

        if fresh and self.denials and self.denials.manual:
            fresh = self.denials.scoped(_original(item), fresh, fresh=True)
        key = _binding(item)
        document = markdown_history.applicable(item)
        for label, keys in item.get("reviewPositions", {}).items():
            self.positions.setdefault(key, {}).setdefault(label, set()).update(keys)
        for row in (*item["fragments"], *item.get("reviewVetoes", ())):
            rejected = list(row.get("rejected", ()))
            if fresh:
                values = (*row.get("facts", ()), *row.get("pending", ()))
                rejected.extend(text for text in values if not _claims(item, row["location"], text).isdisjoint(fresh))
            if fresh or document:
                # Resolve every new local key before resealing any edition. A sibling
                # edition may have omitted that row but still needs its portable veto.
                for kind in ("fact", "record", "observation"):
                    for decision in proof.decisions(row, item.get("skipLayout"), kind).values():
                        position = _position(item, decision)
                        if position in fresh or document and decision.get("manual") == "rejected":
                            self.positions.setdefault(key, {}).setdefault(row["location"], set()).add(position)
            if not rejected:
                continue
            # Layout covers source order, original text, member, position and role.
            # An older pair without that seal can only match another intact, identical fragment.
            legacy = None if item.get("skipLayout") else row.get("text")
            role = row["location"], bool(row.get("visual")), bool(row.get("records")), legacy
            found = self.owners.setdefault(key, {}).setdefault(role, {})
            for fact in rejected:
                found.setdefault(fact, row.get("pixelDigest"))


def confirmed(db, owners=None, *, denials=False):
    """Read retained pairs once per batch, using the (version, path) index for selected owners."""
    from .knowledge_store import _path

    query = """SELECT source FROM versions CROSS JOIN documents ON documents.version=versions.id
               WHERE confirmed=1 AND section='Knowledge'"""
    args = ()
    if owners is not None:
        query += " AND path IN (SELECT value FROM json_each(?))"
        args = (json.dumps([_path(owner) for owner in owners]),)
    if denials:
        query += f""" AND (instr(source,'"rejected"')>0 OR instr(source,'"reviewPositions"')>0 OR {SAFETY_FILTER})"""
    for source, in db.execute(query, args):
        yield json.loads(source)["knowledge"]


def history(db, decisions=(), *, holds=None, owners=None):
    """Collect confirmed evidence and any new veto about to be committed before preload."""
    from . import veto
    from .knowledge_store import _saved_holds

    evidence = _Evidence(Path(db.execute("PRAGMA database_list").fetchone()[2]), denials=veto.index(db))
    evidence.safety.db = db
    # When restoring an older database, a newer registration may match a literal fact
    # in just one edition. Resolve that fact before any sibling edition is reissued.
    fresh = set()
    if holds:
        saved = _saved_holds(db)
        fresh = {key for key, at in holds.items() if at > saved.get(key, 0)}
    for item in confirmed(db, owners, denials=not fresh):
        evidence.safety.add(item)
        evidence.add(item, fresh)
    for item in decisions:
        if isinstance(item, SafetyVeto):
            evidence.safety.add(item)
        evidence.add(item)
    # Publication and undo use the collected evidence after their reader has closed.
    if db.execute("PRAGMA query_only").fetchone()[0]:
        evidence.safety.db = None
    return evidence


def _pixels(path, item, needed):
    """The same layout may switch between a text-and-image and a supplemental image-only read."""
    from . import knowledge_frames, knowledge_projection
    from .knowledge_files import iter_fragments
    from .reviews_cache import original

    with database.reader(path) as db:
        data = original(db, item["digest"])
        related = {a["name"]: original(db, a["digest"]) for a in item["relatedDigests"]}
        frames = knowledge_frames.for_pair(db, item)
    layout = list(iter_fragments(item["name"], data, related, outline=True, outline_text=True,
                                 manual=True, frames=frames))
    if knowledge_projection.layout_id(item["digest"], item["relatedDigests"], layout, frames) != item["skipLayout"]:
        raise ValueError("人工审核画面的原件布局已变化")
    skip = {p["location"] for p in layout} - needed.keys()
    for page in iter_fragments(item["name"], data, related, skip=skip, manual=True, frames=frames):
        digest = needed.pop(page["location"])
        if (not page["image"] or page["records"] or not page["text"].strip()
                or sha256(page["image"]).hexdigest() != digest):
            raise ValueError("人工审核画面与补图像素不符")
    if needed:
        raise ValueError("人工审核画面已缺失")


def restore(item, evidence):
    """Reattach only verified denials. A skipped page never becomes a serving fragment."""
    key = _binding(item)
    prior = evidence.owners.get(key)
    if not prior:
        return False
    layout = item.get("skipLayout")
    parts = {p["location"]: p for p in item["fragments"]}
    skipped = set(item.get("skipped", ()))
    saved = {p["location"]: p for p in item.get("reviewVetoes", ())}
    changed = False
    needed = {}
    for (label, visual, records, legacy), facts in prior.items():
        if label in parts:
            part = parts[label]
            if (bool(part.get("visual")) != visual or bool(part.get("records")) != records
                    or not layout and part.get("text") != legacy):
                continue
        elif label in skipped and layout:
            part = saved.setdefault(label, dict(location=label, visual=visual, records=records, rejected=[]))
        else:
            continue
        present = {veto_key(text) for text in part.get("rejected", ())}
        for fact, pixel in facts.items():
            claim = veto_key(fact)
            if claim in present:
                continue
            # Without a layout seal, do not attach a later fact to an unrelated old
            # interpretation. Existing matching candidates can still be checked.
            if (not layout and not any(veto_key(text) == claim
                                        for text in (*part.get("facts", ()), *part.get("pending", ())))
                    and not any(same_reading_overlap(text, fact) for text in part.get("automatic", ()))):
                continue
            if pixel and part.get("pixelDigest", pixel) != pixel:
                raise ValueError("人工审核画面与补图像素不符")
            if pixel and label in skipped:
                part["pixelDigest"] = pixel
            if pixel != part.get("pixelDigest"):
                needed[label] = pixel or part["pixelDigest"]
            part.setdefault("rejected", []).append(fact)
            present.add(claim)
            changed = True
    if saved:
        item["reviewVetoes"] = list(saved.values())
    if needed:
        _pixels(evidence.path, item, needed)
    return changed


def inherit(repository, item, previous):
    if same(item, previous):
        evidence = _Evidence(repository.path)
        evidence.add(previous)
        restore(item, evidence)
