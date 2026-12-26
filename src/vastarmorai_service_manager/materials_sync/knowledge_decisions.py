"""Keep human vetoes with a sealed manual pair even when a new reading omits the page."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re

from vastarmorai_mcp_materials import database, evidence_projection as proof
from vastarmorai_mcp_materials.knowledge_metrics import veto_key

from .reading_conflicts import same_reading_overlap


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
    if row["kind"] == "fact" and not decision.get("row"):
        candidates = parts[0]["candidates"]
        text = candidates[row["index"]]
        # A unique, non-tabular reading also has a literal label in earlier editions.
        # The aliases cover historical renderings of the same measured quantity.
        if sum(veto_key(value) == veto_key(text) for value in candidates) == 1:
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
                if allowed:
                    part["observations"] = [values[i] for i in sorted(allowed)]
                else:
                    part.pop("observations", None)
                    part.pop("observationModel", None)
    if positions:
        item["reviewPositions"] = {label: sorted(keys) for label, keys in positions.items()}
    return changed or previous != item.get("reviewPositions", {})


@dataclass
class _Evidence:
    path: Path
    owners: dict = field(default_factory=dict)
    positions: dict = field(default_factory=dict)

    def add(self, item, fresh=()):
        from .knowledge_store import _claims

        key = _binding(item)
        for label, keys in item.get("reviewPositions", {}).items():
            self.positions.setdefault(key, {}).setdefault(label, set()).update(keys)
        for row in (*item["fragments"], *item.get("reviewVetoes", ())):
            rejected = list(row.get("rejected", ()))
            if fresh:
                values = (*row.get("facts", ()), *row.get("pending", ()))
                rejected.extend(text for text in values if not _claims(item, row["location"], text).isdisjoint(fresh))
                # Resolve every new local key before resealing any edition. A sibling
                # edition may have omitted that row but still needs its portable veto.
                for kind in ("fact", "record", "observation"):
                    for decision in proof.decisions(row, item.get("skipLayout"), kind).values():
                        position = _position(item, decision)
                        if position in fresh:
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
        query += """ AND (instr(source,'"rejected"')>0 OR instr(source,'"reviewPositions"')>0)"""
    for source, in db.execute(query, args):
        yield json.loads(source)["knowledge"]


def history(db, decisions=(), *, holds=None, owners=None):
    """Collect confirmed evidence and any new veto about to be committed before preload."""
    from .knowledge_store import _saved_holds

    evidence = _Evidence(Path(db.execute("PRAGMA database_list").fetchone()[2]))
    # When restoring an older database, a newer registration may match a literal fact
    # in just one edition. Resolve that fact before any sibling edition is reissued.
    fresh = set()
    if holds:
        saved = _saved_holds(db)
        fresh = {key for key, at in holds.items() if at > saved.get(key, 0)}
    for item in confirmed(db, owners, denials=not fresh):
        evidence.add(item, fresh)
    for item in decisions:
        evidence.add(item)
    return evidence


def _pixels(path, item, needed):
    """The same layout may switch between a text-and-image and a supplemental image-only read."""
    from . import knowledge_projection
    from .knowledge_files import iter_fragments
    from .reviews_cache import original

    with database.reader(path) as db:
        data = original(db, item["digest"])
        related = {a["name"]: original(db, a["digest"]) for a in item["relatedDigests"]}
    layout = list(iter_fragments(item["name"], data, related, outline=True, outline_text=True))
    if knowledge_projection.layout_id(item["digest"], item["relatedDigests"], layout) != item["skipLayout"]:
        raise ValueError("人工审核画面的原件布局已变化")
    skip = {p["location"] for p in layout} - needed.keys()
    for page in iter_fragments(item["name"], data, related, skip=skip):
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
