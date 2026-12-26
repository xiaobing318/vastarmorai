"""Link independent attachment readings to the original website document and physical position."""

from collections import defaultdict, deque
from contextlib import closing
import json
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from vastarmorai_mcp_materials import evidence_projection
from vastarmorai_mcp_materials.fragment_scope import blocked_frames, frame_key
from vastarmorai_mcp_materials.official_copies import describe as describe
from vastarmorai_mcp_materials.preview_observations import valid as valid_observation

from .. import review_safety, xlsx
from ..knowledge_files import iter_fragments
from ..knowledge_images import _valid_record


def attachment_candidates(record: dict, part: dict) -> list[str]:
    """Supply candidates only for the identical still or an address on this part of the sheet."""
    if review_safety.held(part):
        return []
    url = part["url"]
    if part.get("name") != PurePosixPath(urlsplit(url).path).name:
        return []
    values, fields = [], []
    for row in record.get("attachments", ()):
        if (row["url"], row["sha256"]) != (url, part["sha256"]):
            continue
        if row["method"] == "vision":
            if part["location"] == "图片 总览" and part["visual"]:
                values.append(row["text"])
        elif field := xlsx.located(row, part):
            fields.append(field)
            values.append(field["text"])
    if fields:
        part["worksheet"] = fields
    return values


def supplement(copy: dict, rows: list[dict]) -> dict | None:
    """A later transcription can open its review without repeating the completed reading."""
    if not rows or not copy or copy["state"] == "missing":
        return None
    blocked = blocked_frames(copy)
    for part in copy["fragments"]:
        if frame_key(part) in blocked:
            continue
        previous = set(part.get("pending", ()))
        if any(text not in previous for text in attachment_candidates({"attachments": rows}, part.copy())):
            return copy
    return None


def attachment_rows(part: dict) -> None:
    """Keep candidate indices, original row numbers and the optional product fields in step."""
    if not part.get("worksheet"):
        return
    values = part["candidates"]
    fields = {field["text"]: field for field in part["worksheet"] if field}
    rows = list(part.get("rows", ()))
    rows.extend([0] * (len(values) - len(rows)))
    part["worksheet"] = [fields.get(value) for value in values]
    for index, field in enumerate(part["worksheet"]):
        if field:
            rows[index] = field["row"]
    part["rows"] = rows


def worksheet_evidence(data: bytes, part: dict, fragment: dict) -> None:
    """Reparse the workbook bytes. The staged candidate only selects a cell and a SKU."""
    if not part.get("worksheet"):
        return
    scopes = list(dict.fromkeys(field["scope"] for field in part["worksheet"] if field))

    def address(field):
        return field["scope"], field["locator"], field["fieldIndex"]

    fields = {}
    for row in xlsx.candidates(data, {"skus": scopes}):
        if row["status"] == "pending" and (field := xlsx.located(row, fragment)):
            fields[address(field)] = field
    fragment["worksheet"] = [fields.get(address(f)) if f else None for f in part["worksheet"]]


def candidates(part: dict, *, native: bool):
    """Resolve duplicate lines by their source occurrence, never by a filtered position."""
    if not native:
        positions = defaultdict(deque)
        for index, value in enumerate(part.get("candidates", part["pending"])):
            if isinstance(value, str):
                positions[value].append(index)
        for text in part["pending"]:
            if isinstance(text, str):
                yield "fact", positions[text].popleft() if positions[text] else -1, text
        return
    for index, row in enumerate(part.get("records", ())):
        if _valid_record(row):
            yield "record", index, json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    for index, line in enumerate(evidence_projection.values(part, "observation")):
        if valid_observation(line):
            yield "observation", index, line


def original_entries(data: bytes, part: dict, kind: str) -> list[dict]:
    """Look up the original record or complete table row before an administrator confirms it."""
    from ..knowledge_understand import extract
    from ..product_images import product_image_at

    path = PurePosixPath(urlsplit(part["url"]).path)
    if path.suffix.lower() == ".zip":
        data = product_image_at(data, part["name"])
    elif path.name != part["name"]:
        raise ValueError("原件名称已变化")
    with closing(iter_fragments(part["name"], data, target=part["location"])) as fragments:
        for fragment in fragments:
            if fragment["location"] == part["location"]:
                original = extract(fragment)
                return [evidence_projection.reference(original, kind, i)
                        for i in range(len(evidence_projection.values(original, kind)))]
    return []


def decide(part: dict, binding: str, row: dict, decision: str) -> dict:
    """Update the matching sealed occurrence. Do not infer a decision on a neighbouring line."""
    kind, index = row["kind"], row["index"]
    if kind == "fact":
        part.setdefault("candidates", part["pending"].copy())
    proof = evidence_projection.manual(part, binding, kind, index, decision)
    kept = [p for p in part.get("proofs", ()) if (p.get("kind"), p.get("index")) != (kind, index)]
    part["proofs"] = [*kept, proof]
    if kind == "observation":
        values = part.setdefault("observationCandidates", part.get("observations", []).copy())
        approved = evidence_projection.approved(part, binding, kind)
        if approved:
            part["observations"] = [values[i] for i in sorted(approved)]
            part.setdefault("observationModel", row["model"])
        else:
            part.pop("observations", None)
            part.pop("observationModel", None)
        if len(approved) == len(values):
            part.pop("unconfirmedObservations", None)
        else:
            part["unconfirmedObservations"] = True
    return proof
