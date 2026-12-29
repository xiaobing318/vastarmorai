"""Private links between retained manual answer lines and their approved sources."""

from __future__ import annotations

from hashlib import sha256
import json
from operator import itemgetter
import re

from .evidence_projection import digest
from .fragment_scope import unavailable_frames, frame_key, searchable, serving_copy, veto_scope
from . import database, knowledge, knowledge_metrics as metrics, knowledge_products, knowledge_verify, preview_candidates
from .preview_candidates import CANDIDATE_LIMIT as _LIMIT
from .terms import _normalise

_PAGE = re.compile(r"PDF 第 [1-9]\d* 页(?: 第 [1-9]\d* 段)?")
_LABELS = itemgetter("gpu", "model", "quantization", "mode", "category", "split")


def blocked(entries: dict, *, conflicts: dict | None = None) -> set[tuple[str, int]]:
    """Check the whole collection, including measurements outside the user's filters.

    The supervisor maps these fragment positions to physical views. A second
    fragment of the same page or frame must not bypass a veto on the first.
    """
    entries = {key: serving_copy(value) for key, value in entries.items()}
    disputes = knowledge.disputes(entries) if conflicts is None else conflicts
    readings, labels, slides = {}, {}, {}
    disallowed = set()
    for owner, entry in entries.items():
        dataset = entry["dataset"]
        omitted = unavailable_frames(entry)
        blocked_slides = {veto_scope(key[-1]) for key in omitted if key[-1].startswith("幻灯片 ")}
        for index, part in enumerate(entry["fragments"]):
            position = (owner, index)
            # A native illustration and its rendered slide are distinct
            # positive grants but can expose the same rejected content.
            if "frameSeal" in entry and part.get("location", "").startswith("幻灯片 "):
                scope = veto_scope(part["location"])
                slides.setdefault((entry["digest"], scope), set()).add(position)
                if scope in blocked_slides:
                    disallowed.add(position)
            facts = part.get("facts", ())
            if (not searchable(entry) or omitted and frame_key(part) in omitted
                    or part.get("frameBlocked") and not (facts or part.get("records"))
                    or entry.get("restriction") or part.get("pending") or part.get("rejected") or part.get("deferred")
                    or not set(part.get("automatic", ())) <= set(part.get("approved", ())) <= set(facts)
                    or position in disputes or any(not knowledge._public(fact) for fact in facts)):
                disallowed.add(position)
            for row in part.get("records", ()):
                # A chart may repeat the same labels across a thousand loads.
                # Check each distinct set of original strings once per pass.
                if row["metric"] not in metrics.METRICS or row["channel"] not in metrics.CHANNELS:
                    disallowed.add(position)
                    continue
                names = _LABELS(row)
                if names not in labels:
                    labels[names] = knowledge._public(metrics.describe(row))
                if not labels[names]:
                    disallowed.add(position)
                key = dataset, metrics.identity(row)
                value = metrics.reading(row)
                if key not in readings:
                    readings[key] = value, [position]
                else:
                    prior, positions = readings[key]
                    if prior == value:
                        positions.append(position)
                    else:
                        disallowed.update(positions)
                        disallowed.add(position)
                        readings[key] = None, []
    for positions in slides.values():
        if not positions.isdisjoint(disallowed):
            disallowed.update(positions)
    return disallowed


def _coverage(dataset: str, row: dict) -> str:
    key = json.dumps([dataset, metrics.identity(row)], ensure_ascii=False, separators=(",", ":"))
    return sha256(key.encode()).hexdigest()


def _candidate(entry: dict, index: int, kind: str, **proof) -> dict:
    return {"owner": entry["id"], "index": index, "kind": kind, "proof": {"stamp": entry["stamp"], **proof}}


def _charts(entries, targets, scores, exclusions):
    # Rejoin the exact identities *after* filtering, sampling, verification and
    # character limits. Different chart projections can carry the same row.
    choices = []
    for owner, entry in entries.items():
        dataset = entry["dataset"]
        if dataset not in targets:
            continue
        for index, part in enumerate(entry["fragments"]):
            if not part.get("visual") or (owner, index) in exclusions:
                continue
            hits = {}
            for number, row in enumerate(part.get("records", ())):
                identity = metrics.identity(row)
                if identity in targets[dataset] and targets[dataset][identity] in (None, (owner, index)):
                    hits.setdefault((dataset, identity), number)
            if hits:
                choices.append((hits, scores.get((owner, index), 0), entry, index))
    missing = {(dataset, key) for dataset, rows in targets.items() for key in rows}
    primary, reserve = [], []
    while choices and len(primary) + len(reserve) < _LIMIT:
        # Stable input order breaks equal scores. Keep duplicate projections
        # in reserve in case a stronger chart has no current public review.
        best = max(range(len(choices)), key=lambda i: (
            len(missing.intersection(choices[i][0])), len(choices[i][0]), choices[i][1],
        ))
        hits, _, entry, index = choices.pop(best)
        group = primary if missing.intersection(hits) else reserve
        missing.difference_update(hits)
        rows = entry["fragments"][index]["records"]
        numbers = list(hits.values())[:knowledge_verify.FACT_LIMIT]
        coverage = [_coverage(entry["dataset"], rows[n]) for n in numbers]
        group.append(_candidate(entry, index, "image", records=numbers, coverage=coverage))
    return primary, reserve


def _pieces(fact: str) -> list[str]:
    """Only complete source lines or complete clauses can form an excerpt."""
    result = []
    for line in fact.splitlines():
        result.append(line)
        parts = re.split("[,，；;]", line)
        if len(parts) > 1:
            result.extend(parts)
    return result


def _fact_kind(part: dict, fact: str, markdown=None) -> str | None:
    # Later fragments of a long PDF page have no raster of their own.
    if _PAGE.fullmatch(part.get("location", "")):
        return "pdf"
    if part.get("visual"):
        # HTML and Office illustrations also carry neighbouring text. A
        # nearby paragraph does not attest to the contents of the image.
        return "image" if fact in part.get("approved", ()) else None
    if markdown:
        return "table"
    lines = fact.splitlines()
    header = knowledge._CELL.sub("", lines[0])
    return "table" if len(lines) > 1 and knowledge._table_heading(header) else "text"


def _positions(fact, projection):
    pieces = _pieces(fact)
    positions = []
    cursor = 0
    for line in projection.splitlines():
        try:
            at = pieces.index(line, cursor)
        except ValueError:
            # A shared unit can be repeated in the answer. Show the
            # original heading and reading without synthesizing a value.
            units = knowledge._UNIT.findall(pieces[0])
            if len(units) != 1 or not line.endswith(" " + units[0]):
                return None
            try:
                at = pieces.index(line.removesuffix(" " + units[0]), cursor)
            except ValueError:
                return None
        positions.append(at)
        cursor = at + 1
    return positions


def _picture_proof(part, fact, projection):
    proof = {"fact": part["facts"].index(fact)}
    if fact != projection:
        proof["excerpt"] = True
        if parts := _positions(fact, projection):
            proof["parts"] = parts
    return proof


def picture_lines(entry, candidate, exclusions):
    """Recompute only complete returned claims and precisely identified clauses."""
    index, proof, kind = candidate["index"], candidate["proof"], candidate["kind"]
    main = entry["fragments"][index]
    label = preview_candidates.frame_label(main.get("location", ""))
    if "index" in proof:
        raise ValueError("画面证据含重复位置")
    fields = {k: v for k, v in proof.items() if k not in ("also", "stamp")}
    extra = proof.get("also", [])
    if not isinstance(extra, list) or len(extra) >= knowledge_verify.FACT_LIMIT:
        raise ValueError("画面证据数量无效")
    lines = []
    seen = set()
    for source in (fields, *extra):
        item = source.copy()
        pos = item.pop("index", index)
        n = item["fact"]
        if (type(n) is not int or n < 0 or type(pos) is not int or pos < 0 or (pos, n) in seen
                or (entry["id"], pos) in exclusions):
            raise ValueError("画面证据索引无效")
        seen.add((pos, n))
        part = entry["fragments"][pos]
        if pos != index and (kind != "image" or not label.endswith(" 总览")
                             or preview_candidates.frame_label(part["location"]) != label):
            raise ValueError("证据属于不同画面")
        fact = part["facts"][n]
        if _fact_kind(part, fact) != kind or not knowledge._public(fact):
            raise ValueError("画面证据已失效")
        if set(item) == {"fact"}:
            lines.append(fact)
        elif item.get("excerpt") is True and set(item) <= {"fact", "excerpt", "parts"}:
            if "parts" in item:
                pieces = _pieces(fact)
                if not _indices(item["parts"], len(pieces)):
                    raise ValueError("摘录位置无效")
                text = "\n".join(pieces[n] for n in item["parts"])
                if knowledge._public(text):
                    lines.append(text)
        else:
            raise ValueError("画面证据无效")
    return lines


def _markdown_candidate(entry, index, number, columns):
    # A projected fact number can change after a sibling is revoked. Bind the
    # selected columns to the sealed occurrence, including its physical line.
    ref = entry["fragments"][index]["factRefs"][number]
    key = digest([entry["stamp"], index, ref, columns])
    return _candidate(entry, index, "table", fact=number, rows=[ref["row"]], columns=columns, markdown=key)


def _fact_candidate(entry, block, fact, selection):
    part = entry["fragments"][block.index]
    position = part["facts"].index(fact)
    markdown = knowledge._markdown_row(part, position)
    kind = _fact_kind(part, fact, markdown)
    if not kind:
        return None
    projection = selection.focus(fact, markdown, entry.get("stamp", ""))
    if not (block.verified or block.related or selection.query in _normalise(projection)
            or knowledge._terms(selection.query).intersection(knowledge._terms(_normalise(projection)))):
        return None
    proof = {"fact": position}
    if kind in {"image", "pdf"}:
        proof = _picture_proof(part, fact, projection)
    elif kind == "table":
        lines = fact.splitlines()
        if not markdown and knowledge_products.Field.read(fact):
            # The product, its condition and the selected specification
            # already form one verified row. Do not infer a second layout.
            if not projection:
                return None
            columns = list(range(len(knowledge._cells(lines[0]))))
            return _candidate(entry, block.index, kind, fact=position, rows=[1], columns=columns)
        wanted = iter(projection.splitlines())
        expected = next(wanted, None)
        rows, omitted = [], set()
        for rendered, number, hidden in knowledge._table(lines, selection, markdown):
            if rendered == expected:
                rows.append(number)
                omitted.update(hidden)
                expected = next(wanted, None)
        if expected is not None or not rows:
            return None
        if markdown:
            columns = [key for key in knowledge._markdown_columns(markdown, selection)
                       if key not in omitted and markdown[1][key]]
            return _markdown_candidate(entry, block.index, position, columns) if columns else None
        # Exclude a column if any selected nonempty value was withheld. A
        # genuine sparse cell remains blank under its original heading.
        columns = [n for n, key in enumerate(knowledge._cells(lines[0])) if key not in omitted]
        if not columns:
            return None
        proof.update(rows=rows, columns=columns)
    elif kind == "text":
        positions = _positions(fact, projection)
        if not positions:
            return None
        proof.update(parts=positions)
    return _candidate(entry, block.index, kind, **proof)


def candidates(entries: dict, retained: list, ranked: list, selection: knowledge._Selection,
               *, conflicts: dict | None = None) -> list[dict]:
    """Prepare a bounded batch before adding anything to the request-local collector."""
    exclusions = blocked(entries, conflicts=conflicts)
    scores = {}
    for score, owner, index in ranked:
        scores.setdefault((owner, index), score)
    targets, visuals, passages = {}, [], []
    returned, positions = {}, {}

    def include(candidate, row):
        owner, index = candidate["owner"], candidate["index"]
        label = preview_candidates.frame_label(entries[owner]["fragments"][index].get("location", ""))
        key = (owner, label if label.endswith(" 总览") and candidate["kind"] == "image" else index)
        if prior := positions.get(key):
            base = prior["proof"]
            source = candidate["proof"]
            identity = index, source["fact"]
            if (identity != (prior["index"], base["fact"]) and len(base.get("also", ())) < knowledge_verify.FACT_LIMIT - 1
                    and all((p["index"], p["fact"]) != identity for p in base.get("also", ()))):
                base.setdefault("also", []).append(dict(index=index, **{k: v for k, v in source.items() if k != "stamp"}))
        else:
            positions[key] = candidate
            preview_candidates.bind(owner, index, row)
            visuals.append(candidate)

    for row, (block, kept) in enumerate(retained):
        for number in kept:
            if number in block.samples:
                key = metrics.identity(block.samples[number])
                source = (block.owner, block.index) if block.verified else None
                targets.setdefault(block.dataset, {})[key] = source
            elif block.facts and (block.owner, block.index) not in exclusions:
                candidate = _fact_candidate(entries[block.owner], block, block.facts[number], selection)
                if not candidate:
                    continue
                if not block.verified and "markdown" not in candidate["proof"]:
                    returned.setdefault((entries[block.owner]["dataset"], block.facts[number]), row)
                if candidate["kind"] in {"image", "pdf"}:
                    include(candidate, row)
                else:
                    passages.append(candidate)
    # Literal deduplication can retain just one of several identical facts.
    # Rejoin only ranked, approved occurrences in the same dataset, never by caption.
    if returned:
        for owner, index in scores:
            if len(visuals) >= _LIMIT:
                break
            entry = entries[owner]
            part = entry["fragments"][index]
            if not part.get("visual") or (owner, index) in exclusions:
                continue
            for fact in part.get("approved", ()):
                key = entry["dataset"], fact
                if key in returned:
                    proof = _picture_proof(part, fact, selection.focus(fact))
                    include(_candidate(entry, index, _fact_kind(part, fact), **proof), returned[key])
    charts, reserve = _charts(entries, targets, scores, exclusions)
    return (charts + visuals + passages + reserve)[:_LIMIT]


def _indices(numbers: object, size: int, start: int = 0) -> bool:
    return (isinstance(numbers, list) and 0 < len(numbers) <= size
            and all(type(n) is int and start <= n < size for n in numbers)
            and numbers == sorted(set(numbers)))


def resolve(entries: dict, candidate: dict, *, exclusions: set | None = None) -> dict | None:
    """Rebuild a private proof against a freshly verified, eligible publication.

    The stamp binds the complete pair including the original, model, facts and
    their order. Neither a query nor client-supplied captions become content.
    """
    try:
        owner, index, kind, proof = (candidate[k] for k in ("owner", "index", "kind", "proof"))
        entry = entries[owner]
        if entry.get("stamp") != database.pair_stamp(entry):
            return None
        entry = database.serving_pair(entry)
        if exclusions is None:
            exclusions = blocked(entries)
        if (not searchable(entry) or entry["id"] != owner or type(index) is not int
                or index < 0 or proof["stamp"] != entry["stamp"]
                or (owner, index) in exclusions):
            return None
        part = entry["fragments"][index]
        if "records" in proof:
            numbers, rows = proof["records"], part["records"]
            if (kind != "image" or not part["visual"] or set(proof) != {"stamp", "records", "coverage"}
                    or not _indices(numbers, len(rows)) or len(numbers) > knowledge_verify.FACT_LIMIT
                    or proof["coverage"] != [_coverage(entry["dataset"], rows[n]) for n in numbers]):
                return None
            return {}
        number = proof["fact"]
        if type(number) is not int or number < 0:
            return None
        fact = part["facts"][number]
        markdown = knowledge._markdown_row(part, number)
        if not kind or kind != _fact_kind(part, fact, markdown) or not knowledge._public(fact):
            return None
        if kind in {"image", "pdf"}:
            picture_lines(entry, candidate, exclusions)
            return {}
        if kind == "text":
            pieces = _pieces(fact)
            if set(proof) != {"stamp", "fact", "parts"} or not _indices(proof["parts"], len(pieces)):
                return None
            text = "\n".join(pieces[i] for i in proof["parts"])
            return {"text": text} if knowledge._public(text) else None
        if markdown:
            titles, values = markdown
            columns = proof["columns"]
            if (not _indices(columns, len(titles)) or candidate != _markdown_candidate(entry, index, number, columns)
                    or type(proof["rows"][0]) is not int):
                return None
            return {"columns": [titles[i] for i in columns], "rows": [[values[i] for i in columns]]}
        lines = fact.splitlines()
        titles = knowledge._cells(lines[0])
        if (set(proof) != {"stamp", "fact", "columns", "rows"}
                or not _indices(proof["columns"], len(titles)) or not _indices(proof["rows"], len(lines), 1)):
            return None
        keys = list(titles)
        columns = [keys[i] for i in proof["columns"]]
        return {"columns": [titles[key] for key in columns],
                "rows": [[cells.get(key, "") for key in columns]
                         for cells in (knowledge._cells(lines[i]) for i in proof["rows"])]}
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None
