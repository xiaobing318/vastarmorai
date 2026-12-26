"""Project only returned official evidence and replay its exact binding on each read."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from urllib.parse import urlsplit

from . import preview_candidates, preview_observations
from .documents import _LABELLED_LIST_ITEM, _REVIEW_SECTION, _is_table_separator
from .evidence import _FAN_SIZE_FIELDS, _applicable_reviews, _requested_specs
from .fragment_scope import unavailable_frames, frame_key
from .knowledge import _Selection, _public
from .knowledge_verify import FACT_LIMIT
from .query import _query_tokens
from .records import MaterialDocument, _Evidence, _MaterialSnapshot, _Query
from .terms import _identities, _normalise, _search_text


def _key(*values) -> str:
    # Same canonical field order and encoding as materials_sync.reviews_cache.key.
    return sha256(json.dumps(values, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _part_key(path: str, copy: dict, part: dict, row: dict) -> str:
    member = part["name"] if urlsplit(part["url"]).path.lower().endswith(".zip") else ""
    return _key("understanding", path, row["owner"], copy["binding"], copy["processor"],
                part["url"], part["sha256"], member, row["scope"], part["location"], row["text"])


def _published(row: dict) -> str:
    condition = f"适用条件【{row['condition']}】 " if row.get("condition") else ""
    return (f"- {row['scope']}（{row['locator']}，{row['date']} 核验） "
            f"{condition}{row['text']} [官网原件]({row['url']})")


def _valid(row: dict, source: dict, path: str, *, status="approved") -> bool:
    if (row.get("path") != path or not row.get("owner") or row["owner"] != source.get("identityKey")
            or source.get("available", {}).get(row["url"]) != row["sha256"]
            or row.get("status") != status or row.get("error") or not row.get("text")):
        return False
    text = row["text"]
    if not any(c in text for c in "\t\r\n"):
        text = re.sub(r" *[:：] *", ":", re.sub(" +", " ", text.strip()))
    fields = row["owner"], row["sha256"], row["scope"], text
    claim = _key(*fields, row["condition"]) if row.get("condition") else _key(*fields)
    kind = row.get("kind", "fact")
    if row.get("row") or kind != "fact" or row.get("method") == "xlsx" and "fieldIndex" in row:
        claim = _key(claim, kind, row["locator"])
    return row["claim"] == claim and row["id"] == _key(row["input"], claim, row["model"], row["locator"])


def _locations(path: str, source: dict, copy: dict, body: str, *,
               located_revocations=None) -> tuple[dict[int, list[dict]], set[int]]:
    """A review on one page, member or frame cannot authorize a different one."""
    parts = copy.get("fragments", ())
    approvals, assets, proposals = defaultdict(list), defaultdict(list), defaultdict(list)
    omitted = unavailable_frames(copy)
    denied = {i for i, part in enumerate(parts) if omitted and frame_key(part) in omitted}
    published = "\n" + body.partition(_REVIEW_SECTION)[2].strip() + "\n"
    for i, part in enumerate(parts):
        origin = part["url"], part["sha256"]
        assets[origin].append(i)
        for text in part.get("pending", ()):
            proposals[origin, " ".join(part["location"].split()), text].append(i)

    def positions(origin, row):
        if "proof" in row:
            return [i for i in assets.get(origin, ()) if row["id"] in parts[i].get("reviewIds", ())]
        return [i for i in proposals.get((origin, row["locator"], row["text"]), ())
                if row["model"] == copy["processor"] and _part_key(path, copy, parts[i], row) == row["input"]]

    for row in source.get("reviewedFacts", ()):
        origin = row["url"], row["sha256"]
        indices = assets.get(origin, ())
        if row.get("status") == "revoked":
            # The withdrawn line must be absent. Narrow its veto only when
            # the complete original proof still identifies one exact fragment.
            if (row["method"] == "understanding" and _valid(row, source, path, status="revoked")
                    and f"\n{_published(row)}\n" not in published and len(matches := positions(origin, row)) == 1):
                denied.add(matches[0])
                if located_revocations is not None:
                    located_revocations.add((row["id"], row["sha256"]))
            else:
                denied.update(indices)
            continue
        if row.get("kind", "fact") != "fact":
            if not _valid(row, source, path) or len(positions(origin, row)) != 1:
                denied.update(indices)
            continue
        if (not _valid(row, source, path) or f"\n{_published(row)}\n" not in published
                or not _public(row["text"]) or not _public(row["scope"])
                or row.get("condition") and not _public(row["condition"])):
            denied.update(indices)
            continue
        if row["method"] == "understanding":
            indices = positions(origin, row)
        elif row["method"] == "vision":
            # The legacy OCR decision refers to a whole still, never one frame of a movie.
            indices = [i for i in indices if parts[i].get("visual") and parts[i]["location"] == "图片 总览"]
        elif row["method"] == "xlsx":
            # Only the approved SKU column and condition may leave the published citation.
            indices = [-1]
        else:
            indices = []
        if len(indices) == 1:
            approvals[indices[0]].append(row)
    for i, part in enumerate(parts):
        approved = {row["text"] for row in approvals.get(i, ())}
        if part.get("deferred") or "reviewIds" not in part and set(part.get("pending", ())) - approved:
            denied.add(i)
    return approvals, denied


def blocked(snapshot: _MaterialSnapshot, rejected: set[str]) -> set[tuple[str, int]]:
    """Include withdrawn claims, unresolved positions and other owners of identical bytes."""
    denied, digests = set(), set(rejected)
    documents = {doc.relative_path: doc for doc in snapshot.documents}
    for path in snapshot.official_sources.keys() | snapshot.official.keys():
        copy = snapshot.official.get(path, {})
        source = snapshot.official_sources.get(path)
        doc = documents[path]
        parts = copy.get("fragments", ())
        if (source is None or source.get("conflicts") or source.get("retiredFields")
                or doc.metadata.get("invalidated_sections") or doc.metadata.get("invalidated_fields")):
            denied.update((path, i) for i in range(-1, len(parts)))
            continue
        try:
            located = set()
            _, unresolved = _locations(path, source, copy, doc.body, located_revocations=located)
            denied.update((path, i) for i in unresolved)
            for row in source.get("reviewedFacts", ()):
                if row["status"] != "approved" or {row["id"], row["claim"], row["sha256"]} & rejected:
                    if (row["id"], row["sha256"]) not in located:
                        digests.add(row["sha256"])
                    denied.add((path, -1))
        except (KeyError, TypeError, ValueError, AttributeError):
            denied.update((path, i) for i in range(-1, len(parts)))
    for path, copy in snapshot.official.items():
        denied.update((path, i) for i, part in enumerate(copy["fragments"]) if part["sha256"] in digests)
    return denied


@dataclass(frozen=True, slots=True)
class _Entry:
    line: str
    text: str
    payload: dict
    index: int = -1
    review: bool = False

    def candidate(self, path: str, copy: dict, stamp: str) -> dict:
        if self.payload:
            kind = "text" if "text" in self.payload else "table"
        else:
            part = copy["fragments"][self.index]
            kind = "pdf" if part["name"].lower().endswith(".pdf") else "image"
        proof = _key(stamp, path, self.index, kind, self.line, self.payload)
        return {"owner": path, "index": self.index, "kind": kind, "proof": {"key": proof}}


def _reviewed(row: dict, index: int, copy: dict) -> _Entry:
    line, text = _published(row), row["text"]
    if index >= 0:
        part = copy["fragments"][index]
        if part.get("visual") or part["name"].lower().endswith(".pdf"):
            return _Entry(line, text, {}, index, True)
    if row["method"] == "xlsx" and (pair := _LABELLED_LIST_ITEM.match("- " + text)):
        data = {"columns": ["产品编号", "适用条件", pair[1]], "rows": [[row["scope"], row.get("condition", ""), pair[2]]]}
    else:
        prefix = " ".join(filter(None, (row["scope"], row.get("condition"))))
        data = {"text": f"{prefix}\n{text}"}
    return _Entry(line, text, data, index, True)


def _columns(line: str) -> list[str]:
    if line.startswith("|") and line.endswith("|") and "\\|" not in line:
        return [cell.strip() for cell in line[1:-1].split("|")]
    return []


def _body(doc: MaterialDocument, copy: dict) -> Iterator[_Entry]:
    # Historical website transcripts carry the digest immediately after the image URL.
    # Product content views remove those two maintenance lines before returning a hit.
    lines = doc.body.partition(_REVIEW_SECTION)[0].splitlines()
    pictures = {}
    for i, part in enumerate(copy.get("fragments", ())):
        if part.get("visual") and part["location"] == "图片 总览":
            pictures[part["url"], part["sha256"]] = i
    section, columns, index = "", [], -1
    for pos, line in enumerate(lines):
        if line.startswith("#"):
            if line.startswith("## "):
                section = line[3:]
            index = -1
            continue
        if "[官网原图]" in line:
            index = -1
            if (section in {"介绍图片中的已核验知识", "图片核验与知识转录"}
                    and doc.metadata.get("image_transcription_status") == "verified"
                    and (link := re.search(r"\[官网原图\]\((https://[^)\s]+)\)", line))):
                following = next((s for s in lines[pos + 1:pos + 4] if s.strip()), "")
                if match := re.fullmatch(r"(?:- |原图 )SHA-256：`([a-f0-9]{64})`", following):
                    url = link[1].replace("https://www.vastarmor.com/", "https://www.vastarmor.com.cn/", 1)
                    index = pictures.get((link[1], match[1]), pictures.get((url, match[1]), -1))
            continue
        if cells := _columns(line):
            if pos + 1 < len(lines) and (rule := _columns(lines[pos + 1])) and all(map(_is_table_separator, rule)):
                columns = cells
            elif len(cells) == len(columns) and any(cells) and not all(map(_is_table_separator, cells)):
                yield _Entry(line, line, {"columns": columns, "rows": [cells]})
            continue
        columns = []
        if not line.strip() or line.startswith("|"):
            continue
        if index >= 0:
            yield _Entry(line, line, {}, index)
        elif pair := _LABELLED_LIST_ITEM.match(line):
            yield _Entry(line, line, {"columns": ["字段", "值"], "rows": [[pair[1], pair[2]]]})
        else:
            yield _Entry(line, line, {"text": line})


def _entries(doc: MaterialDocument, snapshot: _MaterialSnapshot):
    path = doc.relative_path
    source = snapshot.official_sources.get(path)
    if (source is None or source.get("conflicts") or path in snapshot.restricted_paths
            or path in snapshot.warnings or doc.metadata.get("invalidated_sections")
            or doc.metadata.get("invalidated_fields")):
        return
    copy = snapshot.official.get(path, {})
    stamp = _key(doc.source_url, doc.body, source, copy)
    approvals, denied = _locations(path, source, copy, doc.body)
    for index, rows in approvals.items():
        if index not in denied:
            for row in rows:
                item = _reviewed(row, index, copy)
                yield item, item.candidate(path, copy, stamp)
    if source.get("reviewBase"):
        return
    for item in _body(doc, copy):
        if item.index in denied:
            continue
        if item.payload.get("columns") and not all(not col or _public(col) for col in item.payload["columns"]):
            continue
        if _public(item.text):
            yield item, item.candidate(path, copy, stamp)


def _frame(snapshot: _MaterialSnapshot, candidate: dict) -> tuple:
    """Only crops of one original, archive member, illustration and frame may share facts."""
    owner = candidate["owner"]
    part = snapshot.official[owner]["fragments"][candidate["index"]]
    label = preview_candidates.frame_label(part["location"])
    return owner, part["url"], part["name"], part["sha256"], label


def _lookup(snapshot: _MaterialSnapshot, candidate: dict) -> list[_Entry]:
    if (not isinstance(candidate, dict) or set(candidate) != {"owner", "index", "kind", "proof"}
            or type(candidate["index"]) is not int or not isinstance(candidate["proof"], dict)):
        return []
    proof = candidate["proof"]
    keys = [proof.get("key")]
    if set(proof) != {"key"}:
        related = proof.get("related")
        if (set(proof) != {"key", "related"} or candidate["kind"] != "image"
                or not isinstance(related, list) or not 0 < len(related) < FACT_LIMIT):
            return []
        keys.extend(related)
    if not all(isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
        return []
    doc = next((d for d in snapshot.documents if d.relative_path == candidate["owner"]), None)
    if doc:
        try:
            wanted = set(keys)
            found = {}
            for item, current in _entries(doc, snapshot):
                key = current["proof"]["key"]
                if key not in wanted:
                    continue
                if current["kind"] != candidate["kind"]:
                    return []
                if key == keys[0]:
                    if current["index"] != candidate["index"]:
                        return []
                elif _frame(snapshot, current) != _frame(snapshot, candidate):
                    return []
                found[key] = item
                if len(found) == len(keys):
                    return [found[key] for key in keys]
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            return []
    return []


def resolve(snapshot: _MaterialSnapshot, candidate: dict) -> dict | None:
    """Rebuild from the filtered snapshot. Proofs cannot supply paths, text, rows or pixels."""
    items = _lookup(snapshot, candidate)
    return items[0].payload if items else None


def context(snapshot: _MaterialSnapshot, candidate: dict) -> list[str]:
    """Give the selector complete, returned image claims without changing the short caption."""
    items = _lookup(snapshot, candidate)
    if not items or candidate["kind"] != "image":
        return []
    return list(dict.fromkeys(item.text for item in items))


def caption(snapshot: _MaterialSnapshot, candidate: dict) -> str:
    """Keep a complete short citation. Long claims can lose qualifiers if shortened."""
    items = _lookup(snapshot, candidate)
    if items and not items[0].payload:
        text = items[0].text.strip().removeprefix("- ").removeprefix("> ")
        if len(text) <= 96 and _public(text):
            return text
    return ""


def _relevance(item: _Entry, query: _Query, labels: frozenset[str], focus: set[str]) -> int:
    text = _search_text(item.text)
    skus, gpus = _identities(text)
    if (query.skus and skus - query.skus) or (query.gpus and gpus - query.gpus):
        return 0
    if labels:
        if item.review:
            pair = _LABELLED_LIST_ITEM.match("- " + item.text)
            return int(bool(pair and _normalise(pair[1]) in labels))
        if rows := item.payload.get("rows"):
            return int(_normalise(rows[0][0]) in labels)
        if labels & _FAN_SIZE_FIELDS and "风扇" in text and re.search(r"\d\s*(?:mm|毫米)", text):
            return 1
        return int(any(label in text for label in labels))
    return len(focus & _query_tokens(text))


def _matches(doc: MaterialDocument, query: _Query, prepared: _Query, snapshot: _MaterialSnapshot,
             content: str) -> Iterator[tuple[tuple, tuple, dict]]:
    returned = Counter(content.splitlines())
    source_lines = Counter(doc.body.splitlines())
    reviews = {row.line for row in _applicable_reviews(doc, query)}
    specs = ()
    if doc.metadata.get("page_type") == "product_detail":
        specs = _requested_specs(query.text, doc.reviews) or _requested_specs(prepared.text, doc.reviews)
    labels = frozenset().union(*specs)
    model_tokens = _query_tokens(" ".join((*query.skus, *query.gpus)).replace(":", " "))
    selection = _Selection.parse(query.text)
    focus = {token for token in query.tokens - model_tokens if len(token) > 1} - {
        "显卡", "产品", "请问", "什么", "多少", "是否", "介绍", "资料", "查询", "官方", "官网", "瀚铠", "支持",
    }
    for item, candidate in _entries(doc, snapshot):
        # A repeated transcript cut down to one occurrence no longer identifies the returned picture.
        if returned[item.line] < source_lines[item.line] or item.review and doc.reviews and item.line not in reviews:
            continue
        if selection.subject or selection.mode or selection.scope.fields:
            focused = selection.focus(item.text)
            if not focused or candidate["kind"] == "image" and focused != item.text:
                continue
        relevance = _relevance(item, query, labels, focus)
        if not relevance:
            continue
        owner = doc.relative_path
        identity = owner, candidate["kind"]
        vector = 0
        if candidate["kind"] == "table":
            identity += (item.line,)
        elif not item.payload:
            part = snapshot.official[owner]["fragments"][item.index]
            location = re.sub(r"( 总览| 局部 [0-9,]+| 第 \d+ 段)$", "", part["location"])
            identity = part["sha256"], part["name"], location
            vector = preview_candidates.scores().get((owner, item.index), 0)
        rank = (relevance, not item.payload, vector)
        yield rank, identity, candidate


def collect(snapshot: _MaterialSnapshot, response: dict, evidence: list[_Evidence], prepared: _Query) -> None:
    """A complete single scope is implicit in the public result. Preserve its primary hit too."""
    if (not preview_candidates.enabled() or not evidence or not prepared.text or prepared.catalog_requested
            or response.get("safeAnswer") or response.get("responseMode") or response.get("clarification")):
        return
    returned = {row["relativePath"]: row["content"] for row in response.get("results", ())}
    best, coverage, visual = {}, defaultdict(set), {}
    pictures = defaultdict(dict)
    for scope in evidence:
        if not scope.hit or scope.candidate_skus:
            continue
        doc = scope.hit.document
        content = returned.get(doc.relative_path)
        if not content or not content.strip(" #…\n"):
            continue
        owner = doc.relative_path
        copy = snapshot.official.get(owner)
        if (copy and scope.query.skus <= doc.skus and scope.query.gpus <= doc.gpus
                and any(part.get("observations") for part in copy["fragments"])):
            visual[owner] = copy
        for rank, identity, candidate in _matches(doc, scope.query, prepared, snapshot, content):
            if candidate["kind"] in ("image", "pdf"):
                coverage[identity].add(candidate["proof"]["key"])
            if candidate["kind"] == "image":
                # Retain only independently matched lines, never other facts from the same copy.
                keys = pictures[_frame(snapshot, candidate)]
                if len(keys) < FACT_LIMIT:
                    keys[candidate["proof"]["key"]] = None
            if identity not in best or rank > best[identity][0]:
                best[identity] = rank, candidate
    for key in sorted(best, key=lambda k: (len(coverage.get(k, ())) or 1, best[k][0]), reverse=True)[:preview_candidates.CANDIDATE_LIMIT]:
        candidate = best[key][1]
        if candidate["kind"] == "image":
            proof = candidate["proof"]
            related = [k for k in pictures[_frame(snapshot, candidate)] if k != proof["key"]]
            if related:
                proof["related"] = related[:FACT_LIMIT - 1]
        preview_candidates.add(candidate)
    if visual:
        preview_observations.collect(visual, prepared.text, preview_candidates.scores(), snapshot=snapshot)
