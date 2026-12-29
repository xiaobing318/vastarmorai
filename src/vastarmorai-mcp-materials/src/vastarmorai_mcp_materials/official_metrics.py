"""Search approved chart rows in their own official category, keeping the page as the citation."""

from datetime import date
from urllib.parse import urlsplit

from . import evidence_projection, knowledge_metrics as metrics
from .documents import _evidence_status
from .records import MaterialDocument, OfficialMeasurement, SearchHit, _MaterialSnapshot, _Query
from .terms import _identities, _search_text


def _members(copy: dict) -> dict[str, dict[str, int]]:
    """Count ZIP members in the original order, including omitted positions, without disclosing paths."""
    parts = copy["fragments"].copy()
    for gap in copy.get("skipped", ()):
        if type(gap.get("position")) is int:
            parts.insert(gap["position"], gap)
    members = {}
    for part in parts:
        if urlsplit(part["url"]).path.lower().endswith(".zip"):
            names = members.setdefault(part["url"], {})
            names.setdefault(part["name"], len(names) + 1)
    return members


def collect(copy: dict, source: dict) -> tuple[OfficialMeasurement, ...]:
    """Join only approved public rows to their original positions, never to the filtered index."""
    from .knowledge import _public

    authorized = {r["id"]: r for r in source.get("reviewedFacts", ())
                  if r.get("kind") == "record" and r.get("status") == "approved" and r.get("proof")}
    if not authorized or source.get("conflicts"):
        return ()
    originals = source.get("available", {})
    numbers = {url: i for i, url in enumerate(originals, 1)}
    members = _members(copy)
    measurements = {}
    for part in copy["fragments"]:
        rows, refs = part.get("records", ()), part.get("recordRefs", ())
        if not rows or len(rows) != len(refs) or not _public(part["location"]):
            continue
        url = part["url"]
        if originals.get(url) != part["sha256"]:
            continue
        approvals = {r["index"]: r for key in part.get("reviewIds", ()) if (r := authorized.get(key))}
        locator = f"官网附件 {numbers[url]} · {part['location']}"
        if url in members:
            locator += f" · 压缩包成员 {members[url][part['name']]}"
        for row, ref in zip(rows, refs, strict=True):
            index = ref["index"]
            approval = approvals.get(index)
            if (not approval or approval["url"] != url or approval["sha256"] != part["sha256"]
                    or approval["proof"]["digest"] != ref["digest"]
                    or evidence_projection.digest(row) != ref["digest"]):
                continue
            try:
                checked = date.fromisoformat(approval["date"]).isoformat()
            except (KeyError, ValueError, TypeError):
                continue
            identity = metrics.identity(row)
            if identity not in measurements:
                measurements[identity] = OfficialMeasurement(row, locator, index, checked)
            elif (prior := measurements[identity]) and metrics.reading(prior.record) != metrics.reading(row):
                measurements[identity] = None
    return tuple(value for value in measurements.values() if value)


def rank(snapshot: _MaterialSnapshot, candidates: list[MaterialDocument], query: _Query, prepared: _Query,
         hits: list[SearchHit]) -> list[SearchHit]:
    """A chart can answer a measurement request even when its page title is unrelated."""
    if (query.catalog_requested or query.video_requested or query.intents not in ((), ("manual",))
            or hits and _evidence_status(hits[0].document.metadata) != "verified"):
        return hits
    filters = metrics.conditions(query.text)
    # A trailing question can qualify a list of cards. A target with its
    # own measurement must keep the value stated for that target.
    request = query.text if "metric" in filters.fields else prepared.text
    accepts = metrics.record_filter(request, full_query=prepared.text)
    if len(prepared.targets) > 1 and (shared := metrics.conditions(prepared.text)).benchmark:
        # “GPU A and GPU B at concurrency 8” shares the load, never the device identity.
        filters.benchmark = True
        filters.fields = shared.fields | filters.fields
        filters.quant = filters.quant or shared.quant
        filters.models = filters.models or shared.models
    if not filters.benchmark:
        return hits
    selected = []
    target = query.targets[0]
    score = max((hit.score for hit in hits), default=0.0) + 1
    for doc in candidates:
        rows = snapshot.measurements.get(doc.relative_path)
        if (not rows or query.skus and query.skus != doc.skus or not query.colors <= doc.colors
                or not query.capacities <= doc.capacities or not target.variants <= doc.variants):
            continue
        matches = tuple(cell for cell in rows if filters.matches(cell.record) and accepts(cell.record) and
                        (not query.gpus or query.gpus <= _identities(_search_text(cell.record["gpu"]))[1]))
        if matches:
            selected.append(SearchHit(doc, score, matches))
    if not selected:
        return hits
    paths = {hit.document.relative_path for hit in selected}
    return [*selected, *(hit for hit in hits if hit.document.relative_path not in paths)]


def line(cell: OfficialMeasurement) -> str:
    return (f"{cell.locator} · 原生记录 {cell.index + 1}（{cell.date} 核验）"
            f"{metrics.describe(cell.record)}")


def passage(rows: tuple[OfficialMeasurement, ...], allowance: int) -> tuple[str, bool]:
    """Never split a reading from its conditions, original record number or unit."""
    lines = []
    for cell in rows:
        reading = line(cell)
        if len(reading) + bool(lines) > allowance:
            return "\n".join(lines), True
        allowance -= len(reading) + bool(lines)
        lines.append(reading)
    return "\n".join(lines), False
